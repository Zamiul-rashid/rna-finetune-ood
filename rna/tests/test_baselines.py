"""Tests for rnaft.baselines: RNAfold on short sequences and the run-file writer."""

import json

import numpy as np
import pytest

from rnaft import baselines
from rnaft.baselines import run_path, run_vienna, vienna_fold, vienna_predict
from rnaft.data import Example, parse_dot_bracket, write_split

HAIRPIN = "GGGGAAACCCC"
UNPAIRABLE = "AAAAAAAAAA"


def test_vienna_fold_two_sequences():
    assert vienna_fold(HAIRPIN) == "((((...))))"
    assert vienna_fold(UNPAIRABLE) == "." * len(UNPAIRABLE)


def test_vienna_predict_parallel_matches_serial():
    seqs = [HAIRPIN, UNPAIRABLE]
    serial = vienna_predict(seqs, processes=1)
    parallel = vienna_predict(seqs, processes=2)
    assert serial[0].tolist() == [[0, 10], [1, 9], [2, 8], [3, 7]]
    assert serial[1].shape == (0, 2)
    assert all(np.array_equal(a, b) for a, b in zip(serial, parallel))


def test_run_path_format():
    assert run_path("runs", "none", "vienna", 0, 0).name == "none__vienna__lr0__s0.json"
    assert run_path("runs", "ernierna", "lora", 3e-4, 1).name == "ernierna__lora__lr0.0003__s1.json"


def test_run_vienna_writes_once(tmp_path):
    data_root, runs_dir = tmp_path / "data", tmp_path / "runs"
    data_root.mkdir()
    write_split([Example("h", HAIRPIN, parse_dot_bracket("((((...))))"))], data_root / "val.jsonl")
    out = run_vienna(["val"], data_root, runs_dir, processes=1)
    result = json.loads(out.read_text())
    config = result["config"]
    assert (config["model"], config["arm"], config["lr"], config["seed"]) == ("none", "vienna", 0.0, 0)
    assert result["name"] == "none__vienna__lr0__s0"
    assert result["results"]["val"] == {
        "n": 1, "f1": 1.0, "f1_shift": 1.0, "ids": ["h"], "per_seq_f1": [1.0], "per_seq_f1_shift": [1.0]
    }
    assert run_vienna(["val"], data_root, runs_dir, processes=1) is None


def test_run_vienna_subset(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    examples = [Example(f"h{k}", HAIRPIN, parse_dot_bracket("((((...))))")) for k in range(3)]
    write_split(examples, data_root / "val.jsonl")
    out = run_vienna(["val"], data_root, tmp_path / "runs", processes=1, subset=2)
    assert json.loads(out.read_text())["results"]["val"]["ids"] == ["h0", "h1"]


CHANRG_EVAL = ("val", "test_id", "test_genA", "test_genC", "test_genF")


def chanrg_data(root):
    """A tiny CHANRG-layout data directory: two hairpins per eval split, with family annotations."""
    root.mkdir()
    for split in CHANRG_EVAL:
        meta = {"family": f"{split}_RF", "clan": None, "architecture": None, "super_family": None}
        examples = [Example(f"{split}{k}", HAIRPIN, parse_dot_bracket("((((...))))"), meta) for k in range(2)]
        write_split(examples, root / f"{split}.jsonl")
    return root


def test_cli_runs_vienna_on_chanrg_with_the_pilot_schema(tmp_path):
    """`--dataset chanrg` folds every CHANRG eval split into one file with exactly the bpRNA vienna file's keys."""
    data_root, runs_dir = chanrg_data(tmp_path / "chanrg"), tmp_path / "runs"
    baselines.main(["--dataset", "chanrg", "--data-root", str(data_root), "--runs-dir", str(runs_dir),
                    "--processes", "1"])
    chanrg = json.loads((runs_dir / "none__vienna__lr0__s0.json").read_text())
    assert list(chanrg["results"]) == list(CHANRG_EVAL) and chanrg["config"]["splits"] == list(CHANRG_EVAL)
    assert all(res["n"] == 2 and res["f1"] == 1.0 for res in chanrg["results"].values())
    # same schema as the pilot's vienna file (top-level, config and per-split keys)
    bprna_root = tmp_path / "bprna"
    bprna_root.mkdir()
    write_split([Example("h", HAIRPIN, parse_dot_bracket("((((...))))"))], bprna_root / "val.jsonl")
    bprna = json.loads(run_vienna(["val"], bprna_root, tmp_path / "bprna_runs", processes=1).read_text())
    assert list(chanrg) == list(bprna) and list(chanrg["config"]) == list(bprna["config"])
    assert list(chanrg["results"]["test_genF"]) == list(bprna["results"]["val"])
    # a rerun skips; a bpRNA run pointed at the CHANRG runs directory fails instead of skipping
    assert run_vienna(list(CHANRG_EVAL), data_root, runs_dir, processes=1, dataset="chanrg") is None
    with pytest.raises(ValueError, match="holds a 'chanrg' run"):
        baselines.main(["--runs-dir", str(runs_dir), "--processes", "1"])


def test_cli_split_names_follow_the_dataset(tmp_path):
    with pytest.raises(SystemExit):
        baselines.main(["--split", "test_genA", "--runs-dir", str(tmp_path)])  # not a bpRNA split
    with pytest.raises(SystemExit):
        baselines.main(["--dataset", "chanrg", "--split", "test_ood", "--runs-dir", str(tmp_path)])
