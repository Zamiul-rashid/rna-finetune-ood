"""Tests for rnaft.checkpoint: which arms save what, the JSON record, atomic files, and exact reloads.

Every run here is a short CPU run on a tiny random backbone of the real multimolecule class (tests.test_models).
"""

import json

import numpy as np
import pytest
import torch
from safetensors import safe_open

from rnaft import checkpoint, models, train
from rnaft.checkpoint import (
    BACKBONE_ARMS,
    STAGE1_PREFIX,
    checkpoint_path,
    load_checkpoint,
    read_checkpoint,
    resolve_checkpoint_arms,
    run_eval_examples,
    selected_run_paths,
)
from rnaft.data import load_split
from rnaft.train import load_candidates, predict_candidates, run_one, score
from tests.test_models import tiny_backbone
from tests.test_train import DEVICE, chanrg_root, data_root  # noqa: F401  (pytest fixtures)

# The pilot's run-file top-level keys, in file order (bpRNA runs without a checkpoint must keep exactly these).
PILOT_KEYS = ["name", "config", "git_commit", "host", "gpu_name", "peak_mem_gb", "peak_mem_reserved_gb",
              "torch_version", "params", "wall_time_s", "n_train", "steps_per_epoch", "curves", "best_epoch",
              "epochs_run", "threshold", "threshold_raw", "threshold_at_edge", "val_f1_by_threshold",
              "candidates_file", "results"]


@pytest.fixture
def tiny_models(monkeypatch):
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)


def test_resolve_checkpoint_arms():
    assert resolve_checkpoint_arms("auto", "bprna") == () == resolve_checkpoint_arms(None, "bprna")
    assert resolve_checkpoint_arms("auto", "chanrg") == models.ARMS
    assert resolve_checkpoint_arms("all", "bprna") == models.ARMS
    assert resolve_checkpoint_arms("none", "chanrg") == ()
    assert resolve_checkpoint_arms("full, lp_ft", "bprna") == ("full", "lp_ft")
    with pytest.raises(ValueError, match="unknown arm"):
        resolve_checkpoint_arms("full,bogus", "chanrg")


def test_bprna_default_writes_no_checkpoint(data_root, tmp_path):
    """The pilot path: no checkpoint file, and the run file keeps the pilot's top-level keys in order."""
    path = run_one("ernierna", "onehot", 1e-3, 0, data_root, tmp_path / "runs", max_epochs=1, device=DEVICE)
    assert list(json.loads(path.read_text())) == PILOT_KEYS
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, train.candidates_path(path).name])


def test_chanrg_default_saves_every_arm(chanrg_root, tmp_path):
    path = run_one("ernierna", "onehot", 1e-3, 0, chanrg_root, tmp_path, max_epochs=1, device=DEVICE,
                   dataset="chanrg", train_subsample=12)
    payload = json.loads(path.read_text())
    assert payload["checkpoint"]["file"] == "none__onehot__lr0.001__s0__tr12.ckpt.safetensors"
    assert checkpoint_path(path).exists()
    keys = list(payload)
    assert keys[keys.index("candidates_file") + 1] == "checkpoint"  # inserted before results, nothing else moves
    assert [k for k in keys if k != "checkpoint"] == PILOT_KEYS


def expected_names(net: torch.nn.Module, arm: str) -> set[str]:
    if arm in BACKBONE_ARMS:
        return set(net.state_dict())
    return {n for n, p in net.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("arm", ["onehot", "frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft"])
def test_reloaded_model_reproduces_the_run(tiny_models, data_root, tmp_path, arm):
    """Every arm: the checkpoint holds the documented tensors (float32), its record matches the file, and the
    reloaded model reproduces the stored per-sequence F1 and the sidecar's candidate logits exactly."""
    path = run_one("rinalmo-mega", arm, 1e-3, 0, data_root, tmp_path / "runs", max_epochs=2, device=DEVICE,
                   checkpoint_arms="all")
    payload = json.loads(path.read_text())
    record = payload["checkpoint"]
    ckpt = checkpoint_path(path)
    assert record["file"] == ckpt.name and record["bytes"] == ckpt.stat().st_size
    assert record["sha256"] == checkpoint.file_sha256(ckpt) and record["contents"] == checkpoint.CONTENTS[arm]
    assert not [p for p in path.parent.iterdir() if p.name.startswith(".")]  # no temporary file left behind

    net = load_checkpoint(path, device=DEVICE)  # same device as training: CPU and GPU logits differ slightly
    assert not net.training
    _, tensors = read_checkpoint(path)
    model_tensors, stage1 = checkpoint.split_stage1(tensors)
    assert set(model_tensors) == expected_names(net, arm) and record["n_tensors"] == len(tensors)
    assert all(t.dtype == torch.float32 for t in tensors.values() if t.is_floating_point())
    if arm == "lp_ft":
        assert stage1 and set(stage1) == {n for n in net.state_dict() if n.startswith("head.")}
        assert any(not torch.equal(stage1[n], model_tensors[n]) for n in stage1)  # stage 2 moved the head
    else:
        assert not stage1
    if arm == "frozen_mix":
        assert {"extractor.mix.weights", "extractor.mix.gamma"} <= set(model_tensors)
    if arm == "lora":
        assert all("lora_" in n or n.startswith("head.") for n in model_tensors)

    sidecar = load_candidates(train.candidates_path(path))
    for split, examples in run_eval_examples(payload).items():
        candidates = predict_candidates(net, examples, payload["config"]["token_budget"], torch.device(DEVICE))
        result = score(examples, candidates, payload["threshold"])
        assert result["per_seq_f1"] == payload["results"][split]["per_seq_f1"]
        assert result["f1"] == payload["results"][split]["f1"]
        for (_, pairs, logits), (ref_pairs, ref_logits) in zip(sidecar[split], candidates):
            assert pairs.tolist() == ref_pairs.tolist()
            assert np.array_equal(logits, ref_logits.astype(np.float16).astype(np.float32))


def test_float16_backbone_option(tiny_models, data_root, tmp_path):
    """--checkpoint-dtype float16 stores the backbone in float16 and the head in float32; it still loads."""
    path = run_one("ernierna", "full", 1e-4, 0, data_root, tmp_path, max_epochs=1, device=DEVICE,
                   checkpoint_arms="full", checkpoint_dtype="float16")
    payload = json.loads(path.read_text())
    assert payload["checkpoint"]["dtype"] == "float16"
    with safe_open(str(checkpoint_path(path)), framework="pt") as handle:
        dtypes = {n: handle.get_tensor(n).dtype for n in handle.keys()}
    assert all(d == torch.float16 for n, d in dtypes.items() if n.startswith("extractor.") and d.is_floating_point)
    assert all(d == torch.float32 for n, d in dtypes.items() if n.startswith("head."))
    net = load_checkpoint(path)
    assert all(p.dtype == torch.float32 for p in net.parameters())
    # an arm not in the list saves nothing
    other = run_one("ernierna", "frozen_last", 1e-3, 0, data_root, tmp_path, max_epochs=1, device=DEVICE,
                    checkpoint_arms="full")
    assert "checkpoint" not in json.loads(other.read_text()) and not checkpoint_path(other).exists()


def test_corrupt_or_missing_checkpoint_is_an_error(tiny_models, data_root, tmp_path):
    path = run_one("ernierna", "frozen_last", 1e-3, 0, data_root, tmp_path, max_epochs=1, device=DEVICE,
                   checkpoint_arms="all")
    ckpt = checkpoint_path(path)
    data = bytearray(ckpt.read_bytes())
    data[-1] ^= 0xFF  # same size, different content
    ckpt.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        load_checkpoint(path)
    bare = run_one("ernierna", "onehot", 1e-3, 0, data_root, tmp_path / "bare", max_epochs=1, device=DEVICE)
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        load_checkpoint(bare)


def test_run_eval_examples_checks_ids(data_root, tmp_path):
    path = run_one("ernierna", "onehot", 1e-3, 0, data_root, tmp_path, max_epochs=1, device=DEVICE, eval_subset=5)
    payload = json.loads(path.read_text())
    examples = run_eval_examples(payload)
    assert {s: len(e) for s, e in examples.items()} == {"val": 5, "test_id": 5, "test_ood": 5}
    assert [ex.id for ex in examples["val"]] == [ex.id for ex in load_split("val", data_root)[:5]]
    payload["results"]["val"]["ids"] = payload["results"]["val"]["ids"][::-1]
    with pytest.raises(ValueError, match="not the split the run scored"):
        run_eval_examples(payload)


def fake_run(runs_dir, model, arm, lr, seed, val_f1, ckpt=True, tr=None, ckpt_file=True):
    name = train.result_name(model, arm, lr, seed, tr)
    payload = {"name": name[:-5], "config": {"model": model, "arm": arm, "lr": lr, "seed": seed,
                                             "train_subsample": tr},
               "results": {"val": {"f1": val_f1}}}
    if ckpt:
        payload["checkpoint"] = {"file": name[:-5] + ".ckpt.safetensors"}
        if ckpt_file:
            (runs_dir / payload["checkpoint"]["file"]).write_bytes(b"")
    path = runs_dir / name
    path.write_text(json.dumps(payload))
    return path


def test_selected_run_paths(tmp_path):
    """Val-best LR per cell (seed 0 decides, all its seeds kept); one-LR cells keep everything; no checkpoint, no
    entry; --all-lrs keeps every LR."""
    best = [fake_run(tmp_path, "ernierna", "lp_ft", 3e-5, s, 0.6 + s / 100) for s in (0, 1, 2)]
    worse = [fake_run(tmp_path, "ernierna", "lp_ft", lr, 0, 0.5) for lr in (1e-5, 1e-4)]
    transfer = [fake_run(tmp_path, "rinalmo-mega", "full", 1e-4, s, 0.7, tr=300) for s in (0, 1, 2)]
    fake_run(tmp_path, "ernierna", "full", 1e-5, 0, 0.9, ckpt=False)
    fake_run(tmp_path, "ernierna", "frozen_last", 1e-3, 0, 0.9)
    assert selected_run_paths(tmp_path, ("full", "lp_ft")) == sorted(best + transfer)
    assert selected_run_paths(tmp_path, ("full", "lp_ft"), all_lrs=True) == sorted(best + worse + transfer)
    assert selected_run_paths(tmp_path, ("lora",)) == []


def test_selected_run_paths_keeps_the_seeded_lr(tmp_path):
    """bpRNA full re-runs: 3 seeds at the pilot's LR plus seed 0 at the two other LRs. Even when a re-run screen
    point has the best val F1, the selected LR is the one the seeds were trained at."""
    seeded = [fake_run(tmp_path, "ernierna", "full", 3e-5, s, 0.70) for s in (0, 1, 2)]
    fake_run(tmp_path, "ernierna", "full", 1e-5, 0, 0.69)
    fake_run(tmp_path, "ernierna", "full", 1e-4, 0, 0.71)  # better val, but only a screen point
    assert selected_run_paths(tmp_path, ("full",)) == sorted(seeded)
    assert len(selected_run_paths(tmp_path, ("full",), all_lrs=True)) == 5


def test_selected_run_paths_skips_absent_checkpoints(tmp_path, capsys):
    """A run JSON whose checkpoint file is not on this machine (fetched without weights) is skipped with a note,
    and still counts for the LR selection."""
    here = fake_run(tmp_path, "ernierna", "lp_ft", 3e-5, 0, 0.7)
    fake_run(tmp_path, "ernierna", "lp_ft", 3e-5, 1, 0.7, ckpt_file=False)
    fake_run(tmp_path, "ernierna", "lp_ft", 1e-4, 0, 0.6, ckpt_file=False)
    assert selected_run_paths(tmp_path, ("lp_ft",)) == [here]
    out = capsys.readouterr().out
    assert "note: 1 run(s)" in out and "not on this machine" in out and "FAILED" not in out
    assert selected_run_paths(tmp_path, ("lp_ft",), quiet=True) == [here]
    assert capsys.readouterr().out == ""
