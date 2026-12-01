"""Tests for rnaft.diagnostics: crossing pairs, the pseudoknot-free ID subset, the finer threshold grid, GenA without
the shared clans and the length-matched table, on tiny synthetic runs with real candidate sidecars."""

import csv
import json

import numpy as np
import pytest

from rnaft import diagnostics
from rnaft.data import Example, write_split
from rnaft.train import POS_WEIGHT, write_candidates_atomic

CAL = lambda t: float(np.log(t / (1 - t)) + np.log(POS_WEIGHT))  # noqa: E731  logit at calibrated probability t


def test_crossing_mask():
    assert diagnostics.crossing_mask(np.array([[0, 9], [1, 8], [2, 7]])).tolist() == [False, False, False]
    assert diagnostics.crossing_mask(np.array([[0, 5], [2, 8], [10, 12]])).tolist() == [True, True, False]
    assert diagnostics.crossing_mask(np.zeros((0, 2))).tolist() == []


def examples(split, n, length=60, pk=(), clan=None):
    out = []
    for k in range(n):
        pairs = np.array([[0, 5], [2, 8]] if k in pk else [[0, 9], [1, 8]], np.int32)
        meta = {"family": f"F{k}", "clan": clan(k) if clan else None, "architecture": None, "super_family": None}
        out.append(Example(f"{split}{k}", "G" * (length if k % 2 == 0 else 300), pairs, meta))
    return out


def write_run(runs_dir, model, arm, seed, splits, threshold=0.5, logit_t=0.9, crossing=()):
    """A run whose sidecar predicts each sequence's reference pairs at calibrated probability `logit_t`, plus a
    crossing pair for the sequences in `crossing`; per-sequence F1 1 except sequence 0 of every split (0)."""
    name = f"{model}__{arm}__lr0.0001__s{seed}"
    results, cands = {}, {}
    for split, exs in splits.items():
        f1 = [0.0 if k == 0 else 1.0 for k in range(len(exs))]
        results[split] = {"n": len(exs), "f1": float(np.mean(f1)), "f1_shift": 0.0, "ids": [e.id for e in exs],
                          "per_seq_f1": f1, "per_seq_f1_shift": f1}
        cand = []
        for k, ex in enumerate(exs):
            pairs = ex.pairs if f"{split}{k}" not in crossing else np.array([[0, 9], [3, 12]], np.int32)
            cand.append((pairs.astype(np.int32), np.full(len(pairs), CAL(logit_t), np.float32)))
        cands[split] = (exs, cand)
    payload = {"name": name, "config": {"model": model, "arm": arm, "lr": 1e-4, "seed": seed}, "results": results,
               "threshold": threshold}
    write_candidates_atomic(runs_dir / f"{name}.cand.npz", cands, threshold)
    (runs_dir / f"{name}.json").write_text(json.dumps(payload))


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_bprna_diagnostics(tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    runs.mkdir()
    splits = {"val": examples("val", 4), "test_id": examples("test_id", 4, pk={1}), "test_ood": examples("test_ood", 6)}
    for split, exs in splits.items():
        write_split(exs, data / f"{split}.jsonl")
    write_run(runs, "ernierna", "full", 0, splits, crossing={"test_ood2", "test_ood3"})
    write_run(runs, "ernierna", "random_init", 0, splits, threshold=0.05, logit_t=0.02)
    out = tmp_path / "diag"
    written = diagnostics.run_diagnostics(runs, out, "bprna", data)
    assert set(written) == {"pk_free_id.csv", "crossing_pairs.csv", "fine_threshold.csv"}
    pk = {r["arm"]: r for r in read(out / "pk_free_id.csv")}["full"]
    # test_id F1: seq 0 -> 0, others 1; seq 1 pseudoknotted
    assert (pk["n_all"], pk["n_pk_free"], pk["n_pk"]) == ("4", "3", "1")
    assert float(pk["test_id_f1_all"]) == pytest.approx(0.75) and float(pk["test_id_f1_pk_free"]) == pytest.approx(2 / 3)
    cross = {r["arm"]: r for r in read(out / "crossing_pairs.csv")}
    assert float(cross["full"]["test_ood_frac_seqs_with_crossing"]) == pytest.approx(2 / 6)
    assert float(cross["full"]["test_ood_crossing_pairs_per_seq"]) == pytest.approx(4 / 6)
    assert float(cross["full"]["test_id_frac_seqs_with_crossing"]) == pytest.approx(1 / 4)  # the reference pk
    # random_init: its pairs sit at calibrated 0.02, below the training grid: invisible at 0.05, found by the fine grid
    assert float(cross["random_init"]["test_ood_pairs_per_seq"]) == 0
    [fine] = read(out / "fine_threshold.csv")
    assert fine["arm"] == "random_init" and float(fine["fine_threshold"]) < 0.02
    assert float(fine["val_f1_fine"]) == pytest.approx(1.0) and float(fine["val_f1_stored"]) == pytest.approx(0.75)


def test_chanrg_diagnostics(tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    runs.mkdir()
    write_split(examples("train", 3, clan=lambda k: "CL1" if k == 0 else None), data / "train.jsonl")
    splits = {"val": examples("val", 4), "test_id": examples("test_id", 4)}
    splits["test_genA"] = examples("test_genA", 4, clan=lambda k: "CL1" if k in (0, 1) else "CL9")
    splits["test_genC"] = examples("test_genC", 4)
    splits["test_genF"] = examples("test_genF", 4)
    for split, exs in splits.items():
        write_split(exs, data / f"{split}.jsonl")
    for seed in (0, 1):
        write_run(runs, "rinalmo-mega", "lp_ft", seed, splits)
    for p in runs.glob("*.json"):  # CHANRG runs record their subsample
        payload = json.loads(p.read_text())
        payload["config"].update(dataset="chanrg", train_subsample=300)
        p.write_text(json.dumps(payload))
    out = tmp_path / "diag"
    written = diagnostics.run_diagnostics(runs, out, "chanrg", data, train_subsample=300)
    assert {"gena_shared_clans.csv", "length_matched.csv"} <= set(written)
    [gena] = read(out / "gena_shared_clans.csv")
    # GenA seqs 0, 1 in a Train clan; F1 0, 1, 1, 1
    assert (gena["n_all"], gena["n_without_shared_clans"], gena["n_shared_clans_only"]) == ("4", "2", "2")
    assert float(gena["genA_f1_without_shared_clans"]) == 1.0 and float(gena["genA_f1_shared_clans_only"]) == 0.5
    [length] = read(out / "length_matched.csv")
    # even k: 60 nt (inside 50-200), odd k: 300 nt; inside: seq 0 (F1 0) and seq 2 (F1 1)
    assert length["n_test_genF"] == "2" and float(length["test_genF_f1_len50_200"]) == pytest.approx(0.5)
    assert float(length["ood_mean_f1_len50_200"]) == pytest.approx(0.5)
    assert length["n_seeds"] == "2"
