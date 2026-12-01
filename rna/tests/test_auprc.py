"""Tests for rnaft.auprc: average precision against hand-computed values, the candidate-set (partial) AP from
sidecar candidates, the full-map histogram and on-device AP, and the GPU CLI end to end on a tiny CPU model."""

import json

import numpy as np
import pytest
import torch

from rnaft import auprc, models
from rnaft.train import run_one
from tests.test_models import tiny_backbone
from tests.test_train import DEVICE, data_root  # noqa: F401  (pytest fixture)


def test_average_precision_hand_computed():
    # ranks: T (P 1, R 1/3), F, T (P 2/3, R 2/3), F; a third positive was never scored: AP = 1/3 + 2/9
    assert auprc.average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0], n_positive=3) == pytest.approx(5 / 9)
    # every positive scored: 1/2 * 1 + 1/2 * 2/3 (what sklearn's average_precision_score gives)
    assert auprc.average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0]) == pytest.approx(5 / 6)
    # a tie is one threshold step: at 0.9 one T and one F (P 1/2, R 1/2), then the T at 0.5 (P 2/3, R 1)
    assert auprc.average_precision([0.9, 0.9, 0.5], [1, 0, 1]) == pytest.approx(0.25 + 1 / 3)
    assert auprc.average_precision([0.9, 0.9, 0.5], [0, 1, 1]) == pytest.approx(0.25 + 1 / 3)  # order-free
    assert np.isnan(auprc.average_precision([0.3], [0]))
    assert auprc.average_precision([], [], n_positive=2) == 0.0


def test_histogram_and_device_ap_equal_the_sorted_ap():
    # bins ascending: bin 2 holds a positive, bin 1 a negative, bin 0 a positive -> the 5/6 case above
    assert auprc.ap_from_histogram([1, 0, 1], [0, 1, 0]) == pytest.approx(5 / 6)
    assert auprc.ap_from_histogram([1, 0, 1], [0, 1, 0], n_positive=3) == pytest.approx(5 / 9)
    rng = np.random.default_rng(0)
    scores = torch.tensor(rng.normal(0, 3, 4000), dtype=torch.float32)
    labels = torch.tensor(rng.uniform(size=4000) < 0.1)
    rounded = scores.to(torch.float16).double().numpy()  # float16 rounding creates ties
    expected = auprc.average_precision(rounded, labels.numpy(), int(labels.sum()) + 5)
    bins = auprc.score_keys(scores)
    assert np.array_equal(np.argsort(bins.numpy(), kind="stable"), np.argsort(rounded, kind="stable"))
    pos = torch.bincount(bins[labels], minlength=auprc.N_BINS).numpy()
    neg = torch.bincount(bins[~labels], minlength=auprc.N_BINS).numpy()
    assert auprc.ap_from_histogram(pos, neg, int(labels.sum()) + 5) == pytest.approx(expected, abs=1e-12)
    assert auprc.average_precision_torch(bins, labels, int(labels.sum()) + 5) == pytest.approx(expected, abs=1e-12)
    keys = auprc.score_keys(torch.tensor([-1e4, -2.0, -0.0, 0.0, 1e-3, 3.0]))
    assert torch.all(keys[1:] >= keys[:-1])  # monotone in the score


def test_candidate_ap_hand_computed():
    true = {"A": np.array([[0, 9], [8, 1], [2, 7]]), "B": np.array([[0, 10]])}
    cands = [("A", np.array([[0, 9], [1, 8], [3, 6]]), np.array([2.0, -1.0, 0.5])),  # (2, 7) is not a candidate
             ("B", np.array([[0, 10], [2, 6]]), np.array([1.0, 1.5]))]
    out = auprc.candidate_ap(cands, true)
    # pooled: 2.0 T, 1.5 F, 1.0 T, 0.5 F, -1.0 T over 4 reference pairs: 1/4 * (1 + 2/3 + 3/5)
    assert out["cand_ap_partial"] == pytest.approx(0.25 * (1 + 2 / 3 + 3 / 5))
    assert out["cand_recall_ceiling"] == pytest.approx(3 / 4) and out["n_true_pairs"] == 4
    # per sequence: A 1/3 * (1 + 2/3) = 5/9, B 1 * 1/2; mean over the two sequences with reference pairs
    assert out["cand_ap_partial_seqmean"] == pytest.approx((5 / 9 + 0.5) / 2) and out["n_seqs_with_pairs"] == 2
    empty = auprc.candidate_ap([("C", np.zeros((0, 2), int), np.zeros(0))], {"C": np.zeros((0, 2), int)})
    assert np.isnan(empty["cand_ap_partial"]) and np.isnan(empty["cand_ap_partial_seqmean"])


def test_sequence_pair_scores_hand_computed():
    """n = 6: the valid pairs are (0, 4), (0, 5), (1, 5). Reference pairs (1, 5) and (0, 2) (too close to score)."""
    logit = torch.full((6, 6), 100.0)  # masked region: must never count
    logit[0, 4], logit[0, 5], logit[1, 5] = 1.0, 3.0, 2.0
    bins, is_pos, n_true, n_unscorable = auprc.sequence_pair_scores(logit, np.array([[5, 1], [0, 2]]))
    assert bins.numel() == 3 and is_pos.tolist() == [False, False, True] and (n_true, n_unscorable) == (2, 1)
    # ranks: (0, 5) F, (1, 5) T at precision 1/2; recall 1/2 of the 2 reference pairs
    assert auprc.average_precision_torch(bins, is_pos, n_true) == pytest.approx(0.25)
    pos = torch.bincount(bins[is_pos], minlength=auprc.N_BINS).numpy()
    neg = torch.bincount(bins[~is_pos], minlength=auprc.N_BINS).numpy()
    assert auprc.ap_from_histogram(pos, neg, n_true) == pytest.approx(0.25)


def test_run_auprc_end_to_end(monkeypatch, data_root, tmp_path):  # noqa: F811
    """A tiny trained run with a checkpoint: the CLI writes the sibling auprc/ JSON, its forward pass reproduces
    the run's per-sequence F1 exactly, and a second call skips."""
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)
    runs = tmp_path / "pilot" / "runs"
    path = run_one("ernierna", "full", 1e-3, 0, data_root, runs, max_epochs=1, device=DEVICE,
                   checkpoint_arms="all")
    out_path = auprc.run_auprc(path, device=DEVICE)
    assert out_path == tmp_path / "pilot" / "auprc" / "ernierna__full__lr0.001__s0.auprc.json"
    assert sorted(p.name for p in runs.glob("*.json")) == [path.name]  # nothing new in the runs directory
    out = json.loads(out_path.read_text())
    assert set(out["splits"]) == {"val", "test_id", "test_ood"} and "full-map" in out["scope"]
    for split, stats in out["splits"].items():
        assert stats["f1_check"]["exact"], split
        assert 0 <= stats["auprc_fullmap"] <= 1 and stats["n_true_pairs_unscorable"] == 0
        values = [v for v in stats["per_seq_auprc"] if v is not None]
        assert stats["auprc_fullmap_seqmean"] == pytest.approx(np.mean(values))
    mtime = out_path.stat().st_mtime_ns
    assert auprc.run_auprc(path, device=DEVICE) == out_path and out_path.stat().st_mtime_ns == mtime
    est = auprc.estimate(runs)
    assert sum(row["runs"] for row in est.values()) == 1
    assert auprc.run_batch(runs, device=DEVICE) == []  # skips the existing output, fails nothing


def test_eval_tail_seconds():
    run = {"wall_time_s": 100.0, "curves": [{"seconds": 30.0}, {"seconds": 40.0}]}
    assert auprc.eval_tail_seconds(run) == pytest.approx(30.0)
