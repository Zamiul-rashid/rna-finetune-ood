"""Tests for rnaft.metrics: per-sequence scores, empty-set conventions and the one-base shift."""

import numpy as np
import pytest

from rnaft.metrics import mean_f1, pair_scores, per_sequence_scores, score_split

EMPTY = np.zeros((0, 2), dtype=np.int32)


def P(*pairs):
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 2)


def test_perfect_prediction():
    assert pair_scores(P((0, 10), (1, 9)), P((1, 9), (0, 10))) == (1.0, 1.0, 1.0)


def test_partial_prediction():
    precision, recall, f1 = pair_scores(P((0, 10), (1, 9), (2, 8), (3, 7)), P((0, 10), (5, 20)))
    assert precision == 0.5 and recall == 0.25
    assert f1 == pytest.approx(2 * 0.5 * 0.25 / 0.75)


def test_empty_true_and_empty_pred_is_perfect():
    assert pair_scores(EMPTY, EMPTY) == (1.0, 1.0, 1.0)
    assert pair_scores(EMPTY, EMPTY, shift=True) == (1.0, 1.0, 1.0)


def test_empty_true_some_pred_is_zero():
    assert pair_scores(EMPTY, P((0, 5)))[2] == 0.0
    assert pair_scores(EMPTY, P((0, 5)), shift=True)[2] == 0.0


def test_empty_pred_is_zero():
    assert pair_scores(P((0, 5)), EMPTY) == (0.0, 0.0, 0.0)


def test_pair_orientation_and_duplicates_ignored():
    assert pair_scores(P((0, 10)), P((10, 0), (0, 10))) == (1.0, 1.0, 1.0)


def test_shift_tolerance():
    true = P((5, 20))
    for shifted in [(4, 20), (6, 20), (5, 19), (5, 21)]:
        assert pair_scores(true, P(shifted))[2] == 0.0
        assert pair_scores(true, P(shifted), shift=True)[2] == 1.0
    for far in [(4, 19), (7, 20), (5, 22)]:
        assert pair_scores(true, P(far), shift=True)[2] == 0.0


def test_shift_counts_precision_and_recall_separately():
    # two predicted pairs both within one base of the same true pair: precision 1, recall 1
    precision, recall, _ = pair_scores(P((5, 20)), P((4, 20), (6, 20)), shift=True)
    assert precision == 1.0 and recall == 1.0
    # two true pairs recovered by one shifted prediction
    precision, recall, _ = pair_scores(P((4, 20), (6, 20)), P((5, 20)), shift=True)
    assert precision == 1.0 and recall == 1.0


def test_mean_over_sequences():
    trues = [P((0, 10)), EMPTY, P((0, 10), (1, 9))]
    preds = [P((0, 10)), EMPTY, EMPTY]
    mean, per_seq = mean_f1(trues, preds)
    assert per_seq.tolist() == [1.0, 1.0, 0.0]
    assert mean == pytest.approx(2 / 3)
    assert per_sequence_scores(trues, preds).shape == (3, 3)


def test_score_split_keys_and_length_check():
    out = score_split([P((5, 20))], [P((5, 21))])
    assert out["f1"] == 0.0 and out["f1_shift"] == 1.0
    assert out["per_seq_f1"].shape == (1,) and out["per_seq_f1_shift"].shape == (1,)
    with pytest.raises(ValueError):
        mean_f1([EMPTY], [])
