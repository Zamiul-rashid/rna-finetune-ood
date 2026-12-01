"""Base-pair precision, recall and F1 per sequence, and their means over a split.

Conventions (SPEC_pilot.md):
- Scores are computed per sequence and then averaged over sequences (SPOT-RNA, UFold, bpRNA-new papers).
- No true and no predicted pairs: precision = recall = F1 = 1.
- Otherwise a ratio with an empty denominator is 0 (no predicted pairs -> precision 0; no true
  pairs -> recall 0), so "no true pairs but some predicted" gives F1 = 0, and vice versa.
- Shifted scores (secondary metric) follow the one-base-slip rule of Mathews 2019, as used by MXfold2:
  a predicted pair (i, j) counts as correct if (i, j), (i +- 1, j) or (i, j +- 1) is a true pair, and a
  true pair counts as recovered if one of those shifts of it was predicted. Precision and recall use
  these two counts and F1 is their harmonic mean.

Pairs are int arrays of shape (P, 2) with 0-based positions; the order inside a pair does not matter.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

_KEY_BASE = 1 << 20  # larger than any sequence position, so i * base + j identifies a pair
_SHIFTS = np.array([0, _KEY_BASE, -_KEY_BASE, 1, -1], dtype=np.int64)  # (0,0), (+-1,0), (0,+-1)


def _pair_keys(pairs: np.ndarray) -> np.ndarray:
    """Unique int64 keys i * base + j for pairs, with i < j enforced."""
    pairs = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
    return np.unique(pairs[:, 0] * _KEY_BASE + pairs[:, 1])


def _matched(keys: np.ndarray, reference: np.ndarray, shift: bool) -> int:
    """Number of `keys` present in `reference`, exactly or (if shift) up to a one-base slip."""
    if not shift:
        return int(np.isin(keys, reference).sum())
    candidates = keys[:, None] + _SHIFTS[None, :]
    return int(np.isin(candidates, reference).any(axis=1).sum())


def pair_scores(
    true_pairs: np.ndarray, pred_pairs: np.ndarray, shift: bool = False
) -> tuple[float, float, float]:
    """Precision, recall and F1 of predicted pairs against true pairs for one sequence."""
    true_keys, pred_keys = _pair_keys(true_pairs), _pair_keys(pred_pairs)
    if len(true_keys) == 0 and len(pred_keys) == 0:
        return 1.0, 1.0, 1.0
    precision = _matched(pred_keys, true_keys, shift) / len(pred_keys) if len(pred_keys) else 0.0
    recall = _matched(true_keys, pred_keys, shift) / len(true_keys) if len(true_keys) else 0.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total > 0 else 0.0
    return precision, recall, f1


def per_sequence_scores(
    trues: Sequence[np.ndarray], preds: Sequence[np.ndarray], shift: bool = False
) -> np.ndarray:
    """(N, 3) float array of per-sequence precision, recall and F1."""
    if len(trues) != len(preds):
        raise ValueError(f"{len(trues)} true structures but {len(preds)} predictions")
    scores = [pair_scores(t, p, shift) for t, p in zip(trues, preds)]
    return np.asarray(scores, dtype=np.float64).reshape(-1, 3)


def mean_f1(
    trues: Sequence[np.ndarray], preds: Sequence[np.ndarray], shift: bool = False
) -> tuple[float, np.ndarray]:
    """Mean over sequences of per-sequence F1, and the per-sequence F1 array itself."""
    f1 = per_sequence_scores(trues, preds, shift)[:, 2]
    return float(f1.mean()) if len(f1) else float("nan"), f1


def score_split(trues: Sequence[np.ndarray], preds: Sequence[np.ndarray]) -> dict:
    """Exact and shifted mean F1 plus both per-sequence F1 arrays, as stored in run files."""
    f1, per_seq = mean_f1(trues, preds)
    f1_shift, per_seq_shift = mean_f1(trues, preds, shift=True)
    return {"f1": f1, "f1_shift": f1_shift, "per_seq_f1": per_seq, "per_seq_f1_shift": per_seq_shift}
