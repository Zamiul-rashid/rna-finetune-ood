"""Tests for rnaft.head: symmetry, masking, padding invariance and the decoding rule."""

import math

import pytest
import torch

from rnaft.head import MASKED_LOGIT, PairHead, candidate_pairs, decode, logit_cut, raw_threshold, valid_pair_mask


def make_head(in_dim: int = 16) -> PairHead:
    torch.manual_seed(0)
    return PairHead(in_dim).eval()


def test_logits_symmetric_and_masked():
    head = make_head()
    lengths = torch.tensor([12, 7])
    logits = head(torch.randn(2, 12, 16), lengths)
    assert logits.shape == (2, 12, 12) and logits.dtype == torch.float32
    assert torch.equal(logits, logits.transpose(1, 2))
    valid = valid_pair_mask(lengths, 12)
    assert torch.all(logits[~valid] == MASKED_LOGIT)
    assert torch.all(logits[valid] > MASKED_LOGIT / 2)
    # spot checks: near-diagonal and padding entries are masked, a far in-sequence pair is not
    assert not valid[0, 3, 6] and valid[0, 3, 7]
    assert not valid[1, 0, 8] and not valid[1, 8, 9]


def test_output_independent_of_batch_padding():
    head = make_head()
    h = torch.randn(2, 15, 16)
    batch = head(h, torch.tensor([15, 9]))
    alone = head(h[1:2, :9], torch.tensor([9]))
    assert torch.allclose(batch[1, :9, :9], alone[0], atol=1e-5)


def test_gradients_reach_inputs():
    head = PairHead(8).train()
    h = torch.randn(1, 10, 8, requires_grad=True)
    head(h, torch.tensor([10]))[0].triu(4).sum().backward()
    assert h.grad is not None and h.grad.abs().sum() > 0


def test_decode_one_partner_per_base():
    torch.manual_seed(1)
    for _ in range(20):
        logits = torch.randn(30, 30) * 3
        logit = (logits + logits.T) / 2
        for threshold in (0.1, 0.5, 0.9):
            pairs = decode(logit, threshold, pos_weight=1.0)
            assert torch.all(pairs[:, 0] < pairs[:, 1])
            bases = pairs.flatten()
            assert len(bases) == len(torch.unique(bases))
            assert torch.all(torch.sigmoid(logit[pairs[:, 0], pairs[:, 1]]) > threshold)


def symmetric_map(n: int, entries: dict[tuple[int, int], float]) -> torch.Tensor:
    """(n, n) logit map at MASKED_LOGIT except the given symmetric entries."""
    logit = torch.full((n, n), MASKED_LOGIT)
    for (i, j), value in entries.items():
        logit[i, j] = logit[j, i] = value
    return logit


def test_decode_keeps_mutual_maxima_only():
    logit = symmetric_map(6, {
        (0, 5): 2.2,   # mutual maximum of rows 0 and 5 (sigmoid 0.90)
        (1, 5): 1.4,   # row 1's best, but column 5 prefers base 0
        (2, 4): -0.85,  # mutual maximum, sigmoid 0.30, below a 0.5 threshold
    })
    assert decode(logit, 0.5, pos_weight=1.0).tolist() == [[0, 5]]
    assert decode(logit, 0.2, pos_weight=1.0).tolist() == [[0, 5], [2, 4]]
    pairs, scores = candidate_pairs(logit)
    assert pairs.tolist() == [[0, 5], [2, 4]]
    assert torch.allclose(scores, torch.tensor([2.2, -0.85]))


def test_mutual_max_uses_logits_not_saturated_probabilities():
    """float32 sigmoid is exactly 1.0 for logits >= 17, so a max over probabilities ties and picks by index."""
    logit = symmetric_map(10, {(0, 6): 18.0, (0, 7): 25.0, (2, 9): 40.0, (3, 9): 30.0})
    prob = torch.sigmoid(logit)
    assert prob[0, 6] == prob[0, 7] == prob[2, 9] == prob[3, 9] == 1.0  # saturated
    pairs, scores = candidate_pairs(logit)
    assert pairs.tolist() == [[0, 7], [2, 9]]  # the true maxima, not the first index among the ties
    assert scores.tolist() == [25.0, 40.0]
    assert candidate_pairs(prob)[0].tolist() == [[0, 6], [2, 9]]  # what the probability version picked
    assert decode(logit, 0.95, pos_weight=300.0).tolist() == [[0, 7], [2, 9]]


def test_calibrated_threshold():
    pos_weight = 300.0
    assert logit_cut(0.5, pos_weight) == pytest.approx(math.log(pos_weight))
    assert logit_cut(0.5) == 0.0
    # p_cal = sigmoid(logit - ln w); the raw equivalent of t is t w / (t w + 1 - t)
    for t in (0.05, 0.25, 0.5, 0.95):
        assert raw_threshold(t, pos_weight) == pytest.approx(t * pos_weight / (t * pos_weight + 1 - t))
        cut = logit_cut(t, pos_weight)
        assert 1 / (1 + math.exp(-(cut - math.log(pos_weight)))) == pytest.approx(t)
    assert raw_threshold(0.25, pos_weight) == pytest.approx(0.990, abs=1e-3)  # the reviewers' raw optimum
    logit = symmetric_map(8, {(0, 7): math.log(pos_weight) + 0.1, (1, 6): math.log(pos_weight) - 0.1})
    assert decode(logit, 0.5, pos_weight=pos_weight).tolist() == [[0, 7]]
    assert decode(logit, 0.4, pos_weight=pos_weight).tolist() == [[0, 7], [1, 6]]
    with pytest.raises(ValueError):
        logit_cut(1.0, pos_weight)
