"""The shared 2D pairing head and the decoding rule (SPEC_pilot.md, "2D head"), identical in every arm.

Per-token features h (B, L, d) -> Linear to 64 -> pair features [h_i, h_j, h_i * h_j] (192 channels)
-> 1x1 conv to 64 -> 6 residual blocks (3x3 conv with dilations 1, 2, 4, 1, 2, 4, GroupNorm, ReLU)
-> 1x1 conv -> logit (B, L, L) -> symmetrise (logit + logit^T) / 2 -> mask |i - j| < 4 and padding.

Normalisation: GroupNorm (8 groups of 8 channels), computed over the valid (unpadded) L x L region only.
- BatchNorm statistics would come from very few maps: the token budget allows only a handful of sequences
  per batch at L = 512, so batch statistics are noisy and differ between the length buckets that train
  and the running averages used at evaluation.
- GroupNorm depends on one sequence only, so a prediction does not depend on batch size or neighbours.
- Restricting its statistics to the valid region, and zeroing padded positions after every layer, makes the
  head's output for a sequence independent of how much padding its batch carries (tested).

Decoding: a pair (i, j) is kept only if it is the maximum of row i and of column j (so each base pairs at
most once) and its probability is above the threshold. The mutual-maximum test runs on the logits, not on
sigmoid probabilities: float32 sigmoid saturates to exactly 1.0 for logits >= 17, which would turn distinct
strong candidates into ties broken by index. Ties between equal logits go to the first index (argmax).
Because the row/column-max test does not depend on the threshold, `candidate_pairs` computes the
mutual-maximum pairs once and every threshold of the validation sweep only filters their logits.

Thresholds live in calibrated probability space (SPEC_pilot.md, "Deviations"). The loss up-weights positives
by pos_weight w, so sigmoid(logit) over-states the pairing probability by roughly the odds factor w; the
calibrated probability is p_cal = sigmoid(logit - ln w). p_cal > t is tested as logit > logit(t) + ln w
(`logit_cut`), which never saturates. `raw_threshold` gives the equivalent cut on sigmoid(logit).
"""

from __future__ import annotations

import math

import torch
from torch import nn

CHANNELS = 64
DILATIONS = (1, 2, 4, 1, 2, 4)
GROUPS = 8
MIN_SEPARATION = 4
MASKED_LOGIT = -1e4  # sigmoid(-1e4) == 0, so masked entries can never pass a threshold


def sequence_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B, L) bool, true at positions inside each sequence."""
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


def valid_pair_mask(lengths: torch.Tensor, max_len: int, min_sep: int = MIN_SEPARATION) -> torch.Tensor:
    """(B, L, L) bool, true where both positions are inside the sequence and |i - j| >= min_sep."""
    inside = sequence_mask(lengths, max_len)
    idx = torch.arange(max_len, device=lengths.device)
    far = (idx[:, None] - idx[None, :]).abs() >= min_sep
    return inside[:, :, None] & inside[:, None, :] & far[None]


class MaskedGroupNorm(nn.Module):
    """GroupNorm whose mean and variance use only positions where `mask` is 1 (computed in float32)."""

    def __init__(self, groups: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.groups, self.eps = groups, eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B, C, L, L), mask (B, 1, L, L) float; returns the normalised x, zero where mask is 0."""
        b, c, h, w = x.shape
        xg = x.float().view(b, self.groups, c // self.groups, h, w)
        m = mask.float().view(b, 1, 1, h, w)
        count = m.sum(dim=(2, 3, 4), keepdim=True) * (c // self.groups)
        mean = (xg * m).sum(dim=(2, 3, 4), keepdim=True) / count
        centred = (xg - mean) * m
        var = (centred * centred).sum(dim=(2, 3, 4), keepdim=True) / count
        y = (centred * torch.rsqrt(var + self.eps)).view(b, c, h, w).to(x.dtype)
        y = y * self.weight.view(1, c, 1, 1).to(x.dtype) + self.bias.view(1, c, 1, 1).to(x.dtype)
        return y * mask


class ResidualBlock(nn.Module):
    """x + ReLU(GroupNorm(dilated 3x3 conv(x))), with padded positions kept at zero."""

    def __init__(self, channels: int, dilation: int, groups: int = GROUPS):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = MaskedGroupNorm(groups, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B, C, L, L), mask (B, 1, L, L)."""
        return (x + torch.relu(self.norm(self.conv(x), mask))) * mask


class PairHead(nn.Module):
    """Maps per-token features (B, L, d) to symmetric, masked pairing logits (B, L, L)."""

    def __init__(self, in_dim: int, channels: int = CHANNELS, dilations: tuple[int, ...] = DILATIONS):
        super().__init__()
        self.proj = nn.Linear(in_dim, channels)
        self.pair_in = nn.Conv2d(3 * channels, channels, kernel_size=1)
        self.blocks = nn.ModuleList(ResidualBlock(channels, d) for d in dilations)
        self.out = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Float32 logits; entries with |i - j| < 4 or outside the sequence are set to MASKED_LOGIT."""
        _, max_len, _ = h.shape
        inside = sequence_mask(lengths, max_len)
        x = (self.proj(h) * inside[..., None]).transpose(1, 2)  # (B, C, L)
        xi = x[:, :, :, None].expand(-1, -1, -1, max_len)
        xj = x[:, :, None, :].expand(-1, -1, max_len, -1)
        mask = (inside[:, :, None] & inside[:, None, :])[:, None].to(x.dtype)  # (B, 1, L, L)
        z = self.pair_in(torch.cat([xi, xj, xi * xj], dim=1)) * mask
        for block in self.blocks:
            z = block(z, mask)
        logit = self.out(z)[:, 0].float()
        logit = (logit + logit.transpose(1, 2)) / 2
        return logit.masked_fill(~valid_pair_mask(lengths, max_len), MASKED_LOGIT)


def logit_cut(threshold: float, pos_weight: float = 1.0) -> float:
    """Logit above which the calibrated probability sigmoid(logit - ln pos_weight) exceeds `threshold`."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    return math.log(threshold / (1.0 - threshold)) + math.log(pos_weight)


def raw_threshold(threshold: float, pos_weight: float = 1.0) -> float:
    """The calibrated `threshold` expressed as a threshold on the raw sigmoid(logit)."""
    return 1.0 / (1.0 + math.exp(-logit_cut(threshold, pos_weight)))


def candidate_pairs(logit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairs (P, 2) with i < j that are the maximum of their row and their column, and their logits (P,).

    `logit` is one sequence's (L, L) logit map with masked entries at MASKED_LOGIT. The maxima are taken on
    the logits themselves (see the module docstring).
    """
    rows = torch.arange(logit.shape[0], device=logit.device)
    row_best = logit.argmax(dim=1)  # partner of i by its row
    col_best = logit.argmax(dim=0)  # partner of j by its column
    keep = (col_best[row_best] == rows) & (rows < row_best)
    i, j = rows[keep], row_best[keep]
    return torch.stack([i, j], dim=1), logit[i, j]


def decode(logit: torch.Tensor, threshold: float, *, pos_weight: float) -> torch.Tensor:
    """Predicted pairs (P, 2), i < j, each base used at most once, with sigmoid(logit - ln pos_weight) > threshold.

    pos_weight is required: a run's stored threshold is calibrated for the pos_weight it was trained with
    (rnaft.train.POS_WEIGHT), and pos_weight=1 would cut in raw-sigmoid space instead.
    """
    pairs, scores = candidate_pairs(logit)
    return pairs[scores > logit_cut(threshold, pos_weight)]
