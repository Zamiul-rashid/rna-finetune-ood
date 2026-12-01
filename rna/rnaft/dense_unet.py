"""A dense, masked forward of MultiMolecule 0.2.3's contact U-Net head (`contact.logits.unet`), equal to its
per-element NestedTensor forward up to floating-point rounding.

Why: the head's NestedTensor forward runs through DanLing 0.4.11, whose convolutions, group norms and residual
pads work element by element and synchronise with the GPU hundreds of times per call (`.item()`, `.tolist()`,
shape bookkeeping). On RiNALMo-mega at batch 4 that makes the head's forward ~0.6 s of a ~0.8 s training step,
for ~20 ms of GPU work. This module runs the same modules (same weights, same conv layers) on one zero-padded
(B, C, S, S) tensor, S = the longest map of the group, and keeps every padded cell exactly zero wherever a layer
reads it, so each sequence sees exactly what it sees alone:

- every map is stored top-left aligned; a sequence of length L at U-Net level d has the valid square
  s_d = floor(s_{d-1} / 2), s_0 = L (what a stride-2, kernel-2 convolution of its own map gives);
- 3x3 convolutions (padding 1) read the zero border of each sequence's own square, because cells outside the
  square are zero at their input (they are re-zeroed after every layer that can make them non-zero: biased
  stride-2 convolutions, transposed convolutions, the norms);
- a stride-2, kernel-2 convolution's valid outputs read only cells inside the square (2 s_{d+1} <= s_d), and a
  transposed one's valid outputs (2 s_{d+1} of them) read only valid inputs; the decoder then zero-pads to s_d
  on the right/bottom exactly like `DecoderLayer._residual` (diff = s_d - 2 s_{d+1} is 0 or 1, so left = 0);
- `LayerNorm2d` is GroupNorm with one group: mean and variance over the C x s_d x s_d valid cells of each
  sequence, never the padding (`masked_group_norm`, a custom autograd function with the analytic GroupNorm
  backward, so it saves one tensor like the native kernel does);
- symmetrisation (x + x^T) / 2 maps the valid square onto itself.

The head has no dropout (p = 0) and an identity transform in the chanrg_author recipe; anything else is refused
(a dense dropout would draw different random numbers than the packed one). Equivalence with the NestedTensor
path is tested in tests/test_chanrg_repro.py (logits, loss, every gradient, parameters after optimizer steps;
float64 equality, fp32/bf16 to rounding).

One deliberate difference: on CUDA, DanLing 0.4.11's NestedTensor `conv_transpose2d` (its tiled Triton/cuDNN
path) has a wrong backward when the elements of a NestedTensor differ in size: the forward is exact, the input,
weight and bias gradients are off by 50-90% (float64; correct for one element or equal sizes, and on CPU). The
U-Net decoder's four transposed convolutions use it, so the NestedTensor head's gradient is wrong for every
mixed-length micro-batch on a GPU (~10-20% of the whole gradient's norm for RiNALMo-mega). This module never
calls it on a NestedTensor and gives the correct gradient (docs/chanrg_repro.md section 6.4).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def to_device(tensor: Tensor, device: torch.device) -> Tensor:
    """A CPU tensor on `device` without a host-device sync: a blocking host-to-GPU copy waits for every queued
    kernel; a non-blocking copy from pinned memory does not (PyTorch's pinned allocator keeps the staging block
    alive until the copy has run)."""
    if device.type != "cuda":
        return tensor.to(device)
    return tensor.pin_memory().to(device, non_blocking=True)


class _Grid:
    """Valid square sizes of one U-Net level: per-sequence side `sizes` (B,) inside a padded side `side`."""

    def __init__(self, sizes: Tensor, side: int):
        self.sizes = sizes
        self.side = side
        idx = torch.arange(side, device=sizes.device)
        valid = idx[None, :] < sizes[:, None]
        self.invalid = ~(valid[:, :, None] & valid[:, None, :])[:, None]  # (B, 1, S, S), True = padding
        self.cells = sizes * sizes  # valid cells per sequence (int64)

    def down(self) -> "_Grid":
        """The level below: floor(s / 2) per sequence, floor(S / 2) padded (kernel-2, stride-2 convolution)."""
        return _Grid(self.sizes // 2, self.side // 2)

    def upsampled_invalid(self, side: int) -> Tensor:
        """Padding mask of this level's transposed-convolution output (side 2 S): valid = 2 s per sequence."""
        idx = torch.arange(side, device=self.sizes.device)
        valid = idx[None, :] < (2 * self.sizes)[:, None]
        return ~(valid[:, :, None] & valid[:, None, :])[:, None]


class _MaskedGroupNorm(torch.autograd.Function):
    """GroupNorm with one group over the valid cells of each sample; padded outputs are 0.

    x (B, C, H, W) float32, invalid (B, 1, H, W) bool, n (B,) = C x valid cells. Biased variance, as GroupNorm.
    """

    @staticmethod
    def forward(ctx, x, invalid, n, weight, bias, eps):
        shape = (-1, 1, 1, 1)
        mean = x.masked_fill(invalid, 0).sum((1, 2, 3)) / n
        xhat = (x - mean.view(shape)).masked_fill_(invalid, 0)
        var = torch.linalg.vector_norm(xhat, 2, dim=(1, 2, 3)).square() / n
        rstd = (var + eps).rsqrt()
        xhat.mul_(rstd.view(shape))
        y = xhat.clone() if weight is None else xhat * weight.view(1, -1, 1, 1)  # 0 on padding (xhat is)
        if bias is not None:
            y = y.add_(bias.view(1, -1, 1, 1)).masked_fill_(invalid, 0)
        ctx.save_for_backward(xhat, invalid, n, rstd, weight)
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, grad):
        xhat, invalid, n, rstd, weight = ctx.saved_tensors
        shape = (-1, 1, 1, 1)
        g = grad.masked_fill(invalid, 0)
        grad_weight = (g * xhat).sum((0, 2, 3)) if weight is not None and ctx.needs_input_grad[3] else None
        grad_bias = g.sum((0, 2, 3)) if ctx.has_bias and ctx.needs_input_grad[4] else None
        grad_x = None
        if ctx.needs_input_grad[0]:
            gxhat = g if weight is None else g * weight.view(1, -1, 1, 1)
            m1 = gxhat.sum((1, 2, 3)) / n
            m2 = (gxhat * xhat).sum((1, 2, 3)) / n
            grad_x = (gxhat - m1.view(shape)).sub_(xhat * m2.view(shape)).mul_(rstd.view(shape))
            grad_x.masked_fill_(invalid, 0)
        return grad_x, None, None, grad_weight, grad_bias, None


_NORM_DTYPE: dict = {}


def _group_norm_out_dtype(x: Tensor) -> torch.dtype:
    """The dtype F.group_norm returns for `x` under the current autocast state (CUDA autocast runs group_norm in
    fp32; CPU autocast keeps the input dtype). Probed once per (device type, dtype, autocast state)."""
    kind = x.device.type
    key = (kind, x.dtype, torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind))
    if key not in _NORM_DTYPE:
        with torch.no_grad():
            _NORM_DTYPE[key] = F.group_norm(torch.zeros(1, 1, 2, 2, dtype=x.dtype, device=x.device), 1).dtype
    return _NORM_DTYPE[key]


def masked_group_norm(norm: nn.GroupNorm, x: Tensor, grid: _Grid) -> Tensor:
    """`norm(x)` (a one-group GroupNorm, MultiMolecule's LayerNorm2d) computed per sample over its valid cells,
    computed in float32 like the native kernel and returned in the dtype the native call would return."""
    if not isinstance(norm, nn.GroupNorm) or norm.num_groups != 1:
        raise ValueError(f"dense U-Net supports one-group GroupNorm (LayerNorm2d) only, got {norm!r}")
    out_dtype = _group_norm_out_dtype(x)
    compute = torch.promote_types(x.dtype, torch.float32)  # the native kernel accumulates in float32 (or float64)
    n = grid.cells.to(compute) * x.shape[1]
    weight = None if norm.weight is None else norm.weight.to(compute)
    bias = None if norm.bias is None else norm.bias.to(compute)
    y = _MaskedGroupNorm.apply(x.to(compute), grid.invalid, n, weight, bias, norm.eps)
    return y.to(out_dtype)


def _block(block: nn.Module, x: Tensor, grid: _Grid) -> Tensor:
    """MultiMolecule's BottleneckBlock / BasicBlock (stride 1, no downsample) on a masked dense map."""
    from multimolecule.modules.networks.resnet import BasicBlock, BottleneckBlock

    if getattr(block, "downsample", None) is not None or getattr(block, "stride", 1) != 1:
        raise ValueError("dense U-Net supports stride-1 blocks without downsample only")
    identity = x
    if isinstance(block, BottleneckBlock):
        out = block.activation(masked_group_norm(block.norm1, block.conv1(x), grid))
        out = block.activation(masked_group_norm(block.norm2, block.conv2(out), grid))
        out = masked_group_norm(block.norm3, block.conv3(out), grid)
    elif isinstance(block, BasicBlock):
        out = block.activation(masked_group_norm(block.norm1, block.conv1(x), grid))
        out = masked_group_norm(block.norm2, block.conv2(out), grid)
    else:
        raise ValueError(f"dense U-Net does not support block {type(block).__name__}")
    out += identity
    return block.activation(out)


def unet_dense(unet: nn.Module, pair: Tensor, lengths: Tensor) -> Tensor:
    """MultiMolecule's `UNet.forward` on a dense pair map (B, S, S, H) whose cells outside each sample's
    (L, L) square are zero; returns (B, S, S, num_labels), valid inside each square (padding is not zeroed)."""
    from multimolecule.modules.networks.unet import UNet

    if not isinstance(unet, UNet):
        raise ValueError(f"dense head supports MultiMolecule's UNet decoder only, got {type(unet).__name__}")
    grid = _Grid(lengths, pair.shape[1])
    x = unet.projection(pair.transpose(1, -1))
    x = unet.activation(masked_group_norm(unet.norm, x, grid))
    features, grids = [x], [grid]
    for layer in unet.encoder.layers:
        if not isinstance(layer.projection, nn.Conv2d):
            raise ValueError("dense U-Net supports the convolutional projection only")
        x = layer.projection(x)
        grid = grid.down()
        x = _block(layer.layer, x.masked_fill(grid.invalid, 0), grid)
        features.append(x)
        grids.append(grid)
    out = features[-1]
    for layer, residual, high, low in zip(unet.decoder.layers, features[-2::-1], grids[-2::-1], grids[:0:-1]):
        if not isinstance(layer.projection, nn.ConvTranspose2d):
            raise ValueError("dense U-Net supports the transposed-convolution projection only")
        up = layer.projection(out)
        up = up.masked_fill(low.upsampled_invalid(up.shape[-1]), 0)
        diff = residual.shape[-1] - up.shape[-1]  # as DecoderLayer._residual: left = diff // 2, 0 for diff <= 1
        if diff:
            if diff != 1:
                raise AssertionError(f"unexpected U-Net size difference {diff}")
            up = F.pad(up, [0, 1, 0, 1])
        out = _block(layer.layer, up + residual, high)
    return unet.prediction(out.transpose(1, -1))


def min_length(head: nn.Module) -> int:
    """Shortest sequence the head's U-Net can run: 2 ** (number of down-sampling layers)."""
    return 2 ** len(head.decoder.encoder.layers)


def dense_head_logits(head: nn.Module, hidden: Tensor, lengths: Sequence[int],
                      groups: Sequence[Sequence[int]] | None = None) -> list[Tensor]:
    """Per-sequence (L, L, num_labels) outputs of `ContactPredictionUNetHead.forward` from the backbone's padded
    last hidden state (B, T, H), whose row k holds <bos> x_1..x_L <eos> then padding (L = lengths[k]).

    `groups` partitions range(B) into the sub-batches the head runs on (default: one); each sample's output does
    not depend on which samples share its group. The caller checks the token layout (`check_special_tokens`).
    """
    from multimolecule.modules.heads.contact import ContactPredictionUNetHead

    if not isinstance(head, ContactPredictionUNetHead):
        raise ValueError(f"dense head supports ContactPredictionUNetHead only, got {type(head).__name__}")
    if head.training and head.dropout.p != 0:
        raise ValueError("dense head requires head dropout 0 (a dense dropout would draw other random numbers)")
    if not isinstance(head.transform, nn.Identity):
        raise ValueError("dense head supports the identity head transform only")
    if min(lengths) < min_length(head):
        raise ValueError(f"the U-Net cannot run sequences shorter than {min_length(head)} nt (got {min(lengths)})")
    out: list[Tensor | None] = [None] * len(lengths)
    for group in groups or [list(range(len(lengths)))]:
        group = list(group)
        side = max(lengths[k] for k in group)
        sizes = to_device(torch.tensor([lengths[k] for k in group]), hidden.device)
        if group == list(range(group[0], group[0] + len(group))):
            h = hidden[group[0]:group[0] + len(group), 1:1 + side, :]
        else:
            h = hidden.index_select(0, to_device(torch.tensor(group), hidden.device))[:, 1:1 + side, :]
        h = h.masked_fill((torch.arange(side, device=hidden.device)[None, :] >= sizes[:, None])[..., None], 0)
        h = head.dropout(h)
        pair = h.unsqueeze(1) * h.unsqueeze(2)  # (B, S, S, H): [b, i, j] = h_j * h_i, as the NestedTensor path
        logits = head.symmetrize(unet_dense(head.decoder, pair, sizes))
        if head.activation is not None:
            logits = head.activation(logits)
        for row, k in enumerate(group):
            out[k] = logits[row, :lengths[k], :lengths[k]]
    return out  # type: ignore[return-value]


def check_special_tokens(head: nn.Module, tokens: Sequence[int]) -> None:
    """The layout the dense path assumes and the NestedTensor head would strip: <bos> x_1..x_L <eos>, with the
    head's own bos/eos ids, and no eos id inside the sequence (the head would zero it)."""
    bos, eos = head.bos_token_id, head.eos_token_id
    if bos is None or eos is None or tokens[0] != bos or tokens[-1] != eos or eos in tokens[1:-1]:
        raise ValueError(f"dense head expects <bos>={bos} x_1..x_L <eos>={eos}; got {list(tokens[:3])}..."
                         f"{list(tokens[-2:])}")


def head_groups(lengths: Sequence[int], overhead_cells: float) -> list[list[int]]:
    """Partition samples into head sub-batches minimising sum over groups of (overhead_cells + n_g * S_g^2),
    S_g = the group's longest sample: contiguous runs of the length-sorted order (dynamic programming). A large
    overhead gives one group; 0 gives one group per distinct length. Only speed depends on the choice."""
    order = sorted(range(len(lengths)), key=lambda k: -lengths[k])
    n = len(order)
    best = [0.0] + [float("inf")] * n
    cut = [0] * (n + 1)
    for end in range(1, n + 1):
        for start in range(end):
            cost = best[start] + overhead_cells + (end - start) * lengths[order[start]] ** 2
            if cost < best[end]:
                best[end], cut[end] = cost, start
    groups, end = [], n
    while end:
        groups.append(order[cut[end]:end])
        end = cut[end]
    return groups[::-1]
