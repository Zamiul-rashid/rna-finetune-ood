"""Reproduce how CHANRG (arXiv 2603.22330) trained and scored its foundation-model (FM) predictors.

CHANRG reports FM predictors at mean base-pair F1 0.673 on Test but 0.180 averaged over its three
out-of-distribution splits (GenA, GenC, GenF). Before we vary the adaptation recipe, we must recover that number
with *their* recipe (referee report, Part 2 item 2). This module does that, and nothing else.

The default recipe, `chanrg_author`, is the training setup CHANRG's authors stated by email (communication from the authors of CHANRG; manuscript subject to change):
- AdamW, lr 1e-5, weight decay 0.01, backbone and head at the same lr (pretrained_ratio None); cosine schedule
  with 5% warmup and 20% cooldown (DanLing's LRScheduler, stepped once per optimizer step);
- up to 20 epochs, BF16, seed 1016; batch 2 (AIDO.RNA, RiNALMo-giga), 4 (RiNALMo-mega), 8 (ERNIE-RNA, RNA-FM,
  RiNALMo-micro) sequences per optimizer step, one forward per batch;
- U-Net contact head: element-wise product of the final hidden states at each pair of positions, an eight-layer
  U-Net, one binary output channel, dropout 0 (`contact.logits.unet` with num_layers 8, dropout 0.0);
- training on Train sequences of <= 1,000 nt (longer ones are dropped, not cropped; the count is in the run file);
- model selection: lowest validation loss; no OOD split is used for selection;
- evaluation at full length on Test, GenA, GenC and GenF; a sequence the model cannot run (CUDA out of memory, or
  longer than a learned absolute position table) is excluded and its id logged per split;
- scoring: per-sequence base-pair binary F1 (MultiMolecule's `binary_prf_mcc`, upper triangle offset 1,
  sigmoid >= 0.5), averaged over sequences; sequences without reference pairs are excluded, and a sequence with
  reference pairs but no predicted pair scores 0 (`f1_author`).

What is MultiMolecule's (0.2.3, the latest release and the version pinned in requirements.lock.txt): the model
(`multimolecule.modules.MODELS.build(type="poly", ...)`), the tokenizer, the label conversion
(`dot_bracket_to_contact_map`), the loss (BCE with logits, element mean over every cell of every contact map in a
batch; `bce_sum` divided by the batch's cell count, checked against the head's criterion), DanLing's AdamW and
LRScheduler, and the per-sequence metric.

What is ours: the training loop (one forward per optimizer batch; with `--max-area`, and only then, the batch is
split into length-sorted micro-batches whose summed gradients equal the whole batch's; with `--fast`, and only
then, the U-Net head runs on masked padded maps, `rnaft.dense_unet`, instead of DanLing's NestedTensor path, whose
CUDA gradient is wrong for mixed-length micro-batches), per-sequence OOM handling
in evaluation, and a second score in rnaft's convention (`rnaft.metrics`: mutual row/column maximum decoding with
|i - j| >= 4, threshold 0.5) so the numbers can be compared with the bpRNA pilot. The earlier recipes inferred from
public code (`runner_default`, `runner_readme`) are kept for the record and are superseded.

Every setting, its source and status: `docs/chanrg_repro.md`.

CLI (run from rna/, with HF_HOME pointing at the cache that holds the CHANRG snapshot):
    python -m rnaft.chanrg_repro --model rinalmo-mega                                  # full reproduction
    python -m rnaft.chanrg_repro --model rinalmo-mega --gradient-checkpoint --max-area 1000000 --fast
                        # the same with the dense U-Net head (`--fast`: faster, and on a GPU the only path with
                        # the correct gradient, docs/chanrg_repro.md section 6.4)
    python -m rnaft.chanrg_repro --model rinalmo-mega --trial-steps 20 --gradient-checkpoint [--max-area 1000000]
                                                                                      # memory trial
    python -m rnaft.chanrg_repro --model rinalmo-mega --smoke                         # tiny run (< 5 min)
    python -m rnaft.chanrg_repro --released multimolecule/ernierna-ss [--smoke]        # score a released checkpoint
    python -m rnaft.chanrg_repro --timing --model rinalmo-mega                        # timed steps -> GPU-hours
    python -m rnaft.chanrg_repro --overlap                                            # CHANRG vs bpRNA overlap
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from rnaft.head import MASKED_LOGIT, candidate_pairs
from rnaft.metrics import pair_scores

RNA_ROOT = Path(__file__).resolve().parents[1]
GIT_COMMIT_FILE = RNA_ROOT / ".git_commit"
DEFAULT_OUT = RNA_ROOT / "results" / "chanrg_repro"
SMOKE_OUT = RNA_ROOT / "results" / "chanrg_repro_smoke"

CHANRG_REPO = "multimolecule/chanrg"
CHANRG_REVISION = "469835a2c1440bcd11dd40b7325090abe9fc22ad"
EVAL_SPLITS = ("Test", "GenA", "GenC", "GenF")
OOD_SPLITS = ("GenA", "GenC", "GenF")
TASK = "secondary_structure"

# The superseded recipes (runner_default, runner_readme) evaluate L <= 1,024: we had read CHANRG's "32,416
# evaluable sequences" (32,790 test-file rows minus the 374 longer than 1,024 nt) as the evaluation set. The author
# says that count belongs to the ERNIE-RNA batch-context analysis; the main evaluation is at full length.
MAX_EVAL_LENGTH = 1024
AUTHOR_MAX_TRAIN_LENGTH = 1000  # "training uses sequences of up to 1,000 nt" (personal communication)
MIN_SEPARATION = 4  # rnaft's decoding rule (rnaft.head), used only for the "ours" scores
THRESHOLD = 0.5  # CHANRG / MultiMolecule metric threshold on sigmoid(logit)
DEFAULT_PRECISION = "fp32"  # precision of a recipe not in RECIPES (the superseded recipes' runner default)
EVAL_MAX_AREA = 1024 ** 2  # evaluation groups: sum of L_max^2 per forward; longer sequences run alone

MODEL_REPOS = {
    "rinalmo-micro": "multimolecule/rinalmo-micro",
    "rinalmo-mega": "multimolecule/rinalmo-mega",
    "rinalmo-giga": "multimolecule/rinalmo-giga",
    "ernierna": "multimolecule/ernierna",
    "rnafm": "multimolecule/rnafm",
}

# Batch size (sequences per optimizer step) of each backbone in CHANRG (personal communication). AIDO.RNA is
# listed for the record: MultiMolecule 0.2.3 has no AIDO.RNA backbone, so it is not in MODEL_REPOS.
AUTHOR_BATCH_SIZES = (("aido.rna", 2), ("rinalmo-giga", 2), ("rinalmo-mega", 4), ("ernierna", 8), ("rnafm", 8),
                      ("rinalmo-micro", 8))

# Published base-pair F1 of the "<backbone>-U-Net" predictors. Four decimals: main text. Two decimals: read off
# the Fig. 2b heatmap (figures/fig2.pdf of the arXiv source, extracted as text). OOD_mean = mean of GenA/C/F.
PUBLISHED_F1 = {
    "rinalmo-giga": {"Test": 0.7579, "GenA": 0.2509, "GenC": 0.1651, "GenF": 0.2260, "OOD_mean": 0.2140},
    "rinalmo-mega": {"Test": 0.7122, "GenA": 0.15, "GenC": 0.17, "GenF": 0.19, "OOD_mean": 0.1697},
    "rinalmo-micro": {"Test": 0.6222, "GenA": 0.10, "GenC": 0.12, "GenF": 0.22, "OOD_mean": 0.1460},
    "ernierna": {"Test": 0.71, "GenA": 0.33, "GenC": 0.28, "GenF": 0.23, "OOD_mean": 0.2807},
    "rnafm": {"Test": 0.51, "GenA": 0.10, "GenC": 0.12, "GenF": 0.22, "OOD_mean": 0.15},
}


@dataclass(frozen=True)
class Recipe:
    """One training recipe. Field sources are in docs/chanrg_repro.md.

    lr / weight_decay: AdamW base values. pretrained_ratio: None = every parameter (backbone included) at lr and
    weight_decay; a float scales both for the backbone (`ModelBase.trainable_parameters`).
    batch_size: sequences per optimizer step; `batch_size_by_model` overrides it per backbone (`for_model`).
    max_train_length: training length cap; `train_long` says whether longer Train sequences are "drop"ped or
    "crop"ped to the cap (runner truncation). max_val_length: Validation (the model-selection set) keeps
    L <= this. max_eval_length: Test/GenA/GenC/GenF keep L <= this; None = full length.
    unet_layers: `num_layers` of MultiMolecule's UNet (None = its default, 6). head_dropout: the head's dropout.
    warmup_ratio / cooldown_ratio: fractions of all optimizer steps (DanLing's defaults are 1/20 and 1/5).
    """

    name: str
    lr: float
    weight_decay: float
    pretrained_ratio: float | None
    epochs: int
    batch_size: int
    max_train_length: int | None
    max_eval_length: int | None = MAX_EVAL_LENGTH
    max_val_length: int | None = MAX_EVAL_LENGTH
    train_long: str = "crop"
    head_type: str = "contact.logits.unet"
    unet_layers: int | None = None
    head_dropout: float = 0.0
    seed: int = 1016
    final_lr: float = 0.0
    warmup_ratio: float = 0.05
    cooldown_ratio: float = 0.2
    precision: str = DEFAULT_PRECISION  # "fp32": no autocast, TF32 matmuls allowed; "bf16": bf16 autocast
    selection: str = "val_loss"
    batch_size_by_model: tuple[tuple[str, int], ...] = ()
    source: str = ""


RECIPES = {
    # The CHANRG authors' statement (communication from the authors of CHANRG; manuscript subject to
    # change). Validation is capped at 1,000 nt like training (our choice: the author did not say; it keeps the
    # model-selection set fixed across epochs, see docs/chanrg_repro.md).
    "chanrg_author": Recipe("chanrg_author", lr=1e-5, weight_decay=0.01, pretrained_ratio=None, epochs=20,
                            batch_size=4, max_train_length=AUTHOR_MAX_TRAIN_LENGTH, max_eval_length=None,
                            max_val_length=AUTHOR_MAX_TRAIN_LENGTH, train_long="drop", unet_layers=8,
                            head_dropout=0.0, precision="bf16", batch_size_by_model=AUTHOR_BATCH_SIZES,
                            source="communication from the authors of CHANRG; manuscript subject to change"),
    # SUPERSEDED by chanrg_author; kept for the record. MultiMolecule runner code defaults (runner/config.py,
    # identical in 0.1.0 and 0.2.3) plus an explicit U-Net head (our choice). Wrong per the author: lr 1e-3,
    # fp32, batch 32, a 1,024-nt crop, the 6-layer U-Net and the L <= 1,024 evaluation set.
    "runner_default": Recipe("runner_default", lr=1e-3, weight_decay=1e-2, pretrained_ratio=None, epochs=20,
                             batch_size=32, max_train_length=MAX_EVAL_LENGTH,
                             source="SUPERSEDED: inferred from MultiMolecule runner code defaults"),
    # SUPERSEDED: the runner README's quick-start config (lr 1e-4, backbone x 1e-2, batch 16, 10 epochs, 512 tokens).
    "runner_readme": Recipe("runner_readme", lr=1e-4, weight_decay=1e-2, pretrained_ratio=1e-2, epochs=10,
                            batch_size=16, max_train_length=510,
                            source="SUPERSEDED: inferred from the MultiMolecule runner README"),
}
DEFAULT_RECIPE = "chanrg_author"


def for_model(recipe: Recipe, model_name: str) -> Recipe:
    """The recipe with the batch size of `model_name` when the recipe sets one per backbone.

    A recipe with a per-backbone table refuses a backbone it does not list (no silent fallback)."""
    if not recipe.batch_size_by_model:
        return recipe
    sizes = dict(recipe.batch_size_by_model)
    if model_name not in sizes:
        raise ValueError(f"recipe {recipe.name} has no batch size for {model_name} (has: {sorted(sizes)})")
    return replace(recipe, batch_size=sizes[model_name])


@dataclass(frozen=True)
class Record:
    """One CHANRG row. `structure` is dot-bracket; `split` is Train, Validation, Test, GenA, GenC or GenF."""

    id: str
    seq: str
    structure: str
    family: str
    clan: str
    split: str


# --------------------------------------------------------------------------------------------------- data


def chanrg_snapshot(hf_home: str | os.PathLike | None = None) -> Path:
    """The pinned CHANRG snapshot directory inside the HF cache (read offline; never downloads)."""
    home = Path(hf_home or os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    path = home / "hub" / "datasets--multimolecule--chanrg" / "snapshots" / CHANRG_REVISION
    if not (path / "train.parquet").exists():
        raise FileNotFoundError(f"CHANRG snapshot {CHANRG_REVISION} not found under {home}")
    return path


def load_chanrg(snapshot: Path) -> dict[str, list[Record]]:
    """All CHANRG rows by split. test.parquet holds Test, GenA, GenC and GenF together (its `split` column)."""
    import pyarrow.parquet as pq

    splits: dict[str, list[Record]] = {}
    for name in ("train", "validation", "test"):
        table = pq.read_table(snapshot / f"{name}.parquet",
                              columns=["id", "sequence", "secondary_structure", "family", "clan", "split"])
        cols = table.to_pydict()
        for row in zip(cols["id"], cols["sequence"], cols["secondary_structure"], cols["family"], cols["clan"],
                       cols["split"]):
            record = Record(*row)
            splits.setdefault(record.split, []).append(record)
    return splits


def select_records(records: Sequence[Record], max_length: int | None, crop: bool) -> tuple[list[Record], dict]:
    """Keep records with length <= max_length; with crop=True, keep longer ones too (they are cropped later).

    Returns the kept records and counts {n_in, n_kept, n_dropped_long, n_cropped}.
    """
    if max_length is None:
        return list(records), {"n_in": len(records), "n_kept": len(records), "n_dropped_long": 0, "n_cropped": 0}
    long = [len(r.seq) > max_length for r in records]
    kept = list(records) if crop else [r for r, is_long in zip(records, long) if not is_long]
    return kept, {"n_in": len(records), "n_kept": len(kept), "n_dropped_long": 0 if crop else sum(long),
                  "n_cropped": sum(long) if crop else 0}


def contact_map(record: Record, max_length: int | None = None) -> np.ndarray:
    """(L, L) bool contact map from the dot-bracket (MultiMolecule's parser), cropped like `truncate_value`."""
    from multimolecule.utils import dot_bracket_to_contact_map

    cmap = np.asarray(dot_bracket_to_contact_map(record.structure), dtype=bool)
    if max_length is not None and cmap.shape[0] > max_length:
        cmap = cmap[:max_length, :max_length]
    return cmap


def true_pairs(cmap: np.ndarray) -> np.ndarray:
    """(P, 2) int pairs i < j of a symmetric contact map."""
    return np.argwhere(np.triu(cmap, 1)).astype(np.int64).reshape(-1, 2)


def encode(records: Sequence[Record], tokenizer: Callable, max_length: int | None, device: torch.device):
    """Token ids and int64 labels as NestedTensors (MultiMolecule's batch layout), plus the numpy contact maps.

    `tokenizer(seq)["input_ids"]` must wrap each sequence as <cls> x_1..x_L <eos>; this is asserted.
    """
    from danling import NestedTensor

    ids, labels, cmaps = [], [], []
    for record in records:
        seq = record.seq if max_length is None else record.seq[:max_length]
        tokens = tokenizer(seq)["input_ids"]
        if len(tokens) != len(seq) + 2:
            raise ValueError(f"{record.id}: {len(tokens)} tokens for {len(seq)} nt (expected <cls> + L + <eos>)")
        cmap = contact_map(record, max_length)
        ids.append(torch.tensor(tokens, dtype=torch.long))
        labels.append(torch.from_numpy(cmap.astype(np.int64)))
        cmaps.append(cmap)
    return NestedTensor(ids).to(device), NestedTensor(labels).to(device), cmaps


class EncodeCache:
    """Token ids and contact-map pairs of each record, computed once (fast path, `--fast`).

    `encode` re-tokenises and re-parses every sequence at every step; both are deterministic, so the fast path
    keeps, per (record, max_length), the token ids `encode` would build (same tokenizer call, same assertion) and
    the (i, j) indices of the ones of `contact_map(record, max_length)`. Labels are rebuilt on the device from
    the indices (`encode_fast`), which gives the same int64 map. `head` (optional): each record's tokens are
    checked against the layout the dense head assumes (`dense_unet.check_special_tokens`).
    """

    def __init__(self, tokenizer: Callable, max_length: int | None, head: torch.nn.Module | None = None):
        self.tokenizer, self.max_length, self.head = tokenizer, max_length, head
        self._store: dict[Record, tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, record: Record) -> tuple[torch.Tensor, torch.Tensor]:
        hit = self._store.get(record)
        if hit is None:
            from rnaft.dense_unet import check_special_tokens

            seq = record.seq if self.max_length is None else record.seq[:self.max_length]
            tokens = self.tokenizer(seq)["input_ids"]
            if len(tokens) != len(seq) + 2:
                raise ValueError(f"{record.id}: {len(tokens)} tokens for {len(seq)} nt (expected <cls> + L + <eos>)")
            if self.head is not None:
                check_special_tokens(self.head, tokens)
            cmap = contact_map(record, self.max_length)
            hit = (torch.tensor(tokens, dtype=torch.long), torch.from_numpy(np.argwhere(cmap).astype(np.int64)))
            self._store[record] = hit
        return hit


def encode_fast(records: Sequence[Record], cache: EncodeCache, device: torch.device):
    """`encode` from an EncodeCache, without host-device synchronisation: the token ids as the padded (B, T)
    int64 tensor and (B, T) bool mask that `NestedTensor(ids).tensor` / `.mask` give (padding 0, the layout the
    backbone receives from PolyModel), the int64 (L, L) label maps as a list of device tensors, and the lengths L.
    Host-to-device copies go through pinned memory (`to_device`)."""
    from rnaft.dense_unet import to_device

    tokens, pairs = zip(*(cache.get(r) for r in records))
    lengths = [len(t) - 2 for t in tokens]
    ids = torch.zeros(len(tokens), max(len(t) for t in tokens), dtype=torch.long)
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    for row, t in enumerate(tokens):
        ids[row, :len(t)] = t
        mask[row, :len(t)] = True
    flat = to_device(torch.cat([p[:, 0] * n + p[:, 1] for p, n in zip(pairs, lengths)]), device)
    labels, start = [], 0
    for p, n in zip(pairs, lengths):
        label = torch.zeros(n * n, dtype=torch.long, device=device)
        label.index_fill_(0, flat[start:start + len(p)], 1)
        labels.append(label.view(n, n))
        start += len(p)
    return (to_device(ids, device), to_device(mask, device)), labels, lengths


# -------------------------------------------------------------------------------------------------- model


def head_config(head_type: str = "contact.logits.unet", unet_layers: int | None = None,
                dropout: float = 0.0) -> dict:
    """The contact head's MultiMolecule config.

    `contact.logits.unet` (`ContactPredictionUNetHead`) forms the pair features as the element-wise product of
    the last hidden states, h_i * h_j (`output.unsqueeze(1) * output.unsqueeze(2)`, `modules/heads/contact.py`),
    applies `dropout` to the hidden states first, and decodes with `UNet(num_layers=config.get("num_layers", 6))`
    (`modules/networks/unet.py`: num_layers // 2 down- and num_layers // 2 up-sampling layers, bottleneck blocks
    from 6 layers on, hidden_size // 8 channels, symmetric convolutions). Keys set here: type, num_labels 1,
    problem_type "binary" (one binary output channel, BCE-with-logits), dropout, and num_layers when given.
    """
    config = {"type": head_type, "num_labels": 1, "problem_type": "binary", "dropout": dropout}
    if unet_layers is not None:
        config["num_layers"] = unet_layers
    return config


def build_model(backbone: str, head_type: str = "contact.logits.unet", use_pretrained: bool = True,
                gradient_checkpoint: bool = False, unet_layers: int | None = None,
                head_dropout: float = 0.0) -> torch.nn.Module:
    """MultiMolecule's PolyModel: the backbone (HF repo id or local config dir) plus one contact head
    (`head_config`).

    `type="poly"` is explicit: the runner's auto dispatch would pick `MonoModel`, which in 0.2.3 builds the
    backbone's own linear `XxxForContactPrediction` head and silently ignores the U-Net head type.
    """
    from multimolecule.modules import MODELS

    sequence = {"name": backbone, "use_pretrained": use_pretrained}
    if gradient_checkpoint:
        sequence["gradient_checkpoint"] = True
    heads = {TASK: head_config(head_type, unet_layers, head_dropout)}
    return MODELS.build(type="poly", backbone={"sequence": sequence}, heads=heads)


def build_recipe_model(backbone: str, recipe: Recipe, **kwargs) -> torch.nn.Module:
    """`build_model` with the recipe's head settings."""
    return build_model(backbone, recipe.head_type, unet_layers=recipe.unet_layers, head_dropout=recipe.head_dropout,
                       **kwargs)


def model_max_length(model: torch.nn.Module) -> int | None:
    """Longest sequence (nt) the backbone can embed: max_position_embeddings - 2 (<cls>, <eos>) for a learned
    absolute position table (RNA-FM: 1,024 nt), None for rotary (RiNALMo) or sinusoidal (ERNIE-RNA, extended on
    the fly) positions. Running past a learned table would index out of range (a device-side assert on CUDA, which
    poisons the process), so such sequences are excluded before the forward, not caught after it."""
    for module in model.modules():
        config = getattr(module, "config", None)
        kind = getattr(config, "position_embedding_type", None)
        if kind is not None:
            limit = getattr(config, "max_position_embeddings", None)
            return limit - 2 if kind == "absolute" and limit else None
    return None


def load_tokenizer(repo: str):
    """The backbone's own tokenizer. Importing multimolecule registers its tokenizer classes with transformers."""
    import multimolecule  # noqa: F401
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo)


def contact_logits(model: torch.nn.Module, ids) -> list[torch.Tensor]:
    """Per-sequence float32 (L, L) logits from a PolyModel (special tokens already removed by the head)."""
    output = model(ids, **{TASK: None})[TASK]
    return [t.squeeze(-1).float() for t in output.logits.unbind()]


# Head sub-batching of the fast path (`dense_unet.head_groups`): one extra head call is worth this many padded
# pair-map cells. Dense head forward + backward (RiNALMo-mega, bf16, 8-layer U-Net) on a shared RTX 4080 SUPER:
# ~5.3 ms per call + ~4.4e-7 s per cell, i.e. ~12,000 cells; set higher for a faster GPU, where a cell costs
# less and a call about the same (docs/chanrg_repro.md section 6.4). It changes speed only, never a number.
HEAD_GROUP_OVERHEAD_CELLS = 20_000


def contact_logits_fast(model: torch.nn.Module, ids, lengths: Sequence[int] | None = None,
                        overhead_cells: float = HEAD_GROUP_OVERHEAD_CELLS) -> list[torch.Tensor]:
    """`contact_logits` with the U-Net head run densely (`rnaft.dense_unet`): the same backbone call
    (`PolyModel.forward` without labels), then the head on zero-padded, masked maps instead of DanLing's
    per-element NestedTensor path. Same function and gradient as `contact_logits` (equal in float64, to rounding
    in fp32/bf16; tests/test_chanrg_repro.py), except that on CUDA DanLing 0.4.11 back-propagates wrongly through
    the NestedTensor transposed convolution of a micro-batch with sequences of different lengths (forward exact,
    gradient ~10-20% off): there the fast path gives the correct gradient and `contact_logits` does not
    (docs/chanrg_repro.md section 6.4). The head runs in sub-batches of similar lengths (`head_groups`; samples
    are independent in the head).

    `ids`: a NestedTensor (as `encode` gives), or the (padded ids, bool mask) pair of `encode_fast`, which are
    the `.tensor` / `.mask` that SequenceBackbone takes from the NestedTensor (same backbone call, without
    DanLing's host syncs). `lengths`: sequence lengths L (default: from `ids`)."""
    from rnaft.dense_unet import dense_head_logits, head_groups

    if getattr(model, "neck", None) is not None:
        raise ValueError("fast path: a PolyModel with a neck is not supported")
    if isinstance(ids, tuple):
        if not getattr(model.backbone, "dense_input", False):
            raise ValueError("fast path: (ids, mask) input needs a backbone that takes dense input")
        tokens, mask = ids
        if lengths is None:
            lengths = [int(n) - 2 for n in mask.sum(1).tolist()]
        output, _ = model.backbone(tokens, attention_mask=mask)
    else:
        if lengths is None:
            lengths = [len(t) - 2 for t in ids.unbind()]
        output, _ = model.backbone(ids, None, None)
    head = model.heads[TASK]
    logits = dense_head_logits(head, output[head.output_name], lengths, head_groups(lengths, overhead_cells))
    return [t.squeeze(-1).float() for t in logits]


def check_fast_path(model: torch.nn.Module, tokenizer: Callable) -> None:
    """Refuse `--fast` for a model or tokenizer the dense head does not reproduce (raises ValueError)."""
    from multimolecule.modules.heads.contact import ContactPredictionUNetHead

    from rnaft.dense_unet import check_special_tokens

    head = model.heads[TASK]
    if not isinstance(head, ContactPredictionUNetHead):
        raise ValueError(f"--fast needs the U-Net contact head, got {type(head).__name__}")
    if head.dropout.p != 0 or not isinstance(head.transform, torch.nn.Identity):
        raise ValueError("--fast needs head dropout 0 and the identity head transform")
    if getattr(model, "neck", None) is not None or not getattr(model.backbone, "dense_input", False):
        raise ValueError("--fast needs a PolyModel without a neck whose backbone takes dense input")
    check_special_tokens(head, tokenizer("ACGU")["input_ids"])


def bce_sum(logits: Sequence[torch.Tensor], labels: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum of BCE-with-logits over every cell of every map. Divided by the batch's cell count it equals the
    MultiMolecule criterion on the batch (an element mean over the NestedTensor's cells)."""
    return sum(F.binary_cross_entropy_with_logits(lg, lb.float(), reduction="sum") for lg, lb in zip(logits, labels))


def make_optimizer(model: torch.nn.Module, recipe: Recipe, fused: bool = False):
    """AdamW exactly as `Runner.build_optimizer` builds it (DanLing's OPTIMIZERS registry).

    fused (`--fused-adamw`, off by default): torch's fused AdamW kernel (one pass over each parameter) instead of
    the default multi-tensor (foreach) one. Same update rule and hyper-parameters; only the float rounding differs
    (the fused kernel also computes the bias corrections on the device instead of on the host). Not part of
    `--fast`; measured difference in docs/chanrg_repro.md section 6.4."""
    import danling as dl

    if recipe.pretrained_ratio is None:
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = model.trainable_parameters(lr=recipe.lr, weight_decay=recipe.weight_decay,
                                            pretrained_ratio=recipe.pretrained_ratio)
    extra = {"fused": True} if fused else {}
    return dl.OPTIMIZERS.build(type="adamw", params=params, lr=recipe.lr, weight_decay=recipe.weight_decay, **extra)


def make_scheduler(optimizer, total_steps: int, recipe: Recipe):
    """DanLing's cosine LRScheduler (final_lr 0.0) with the recipe's warmup and cooldown, as fractions of all
    optimizer steps rounded down (5% and 20%: DanLing's own defaults, total // 20 and total // 5)."""
    from danling.optim.lr_scheduler import LRScheduler

    total = max(total_steps, 1)
    return LRScheduler(optimizer, total_steps=total, final_lr=recipe.final_lr, method="cosine",
                       warmup_steps=math.floor(total * recipe.warmup_ratio + 1e-9),
                       cooldown_steps=math.floor(total * recipe.cooldown_ratio + 1e-9))


# ------------------------------------------------------------------------------------------------ batching


def optimizer_batches(n: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """A shuffled training epoch in floor(n / batch_size) full batches of `batch_size` indices.

    The last short batch is dropped, as in DanLing's runner (`torch_runner.py`: train splits default to
    `shuffle=True, drop_last=True`), whose scheduler also counts len(dataloader) = floor(n / batch) steps per
    epoch. A different shuffle each epoch means a different n mod batch_size sequences sit out each epoch.
    Evaluation never uses this (it scores every sequence).
    """
    order = rng.permutation(n)
    return [order[i:i + batch_size] for i in range(0, n - batch_size + 1, batch_size)]


def train_steps_per_epoch(n: int, batch_size: int) -> int:
    """Optimizer steps in one training epoch: floor(n / batch_size) (drop_last=True, as in the runner)."""
    return n // batch_size


def micro_batches(indices: Iterable[int], lengths: Sequence[int], max_area: int | None) -> list[list[int]]:
    """Split one batch into length-sorted groups whose padded pair-map area (n * L_max^2) is <= max_area.

    A sequence longer than the budget still gets a group of its own. max_area None: no split (one group).
    """
    order = sorted(indices, key=lambda i: -lengths[i])
    if max_area is None:
        return [order] if order else []
    groups: list[list[int]] = []
    for i in order:
        if groups and (len(groups[-1]) + 1) * lengths[groups[-1][0]] ** 2 <= max_area:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


# ------------------------------------------------------------------------------------------------- scoring


def their_pair_scores(logit: torch.Tensor, target: torch.Tensor, threshold: float = THRESHOLD) -> dict:
    """CHANRG / MultiMolecule base-pair precision, recall, F1 and MCC for one sequence.

    Upper triangle with offset 1, prediction = sigmoid(logit) >= threshold, no decoding constraint, computed
    with MultiMolecule's own `binary_prf_mcc`. F1, precision and MCC are NaN when there is neither a true nor a
    predicted pair (the metric then skips the sequence).
    """
    from multimolecule.metrics.rna.secondary_structure.functional import binary_prf_mcc

    n = logit.shape[0]
    tri = torch.triu_indices(n, n, offset=1, device=logit.device)
    pred = (logit[tri[0], tri[1]].float().sigmoid() >= threshold).to(torch.int64)
    tgt = target[tri[0], tri[1]].to(torch.int64)
    precision, recall, f1, mcc = binary_prf_mcc(pred, tgt)
    n_pred, n_true = int(pred.sum()), int(tgt.sum())
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "mcc": float(mcc),
            "n_pred": n_pred, "n_true": n_true, "f1_author": author_f1(float(f1), n_true, n_pred)}


def author_f1(f1: float, n_true: int, n_pred: int) -> float | None:
    """Per-sequence F1 under the CHANRG author's convention (communication from the authors of CHANRG):
    a sequence without reference pairs is excluded from the mean (None), whatever was predicted; a sequence with
    reference pairs but no predicted pair scores 0; otherwise MultiMolecule's binary F1."""
    if n_true == 0:
        return None
    if n_pred == 0 or math.isnan(f1):
        return 0.0
    return f1


def our_pair_scores(logit: torch.Tensor, pairs_true: np.ndarray, threshold: float = THRESHOLD) -> dict:
    """rnaft's convention: mask |i - j| < 4, keep mutual row/column maxima with sigmoid(logit) > threshold, then
    rnaft.metrics F1 (exact and +-1 shifted; no true and no predicted pair -> F1 = 1)."""
    n = logit.shape[0]
    idx = torch.arange(n, device=logit.device)
    near = (idx[:, None] - idx[None, :]).abs() < MIN_SEPARATION
    pairs, scores = candidate_pairs(logit.float().masked_fill(near, MASKED_LOGIT))
    cut = math.log(threshold / (1.0 - threshold))
    pred = pairs[scores > cut].cpu().numpy()
    return {"f1_ours": pair_scores(pairs_true, pred)[2], "f1_ours_shift": pair_scores(pairs_true, pred, True)[2]}


def nan_to_none(x: float) -> float | None:
    """JSON-safe float: NaN becomes None."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def mean_defined(values: Iterable[float | None]) -> float | None:
    """Mean of the values that are not None, or None if there are none."""
    vals = np.array([v for v in values if v is not None], dtype=np.float64)
    return float(vals.mean()) if len(vals) else None


def summarize(rows: Sequence[dict], exclusions: dict | None = None) -> dict:
    """Split-level means over the scored rows (excluded sequences have no row).

    f1_author (the headline): mean over the sequences with reference pairs (author convention). f1, precision,
    recall, mcc: MultiMolecule 0.2.3's meters, which skip NaN (no reference and no predicted pair). f1_ours,
    f1_ours_shift: rnaft's convention, every scored sequence. n: scored sequences; n_no_reference: scored
    sequences without reference pairs (out of f1_author); the exclusion counts of `evaluate` are copied in."""

    def mean(key: str) -> float | None:
        return mean_defined(r.get(key) for r in rows)

    out = {"n": len(rows), "n_no_reference": sum(r.get("n_true") == 0 for r in rows),
           "n_f1_author": sum(r.get("f1_author") is not None for r in rows),
           "n_f1_undefined": sum(r["f1"] is None for r in rows),
           "f1_author": mean("f1_author"), "f1": mean("f1"), "precision": mean("precision"),
           "recall": mean("recall"), "mcc": mean("mcc"), "f1_ours": mean("f1_ours"),
           "f1_ours_shift": mean("f1_ours_shift")}
    if exclusions is not None:
        out.update({k: v for k, v in exclusions.items() if k.startswith("n_")})
    return out


def ood_mean(split_summaries: dict, key: str = "f1_author") -> float | None:
    """Unweighted mean of GenA, GenC and GenF (CHANRG's OOD_mean)."""
    vals = [split_summaries[s][key] for s in OOD_SPLITS if s in split_summaries and split_summaries[s][key] is not None]
    return float(np.mean(vals)) if len(vals) == len(OOD_SPLITS) else None


# ------------------------------------------------------------------------------------------ train / evaluate


def autocast(device: torch.device, precision: str):
    """bf16 autocast when asked for (chanrg_author); fp32 (the superseded recipes' runner default) otherwise.
    Weights, gradients and AdamW states stay fp32 either way (DanLing's `precision` is a torch.autocast dtype)."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=(precision == "bf16"))


def train_step(model, batch, records, lengths, tokenizer, optimizer, scheduler, recipe: Recipe,
               max_area: int | None, device: torch.device, cache: EncodeCache | None = None
               ) -> tuple[float | torch.Tensor, int]:
    """One optimizer step on one batch of record indices: the element-mean BCE over every cell of the batch's
    contact maps (MultiMolecule's criterion). max_area None (the default): the whole batch in one forward, as
    the runner does. With a max_area the batch is split into length-sorted micro-batches, each adding its BCE sum
    divided by the whole batch's cell count, so the summed gradient is the whole batch's (only the order of float
    summation and the backbone's dropout draws differ). Returns the batch loss and the number of forwards.

    `cache` (an EncodeCache) selects the fast path (`--fast`): pre-tokenised records (`encode_fast`), the dense
    U-Net head (`contact_logits_fast`) and no host synchronisation: the loss comes back as a float64 0-dim device
    tensor. Same micro-batches, same backbone calls (so the same dropout draws), same loss; logits and gradients
    equal the default path's up to float rounding, except the default path's wrong CUDA gradient for micro-batches
    of mixed lengths (DanLing 0.4.11, `contact_logits_fast`), which the fast path does not have."""
    n_cells = float(sum(lengths[i] ** 2 for i in batch))
    total, n_micro = 0.0, 0
    for group in micro_batches(batch, lengths, max_area):
        if cache is not None:
            ids, labels, group_lengths = encode_fast([records[i] for i in group], cache, device)
            with autocast(device, recipe.precision):
                logits = contact_logits_fast(model, ids, group_lengths)
            loss = bce_sum(logits, labels) / n_cells
            loss.backward()
            total = total + loss.detach().double()  # stays on the device: no sync per step
            n_micro += 1
            continue
        ids, labels, _ = encode([records[i] for i in group], tokenizer, recipe.max_train_length, device)
        with autocast(device, recipe.precision):
            logits = contact_logits(model, ids)
        loss = bce_sum(logits, labels.unbind()) / n_cells
        loss.backward()
        total += float(loss.detach())
        n_micro += 1
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return total, n_micro


def train_epoch(model, records, lengths, tokenizer, optimizer, scheduler, rng, recipe: Recipe,
                max_area: int | None, device: torch.device, max_steps: int | None = None,
                cache: EncodeCache | None = None) -> dict:
    """One epoch of runner-equivalent training: batches of `recipe.batch_size` shuffled sequences (train_step).
    With `cache` (fast path) the batch losses stay on the device until the end of the epoch."""
    model.train()
    batch_losses, n_micro = [], 0
    for step, batch in enumerate(optimizer_batches(len(records), recipe.batch_size, rng)):
        if max_steps is not None and step >= max_steps:
            break
        loss, micro = train_step(model, batch, records, lengths, tokenizer, optimizer, scheduler, recipe, max_area,
                                 device, cache)
        batch_losses.append(loss)
        n_micro += micro
    if batch_losses and isinstance(batch_losses[0], torch.Tensor):
        batch_losses = torch.stack(batch_losses).cpu().tolist()
    return {"train_loss": float(np.mean(batch_losses)) if batch_losses else float("nan"),
            "optimizer_steps": len(batch_losses), "micro_batches": n_micro}


def release_memory(device: torch.device) -> None:
    """Return cached CUDA blocks after an out-of-memory error (no-op on CPU)."""
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.inference_mode()
def evaluate(model, records, tokenizer, max_area: int | None, device: torch.device, precision: str,
             score: Callable[[Record, torch.Tensor, torch.Tensor, np.ndarray], dict],
             forward: Callable | None = None, max_length: int | None = None) -> tuple[float, list[dict], dict]:
    """Element-mean BCE over the scored sequences, one score row per scored record (input order), and the
    exclusions.

    `forward(model, ids)` returns per-sequence (L, L) logits; default `contact_logits`. Records run in
    length-sorted groups under `max_area` (a sequence beyond it runs alone); the U-Net head is padding-free, so
    grouping changes no prediction beyond float rounding. A record longer than `max_length` (the model's position
    table, `model_max_length`) is not run. A group that raises CUDA out-of-memory is retried one sequence at a time,
    and a single sequence that still runs out of memory is excluded: the cache is emptied and evaluation continues.
    Exclusions: {n_excluded_oom, excluded_oom_ids, n_excluded_too_long, excluded_too_long_ids}.
    """
    model.eval()
    forward = forward or contact_logits
    lengths = [len(r.seq) for r in records]
    too_long = [i for i, n in enumerate(lengths) if max_length is not None and n > max_length]
    runnable = [i for i in range(len(records)) if max_length is None or lengths[i] <= max_length]
    rows: list[dict | None] = [None] * len(records)
    oom: list[int] = []
    loss_sum, n_cells = 0.0, 0
    pending = list(reversed(micro_batches(runnable, lengths, max_area)))  # a stack: pop() takes the next group
    while pending:
        group = pending.pop()
        try:
            ids, labels, cmaps = encode([records[i] for i in group], tokenizer, None, device)
            with autocast(device, precision):
                logits = forward(model, ids)
            done = []
            for i, logit, label, cmap in zip(group, logits, labels.unbind(), cmaps):
                bce = float(F.binary_cross_entropy_with_logits(logit.float(), label.float(), reduction="sum"))
                done.append((i, bce, label.numel(), score(records[i], logit, label, cmap)))
            failed = False
        except torch.cuda.OutOfMemoryError:
            failed = True
        if failed:  # outside the except block, so the traceback no longer pins the group's tensors
            ids = labels = logits = logit = label = done = None
            getattr(score, "drop", lambda: None)()  # forget metric-suite updates of the failed group
            release_memory(device)
            if len(group) > 1:
                pending.extend([i] for i in reversed(group))
            else:
                oom.append(group[0])
                print(f"evaluate: out of memory on {records[group[0]].id} ({lengths[group[0]]} nt): excluded",
                      flush=True)
            continue
        getattr(score, "flush", lambda: None)()
        for i, bce, cells, row in done:
            loss_sum += bce
            n_cells += cells
            rows[i] = row
    exclusions = {"n_excluded_oom": len(oom), "excluded_oom_ids": [records[i].id for i in sorted(oom)],
                  "n_excluded_too_long": len(too_long), "excluded_too_long_ids": [records[i].id for i in too_long]}
    scored = [r for r in rows if r is not None]
    return (loss_sum / n_cells if n_cells else float("nan")), scored, exclusions


def score_val(record: Record, logit: torch.Tensor, label: torch.Tensor, cmap: np.ndarray) -> dict:
    """Per-epoch validation row: their F1, raw (MultiMolecule 0.2.3 meters) and under the author convention."""
    theirs = their_pair_scores(logit, label)
    return {"f1": nan_to_none(theirs["f1"]), "f1_author": theirs["f1_author"]}


def make_score_test(full_metrics: dict | None = None):
    """Final scoring row: their precision/recall/F1/MCC, the author-convention F1, our F1 (exact, shifted), and
    optionally feed the whole MultiMolecule metric suite (`full_metrics[split]`, an RnaSecondaryStructureMetrics)
    with sigmoid maps. Suite updates are queued and applied by `score.flush()` once the whole evaluation group has
    succeeded (`evaluate` calls it; `score.drop()` forgets them after an out-of-memory retry), so a retried
    sequence is never counted twice."""
    queued: list[tuple] = []

    def score(record: Record, logit: torch.Tensor, label: torch.Tensor, cmap: np.ndarray) -> dict:
        theirs = their_pair_scores(logit, label)
        ours = our_pair_scores(logit, true_pairs(cmap))
        if full_metrics is not None:
            queued.append((record.split, logit.float().sigmoid().cpu(), label.cpu(), record.seq[:len(cmap)]))
        return {"id": record.id, "family": record.family, "length": len(cmap),
                **{k: nan_to_none(v) for k, v in theirs.items()}, **ours}

    def flush() -> None:
        for split, prob, label, seq in queued:
            full_metrics[split].update(prob, label, sequences=seq)
        queued.clear()

    score.flush = flush  # type: ignore[attr-defined]
    score.drop = queued.clear  # type: ignore[attr-defined]
    return score


def full_metric_suites(splits: Iterable[str]) -> dict:
    """One MultiMolecule RnaSecondaryStructureMetrics (threshold 0.5) per split."""
    from multimolecule.metrics.rna.secondary_structure import RnaSecondaryStructureMetrics

    return {s: RnaSecondaryStructureMetrics(threshold=THRESHOLD) for s in splits}


def suite_averages(meters) -> dict:
    """{metric: average} of an RnaSecondaryStructureMetrics."""
    return {k: nan_to_none(float(m.avg)) for k, m in meters.items()}


# ---------------------------------------------------------------------------------------------- run helpers


def read_git_commit() -> str:
    """rna/.git_commit (written by the sync scripts) if present, else `git rev-parse HEAD`, else 'unknown'."""
    if GIT_COMMIT_FILE.exists():
        return GIT_COMMIT_FILE.read_text().strip()
    try:
        out = subprocess.run(["git", "-C", str(RNA_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON to a temporary file next to `path`, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False))
    os.replace(tmp, path)


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment(device: torch.device) -> dict:
    """Host, GPU and library versions for the run file."""
    from importlib.metadata import PackageNotFoundError, version

    def pkg(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "unknown"

    return {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "multimolecule": pkg("multimolecule"), "danling": pkg("danling"), "transformers": pkg("transformers"),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}


def with_overrides(recipe: Recipe, precision: str | None = None, max_train_length: int | None = None) -> Recipe:
    """The recipe with CLI overrides applied. Each override that differs from the recipe's own value renames the
    recipe, so the deviation is in the run's file name and no two variants share a file: `_crop{N}` (a recipe
    that crops long training sequences) or `_max{N}` (one that drops them) for another training length cap, then
    `_{precision}` (e.g. `_fp32`) for another precision.

    Micro-batching (`--max-area`, off by default) and gradient checkpointing do not rename the recipe: they change
    neither the loss nor the gradient of an optimizer step (micro-batches accumulate to the whole batch's gradient,
    and the U-Net head is padding-free), only floating-point summation order and how the backbone's dropout random
    stream is split over forward calls. Both are recorded in the run file (`max_area`, `gradient_checkpoint`).
    """
    if max_train_length and max_train_length != recipe.max_train_length:
        tag = "crop" if recipe.train_long == "crop" else "max"
        recipe = replace(recipe, name=f"{recipe.name}_{tag}{max_train_length}", max_train_length=max_train_length)
    if precision and precision != recipe.precision:
        recipe = replace(recipe, name=f"{recipe.name}_{precision}", precision=precision)
    return recipe


def base_recipe(name: str) -> Recipe | None:
    """The RECIPES entry a (possibly override-renamed) recipe name derives from: the longest key equal to the
    name or prefixing it followed by "_"; None for a recipe built in code under another name."""
    keys = [k for k in RECIPES if name == k or name.startswith(k + "_")]
    return RECIPES[max(keys, key=len)] if keys else None


def result_path(out_dir: Path, model_name: str, recipe: Recipe, smoke: bool) -> Path:
    """results/chanrg_repro/{model}__{recipe}__s{seed}.json (smoke runs go to results/chanrg_repro_smoke).

    A recipe whose precision is not its base recipe's (`base_recipe`; fp32 for a recipe built in code) always
    carries `_{precision}` in its name (added here if `with_overrides` did not), so two precisions of one recipe
    never share a file. chanrg_author runs in bf16, its own precision, so its file is `..._chanrg_author__s1016`.
    """
    name = recipe.name
    base = base_recipe(name)
    expected = base.precision if base is not None else DEFAULT_PRECISION
    if recipe.precision != expected and not name.endswith(f"_{recipe.precision}"):
        name = f"{name}_{recipe.precision}"
    return out_dir / f"{model_name}__{name}__s{recipe.seed}{'__smoke' if smoke else ''}.json"


@dataclass(frozen=True)
class Limits:
    """Subsets for smoke runs: first n records (after the length filter) of each split, and epochs/steps."""

    n_train: int | None = None
    n_val: int | None = None
    n_eval: int | None = None
    max_length: int | None = None  # extra length cap on every split (smoke only, to fit a 6 GB budget)
    max_steps: int | None = None


SMOKE_LIMITS = Limits(n_train=192, n_val=48, n_eval=24, max_length=160, max_steps=None)
SMOKE_MAX_AREA = 2 * 160 ** 2  # fits RiNALMo-mega + U-Net training under a 5.5 GiB cap on the shared 4090


def prepare_data(splits: dict[str, list[Record]], recipe: Recipe, limits: Limits) -> tuple[dict, dict]:
    """Train (L <= max_train_length; longer ones dropped or cropped per `recipe.train_long`), Validation
    (L <= max_val_length) and the four eval splits (L <= max_eval_length; None = every row), with the counts of
    every filter step."""
    stats: dict[str, dict] = {}
    data: dict[str, list[Record]] = {}
    for name in ("Train", "Validation", *EVAL_SPLITS):
        if name == "Train":
            cap, crop = recipe.max_train_length, recipe.train_long == "crop"
        elif name == "Validation":
            cap, crop = recipe.max_val_length, False
        else:
            cap, crop = recipe.max_eval_length, False
        records, st = select_records(splits[name], cap, crop=crop)
        if limits.max_length is not None:
            records = [r for r in records if len(r.seq) <= limits.max_length]
        n = limits.n_train if name == "Train" else limits.n_val if name == "Validation" else limits.n_eval
        if n is not None:
            records = records[:n]
        st["n_used"] = len(records)
        data[name], stats[name] = records, st
    return data, stats


def train_lengths_of(records: Sequence[Record], recipe: Recipe) -> list[int]:
    """Training lengths after the recipe's crop (a dropping recipe has no sequence above its cap)."""
    return [min(len(r.seq), recipe.max_train_length or len(r.seq)) for r in records]


def run_reproduction(model_name: str, recipe: Recipe, *, snapshot: Path, out_dir: Path, smoke: bool = False,
                     limits: Limits = Limits(), max_area: int | None = None,
                     eval_max_area: int | None = EVAL_MAX_AREA, device: torch.device | None = None,
                     full_metrics: bool = False,
                     gradient_checkpoint: bool = False, backbone: str | None = None, tokenizer=None,
                     use_pretrained: bool = True, fast: bool = False, fused_adamw: bool = False) -> Path:
    """Train `model_name` with `recipe` (batch size per backbone, `for_model`) on CHANRG Train, select on
    Validation loss, score Test/GenA/GenC/GenF (full length for chanrg_author, sequences the model cannot run
    excluded and logged).

    max_area: None (default) trains each optimizer batch in one forward; a value splits batches into micro-batches
    (`train_step`). eval_max_area: evaluation grouping (`evaluate`). Writes one JSON (atomic; skipped if it exists)
    and returns its path. `backbone` / `tokenizer` override the HF repo and its tokenizer (tests use a tiny local
    config). fast: training steps and the per-epoch Validation pass take the fast path (pre-tokenised records,
    dense U-Net head, no per-step host sync; same maths up to float rounding, and on CUDA the correct gradient
    where the default path's is wrong, `train_step`); the final scoring always takes the default path (its
    forward is exact), so its out-of-memory exclusions are the default path's. fused_adamw: torch's fused AdamW
    kernel (`make_optimizer`).
    """
    recipe = for_model(recipe, model_name)
    path = result_path(out_dir, model_name, recipe, smoke)
    if path.exists():
        print(f"skip (exists): {path}")
        return path
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = read_git_commit()
    seed_everything(recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True  # runner default allow_tf32=True
    torch.backends.cudnn.allow_tf32 = True
    t_start = time.time()

    data, data_stats = prepare_data(load_chanrg(snapshot), recipe, limits)
    if tokenizer is None:
        tokenizer = load_tokenizer(backbone or MODEL_REPOS[model_name])
    model = build_recipe_model(backbone or MODEL_REPOS[model_name], recipe, use_pretrained=use_pretrained,
                               gradient_checkpoint=gradient_checkpoint).to(device)
    max_length = model_max_length(model)
    cache, val_forward = None, None
    if fast:
        check_fast_path(model, tokenizer)
        cache, val_forward = EncodeCache(tokenizer, recipe.max_train_length, model.heads[TASK]), contact_logits_fast
    n_params = {"total": sum(p.numel() for p in model.parameters()),
                "head": sum(p.numel() for p in model.heads.parameters())}
    train = data["Train"]
    train_lengths = train_lengths_of(train, recipe)
    steps_per_epoch = train_steps_per_epoch(len(train), recipe.batch_size)
    if steps_per_epoch == 0:
        raise ValueError(f"{len(train)} training sequences is less than one batch of {recipe.batch_size} "
                         "(the runner drops the last short batch, so nothing would train)")
    if limits.max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, limits.max_steps)
    optimizer = make_optimizer(model, recipe, fused=fused_adamw)
    scheduler = make_scheduler(optimizer, recipe.epochs * steps_per_epoch, recipe)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history, best = [], {"val_loss": float("inf"), "epoch": -1, "state": None}
    rng = np.random.default_rng(recipe.seed)
    for epoch in range(recipe.epochs):
        t0 = time.time()
        stats = train_epoch(model, train, train_lengths, tokenizer, optimizer, scheduler, rng, recipe, max_area,
                            device, limits.max_steps, cache)
        t_train = time.time() - t0
        val_loss, val_rows, val_excl = evaluate(model, data["Validation"], tokenizer, eval_max_area, device,
                                                recipe.precision, score_val, forward=val_forward,
                                                max_length=max_length)
        val_f1 = mean_defined(r["f1_author"] for r in val_rows)
        history.append({"epoch": epoch, **stats, "val_loss": val_loss, "val_f1_author": val_f1,
                        "val_f1": mean_defined(r["f1"] for r in val_rows),
                        "val_excluded": val_excl["n_excluded_oom"] + val_excl["n_excluded_too_long"],
                        "train_seconds": t_train, "val_seconds": time.time() - t0 - t_train,
                        "lr_end": optimizer.param_groups[0]["lr"]})
        print(f"epoch {epoch}: train_loss {stats['train_loss']:.5f} val_loss {val_loss:.5f} "
              f"val_f1_author {val_f1} ({time.time() - t0:.0f} s)", flush=True)
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}

    if best["state"] is not None:  # None only if every validation loss was NaN: keep the last state
        model.load_state_dict(best["state"])
    peak_train_gb = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None
    del optimizer, scheduler, best["state"]  # free the AdamW states before full-length evaluation
    model.zero_grad(set_to_none=True)
    release_memory(device)
    t_eval = time.time()
    suites = full_metric_suites(EVAL_SPLITS) if full_metrics else None
    score = make_score_test(suites)
    per_split, summaries, losses, exclusions = {}, {}, {}, {}
    for split in ("Validation", *EVAL_SPLITS):
        losses[split], rows, exclusions[split] = evaluate(
            model, data[split], tokenizer, eval_max_area, device, recipe.precision,
            make_score_test(None) if split == "Validation" else score, max_length=max_length)
        per_split[split], summaries[split] = rows, summarize(rows, exclusions[split])
        sm = summaries[split]
        print(f"{split}: scored {sm['n']} (no reference {sm['n_no_reference']}, excluded OOM "
              f"{sm['n_excluded_oom']}, too long {sm['n_excluded_too_long']}) F1 author {sm['f1_author']} "
              f"(MultiMolecule raw {sm['f1']}, ours {sm['f1_ours']})", flush=True)
    by_f1 = max(range(len(history)), key=lambda e: history[e]["val_f1_author"] or -1.0)
    payload = {
        "kind": "chanrg_reproduction", "model": model_name, "backbone_repo": backbone or MODEL_REPOS[model_name],
        "recipe": asdict(recipe), "smoke": smoke, "limits": asdict(limits), "max_area": max_area,
        "eval_max_area": eval_max_area, "model_max_length": max_length,
        "head": head_config(recipe.head_type, recipe.unet_layers, recipe.head_dropout),
        "gradient_checkpoint": gradient_checkpoint, "fast": fast, "fused_adamw": fused_adamw,
        "chanrg_revision": CHANRG_REVISION, "data": data_stats,
        "git_commit": commit, **environment(device), "params": n_params,
        "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None,
        "peak_train_mem_gb": peak_train_gb,
        "seconds": {"total": time.time() - t_start, "final_eval": time.time() - t_eval},
        "history": history, "best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
        "best_epoch_by_val_f1_author": by_f1, "loss": losses, "splits": summaries, "excluded": exclusions,
        "ood_mean": {"f1_author": ood_mean(summaries), "f1": ood_mean(summaries, "f1"),
                     "f1_ours": ood_mean(summaries, "f1_ours")},
        "published_f1": PUBLISHED_F1.get(model_name),
        "full_metrics": {s: suite_averages(m) for s, m in suites.items()} if suites else None,
        "per_sequence": per_split,
    }
    write_json_atomic(path, payload)
    print(f"wrote {path}")
    return path


def trial_path(out_dir: Path, model_name: str, recipe: Recipe, steps: int, gradient_checkpoint: bool,
               max_area: int | None, fast: bool = False, fused_adamw: bool = False) -> Path:
    """{out_dir}/trial__{model}__{recipe}[__gc][__ma{max_area}][__fast][__fused]__{steps}steps.json"""
    gc = "__gc" if gradient_checkpoint else ""
    ma = f"__ma{max_area}" if max_area is not None else ""
    tags = ("__fast" if fast else "") + ("__fused" if fused_adamw else "")
    return out_dir / f"trial__{model_name}__{recipe.name}{gc}{ma}{tags}__{steps}steps.json"


def run_trial(model_name: str, recipe: Recipe, steps: int, *, snapshot: Path, out_dir: Path,
              max_area: int | None = None, device: torch.device | None = None, gradient_checkpoint: bool = False,
              backbone: str | None = None, tokenizer=None, use_pretrained: bool = True,
              fast: bool = False, fused_adamw: bool = False) -> Path:
    """Memory / speed trial: `steps` real optimizer steps of `recipe` (batch size per backbone, `for_model`) on
    CHANRG Train, then stop (no validation, no scoring, no run file). The first step takes the `batch_size`
    longest training sequences the recipe keeps (chanrg_author, RiNALMo-mega: the 4 longest of <= 1,000 nt), the
    worst case for memory; the rest are ordinary shuffled batches. An out-of-memory step is recorded and ends the
    trial (`fits` false). Writes `trial_path(...)` with per-step seconds, allocated and reserved peaks, and the
    device's total memory. fast: the fast training step (`train_step` with an EncodeCache); fused_adamw: torch's
    fused AdamW (`make_optimizer`)."""
    recipe = for_model(recipe, model_name)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(recipe.seed)
    data, data_stats = prepare_data(load_chanrg(snapshot), recipe, Limits())
    train = data["Train"]
    lengths = train_lengths_of(train, recipe)
    if tokenizer is None:
        tokenizer = load_tokenizer(backbone or MODEL_REPOS[model_name])
    model = build_recipe_model(backbone or MODEL_REPOS[model_name], recipe, use_pretrained=use_pretrained,
                               gradient_checkpoint=gradient_checkpoint).to(device)
    cache = None
    if fast:
        check_fast_path(model, tokenizer)
        cache = EncodeCache(tokenizer, recipe.max_train_length, model.heads[TASK])
    optimizer = make_optimizer(model, recipe, fused=fused_adamw)
    scheduler = make_scheduler(optimizer, recipe.epochs * train_steps_per_epoch(len(train), recipe.batch_size),
                               recipe)
    longest = np.argsort([-n for n in lengths], kind="stable")[:recipe.batch_size]
    batches = [longest] + optimizer_batches(len(train), recipe.batch_size, np.random.default_rng(recipe.seed))
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    rows, fits = [], True
    for step, batch in enumerate(batches[:steps]):
        t0 = time.time()
        try:
            loss, micro = train_step(model, batch, train, lengths, tokenizer, optimizer, scheduler, recipe,
                                     max_area, device, cache)
            loss = float(loss)
            oom = False
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            optimizer.zero_grad(set_to_none=True)
            loss, micro, fits = None, None, False
        if cuda:
            torch.cuda.synchronize(device)
        rows.append({"step": step, "seconds": time.time() - t0, "loss": loss, "micro_batches": micro, "oom": oom,
                     "lengths": sorted((int(lengths[i]) for i in batch), reverse=True),
                     "peak_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30 if cuda else None,
                     "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 2 ** 30 if cuda else None})
        print(f"trial step {step}: {rows[-1]['seconds']:.2f} s, lengths {rows[-1]['lengths'][:4]}, "
              f"peak {rows[-1]['peak_gb']} GiB (reserved {rows[-1]['peak_reserved_gb']}){' OOM' if oom else ''}",
              flush=True)
        if oom:
            break
    path = trial_path(out_dir, model_name, recipe, steps, gradient_checkpoint, max_area, fast, fused_adamw)
    ok = [r["seconds"] for r in rows if not r["oom"]]
    payload = {"kind": "chanrg_trial", "model": model_name, "recipe": asdict(recipe), "max_area": max_area,
               "gradient_checkpoint": gradient_checkpoint, "fast": fast, "fused_adamw": fused_adamw,
               **environment(device), "git_commit": read_git_commit(),
               "data": {"Train": data_stats["Train"]}, "fits": fits, "steps": rows,
               "median_seconds_per_step": float(np.median(ok)) if ok else None,
               "peak_gb": max((r["peak_gb"] or 0.0) for r in rows) if cuda else None,
               "peak_reserved_gb": max((r["peak_reserved_gb"] or 0.0) for r in rows) if cuda else None,
               "device_total_gb": torch.cuda.get_device_properties(device).total_memory / 2 ** 30 if cuda else None}
    write_json_atomic(path, payload)
    print(f"wrote {path}")
    return path


# ---------------------------------------------------------------------------------------- released models


def released_forward(model, ids) -> list[torch.Tensor]:
    """(L, L) logits of a released `XxxForSecondaryStructurePrediction` checkpoint, one sequence per call.

    Uses the model's own `postprocess` (its canonical-pair and sharp-loop constraints, then sigmoid) when it has
    one, and converts the probabilities back to logits so that one scoring path serves both modes.
    """
    out = []
    for seq_ids in ids.unbind():
        x = seq_ids[None].long()
        outputs = model(input_ids=x, attention_mask=torch.ones_like(x))
        if hasattr(model, "postprocess"):
            prob = model.postprocess(outputs, input_ids=x)
        else:
            prob = outputs["logits"].sigmoid()
        n = len(seq_ids) - 2
        if prob.numel() != n * n:
            raise ValueError(f"released model returned {tuple(prob.shape)} for {n} nt")
        out.append(torch.logit(prob.float().reshape(n, n).clamp(1e-7, 1 - 1e-7)))
    return out


def run_released(repo: str, *, snapshot: Path, out_dir: Path, smoke: bool = False, limits: Limits = Limits(),
                 device: torch.device | None = None, overlap: dict | None = None) -> Path:
    """Inference only: score a released fine-tuned secondary-structure checkpoint on Test/GenA/GenC/GenF."""
    name = repo.replace("/", "--")
    path = out_dir / f"released__{name}{'__smoke' if smoke else ''}.json"
    if path.exists():
        print(f"skip (exists): {path}")
        return path
    from multimolecule import AutoModelForRnaSecondaryStructurePrediction

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    recipe = RECIPES[DEFAULT_RECIPE]  # full-length evaluation splits
    data, data_stats = prepare_data(load_chanrg(snapshot), recipe, replace(limits, n_train=0, n_val=0))
    tokenizer = load_tokenizer(repo)
    model = AutoModelForRnaSecondaryStructurePrediction.from_pretrained(repo).to(device).eval()
    max_length = model_max_length(model)
    summaries, per_split, exclusions = {}, {}, {}
    score = make_score_test(None)
    for split in EVAL_SPLITS:
        _, rows, exclusions[split] = evaluate(model, data[split], tokenizer, 1, device, "fp32", score,
                                              forward=released_forward, max_length=max_length)
        per_split[split], summaries[split] = rows, summarize(rows, exclusions[split])
        print(f"{split}: scored {len(rows)} F1 author {summaries[split]['f1_author']} "
              f"(ours {summaries[split]['f1_ours']})", flush=True)
    payload = {"kind": "chanrg_released_checkpoint", "repo": repo, "smoke": smoke, "limits": asdict(limits),
               "chanrg_revision": CHANRG_REVISION, "data": {s: data_stats[s] for s in EVAL_SPLITS},
               "model_max_length": max_length, "git_commit": read_git_commit(), **environment(device),
               "seconds": time.time() - t_start, "splits": summaries, "excluded": exclusions,
               "ood_mean": {"f1_author": ood_mean(summaries), "f1": ood_mean(summaries, "f1"),
                            "f1_ours": ood_mean(summaries, "f1_ours")},
               "training_data_overlap": overlap, "per_sequence": per_split}
    write_json_atomic(path, payload)
    print(f"wrote {path}")
    return path


def normalise(seq: str) -> str:
    """Upper case, T -> U (the comparison key for exact-sequence overlap)."""
    return seq.upper().replace("T", "U")


def exact_overlap(splits: dict[str, list[Record]], reference: Iterable[str]) -> dict:
    """Per CHANRG split: how many sequences (and families) occur verbatim in `reference` sequences."""
    ref = {normalise(s) for s in reference}
    out = {}
    for name, records in splits.items():
        hits = [r for r in records if normalise(r.seq) in ref]
        out[name] = {"n": len(records), "n_exact_in_reference": len(hits),
                     "fraction": len(hits) / len(records) if records else None,
                     "families_hit": sorted({r.family for r in hits})}
    return out


def bprna_reference(data_dir: Path) -> tuple[list[str], dict]:
    """bpRNA-spot TR0 + VL0 sequences from the pilot's prepared data (rna/data/{train,val}.jsonl), and how many
    TR0 entries came from Rfam (ids bpRNA_RFAM_*)."""
    seqs, n_rfam = [], 0
    for name in ("train", "val"):
        with open(data_dir / f"{name}.jsonl") as fh:
            for line in fh:
                row = json.loads(line)
                seqs.append(row["seq"])
                n_rfam += name == "train" and row["id"].startswith("bpRNA_RFAM")
    return seqs, {"n_reference": len(seqs), "n_train_from_rfam": n_rfam}


# ------------------------------------------------------------------------------------------------ timing


TIMING_CELLS = ((32, 1), (32, 32), (64, 1), (64, 16), (96, 1), (96, 7), (128, 1), (128, 4), (192, 1), (192, 2),
                (256, 1))


def fit_micro_batch_cost(cells: Sequence[tuple[int, int]], seconds: Sequence[float]) -> tuple[float, float, float]:
    """Least-squares (alpha, beta, gamma) of seconds ~ alpha + beta n + gamma sum(L^2) for micro-batches of n
    sequences of length L (sum(L^2) = n L^2). alpha: per-call overhead; beta: per-sequence overhead (DanLing's
    NestedTensor runs convolutions element by element); gamma: pair-map work."""
    n = np.array([c[1] for c in cells], dtype=np.float64)
    area = np.array([c[1] * c[0] ** 2 for c in cells], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(np.stack([np.ones_like(n), n, area], axis=1), np.asarray(seconds), rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def micro_batch_seconds(coef: tuple[float, float, float], group_lengths: Sequence[int]) -> float:
    """Fitted cost of one micro-batch."""
    return coef[0] + coef[1] * len(group_lengths) + coef[2] * float(sum(L * L for L in group_lengths))


def simulate_seconds(coef, lengths: Sequence[int], max_area: int | None, batch_size: int | None = None,
                     opt_step_s: float = 0.0, seed: int = 0) -> float:
    """Seconds for one pass over `lengths`, grouped exactly as the run groups them: shuffled optimizer batches
    of `batch_size` split by `micro_batches` (training), or one length-sorted pass (evaluation, batch_size None)."""
    if batch_size is None:
        batches = [np.arange(len(lengths))]
    else:
        batches = optimizer_batches(len(lengths), batch_size, np.random.default_rng(seed))
    total = 0.0
    for batch in batches:
        for group in micro_batches(batch, lengths, max_area):
            total += micro_batch_seconds(coef, [lengths[i] for i in group])
        total += opt_step_s if batch_size is not None else 0.0
    return total


def estimate_gpu_hours(train_coef, eval_coef, opt_step_s: float, train_lengths: Sequence[int],
                       val_lengths: Sequence[int], eval_lengths: Sequence[int], epochs: int, batch_size: int,
                       max_area: int | None, eval_max_area: int | None = None) -> dict:
    """GPU-hours of one run: epochs x (train pass + optimizer steps + val pass) + one final scoring pass
    (Validation + the four eval splits). max_area: training micro-batch budget (None: one forward per batch);
    eval_max_area: evaluation grouping (None: the same as max_area)."""
    eval_area = eval_max_area if eval_max_area is not None else max_area
    epoch_s = simulate_seconds(train_coef, train_lengths, max_area, batch_size, opt_step_s)
    val_s = simulate_seconds(eval_coef, val_lengths, eval_area)
    final_s = simulate_seconds(eval_coef, eval_lengths, eval_area) + val_s
    return {"epoch_train_s": epoch_s, "val_pass_s": val_s, "final_eval_s": final_s,
            "total_h": (epochs * (epoch_s + val_s) + final_s) / 3600}


def time_micro_batches(model, tokenizer, cells: Sequence[tuple[int, int]], device: torch.device, precision: str,
                       reps: int = 3) -> list[dict]:
    """Median seconds of forward+backward (train) and of a no-grad forward (eval) for micro-batches of n random
    sequences of length L, and the peak memory of each cell. The first repetition is warm-up."""
    rng = np.random.default_rng(0)

    def fake(length: int, n: int) -> list[Record]:
        half = length // 4
        ss = "(" * half + "." * (length - 2 * half) + ")" * half
        return [Record(f"t{k}", "".join(rng.choice(list("ACGU"), length)), ss, "", "", "timing") for k in range(n)]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    rows = []
    for length, n in cells:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        train_s, eval_s = [], []
        for rep in range(reps + 1):
            ids, labels, _ = encode(fake(length, n), tokenizer, None, device)
            model.train()
            sync()
            t0 = time.perf_counter()
            with autocast(device, precision):
                logits = contact_logits(model, ids)
            (bce_sum(logits, labels.unbind()) / (n * length ** 2)).backward()
            sync()
            t1 = time.perf_counter()
            model.zero_grad(set_to_none=True)
            del logits
            model.eval()
            with torch.inference_mode(), autocast(device, precision):
                contact_logits(model, ids)
            sync()
            t2 = time.perf_counter()
            if rep:
                train_s.append(t1 - t0)
                eval_s.append(t2 - t1)
        rows.append({"length": length, "n": n, "train_s": float(np.median(train_s)),
                     "eval_s": float(np.median(eval_s)),
                     "peak_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None})
    return rows


def time_optimizer_step(model, reps: int = 3) -> float:
    """Median seconds of one AdamW step over every parameter (states allocated in a warm-up step)."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-12)
    for p in params:
        p.grad = torch.zeros_like(p)
    times = []
    for rep in range(reps + 1):
        if params[0].is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.step()
        if params[0].is_cuda:
            torch.cuda.synchronize()
        if rep:
            times.append(time.perf_counter() - t0)
    model.zero_grad(set_to_none=True)
    return float(np.median(times))


def run_timing(model_name: str, *, snapshot: Path, out_dir: Path, cells: Sequence[tuple[int, int]] = TIMING_CELLS,
               device: torch.device | None = None, precision: str = "bf16",
               max_areas: Sequence[int | None] = (None, 2 * 160 ** 2, 512 ** 2, 1024 ** 2)) -> Path:
    """Time real micro-batches (with the default recipe's head), fit the micro-batch cost model and peak memory,
    and estimate the GPU-hours of a full run on the real CHANRG length distribution for every recipe (at its
    batch size for this backbone) and several training micro-batch budgets (None: one forward per batch;
    evaluation always groups under EVAL_MAX_AREA). Writes {out_dir}/timing__{model}__{precision}.json."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = out_dir / f"timing__{model_name}__{precision}.json"
    tokenizer = load_tokenizer(MODEL_REPOS[model_name])
    model = build_recipe_model(MODEL_REPOS[model_name], RECIPES[DEFAULT_RECIPE]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rows = time_micro_batches(model, tokenizer, cells, device, precision)
    opt_step_s = time_optimizer_step(model)
    cells_used = [(r["length"], r["n"]) for r in rows]
    train_coef = fit_micro_batch_cost(cells_used, [r["train_s"] for r in rows])
    eval_coef = fit_micro_batch_cost(cells_used, [r["eval_s"] for r in rows])
    memory = None
    if device.type == "cuda":
        area = np.array([r["n"] * r["length"] ** 2 for r in rows], dtype=np.float64)
        peak = np.array([r["peak_gb"] for r in rows])
        slope, intercept = np.polyfit(area, peak, 1)
        adam_gb = 8 * n_params / 2 ** 30  # two fp32 AdamW moments, not allocated while timing
        memory = {"peak_gb_fit": {"intercept": float(intercept), "per_nt2": float(slope)}, "adam_states_gb": adam_gb,
                  "predicted_train_peak_gb": {str(a): float(intercept + slope * a + adam_gb)
                                              for a in max_areas if a is not None}}
    splits = load_chanrg(snapshot)
    estimates = {}
    for name, recipe in RECIPES.items():
        recipe = for_model(recipe, model_name)
        data, _ = prepare_data(splits, recipe, Limits())
        lengths = (train_lengths_of(data["Train"], recipe), [len(r.seq) for r in data["Validation"]],
                   [len(r.seq) for s in EVAL_SPLITS for r in data[s]])
        estimates[name] = {str(a): estimate_gpu_hours(train_coef, eval_coef, opt_step_s, *lengths, recipe.epochs,
                                                      recipe.batch_size, a, EVAL_MAX_AREA) for a in max_areas}
    payload = {"kind": "chanrg_timing", "model": model_name, "precision": precision, **environment(device),
               "git_commit": read_git_commit(), "n_params": n_params, "cells": rows, "opt_step_s": opt_step_s,
               "train_coef_alpha_beta_gamma": train_coef, "eval_coef_alpha_beta_gamma": eval_coef,
               "memory": memory, "estimates_by_max_area": estimates,
               "note": "Timed while the GPU was shared with a running job; sum(L^2) beyond the timed cells is "
                       "extrapolated linearly."}
    write_json_atomic(path, payload)
    print(json.dumps({k: payload[k] for k in ("cells", "opt_step_s", "train_coef_alpha_beta_gamma",
                                              "eval_coef_alpha_beta_gamma", "memory", "estimates_by_max_area")},
                     indent=1))
    return path


# --------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="rinalmo-mega", choices=sorted(MODEL_REPOS))
    p.add_argument("--recipe", default=DEFAULT_RECIPE, choices=sorted(RECIPES),
                   help=f"training recipe (default {DEFAULT_RECIPE}, the CHANRG author's; runner_default and "
                        "runner_readme are superseded inferences kept for the record)")
    p.add_argument("--precision", choices=("fp32", "bf16"),
                   help="override the recipe's precision (chanrg_author: bf16); a different one renames the recipe "
                        "<recipe>_<precision>")
    p.add_argument("--max-train-length", type=int,
                   help="training length cap instead of the recipe's (chanrg_author: 1,000 nt, longer dropped); the "
                        "recipe is renamed <recipe>_max<N> (or _crop<N> for a cropping recipe)")
    p.add_argument("--smoke", action="store_true", help="tiny run on short sequences, written to chanrg_repro_smoke")
    p.add_argument("--max-area", type=int, default=None,
                   help="split each training batch into micro-batches of at most this sum of L_max^2 (gradient "
                        "accumulation, same loss and gradient); default: no split, one forward per batch")
    p.add_argument("--eval-max-area", type=int, default=EVAL_MAX_AREA,
                   help="evaluation grouping, sum of L_max^2 per forward (longer sequences run alone)")
    p.add_argument("--full-metrics", action="store_true", help="also run the whole MultiMolecule metric suite")
    p.add_argument("--gradient-checkpoint", action="store_true", help="backbone activation checkpointing")
    p.add_argument("--fast", action="store_true",
                   help="fast training and validation passes: pre-tokenised records, the U-Net head run densely on "
                        "masked padded maps instead of DanLing's per-element NestedTensor path, no per-step host "
                        "sync. Same maths up to float rounding (and the correct CUDA gradient for mixed-length "
                        "micro-batches, which DanLing 0.4.11 gets wrong); does not rename the recipe (recorded as "
                        "`fast`)")
    p.add_argument("--fused-adamw", action="store_true",
                   help="torch's fused AdamW kernel instead of the multi-tensor one (same update, other float "
                        "rounding; not part of --fast; recorded as `fused_adamw`)")
    p.add_argument("--gpu-mem-cap", type=float, help="cap this process's GPU memory (GiB)")
    p.add_argument("--n-train", type=int, help="with --smoke: number of training sequences (default 192)")
    p.add_argument("--n-eval", type=int, help="with --smoke: sequences per Validation/eval split (default 48/24)")
    p.add_argument("--chanrg-dir", type=Path, help="CHANRG snapshot dir (default: from HF_HOME)")
    p.add_argument("--out", type=Path, help="output directory")
    p.add_argument("--released", help="score a released checkpoint (HF repo id), no training")
    p.add_argument("--timing", action="store_true", help="time steps and estimate GPU-hours")
    p.add_argument("--trial-steps", type=int,
                   help="memory trial: this many real optimizer steps of the recipe at the backbone's batch size, "
                        "the batch of the longest kept training sequences first, then stop; writes trial__*.json "
                        "(peaks, s/step, OOM), never a run file")
    p.add_argument("--overlap", action="store_true", help="exact overlap of CHANRG splits with bpRNA-spot TR0+VL0")
    p.add_argument("--bprna-data", type=Path, default=RNA_ROOT / "data", help="pilot data dir with train/val.jsonl")
    args = p.parse_args(argv)

    snapshot = args.chanrg_dir or chanrg_snapshot()
    out_dir = args.out or (SMOKE_OUT if args.smoke else DEFAULT_OUT)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    if args.gpu_mem_cap and device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_cap / total), device)
    limits = SMOKE_LIMITS if args.smoke else Limits()
    if args.smoke and args.n_train:
        limits = replace(limits, n_train=args.n_train)
    if args.smoke and args.n_eval:
        limits = replace(limits, n_val=args.n_eval, n_eval=args.n_eval)

    if args.overlap or args.released:
        overlap = None
        if (args.bprna_data / "train.jsonl").exists():
            ref, ref_stats = bprna_reference(args.bprna_data)
            splits = load_chanrg(snapshot)
            overlap = {"reference": "bpRNA-spot TR0+VL0 (rna/data)", **ref_stats,
                       "splits": exact_overlap({s: splits[s] for s in ("Train", "Validation", *EVAL_SPLITS)}, ref)}
            if args.overlap:
                write_json_atomic(out_dir / "overlap__bprna_spot.json", overlap)
                print(json.dumps({s: {k: v for k, v in d.items() if k != "families_hit"}
                                  for s, d in overlap["splits"].items()}, indent=1))
        if args.released:
            run_released(args.released, snapshot=snapshot, out_dir=out_dir, smoke=args.smoke, limits=limits,
                         device=device, overlap=overlap)
        return
    if args.timing:
        run_timing(args.model, snapshot=snapshot, out_dir=out_dir, device=device,
                   precision=args.precision or RECIPES[DEFAULT_RECIPE].precision)
        return
    recipe = with_overrides(RECIPES[args.recipe], args.precision, args.max_train_length)
    if args.trial_steps:
        run_trial(args.model, recipe, args.trial_steps, snapshot=snapshot, out_dir=out_dir, max_area=args.max_area,
                  device=device, gradient_checkpoint=args.gradient_checkpoint, fast=args.fast,
                  fused_adamw=args.fused_adamw)
        return
    if args.smoke:
        recipe = replace(recipe, epochs=1)
    max_area = args.max_area
    if args.smoke:
        max_area = SMOKE_MAX_AREA if max_area is None else min(max_area, SMOKE_MAX_AREA)
    run_reproduction(args.model, recipe, snapshot=snapshot, out_dir=out_dir, smoke=args.smoke, limits=limits,
                     max_area=max_area, eval_max_area=args.eval_max_area, device=device,
                     full_metrics=args.full_metrics, gradient_checkpoint=args.gradient_checkpoint, fast=args.fast,
                     fused_adamw=args.fused_adamw)


if __name__ == "__main__":
    main()
