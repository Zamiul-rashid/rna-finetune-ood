"""One training run of one arm (SPEC_pilot.md, "Training recipe" and "Outputs").

`run_one` trains a feature extractor (rnaft.models) plus the shared 2D head (rnaft.head) on the train split,
selects the epoch and the decoding threshold on val only, then scores the test splits (test_id and the
dataset's OOD splits) once with that state, and writes one JSON result file atomically. An existing result
file is never recomputed.

Datasets (rnaft.data): `bprna` (default; the pilot, eval splits val, test_id, test_ood) and `chanrg` (eval
splits val, test_id, test_genA, test_genC, test_genF). The recipe is the same for both. For a non-default
dataset the config also records `dataset`, `eval_splits`, `ood_splits`, `train_subsample` and
`train_subsample_seed`; bpRNA run files keep exactly the pilot's keys. An existing result file of another
dataset (config.dataset; absent means bpRNA) is an error, never a skip. `train_subsample` (CHANRG only) trains
on a fixed family-stratified subsample of the cleaned train split (rnaft.data.family_stratified_subsample,
seed rnaft.data.SUBSAMPLE_SEED, the same for every arm and seed) and adds `__tr{N}` to the file name.

Recipe:
- AdamW (weight decay 0.01 on every trainable tensor), linear warmup over the first 5% of the scheduled steps,
  then cosine decay to zero at the last scheduled step (max_epochs x batches per epoch); early stopping
  truncates the schedule.
- bf16 autocast on CUDA, gradient-norm clipping at 1.0.
- Learning rates: head-only arms (onehot, frozen_last, frozen_mix) train everything (head, one-hot embedding,
  scalar mix) at `lr`; lora, full and random_init train the head at 1e-3 and the adapters / backbone at `lr`.
  The LoRA rank arms lora_r4 and lora_r64 (rank sensitivity) are `lora` at another rank (alpha = 2 x rank,
  rnaft.models.lora_hparams): same recipe, and `config.lora` records their r, alpha and dropout.
- Batches: sequences sorted by length (random order within a length) and packed greedily while
  n_seqs x max_len <= token_budget; batch order is shuffled every epoch. The pair maps cost L^2, so the
  budget is set by L = 512: at a fixed budget the per-batch cost (n x L^2) grows with L.
- Loss: BCE with logits over the valid upper triangle (i < j, j - i >= 4, inside the sequence), pos_weight
  300, averaged over all such entries of the batch.
- Every epoch: val F1 (mean of per-sequence F1) at each threshold of THRESHOLDS with the row/column-max decode;
  the epoch score is the best of these, so model selection and the threshold follow one rule. The
  best-scoring state is kept in memory (trainable tensors only), and its best threshold is the one applied
  unchanged to both test sets.
- Thresholds are calibrated probabilities (SPEC_pilot.md, "Deviations"): with pos_weight w the raw
  sigmoid(logit) is shifted towards 1 (the val-best raw threshold is about 0.99, beyond the spec's 0.1 .. 0.9
  grid), so the grid 0.05, 0.10, .., 0.95 applies to p_cal = sigmoid(logit - ln w). The result file stores
  the chosen calibrated threshold, its raw equivalent, the val F1 at every grid value and whether the choice
  sits at an edge of the grid.
- max 30 epochs and patience 5, except random_init: max 60 epochs and patience 8.
- The git commit (rna/.git_commit, written by launch_pilot.sh) is read when the run starts, so a later sync
  cannot relabel a run that is already training.

LP-FT (`lp_ft`, Kumar et al., ICLR 2022; design in docs/chanrg_runplan.md and `run_lp_ft`): stage 1 is the
frozen_last recipe with the head at LP_FT_HEAD_LR and its own early stopping; stage 2 starts from stage 1's
best-val head, unfreezes the backbone and trains everything as `full` does (backbone at `lr`, head at HEAD_LR,
a fresh optimizer and schedule, full's epoch limits). The kept state is the best val state of stage 2.

Result file `{model}__{arm}__lr{lr:g}__s{seed}[__tr{N}].json` (model `none` for onehot), top-level keys:
    name, config{model, arm, lr, head_lr, seed, max_epochs, patience, token_budget, subset, pos_weight, ...},
    git_commit, host, gpu_name, peak_mem_gb, peak_mem_reserved_gb, torch_version,
    params{trainable, total}, wall_time_s, n_train, steps_per_epoch,
    curves[{epoch, train_loss, val_f1, val_threshold, val_f1_by_threshold, seconds}],
    best_epoch, epochs_run, threshold (calibrated), threshold_raw, threshold_at_edge, val_f1_by_threshold,
    candidates_file,
    results{each eval split: {n, f1, f1_shift, ids, per_seq_f1, per_seq_f1_shift}}
curves[].val_f1_by_threshold and val_f1_by_threshold are keyed by the calibrated threshold as `f"{t:g}"`.
lp_ft files have the same keys plus `config.lp_ft` (both stages' LRs and epoch limits), `stage_boundary`
(the number of stage-1 epochs: curves[:stage_boundary] are stage 1) and `stage1{best_epoch, val_f1, threshold,
val_f1_by_threshold, epochs_run, params{trainable, total}}`; every curve entry carries `stage` (1 or 2), epochs
are numbered on across the stages, and best_epoch, threshold, params and max_epochs / patience are stage 2's.
The LR screen should select on results.val.f1 (the val F1 of the kept state at its chosen threshold).

Checkpoint `{run_name}.ckpt.safetensors` (rnaft.checkpoint; next to the JSON, written atomically before it, so
the skip rule is unchanged): the tensors needed to rebuild the kept state (backbone + head for full, lp_ft and
random_init, with lp_ft's stage-1 head too; adapters + head for lora; head (+ mix) for the frozen arms), for the
arms selected by `checkpoint_arms` (`auto`: every arm on CHANRG, none on bpRNA, so the pilot's files are
unchanged). A run that saved one has the extra top-level key `checkpoint{file, dtype, bytes, sha256, contents,
n_tensors}`; `rnaft.checkpoint.load_checkpoint(run_json)` rebuilds the model.

Candidate sidecar `{run_name}.cand.npz` (next to the JSON, written atomically before it): for the kept state
and each eval split, every sequence's mutual row/column-max candidate pairs with their
logits, so any threshold can be re-scored later without re-training (`load_candidates`, then
`threshold_pairs`). Arrays per split: `{split}_ids` (str), `{split}_offsets` (int64, n + 1; sequence k owns
entries offsets[k]:offsets[k+1]), `{split}_i`, `{split}_j` (int16), `{split}_logit` (float16); plus
`pos_weight` and `threshold`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import time
from pathlib import Path

# Batch shapes change every step (length buckets), which fragments the CUDA caching allocator: a real
# RiNALMo-mega full run reserved 11.3 GiB for 7.0 GiB allocated. Expandable segments avoid that. Must be set
# before the first CUDA allocation.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from rnaft.checkpoint import (  # noqa: E402
    CHECKPOINT_DTYPES,
    DEFAULT_CHECKPOINT_DTYPE,
    checkpoint_path,
    resolve_checkpoint_arms,
    save_checkpoint,
)
from rnaft.data import (  # noqa: E402
    DATASETS,
    DEFAULT_DATASET,
    OOD_SPLITS,
    SUBSAMPLE_SEED,
    Example,
    check_existing_result,
    default_data_root,
    eval_splits,
    family_stratified_subsample,
    load_split,
    results_base,
)
from rnaft.head import PairHead, candidate_pairs, logit_cut, raw_threshold, valid_pair_mask  # noqa: E402
from rnaft.metrics import mean_f1, score_split  # noqa: E402
from rnaft.models import (  # noqa: E402
    HEAD_ONLY_ARMS,
    LORA_ARMS,
    build_extractor,
    count_params,
    encode_batch,
    lora_hparams,
)

RNA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = RNA_ROOT / "results" / "pilot" / "runs"  # bpRNA; default_runs_dir(dataset) in general
GIT_COMMIT_FILE = RNA_ROOT / ".git_commit"

POS_WEIGHT = 300.0
HEAD_LR = 1e-3
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.05
GRAD_CLIP = 1.0
# Calibrated-probability grid: p_cal = sigmoid(logit - ln POS_WEIGHT) > t (rnaft.head.logit_cut).
THRESHOLDS = tuple(round(0.05 * k, 2) for k in range(1, 20))
# Peak GiB for two optimizer steps on 4 random 512-nt sequences (budget 2048), RTX 4090, worker_a, 2026-11-20
# (`python -m rnaft.train --memory`), allocated / reserved:
#   none onehot 4.80/6.05 | ernierna frozen_last 5.13/6.21, frozen_mix 5.53/6.57, lora 5.85/6.92,
#   full 6.89/7.52, random_init 6.89/7.52 | rinalmo-mega frozen_last 5.69/6.79, frozen_mix 5.84/6.96,
#   lora 5.91/7.00, full 7.77/8.48, random_init 7.77/8.48.
# The head alone accounts for about 4.8 GiB, so 2048 is the largest power-of-two budget under 11 GB.
DEFAULT_TOKEN_BUDGET = 2048
EPOCH_LIMITS = {"random_init": (60, 8)}  # (max_epochs, patience); every other arm uses the default
DEFAULT_EPOCH_LIMITS = (30, 5)
# LP-FT stage 1 = frozen_last at the head LR the pilot's frozen_last screen chose most often (1e-3); there is
# no separate stage-1 screen. Stage 1 uses frozen_last's epoch limits, stage 2 full's (run_lp_ft).
LP_FT_HEAD_LR = 1e-3
LP_FT_STAGE1_ARM, LP_FT_STAGE2_ARM = "frozen_last", "full"
EVAL_SPLITS = ("val", "test_id", "test_ood")  # bpRNA; rnaft.data.eval_splits(dataset) in general


class PairModel(nn.Module):
    """Feature extractor + 2D head: token ids -> (B, L, L) pairing logits."""

    def __init__(self, extractor: nn.Module):
        super().__init__()
        self.extractor = extractor
        self.head = PairHead(extractor.out_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Float32 logits with masked entries at MASKED_LOGIT."""
        return self.head(self.extractor(input_ids, attention_mask), lengths)


def result_name(model: str, arm: str, lr: float, seed: int, train_subsample: int | None = None) -> str:
    """File name of one run; onehot has no backbone, so its model is `none`. A train subsample adds
    `__tr{N}` so runs on different training sets never share a file name."""
    model = "none" if arm == "onehot" else model
    suffix = f"__tr{train_subsample}" if train_subsample else ""
    return f"{model}__{arm}__lr{lr:g}__s{seed}{suffix}.json"


def default_runs_dir(dataset: str = DEFAULT_DATASET, smoke: bool = False) -> Path:
    """results/pilot/runs for bpRNA (as in the pilot), results/{dataset}/runs otherwise."""
    return results_base(dataset, smoke) / "runs"


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_batches(lengths: list[int], token_budget: int, rng: np.random.Generator | None = None) -> list[list[int]]:
    """Length-bucketed batches of indices with n_seqs x max_len <= token_budget (at least one sequence each).

    With `rng`, ties in length are broken randomly and the batch order is shuffled (training); without it the
    order is deterministic (evaluation).
    """
    lengths_arr = np.asarray(lengths)
    order = rng.permutation(len(lengths_arr)) if rng is not None else np.arange(len(lengths_arr))
    order = order[np.argsort(lengths_arr[order], kind="stable")]
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in order:
        # sorted ascending, so the newest sequence is the longest in the batch
        if current and (len(current) + 1) * lengths_arr[idx] > token_budget:
            batches.append(current)
            current = []
        current.append(int(idx))
    if current:
        batches.append(current)
    if rng is not None:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


def collate(examples: list[Example], device: torch.device) -> dict[str, torch.Tensor]:
    """Token ids, attention mask, lengths and the (B, L, L) float target map of a batch."""
    input_ids, attention_mask = encode_batch([ex.seq for ex in examples])
    lengths = torch.tensor([len(ex.seq) for ex in examples])
    max_len = int(lengths.max())
    target = torch.zeros(len(examples), max_len, max_len)
    for b, ex in enumerate(examples):
        if len(ex.pairs):
            i, j = torch.from_numpy(ex.pairs[:, 0]).long(), torch.from_numpy(ex.pairs[:, 1]).long()
            target[b, i, j] = 1.0
            target[b, j, i] = 1.0
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "lengths": lengths, "target": target}
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def pair_loss(logits: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Weighted BCE over the valid upper triangle of every map in the batch."""
    max_len = logits.shape[-1]
    upper = torch.ones(max_len, max_len, dtype=torch.bool, device=logits.device).triu(1)
    keep = valid_pair_mask(lengths, max_len) & upper
    pos_weight = torch.tensor(POS_WEIGHT, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits[keep], target[keep], pos_weight=pos_weight)


def autocast(device: torch.device):
    """bf16 autocast on CUDA; a no-op elsewhere (CPU tests)."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def warmup_cosine(total_steps: int, warmup_fraction: float = WARMUP_FRACTION):
    """LambdaLR factor: linear warmup, then cosine decay to zero at `total_steps`."""
    warmup = max(1, round(warmup_fraction * total_steps))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def make_optimizer(model: PairModel, arm: str, lr: float) -> torch.optim.Optimizer:
    """AdamW with the head at HEAD_LR (or `lr` in head-only arms) and extractor tensors at `lr`."""
    head_lr = lr if arm in HEAD_ONLY_ARMS else HEAD_LR
    groups = [
        {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": head_lr},
        {"params": [p for p in model.extractor.parameters() if p.requires_grad], "lr": lr},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=WEIGHT_DECAY)


def train_epoch(model, examples, batches, optimizer, scheduler, device) -> float:
    """One pass over the training batches; returns the mean batch loss."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    total = 0.0
    for idx in batches:
        batch = collate([examples[i] for i in idx], device)
        with autocast(device):
            logits = model(batch["input_ids"], batch["attention_mask"], batch["lengths"])
        loss = pair_loss(logits, batch["target"], batch["lengths"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        total += loss.item()
    return total / len(batches)


@torch.no_grad()
def predict_candidates(model, examples, token_budget, device) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each sequence (input order): mutual row/column-max pairs (P, 2) and their float32 logits (P,)."""
    model.eval()
    out: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(examples)
    for idx in make_batches([len(ex.seq) for ex in examples], token_budget):
        batch = collate([examples[i] for i in idx], device)
        with autocast(device):
            logits = model(batch["input_ids"], batch["attention_mask"], batch["lengths"])
        for b, i in enumerate(idx):
            n = len(examples[i].seq)
            pairs, scores = candidate_pairs(logits[b, :n, :n])
            out[i] = (pairs.cpu().numpy().astype(np.int32), scores.float().cpu().numpy())
    return out


def threshold_pairs(candidates, threshold: float, pos_weight: float = POS_WEIGHT) -> list[np.ndarray]:
    """Decoded pairs per sequence at one calibrated threshold (candidates carry logits)."""
    cut = logit_cut(threshold, pos_weight)
    return [pairs[scores > cut] for pairs, scores in candidates]


def f1_by_threshold(examples, candidates, thresholds=THRESHOLDS) -> dict[float, float]:
    """Mean per-sequence F1 (exact pairs) at every calibrated threshold of the sweep."""
    trues = [ex.pairs for ex in examples]
    return {t: mean_f1(trues, threshold_pairs(candidates, t))[0] for t in thresholds}


def select_threshold(by_threshold: dict[float, float]) -> float:
    """Threshold with the highest val F1; ties go to the smallest threshold."""
    return max(sorted(by_threshold), key=lambda t: (by_threshold[t], -t))


def candidates_path(result_path: Path) -> Path:
    """Sidecar `{run_name}.cand.npz` next to the result JSON."""
    return result_path.with_name(f"{result_path.stem}.cand.npz")


def write_candidates_atomic(path: Path, split_candidates: dict, threshold: float,
                            pos_weight: float = POS_WEIGHT) -> None:
    """Compressed candidate sidecar (format in the module docstring), via a temporary file and a rename.

    `split_candidates` maps split -> (examples, candidates) with candidates as from predict_candidates.
    """
    arrays: dict[str, np.ndarray] = {"pos_weight": np.float64(pos_weight), "threshold": np.float64(threshold)}
    for split, (examples, candidates) in split_candidates.items():
        counts = np.array([len(pairs) for pairs, _ in candidates], dtype=np.int64)
        pairs = np.concatenate([p for p, _ in candidates]) if candidates else np.zeros((0, 2), np.int32)
        if len(pairs) and pairs.max() > np.iinfo(np.int16).max:
            raise ValueError(f"{split}: position {pairs.max()} does not fit int16")
        arrays[f"{split}_ids"] = np.array([ex.id for ex in examples], dtype=str)
        arrays[f"{split}_offsets"] = np.concatenate([[0], np.cumsum(counts)])
        arrays[f"{split}_i"] = pairs[:, 0].astype(np.int16)
        arrays[f"{split}_j"] = pairs[:, 1].astype(np.int16)
        arrays[f"{split}_logit"] = (np.concatenate([s for _, s in candidates]) if candidates
                                    else np.zeros(0)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")  # ends in .npz, so numpy keeps the name
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_candidates(path: Path) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Sidecar -> split -> [(id, pairs (P, 2) int32, logits (P,) float32)], in the order of the run's split.

    Re-score at any calibrated threshold t with
    `threshold_pairs([(pairs, logits) for _, pairs, logits in cands[split]], t)`.
    """
    with np.load(path) as data:
        splits = sorted({key.rsplit("_", 1)[0] for key in data.files if key.endswith("_offsets")})
        out = {}
        for split in splits:
            off = data[f"{split}_offsets"]
            pairs = np.stack([data[f"{split}_i"], data[f"{split}_j"]], axis=1).astype(np.int32)
            logits = data[f"{split}_logit"].astype(np.float32)
            out[split] = [(str(seq_id), pairs[off[k]:off[k + 1]], logits[off[k]:off[k + 1]])
                          for k, seq_id in enumerate(data[f"{split}_ids"])]
    return out


def score(examples, candidates, threshold: float) -> dict:
    """Mean and per-sequence F1 (exact and shifted), with sequence ids, for one split."""
    scores = score_split([ex.pairs for ex in examples], threshold_pairs(candidates, threshold))
    return {
        "n": len(examples),
        "f1": scores["f1"],
        "f1_shift": scores["f1_shift"],
        "ids": [ex.id for ex in examples],
        "per_seq_f1": scores["per_seq_f1"].tolist(),
        "per_seq_f1_shift": scores["per_seq_f1_shift"].tolist(),
    }


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copy of the trainable tensors (the frozen backbone never changes, so it is not copied)."""
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}


def read_git_commit(git_commit: str | None) -> str:
    """The commit passed in, else rna/.git_commit (written at sync time), else 'unknown'. run_one calls it at
    the start of the run."""
    if git_commit:
        return git_commit
    if GIT_COMMIT_FILE.exists():
        return GIT_COMMIT_FILE.read_text().strip()
    return "unknown"


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON to a temporary file next to `path`, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def load_splits(data_root: Path, subset: int | None, eval_subset: int | None = None,
                dataset: str = DEFAULT_DATASET, train_subsample: int | None = None) -> dict[str, list[Example]]:
    """Train and every eval split of the dataset. `train_subsample` first draws the fixed family-stratified
    subsample of train; then, for smoke tests, train keeps its first `subset` examples and every eval split
    its first `eval_subset` (default: `subset`). None keeps everything."""
    eval_subset = subset if eval_subset is None else eval_subset
    splits = {"train": load_split("train", Path(data_root))}
    if train_subsample:
        splits["train"] = family_stratified_subsample(splits["train"], train_subsample, SUBSAMPLE_SEED)
    splits["train"] = splits["train"][:subset]
    for name in eval_splits(dataset):
        splits[name] = load_split(name, Path(data_root))[:eval_subset]
    return splits


def dataset_config(dataset: str, train_subsample: int | None) -> dict:
    """Config keys that only non-default datasets carry (bpRNA run files keep the pilot's exact keys)."""
    if dataset == DEFAULT_DATASET and not train_subsample:
        return {}
    return {
        "dataset": dataset,
        "eval_splits": list(eval_splits(dataset)),
        "ood_splits": list(OOD_SPLITS[dataset]),
        "train_subsample": train_subsample,
        "train_subsample_seed": SUBSAMPLE_SEED if train_subsample else None,
    }


def fit_stage(net, splits, rng, optimizer, scheduler, max_epochs: int, patience: int, token_budget: int,
              device, epoch_offset: int = 0, stage: int | None = None) -> dict:
    """Train up to `max_epochs` epochs with early stopping on val F1 (best over the calibrated threshold grid).

    Returns {curves, best_f1, best_epoch, best_state, best_threshold, best_by_threshold}; best_state holds the
    trainable tensors of the best-val epoch (CPU copies). Epochs are numbered from `epoch_offset + 1`, so a
    second stage continues the first one's numbering; `stage` (if given) is recorded in every curve entry
    and printed. Patience counts epochs of this stage only.
    """
    curves, best_f1, best_epoch, best_state, best_threshold, best_by_threshold = [], -1.0, epoch_offset, None, THRESHOLDS[0], {}
    train_lengths = [len(ex.seq) for ex in splits["train"]]
    tag = f"stage {stage} " if stage is not None else ""
    for epoch in range(epoch_offset + 1, epoch_offset + max_epochs + 1):
        epoch_start = time.time()
        batches = make_batches(train_lengths, token_budget, rng)
        loss = train_epoch(net, splits["train"], batches, optimizer, scheduler, device)
        val_candidates = predict_candidates(net, splits["val"], token_budget, device)
        by_threshold = f1_by_threshold(splits["val"], val_candidates)
        threshold = select_threshold(by_threshold)
        val_f1 = by_threshold[threshold]
        entry = {
            "epoch": epoch,
            "train_loss": loss,
            "val_f1": val_f1,
            "val_threshold": threshold,
            "val_f1_by_threshold": {f"{t:g}": f for t, f in by_threshold.items()},
            "seconds": time.time() - epoch_start,
        }
        if stage is not None:
            entry["stage"] = stage
        curves.append(entry)
        print(f"{tag}epoch {epoch:3d} loss {loss:.4f} val_f1 {val_f1:.4f} @ {threshold:g} "
              f"({time.time() - epoch_start:.0f}s)", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch, best_threshold, best_state = val_f1, epoch, threshold, trainable_state(net)
            best_by_threshold = by_threshold
        elif epoch - best_epoch >= patience:
            break
    return {"curves": curves, "best_f1": best_f1, "best_epoch": best_epoch, "best_state": best_state,
            "best_threshold": best_threshold, "best_by_threshold": best_by_threshold}


def lp_ft_limits(max_epochs: int | None = None, patience: int | None = None) -> tuple[tuple[int, int], tuple[int, int]]:
    """((max_epochs, patience) of stage 1, of stage 2): frozen_last's and full's limits; an explicit
    `max_epochs` or `patience` (smoke tests, CLI) applies to both stages."""
    stages = []
    for arm in (LP_FT_STAGE1_ARM, LP_FT_STAGE2_ARM):
        default_epochs, default_patience = EPOCH_LIMITS.get(arm, DEFAULT_EPOCH_LIMITS)
        stages.append((max_epochs or default_epochs, patience or default_patience))
    return stages[0], stages[1]


def run_lp_ft(net: PairModel, splits, rng, lr: float, steps_per_epoch: int, token_budget: int, device,
              max_epochs: int | None = None, patience: int | None = None) -> dict:
    """LP-FT (Kumar et al., ICLR 2022, "Fine-Tuning can Distort Pretrained Features and Underperform
    Out-of-Distribution"): fit the head on the frozen backbone first, then fine-tune everything from that head.

    `net` must hold the lp_ft extractor (rnaft.models: frozen_last as built). Returns fit_stage's dict for
    stage 2 plus `stage1` (fit_stage's dict for stage 1), `stage1_params` and `limits`.

    Stage 1 (linear probing; here the 2D pair head) is exactly the frozen_last recipe: backbone frozen, in eval
    mode and under no_grad, the head alone trained by AdamW at LP_FT_HEAD_LR (1e-3, the pilot's most common
    frozen_last choice; no stage-1 screen), warmup + cosine over stage 1's epoch cap, early stopping on val F1
    with frozen_last's limits. Its best-val head is loaded before stage 2.

    Stage 2 (fine-tuning) is exactly the `full` recipe except for the head's initialisation: every weight
    trains, the backbone at the screened `lr` and the head at HEAD_LR (1e-3), with a fresh AdamW and a fresh
    warmup + cosine schedule over full's epoch cap, and full's early stopping. Kumar et al. fine-tune all
    parameters at one LR, but their head is linear and every weight shares SGD's step; in our `full` arm the
    convolutional head already trains at 1e-3 next to a 1e-5..1e-4 backbone, so keeping that split makes
    lp_ft differ from `full` in one thing only, the head it starts from, which is the mechanism LP-FT is about
    (a fitted head sends small, feature-preserving gradients into the backbone; a random head large ones).
    One LR for both would also nearly freeze the head (at 1e-5) and change two things at once. The 5% warmup
    starts the head's LR near zero, so the stage-1 head is not overwritten in the first steps.
    """
    (epochs1, patience1), (epochs2, patience2) = lp_ft_limits(max_epochs, patience)
    stage1_params = count_params(net)
    optimizer = make_optimizer(net, LP_FT_STAGE1_ARM, LP_FT_HEAD_LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(epochs1 * steps_per_epoch))
    stage1 = fit_stage(net, splits, rng, optimizer, scheduler, epochs1, patience1, token_budget, device, stage=1)
    net.load_state_dict(stage1["best_state"], strict=False)
    print(f"stage 1 done: best val_f1 {stage1['best_f1']:.4f} at epoch {stage1['best_epoch']}; "
          f"unfreezing the backbone", flush=True)

    net.extractor.unfreeze()
    optimizer = make_optimizer(net, LP_FT_STAGE2_ARM, lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(epochs2 * steps_per_epoch))
    stage2 = fit_stage(net, splits, rng, optimizer, scheduler, epochs2, patience2, token_budget, device,
                       epoch_offset=len(stage1["curves"]), stage=2)
    return {**stage2, "stage1": stage1, "stage1_params": stage1_params,
            "limits": {"stage1": (epochs1, patience1), "stage2": (epochs2, patience2)}}


def run_one(
    model: str,
    arm: str,
    lr: float,
    seed: int,
    data_root: Path | None = None,
    out_dir: Path | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
    subset: int | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    device: str = "cuda",
    git_commit: str | None = None,
    eval_subset: int | None = None,
    dataset: str = DEFAULT_DATASET,
    train_subsample: int | None = None,
    checkpoint_arms: str | None = "auto",
    checkpoint_dtype: str = DEFAULT_CHECKPOINT_DTYPE,
) -> Path:
    """Train and evaluate one (model, arm, lr, seed) run and write its JSON; returns the result path.

    `max_epochs` and `patience` default to 30 / 5 (60 / 8 for random_init). `subset` keeps only the first
    `subset` sequences of train (and of every eval split unless `eval_subset` is given), for smoke tests.
    `data_root` and `out_dir` default to the dataset's (rna/data and results/pilot/runs for bpRNA).
    `train_subsample` trains on a fixed family-stratified subsample of that size (CHANRG).
    If the result file exists, nothing runs, provided it holds a run of the same dataset (its
    `config.dataset`, absent meaning bpRNA); otherwise ValueError.
    `checkpoint_arms` (rnaft.checkpoint.resolve_checkpoint_arms: auto, all, none or a list of arms) decides whether
    this run writes a checkpoint of its kept state, with the backbone in `checkpoint_dtype`.
    """
    data_root = default_data_root(dataset) if data_root is None else data_root
    out_dir = default_runs_dir(dataset) if out_dir is None else out_dir
    split_names = eval_splits(dataset)
    save_ckpt = arm in resolve_checkpoint_arms(checkpoint_arms, dataset)  # validates the spec before training
    out_path = Path(out_dir) / result_name(model, arm, lr, seed, train_subsample)
    if out_path.exists():
        check_existing_result(out_path, dataset)  # a CHANRG run must never "succeed" on a bpRNA file
        print(f"skip {out_path.name}: exists", flush=True)
        return out_path
    lp_ft = None
    if arm == "lp_ft":
        lp_ft_epochs, lp_ft_patience = max_epochs, patience  # applied to both stages (lp_ft_limits)
        max_epochs, patience = lp_ft_limits(max_epochs, patience)[1]  # the config records stage 2's
    default_epochs, default_patience = EPOCH_LIMITS.get(arm, DEFAULT_EPOCH_LIMITS)
    max_epochs = max_epochs or default_epochs
    patience = patience or default_patience
    commit = read_git_commit(git_commit)  # at the start: a later code sync must not relabel this run
    dev = torch.device(device)
    start = time.time()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    splits = load_splits(data_root, subset, eval_subset, dataset, train_subsample)

    net = PairModel(build_extractor(model, arm)).to(dev)
    train_lengths = [len(ex.seq) for ex in splits["train"]]
    steps_per_epoch = len(make_batches(train_lengths, token_budget))
    if arm == "lp_ft":
        print(f"{out_path.name}: LP-FT, stage 1 trainable {count_params(net)[0]:,d} params", flush=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fit = run_lp_ft(net, splits, rng, lr, steps_per_epoch, token_budget, dev, lp_ft_epochs, lp_ft_patience)
        trainable, total = count_params(net)  # stage 2: every weight
        stage1 = fit["stage1"]
        lp_ft = {
            "config": {
                "stage1_arm": LP_FT_STAGE1_ARM, "stage1_head_lr": LP_FT_HEAD_LR,
                "stage1_max_epochs": fit["limits"]["stage1"][0], "stage1_patience": fit["limits"]["stage1"][1],
                "stage2_arm": LP_FT_STAGE2_ARM, "stage2_backbone_lr": lr, "stage2_head_lr": HEAD_LR,
                "stage2_max_epochs": fit["limits"]["stage2"][0], "stage2_patience": fit["limits"]["stage2"][1],
            },
            "stage_boundary": len(stage1["curves"]),
            "stage1": {
                "best_epoch": stage1["best_epoch"],
                "val_f1": stage1["best_f1"],
                "threshold": stage1["best_threshold"],
                "val_f1_by_threshold": {f"{t:g}": f for t, f in stage1["best_by_threshold"].items()},
                "epochs_run": len(stage1["curves"]),
                "params": dict(zip(("trainable", "total"), fit["stage1_params"])),
            },
        }
        curves = stage1["curves"] + fit["curves"]
    else:
        trainable, total = count_params(net)
        print(f"{out_path.name}: trainable {trainable:,d} / total {total:,d} params", flush=True)
        optimizer = make_optimizer(net, arm, lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(max_epochs * steps_per_epoch))
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fit = fit_stage(net, splits, rng, optimizer, scheduler, max_epochs, patience, token_budget, dev)
        curves = fit["curves"]
    best_epoch, best_state, best_threshold = fit["best_epoch"], fit["best_state"], fit["best_threshold"]
    best_by_threshold = fit["best_by_threshold"]

    net.load_state_dict(best_state, strict=False)
    candidates = {name: predict_candidates(net, splits[name], token_budget, dev) for name in split_names}
    results = {name: score(splits[name], candidates[name], best_threshold) for name in split_names}
    cand_path = candidates_path(out_path)
    write_candidates_atomic(cand_path, {name: (splits[name], candidates[name]) for name in split_names},
                            best_threshold)
    checkpoint = None
    if save_ckpt:  # the kept state is loaded in `net`; lp_ft also keeps stage 1's best head
        checkpoint = save_checkpoint(checkpoint_path(out_path), net, arm, checkpoint_dtype,
                                     stage1_head=fit["stage1"]["best_state"] if lp_ft else None,
                                     metadata={"run": out_path.stem, "model": model, "git_commit": commit})
    payload = {
        "name": out_path.stem,
        "config": {
            "model": "none" if arm == "onehot" else model,
            "arm": arm,
            "lr": lr,
            "head_lr": lr if arm in HEAD_ONLY_ARMS else HEAD_LR,
            "seed": seed,
            "max_epochs": max_epochs,
            "patience": patience,
            "token_budget": token_budget,
            "subset": subset,
            "eval_subset": eval_subset,
            "pos_weight": POS_WEIGHT,
            "weight_decay": WEIGHT_DECAY,
            "warmup_fraction": WARMUP_FRACTION,
            "grad_clip": GRAD_CLIP,
            "thresholds": list(THRESHOLDS),
            "threshold_space": "calibrated: sigmoid(logit - ln(pos_weight))",
            "autocast": "bf16" if dev.type == "cuda" else "off",
            "lora": lora_hparams(arm) if arm in LORA_ARMS else None,  # lora: r 16, alpha 32, dropout 0.05
            "data_root": str(data_root),
            **dataset_config(dataset, train_subsample),
            **({"lp_ft": lp_ft["config"]} if lp_ft else {}),
        },
        "git_commit": commit,
        "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None,
        "peak_mem_reserved_gb": torch.cuda.max_memory_reserved(dev) / 2**30 if dev.type == "cuda" else None,
        "torch_version": torch.__version__,
        "params": {"trainable": trainable, "total": total},
        "wall_time_s": time.time() - start,
        "n_train": len(splits["train"]),
        "steps_per_epoch": steps_per_epoch,
        "curves": curves,
        "best_epoch": best_epoch,
        "epochs_run": len(curves),
        **({"stage_boundary": lp_ft["stage_boundary"], "stage1": lp_ft["stage1"]} if lp_ft else {}),
        "threshold": best_threshold,
        "threshold_raw": raw_threshold(best_threshold, POS_WEIGHT),
        "threshold_at_edge": best_threshold in (THRESHOLDS[0], THRESHOLDS[-1]),
        "val_f1_by_threshold": {f"{t:g}": f for t, f in best_by_threshold.items()},
        "candidates_file": cand_path.name,
        **({"checkpoint": checkpoint} if checkpoint else {}),
        "results": results,
    }
    write_json_atomic(out_path, payload)
    edge = " (AT GRID EDGE)" if payload["threshold_at_edge"] else ""
    scores = " ".join(f"{name} {results[name]['f1']:.4f}" for name in split_names)
    print(f"wrote {out_path} {scores} threshold {best_threshold:g}{edge}", flush=True)
    return out_path


def measure_peak_memory(
    model: str, arm: str, length: int, token_budget: int, device: str = "cuda"
) -> tuple[float, float]:
    """Peak allocated and reserved GiB of two optimizer steps on a full batch of random `length`-nt sequences."""
    dev = torch.device(device)
    torch.cuda.empty_cache()
    seed_everything(0)
    net = PairModel(build_extractor(model, arm)).to(dev)
    if arm == "lp_ft":  # stage 2 is the peak: full fine-tuning
        net.extractor.unfreeze()
    optimizer = make_optimizer(net, LP_FT_STAGE2_ARM if arm == "lp_ft" else arm, 1e-4)
    letters = np.array(list("ACGU"))
    rng = np.random.default_rng(0)
    examples = [
        Example(id=str(k), seq="".join(rng.choice(letters, length)), pairs=np.array([[0, length - 1]], np.int32))
        for k in range(max(1, token_budget // length))
    ]
    batch = collate(examples, dev)
    torch.cuda.reset_peak_memory_stats(dev)
    net.train()
    for _ in range(2):
        with autocast(dev):
            logits = net(batch["input_ids"], batch["attention_mask"], batch["lengths"])
        loss = pair_loss(logits, batch["target"], batch["lengths"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    peak = torch.cuda.max_memory_allocated(dev) / 2**30, torch.cuda.max_memory_reserved(dev) / 2**30
    del net, optimizer, batch, logits, loss
    torch.cuda.empty_cache()
    return peak


def main(argv: list[str] | None = None) -> None:
    """CLI: one run (`--model --arm --lr --seed`), or `--memory` to print the peak-memory table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="ernierna")
    parser.add_argument("--arm", default="frozen_last")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", choices=DATASETS, default=DEFAULT_DATASET)
    parser.add_argument("--train-subsample", type=int,
                        help="train on a fixed family-stratified subsample of this size (CHANRG)")
    parser.add_argument("--data-root", type=Path, help="default rna/data (bprna) or rna/data/chanrg")
    parser.add_argument("--out-dir", type=Path, help="default results/pilot/runs (bprna) or results/chanrg/runs")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--subset", type=int, help="smoke: first N train sequences (and eval, unless --eval-subset)")
    parser.add_argument("--eval-subset", type=int, help="smoke: first N sequences of every eval split")
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory", action="store_true", help="measure peak memory at L=512 for every arm")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--checkpoint-arms", default="auto",
                        help="arms that save a checkpoint of the kept state: auto (every arm on CHANRG, none on "
                             "bpRNA), all, none, or a comma-separated list")
    parser.add_argument("--checkpoint-dtype", default=DEFAULT_CHECKPOINT_DTYPE, choices=sorted(CHECKPOINT_DTYPES),
                        help="dtype of the saved backbone (full, lp_ft, random_init); heads stay float32")
    args = parser.parse_args(argv)
    if args.memory:
        from rnaft.models import ARMS, MODEL_REPOS

        print(f"GPU {torch.cuda.get_device_name()} L={args.length} token_budget={args.token_budget}")
        for model in MODEL_REPOS:
            for arm in ARMS:
                if arm == "onehot" and model != next(iter(MODEL_REPOS)):
                    continue
                allocated, reserved = measure_peak_memory(model, arm, args.length, args.token_budget, args.device)
                label = result_name(model, arm, 0, 0).split("__lr")[0]
                print(f"{label:28s} allocated {allocated:6.2f} GiB  reserved {reserved:6.2f} GiB", flush=True)
        return
    run_one(args.model, args.arm, args.lr, args.seed, args.data_root, args.out_dir, args.max_epochs,
            args.patience, args.subset, args.token_budget, args.device, eval_subset=args.eval_subset,
            dataset=args.dataset, train_subsample=args.train_subsample, checkpoint_arms=args.checkpoint_arms,
            checkpoint_dtype=args.checkpoint_dtype)


if __name__ == "__main__":
    main()
