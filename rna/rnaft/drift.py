"""Representation drift of an adapted model from its pretrained backbone, and its relation to OOD loss (README E8).

Question: does fine-tuning lose unseen-family F1 because it moves the backbone's representations away from the
pretrained ones (Kumar et al., ICLR 2022: feature distortion), and can that movement, measured on in-distribution
data only, warn of the OOD loss before any OOD data is seen?

**Per run** (`drift_run`; arms full, lp_ft and lora, which need a checkpoint, rnaft.checkpoint):
- a fixed probe set: a deterministic sample of `n_probe` sequences (default 500) from val and from each OOD split
  of the run's dataset (`probe_examples`: numpy seed PROBE_SEED, sorted indices; the same sequences for every run
  of a dataset, recorded by a hash of their ids);
- per hidden state k = 0..L (0 = embedding output, k = output of transformer layer k), linear CKA (Kornblith et al.,
  ICML 2019, "Similarity of neural network representations revisited") between the pretrained and the adapted
  backbone's token representations. Tokens are pooled across the probe sequences of one split (nucleotide
  positions only; <cls>, <eos> and padding dropped), so X and Y are (n_tokens, d) matrices with the same rows;
- per layer, the relative weight change ||theta_ft - theta_pre||_F / ||theta_pre||_F over the parameters of that
  layer (groups `embeddings`, `layer.0` .. `layer.{L-1}`, `other`), and over all parameters. For lora the adapted
  weights are the merged ones, W + scaling * B A.
Both backbones run in float32 without autocast and in eval mode (no dropout): bf16 rounding would add noise
that lowers CKA between two nearly identical models.

**Estimator.** CKA uses the debiased HSIC estimator (Song et al., 2012) in its feature-space form (Kornblith et al.'s
`feature_space_linear_cka(debiased=True)`), after centring the columns; the standard (biased) estimator is stored
too. Why debiased: the biased estimator is inflated by a term of order d / n (independent Gaussians with n = 200,
d = 50 give about 0.2 instead of 0; tested), and d differs across our models (480, 640, 768) while n (tokens of one
probe split) is only 50-200 times d, so a biased drift would not compare across model widths. The feature-space
form needs only d x d sums, so all tokens are used exactly (no Gram matrix, no minibatch estimator): two passes over
the probe set, the first for the column means, the second accumulating centred X^T Y, X^T X, Y^T Y and the
row-norm sums in float64 (`CKAAccumulator`). Tested: CKA(X, X) = 1, invariance to orthogonal transforms, isotropic
scaling and translation, near 0 for independent Gaussians, agreement with the Gram-matrix definition, and batched
accumulation equal to one shot.

Scalar summaries per probe split: `drift_mean` = 1 - mean CKA over the transformer layers (k = 1..L) and
`drift_last_quarter` = 1 - mean CKA over the last ceil(L / 4) layers (debiased estimator).

**Second measure: mutual k-nearest-neighbour overlap** (`knn_overlap`; lit/scope.md section 4, threat 7: CKA alone
is fragile). Per hidden state and probe split, on a deterministic subsample of at most KNN_MAX_TOKENS = 4,096 of the
split's probe tokens (`knn_token_index`: numpy seed KNN_TOKEN_SEED, sorted; the same tokens for every run and
baseline of a dataset, as the probe and the token order are fixed): centre each space on the subsample's mean, take
for every token its k = KNN_K = 10 nearest other tokens by cosine similarity in the pretrained space and in the
adapted space, and average |N_pre(i) ∩ N_ada(i)| / k over the tokens. 1 means every token keeps its neighbourhood;
two unrelated spaces give about k / (m - 1) (m tokens). Ties in similarity are broken by token index (a stable
sort), so the measure is deterministic. Unlike CKA it is local and rank-based: invariant to orthogonal transforms,
isotropic scaling and translation of either space, insensitive to how far points move as long as their neighbours
stay. Tested: identical spaces 1, an orthogonal rotation 1, independent random spaces near k / m, monotone decrease
under increasing noise. It comes from the second pass of `layer_cka` (no extra forward pass). The embedding output
(k = 0) of RiNALMo carries no position information, so its tokens of one nucleotide are identical vectors and its
kNN value is set by the tie rule; the summaries skip k = 0 for both measures. Summaries `knn_drift_mean` and
`knn_drift_last_quarter` = 1 - mean overlap over the same layers as CKA's.

**Baselines** (what "a lot of drift" means; threat 7): the same CKA and kNN comparison of the pretrained backbone
with (a) `random_untrained`: a randomly initialised model of the same architecture (torch seed BASELINE_SEED, no
training; `untrained_backbone`), and (b) `random_trained`: the backbone of the trained `random_init` run of the
same model (selected LR, lowest seed; same train subsample) where its checkpoint is on this machine. Each is
computed once per model and probe set and cached in the drift directory as `*.baseline.json`; every drift file
embeds the copies it used (`baselines`, None where absent). Cost: one more comparison per model and baseline.

Drift files carry `schema` = SCHEMA (2: kNN + baselines). An older file (schema 1, CKA only, as written by the
launch commit's tails) is recomputed in place by `drift_run` / `--runs-dir` where its checkpoint is (CKA is the same
computation, so its values are unchanged up to GPU rounding).

Output: `{run_name}.drift.json` in `results/<dataset base>/drift/` (a sibling of the runs directory), atomic,
skipped if it exists; it also copies the run's split F1s, so the analysis needs no run files except frozen_last's.

**Analysis** (`analyze`, `--analyze`). OOD loss of a run = frozen_last's mean OOD F1 (over its seeds at its
val-best LR, same model) minus the run's OOD F1 (OOD F1 = test_ood on bpRNA, the GenA/GenC/GenF mean on CHANRG);
ID gain = the run's test_id F1 minus frozen_last's; retention = the run's OOD F1 / its test_id F1.

The pre-registered analyses use the pre-registered arms only (PRIMARY_ARMS: full, lp_ft, lora). The LoRA rank
arms (lora_r4, lora_r64; bpRNA RiNALMo-mega) get drift files too, and appear in the run table, the within-arm rows,
the profiles and the layer table, never in the primary test or the pooled correlations.

- **Primary test, one per model (pre-registered, README E8)**: the partial Spearman correlation between the
  **val-probe** `drift_mean` (in-distribution data only: the warning signal) and the OOD loss, controlling for the
  ID gain (`partial_spearman`: Pearson correlation of the residuals of the ranks after a linear fit on the ranks of
  the ID gain), with a two-sided Freedman-Lane permutation p-value (`N_PERM` permutations of the OOD-loss rank
  residuals). Why partial: drift and OOD loss could both just track how far training moved from frozen (the ID
  gain); the partial correlation asks whether drift predicts OOD loss beyond that. Its companion, reported with it:
  the Spearman correlation of the same drift with retention (permutation p-value). One primary test per model, so
  no multiplicity correction within a model; the models are reported side by side.
- **Robustness check of the primary test (not pre-registered; `primary_robustness`, analysis_primary_knn.csv)**:
  the same statistic, the same runs and the same control, with the val-probe kNN drift (`val:knn_drift_mean`) in
  place of CKA's (runs whose drift file has no kNN are left out and counted). It is labelled as a robustness check
  and never replaces the primary test.
- **Reported alongside, exploratory**: the same correlation within each arm (`within_arm`), and the per-layer CKA
  and kNN profile of every model x arm x probe split (`cka_profiles`: mean and sd over runs per hidden state, with
  both baselines' values beside them). Per run: `layers` (analysis_layers.csv), each run's per-layer CKA and kNN
  beside the two baselines'; `baselines` (analysis_baselines.csv), each baseline's summaries per probe split.
- **Everything else is exploratory** (`correlations`, `role` = exploratory): Spearman with a percentile bootstrap
  CI over runs, for every probe split, summary and the weight change, pooled and per model. The pooled scope `all` holds the
  models of the original pre-registration only; a model registered later (rnaft.grid.LATE_MODELS: RNA-FM and
  RNAErnie, which get their own primary test like every model) is pooled with them only in the extra scope
  `all_with_late`; a
  structure-supervised model (STRUCTURE_SUPERVISED_MODELS: structRFM) is in no pooled scope, only its own.
  Drift on the OOD probes is a mechanism check, not a warning signal.
These are correlations over a handful of runs (about 13 per model on CHANRG: full and lp_ft over 3 LRs, lora at
one), with arm and LR moving together: read them as consistent or not with a drift mechanism, never as causal
evidence or a calibrated predictor.

CLI:
    python -m rnaft.drift --run results/chanrg/runs/X.json [--n-probe 500]
    python -m rnaft.drift --runs-dir results/chanrg/runs              # every full / lp_ft / lora run with a checkpoint
    python -m rnaft.drift --baselines --runs-dir results/chanrg/runs  # only the baseline files, every model there
    python -m rnaft.drift --analyze --drift-dir results/chanrg/drift --runs-dir results/chanrg/runs \\
                          [--train-subsample 30000]

GPU cost: per run, four float32 forward passes of the two backbones over the probe set (val + OOD splits, 500 each;
2,000 sequences on CHANRG) plus float64 d x d accumulations: a few minutes per run on a 4090; about 3 4090-hours
for the whole plan (docs/chanrg_runplan.md section 7).
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import socket
import time
from pathlib import Path

import numpy as np
import torch

from rnaft import models
from rnaft.checkpoint import load_checkpoint, read_run, run_data_root, selected_run_paths, write_json_atomic
from rnaft.data import OOD_SPLITS, load_split, result_dataset
from rnaft.grid import LATE_MODELS, STRUCTURE_SUPERVISED_MODELS
from rnaft.head import sequence_mask
from rnaft.train import DEFAULT_TOKEN_BUDGET, make_batches, read_git_commit

PRIMARY_ARMS = ("full", "lp_ft", "lora")  # the pre-registered E8 arms (README E8)
DRIFT_ARMS = PRIMARY_ARMS + tuple(models.LORA_RANK_ARMS)  # drift is measured for these; rank arms are exploratory
DEFAULT_N_PROBE = 500
PROBE_SEED = 0
N_BOOT = 10_000
N_PERM = 10_000
REFERENCE_ARM = "frozen_last"
PRIMARY_MEASURE = "val:drift_mean"  # the pre-registered drift measure (in-distribution val probe only)
ROBUSTNESS_MEASURE = "val:knn_drift_mean"  # the same test with kNN drift: a robustness check, not pre-registered
BACKBONE_PREFIX = "extractor.backbone."
SCHEMA = 2  # 1: CKA and weight change only; 2: + kNN overlap and the random-model baselines
KNN_K = 10
KNN_MAX_TOKENS = 4096  # tokens per probe split (and hidden state) for the kNN overlap
KNN_TOKEN_SEED = 0
KNN_CHUNK = 1024  # rows of the similarity matrix at a time
BASELINE_SEED = 0  # torch seed of the untrained random model
BASELINE_KINDS = ("random_untrained", "random_trained")
CKA_SUMMARIES = ("drift_mean", "drift_last_quarter")
KNN_SUMMARIES = ("knn_drift_mean", "knn_drift_last_quarter")


# ---- linear CKA -------------------------------------------------------------------------------------------------

def _debiased_dot(xty_sq: float, ssr_dot: float, sq_x: float, sq_y: float, n: int) -> float:
    """Unbiased HSIC (Song et al. 2012) in feature space, for centred features (Kornblith et al.'s helper):
    ||X^T Y||_F^2 - n/(n-2) sum_i |x_i|^2 |y_i|^2 + (sum_i |x_i|^2)(sum_i |y_i|^2) / ((n-1)(n-2))."""
    return xty_sq - n / (n - 2.0) * ssr_dot + sq_x * sq_y / ((n - 1.0) * (n - 2.0))


class CKAAccumulator:
    """Streams (x, y) row batches of two representations and returns their linear CKA.

    The column means must be known in advance (a first pass); rows are centred with them, then X^T Y, X^T X,
    Y^T Y and the row-norm sums are accumulated in float64. `cka(debiased)` gives Kornblith et al.'s feature-space
    linear CKA, standard or debiased.
    """

    def __init__(self, mean_x: torch.Tensor, mean_y: torch.Tensor):
        self.mean_x, self.mean_y = mean_x.double(), mean_y.double()
        dx, dy, dev = len(mean_x), len(mean_y), mean_x.device
        self.xty = torch.zeros(dx, dy, dtype=torch.float64, device=dev)
        self.xtx = torch.zeros(dx, dx, dtype=torch.float64, device=dev)
        self.yty = torch.zeros(dy, dy, dtype=torch.float64, device=dev)
        self.n = 0
        self.sums = torch.zeros(5, dtype=torch.float64, device=dev)  # sum a, sum b, sum ab, sum a^2, sum b^2

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Add rows x (n, dx) and y (n, dy); row i of x and of y are the same token."""
        if len(x) != len(y):
            raise ValueError(f"{len(x)} rows of x but {len(y)} of y")
        x = x.double() - self.mean_x
        y = y.double() - self.mean_y
        self.xty += x.T @ y
        self.xtx += x.T @ x
        self.yty += y.T @ y
        a, b = (x * x).sum(1), (y * y).sum(1)
        self.sums += torch.stack([a.sum(), b.sum(), (a * b).sum(), (a * a).sum(), (b * b).sum()])
        self.n += len(x)

    def cka(self, debiased: bool = True) -> float:
        """Linear CKA of everything accumulated (NaN if a debiased self-similarity is not positive)."""
        sa, sb, sab, saa, sbb = (float(v) for v in self.sums)
        xy, xx, yy = (float((m * m).sum()) for m in (self.xty, self.xtx, self.yty))
        if not debiased:
            return xy / math.sqrt(xx * yy) if xx > 0 and yy > 0 else float("nan")
        n = self.n
        if n < 4:
            return float("nan")
        hxy = _debiased_dot(xy, sab, sa, sb, n)
        hxx = _debiased_dot(xx, saa, sa, sa, n)
        hyy = _debiased_dot(yy, sbb, sb, sb, n)
        return hxy / math.sqrt(hxx * hyy) if hxx > 0 and hyy > 0 else float("nan")


def linear_cka(x: torch.Tensor | np.ndarray, y: torch.Tensor | np.ndarray, debiased: bool = True) -> float:
    """Linear CKA of two (n, d) representation matrices with the same rows (one shot)."""
    x, y = torch.as_tensor(np.asarray(x)).double(), torch.as_tensor(np.asarray(y)).double()
    acc = CKAAccumulator(x.mean(0), y.mean(0))
    acc.update(x, y)
    return acc.cka(debiased)


# ---- mutual k-nearest-neighbour overlap --------------------------------------------------------------------------

def knn_token_index(n_tokens: int, max_tokens: int = KNN_MAX_TOKENS, seed: int = KNN_TOKEN_SEED) -> np.ndarray:
    """Sorted indices of the tokens the kNN overlap uses: all of them, or a fixed sample of `max_tokens`."""
    if n_tokens <= max_tokens:
        return np.arange(n_tokens)
    return np.sort(np.random.default_rng(seed).choice(n_tokens, size=max_tokens, replace=False))


def knn_indices(z: torch.Tensor, k: int = KNN_K, chunk: int = KNN_CHUNK) -> torch.Tensor:
    """(m, k) indices of each row's k nearest other rows by cosine similarity after centring the columns; ties go
    to the lower index (stable sort), and a row is never its own neighbour."""
    z = z - z.mean(0, keepdim=True)
    z = torch.nn.functional.normalize(z, dim=1)
    out = []
    for start in range(0, len(z), chunk):
        cos_chunk = z[start:start + chunk] @ z.T  # (c, m)
        rows = torch.arange(len(cos_chunk), device=z.device)
        cos_chunk[rows, start + rows] = -math.inf
        out.append(torch.sort(-cos_chunk, dim=1, stable=True).indices[:, :k])
    return torch.cat(out)


def knn_overlap(x: torch.Tensor | np.ndarray, y: torch.Tensor | np.ndarray, k: int = KNN_K,
                chunk: int = KNN_CHUNK) -> float:
    """Mutual kNN overlap of two (m, d) representations with the same rows: the mean over rows of
    |N_x(i) ∩ N_y(i)| / k, with N the k nearest other rows by centred cosine similarity (`knn_indices`).
    1 for identical neighbourhoods, about k / (m - 1) for unrelated spaces; NaN when m <= k."""
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    if len(x) != len(y):
        raise ValueError(f"{len(x)} rows of x but {len(y)} of y")
    if len(x) <= k:
        return float("nan")
    nx, ny = knn_indices(x, k, chunk), knn_indices(y.to(x.device), k, chunk)
    common = (nx.unsqueeze(2) == ny.unsqueeze(1)).any(2).sum(1)  # the k indices of a row are distinct
    return float(common.double().sum()) / (len(x) * k)


# ---- probe set and hidden states --------------------------------------------------------------------------------

def probe_examples(examples: list, n: int, seed: int = PROBE_SEED) -> list:
    """A deterministic sample of min(n, len) examples, in the split's order."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(examples), size=min(n, len(examples)), replace=False))
    return [examples[i] for i in idx]


def ids_hash(examples: list) -> str:
    """Short sha256 of the probe's sequence ids (the analysis checks every run used the same probe)."""
    return hashlib.sha256("\n".join(ex.id for ex in examples).encode()).hexdigest()[:16]


@torch.no_grad()
def paired_hidden_states(pretrained: torch.nn.Module, adapted: torch.nn.Module, examples: list, token_budget: int,
                         device: torch.device):
    """Yields, per batch, (pretrained layers, adapted layers): lists of (n_tokens, d) float32 tensors, one per
    hidden state (embedding output first), nucleotide tokens only, the same tokens in both lists."""
    for idx in make_batches([len(ex.seq) for ex in examples], token_budget):
        input_ids, attention_mask = models.encode_batch([examples[i].seq for i in idx])
        models.check_length(pretrained.config, input_ids)
        width = input_ids.shape[1]  # encode_batch's; models.full_width gives RNAErnie's outputs this width back
        # structRFM's own vocabulary, RNAErnie's input without <eos>; the same tensors for every other model
        input_ids, attention_mask = models.backbone_inputs(pretrained.config, input_ids, attention_mask)
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        lengths = torch.tensor([len(examples[i].seq) for i in idx], device=device)
        inside = sequence_mask(lengths, width - 2)
        pairs = []
        for backbone in (pretrained, adapted):
            out = backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            pairs.append([models.strip_special(models.full_width(pretrained.config, h)).float()[inside]
                          for h in out.hidden_states])
        yield pairs[0], pairs[1]


def layer_cka(pretrained: torch.nn.Module, adapted: torch.nn.Module, examples: list, token_budget: int,
              device: torch.device, knn_k: int = KNN_K, knn_max_tokens: int = KNN_MAX_TOKENS) -> dict:
    """Per hidden state: debiased and standard linear CKA between the two backbones on the probe's tokens, and the
    mutual kNN overlap on the fixed token subsample (`knn_token_index`; knn_k = 0 skips it). The second pass
    gathers the subsample's rows, so kNN costs no extra forward pass."""
    sums_x = sums_y = None
    n_tokens = 0
    for xs, ys in paired_hidden_states(pretrained, adapted, examples, token_budget, device):  # pass 1: means
        if sums_x is None:
            sums_x = [torch.zeros(x.shape[1], dtype=torch.float64, device=device) for x in xs]
            sums_y = [torch.zeros(y.shape[1], dtype=torch.float64, device=device) for y in ys]
        for k, (x, y) in enumerate(zip(xs, ys)):
            sums_x[k] += x.double().sum(0)
            sums_y[k] += y.double().sum(0)
        n_tokens += len(xs[0])
    accs = [CKAAccumulator(sx / n_tokens, sy / n_tokens) for sx, sy in zip(sums_x, sums_y)]
    chosen = knn_token_index(n_tokens, knn_max_tokens) if knn_k else np.zeros(0, np.int64)
    picked_x, picked_y = [[] for _ in accs], [[] for _ in accs]
    offset = 0
    for xs, ys in paired_hidden_states(pretrained, adapted, examples, token_budget, device):  # pass 2: CKA, kNN rows
        n_batch = len(xs[0])
        lo, hi = np.searchsorted(chosen, [offset, offset + n_batch])
        local = torch.as_tensor(chosen[lo:hi] - offset, device=xs[0].device)
        for k, (acc, x, y) in enumerate(zip(accs, xs, ys)):
            acc.update(x, y)
            if len(local):
                picked_x[k].append(x[local].cpu())
                picked_y[k].append(y[local].cpu())
        offset += n_batch
    out = {"n_tokens": n_tokens, "debiased": [acc.cka(True) for acc in accs],
           "standard": [acc.cka(False) for acc in accs]}
    if knn_k:
        out["knn"] = [knn_overlap(torch.cat(px).to(device), torch.cat(py).to(device), knn_k)
                      for px, py in zip(picked_x, picked_y)]
        out["knn_n_tokens"] = len(chosen)
    return out


# ---- weights ----------------------------------------------------------------------------------------------------

def layer_group(name: str) -> str:
    """`layer.K` for a parameter of transformer layer K, `embeddings` for the embedding block, else `other`."""
    match = re.search(r"(?:^|\.)layer\.(\d+)\.", name)
    if match:
        return f"layer.{int(match.group(1))}"
    return "embeddings" if "embedding" in name else "other"


def group_order(group: str) -> tuple[int, int]:
    """embeddings, layer.0 .. layer.N, other."""
    if group == "embeddings":
        return (0, 0)
    if group.startswith("layer."):
        return (1, int(group.split(".")[1]))
    return (2, 0)


def adapted_weights(adapted: torch.nn.Module, arm: str) -> dict[str, torch.Tensor]:
    """The adapted backbone's parameters under the pretrained names; LoRA adapters (any rank) merged into a copy."""
    if arm in models.LORA_ARMS:
        merged = copy.deepcopy(adapted).merge_and_unload()
        return {n: p.detach() for n, p in merged.named_parameters()}
    return {n: p.detach() for n, p in adapted.named_parameters()}


def weight_change(pretrained: torch.nn.Module, adapted: dict[str, torch.Tensor]) -> dict:
    """Relative Frobenius change ||theta_ft - theta_pre|| / ||theta_pre|| per layer group and over all parameters."""
    diff_sq: dict[str, float] = {}
    pre_sq: dict[str, float] = {}
    for name, pre in pretrained.named_parameters():
        if name not in adapted:
            raise ValueError(f"adapted backbone has no parameter {name}")
        group = layer_group(name)
        delta = (adapted[name].double().to(pre.device) - pre.double())
        diff_sq[group] = diff_sq.get(group, 0.0) + float((delta * delta).sum())
        pre_sq[group] = pre_sq.get(group, 0.0) + float((pre.double() * pre.double()).sum())
    groups = sorted(diff_sq, key=group_order)
    return {
        "groups": groups,
        "rel_change": [math.sqrt(diff_sq[g] / pre_sq[g]) if pre_sq[g] > 0 else float("nan") for g in groups],
        "total": math.sqrt(sum(diff_sq.values()) / sum(pre_sq.values())),
    }


def summaries(cka: list[float], knn: list[float] | None = None) -> dict:
    """drift_mean over transformer layers 1..L and drift_last_quarter over the last ceil(L / 4) of them; with
    `knn`, the same two summaries of the kNN overlap (knn_drift_mean, knn_drift_last_quarter)."""
    layers = cka[1:]
    quarter = layers[-math.ceil(len(layers) / 4):]
    out = {"drift_mean": 1.0 - float(np.mean(layers)), "drift_last_quarter": 1.0 - float(np.mean(quarter)),
           "last_quarter_layers": len(quarter)}
    if knn is not None:
        knn_layers = knn[1:]
        out["knn_drift_mean"] = 1.0 - float(np.mean(knn_layers))
        out["knn_drift_last_quarter"] = 1.0 - float(np.mean(knn_layers[-len(quarter):]))
    return out


def knn_config() -> dict:
    """How the kNN overlap was computed (stored with every drift and baseline file)."""
    return {"k": KNN_K, "max_tokens": KNN_MAX_TOKENS, "token_seed": KNN_TOKEN_SEED,
            "similarity": "cosine after centring each space on the token subsample's mean",
            "ties": "lower token index first (stable sort)", "self_excluded": True}


def compare_backbones(reference: torch.nn.Module, other: torch.nn.Module, probe_sets: dict[str, list],
                      token_budget: int, device: torch.device, label: str = "") -> dict:
    """CKA (debiased and standard) and kNN overlap per hidden state of `other` against `reference`, for each probe
    split: {probes, cka, knn, summaries}."""
    probes, cka, knn, summ = {}, {}, {}, {}
    for split, examples in probe_sets.items():
        result = layer_cka(reference, other, examples, token_budget, device)
        probes[split] = {"n_seqs": len(examples), "ids_sha256": ids_hash(examples), "n_tokens": result["n_tokens"],
                         "knn_n_tokens": result["knn_n_tokens"]}
        cka[split] = {"debiased": result["debiased"], "standard": result["standard"]}
        knn[split] = result["knn"]
        summ[split] = summaries(result["debiased"], result["knn"])
        print(f"{label} {split}: {len(examples)} seqs, CKA per layer "
              + " ".join(f"{c:.3f}" for c in result["debiased"]) + "; kNN "
              + " ".join(f"{c:.3f}" for c in result["knn"]), flush=True)
    return {"probes": probes, "cka": cka, "knn": knn, "summaries": summ}


# ---- baselines: the pretrained model against random models of the same architecture -----------------------------

def untrained_backbone(model: str, seed: int = BASELINE_SEED) -> torch.nn.Module:
    """A randomly initialised backbone of the model's architecture (pretrained config, torch seed `seed`)."""
    torch.manual_seed(seed)
    return models.load_backbone(model, pretrained=False)


def baseline_path(out_dir: Path, name: str, n_probe: int) -> Path:
    """`{name}__n{n_probe}.baseline.json` in the drift directory."""
    return Path(out_dir) / f"{name}__n{n_probe}.baseline.json"


def trained_random_run(runs_dir: Path, model: str, train_subsample: int | None) -> Path | None:
    """The trained random_init run of `model` whose checkpoint is on this machine: the selected LR, lowest seed
    (rnaft.checkpoint.selected_run_paths), same train subsample; None if there is none."""
    candidates = []
    for path in selected_run_paths(runs_dir, ("random_init",), quiet=True):
        config = read_run(path)["config"]
        if config["model"] == model and config.get("train_subsample") == train_subsample:
            candidates.append((config["seed"], path.name, path))
    return min(candidates)[2] if candidates else None


def _baseline_is_current(record: dict, probe_sets: dict[str, list]) -> bool:
    return (record.get("schema") == SCHEMA and record.get("knn_config") == knn_config()
            and {s: p["ids_sha256"] for s, p in record.get("probes", {}).items()}
            == {s: ids_hash(ex) for s, ex in probe_sets.items()})


def baseline(kind: str, model: str, pretrained: torch.nn.Module, probe_sets: dict[str, list], out_dir: Path,
             n_probe: int, token_budget: int, device: torch.device, random_run: Path | None = None,
             git_commit: str | None = None) -> dict:
    """The `kind` baseline record of `model` (BASELINE_KINDS; random_trained needs `random_run`), read from its
    cache file in `out_dir` when that holds the same probe set and kNN settings, else computed and cached."""
    if kind not in BASELINE_KINDS:
        raise ValueError(f"unknown baseline kind {kind!r}; expected one of {BASELINE_KINDS}")
    if kind == "random_trained" and random_run is None:
        raise ValueError("the random_trained baseline needs the random_init run")
    name = f"{model}__random_untrained__seed{BASELINE_SEED}" if kind == "random_untrained" else Path(random_run).stem
    path = baseline_path(out_dir, name, n_probe)
    if path.exists():
        record = json.loads(path.read_text())
        if _baseline_is_current(record, probe_sets):
            return record
    start = time.time()
    if kind == "random_untrained":
        other = untrained_backbone(model).to(device).float().eval()
        source = {"seed": BASELINE_SEED, "run": None, "lr": None, "train_subsample": None}
    else:
        other = load_checkpoint(random_run, device).extractor.backbone.float().eval()
        config = read_run(random_run)["config"]
        source = {"seed": config["seed"], "run": Path(random_run).stem, "lr": config["lr"],
                  "train_subsample": config.get("train_subsample")}
    result = compare_backbones(pretrained, other, probe_sets, token_budget, device, f"baseline {name}")
    del other
    n_layers = len(result["knn"]["val"]) - 1
    record = {"name": path.name.removesuffix(".json"), "kind": kind, "model": model, **source,
              "schema": SCHEMA, "n_probe": n_probe, "probe_seed": PROBE_SEED, "knn_config": knn_config(),
              "hidden_states": ["embeddings"] + [f"layer.{k}" for k in range(n_layers)],
              **result, "git_commit": read_git_commit(git_commit), "host": socket.gethostname(),
              "wall_time_s": time.time() - start}
    write_json_atomic(path, record)
    print(f"wrote {path}: drift_mean val {record['summaries']['val']['drift_mean']:.4f}, knn_drift_mean val "
          f"{record['summaries']['val']['knn_drift_mean']:.4f}", flush=True)
    return record


def run_baselines(model: str, pretrained: torch.nn.Module, probe_sets: dict[str, list], out_dir: Path,
                  n_probe: int, token_budget: int, device: torch.device, runs_dir: Path,
                  train_subsample: int | None, git_commit: str | None = None) -> dict:
    """{random_untrained: record, random_trained: record or None, errors: {kind: why}} for one model. A baseline
    that cannot be computed is None with its reason (the drift file is still written; the analysis also reads
    the cache files, so a baseline computed on another worker still reaches it)."""
    out: dict = {"errors": {}}
    random_run = trained_random_run(runs_dir, model, train_subsample)
    for kind in BASELINE_KINDS:
        out[kind] = None
        if kind == "random_trained" and random_run is None:
            out["errors"][kind] = f"no random_init run of {model} with a checkpoint on this machine"
            continue
        try:
            out[kind] = baseline(kind, model, pretrained, probe_sets, out_dir, n_probe, token_budget, device,
                                 random_run, git_commit)
        except Exception as err:  # a baseline must not cost the run its drift file; reported in the file
            out["errors"][kind] = f"{type(err).__name__}: {err}"
            print(f"baseline {kind} of {model} FAILED: {out['errors'][kind]}", flush=True)
    return out


# ---- one run ----------------------------------------------------------------------------------------------------

def output_path(run_json: Path, out_dir: Path | None = None) -> Path:
    """`{run_name}.drift.json` in `out_dir`, default the runs directory's sibling `drift/`."""
    run_json = Path(run_json)
    out_dir = run_json.parent.parent / "drift" if out_dir is None else Path(out_dir)
    return out_dir / f"{run_json.stem}.drift.json"


def run_scores(payload: dict, ood_splits: tuple[str, ...]) -> dict:
    """The run's mean F1 per eval split, plus the OOD mean when there are several OOD splits."""
    scores = {split: res["f1"] for split, res in payload["results"].items()}
    scores["ood"] = float(np.mean([scores[s] for s in ood_splits]))
    return scores


def drift_run(run_json: Path, n_probe: int = DEFAULT_N_PROBE, out_dir: Path | None = None,
              data_root: Path | None = None, device: str = "cuda", token_budget: int = DEFAULT_TOKEN_BUDGET,
              git_commit: str | None = None, with_baselines: bool = True) -> Path:
    """Per-layer CKA, kNN overlap and weight change of one adapted run against its pretrained backbone, plus the
    random-model baselines (cached per model); writes the JSON. An existing file is skipped unless it predates
    SCHEMA (then it is recomputed)."""
    run_json = Path(run_json)
    out_path = output_path(run_json, out_dir)
    if out_path.exists():
        if json.loads(out_path.read_text()).get("schema", 1) >= SCHEMA:
            print(f"skip {out_path.name}: exists", flush=True)
            return out_path
        print(f"upgrade {out_path.name}: schema 1 (no kNN, no baselines); recomputing it", flush=True)
    start = time.time()
    commit = read_git_commit(git_commit)
    payload = read_run(run_json)
    config = payload["config"]
    if config["arm"] not in DRIFT_ARMS:
        raise ValueError(f"{run_json.name}: drift is measured for {DRIFT_ARMS}, not {config['arm']!r}")
    dataset = result_dataset(payload)
    ood_splits = OOD_SPLITS[dataset]
    dev = torch.device(device)
    root = run_data_root(payload, data_root)

    adapted = load_checkpoint(run_json, dev).extractor.backbone.float().eval()
    pretrained = models.load_backbone(config["model"], pretrained=True).to(dev).float().eval()
    probe_sets = {split: probe_examples(load_split(split, root), n_probe) for split in ("val",) + ood_splits}
    result = compare_backbones(pretrained, adapted, probe_sets, token_budget, dev, run_json.stem)
    weights = weight_change(pretrained, adapted_weights(adapted, config["arm"]))
    del adapted
    baselines = None
    if with_baselines:
        baselines = run_baselines(config["model"], pretrained, probe_sets, out_path.parent, n_probe, token_budget,
                                  dev, run_json.parent, config.get("train_subsample"), git_commit)
    n_layers = len(result["cka"]["val"]["debiased"]) - 1
    out = {
        "name": out_path.stem,
        "schema": SCHEMA,
        "run": run_json.name,
        "run_name": payload["name"],
        "config": {"model": config["model"], "arm": config["arm"], "lr": config["lr"], "seed": config["seed"],
                   "dataset": dataset, "train_subsample": config.get("train_subsample")},
        "estimator": "linear CKA, debiased (feature-space, Kornblith et al. 2019); standard also stored",
        "knn_estimator": "mutual k-nearest-neighbour overlap (knn_config), the robustness measure",
        "knn_config": knn_config(),
        "precision": "float32, no autocast, eval mode",
        "n_probe": n_probe,
        "probe_seed": PROBE_SEED,
        "probes": result["probes"],
        "hidden_states": ["embeddings"] + [f"layer.{k}" for k in range(n_layers)],
        "cka": result["cka"],
        "knn": result["knn"],
        "summaries": result["summaries"],
        "baselines": baselines,
        "weight_change": weights,
        "run_scores": run_scores(payload, ood_splits),
        "checkpoint_sha256": payload["checkpoint"]["sha256"],
        "git_commit": commit,
        "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "wall_time_s": time.time() - start,
    }
    write_json_atomic(out_path, out)
    print(f"wrote {out_path}: drift_mean val {out['summaries']['val']['drift_mean']:.4f}, knn_drift_mean val "
          f"{out['summaries']['val']['knn_drift_mean']:.4f}, weight change {weights['total']:.4f}, "
          f"{out['wall_time_s']:.0f}s", flush=True)
    return out_path


def run_batch(runs_dir: Path, n_probe: int = DEFAULT_N_PROBE, out_dir: Path | None = None,
              data_root: Path | None = None, device: str = "cuda") -> list[str]:
    """Drift for every run of DRIFT_ARMS (full, lp_ft, lora and the LoRA rank arms) with a checkpoint in
    `runs_dir`, at every LR (the LR spread is part of what the correlation needs); current outputs are skipped,
    schema-1 outputs recomputed. Returns the runs that failed."""
    failed = []
    paths = selected_run_paths(runs_dir, DRIFT_ARMS, all_lrs=True)
    print(f"drift: {len(paths)} run(s) in {runs_dir}", flush=True)
    for path in paths:
        try:
            drift_run(path, n_probe, out_dir, data_root, device)
        except Exception as err:  # one bad run must not stop the batch; reported at the end
            print(f"FAILED {path.name}: {type(err).__name__}: {err}", flush=True)
            failed.append(path.name)
    return failed


def baselines_batch(runs_dir: Path, n_probe: int = DEFAULT_N_PROBE, out_dir: Path | None = None,
                    data_root: Path | None = None, device: str = "cuda", token_budget: int = DEFAULT_TOKEN_BUDGET,
                    git_commit: str | None = None) -> list[str]:
    """Only the baseline files, for every model with a run in `runs_dir` (untrained always; trained where a
    random_init checkpoint is here, per train subsample). Returns the baselines that failed."""
    out_dir = Path(runs_dir).parent / "drift" if out_dir is None else Path(out_dir)
    by_model: dict[str, list[dict]] = {}
    for path in sorted(Path(runs_dir).glob("*.json")):
        if path.name.startswith("."):
            continue
        payload = read_run(path)
        model = payload.get("config", {}).get("model")
        if model in models.MODEL_REPOS:
            by_model.setdefault(model, []).append(payload)
    failed, dev = [], torch.device(device)
    for model, payloads in sorted(by_model.items()):
        dataset = result_dataset(payloads[0])
        root = run_data_root(payloads[0], data_root)
        probe_sets = {split: probe_examples(load_split(split, root), n_probe)
                      for split in ("val",) + OOD_SPLITS[dataset]}
        pretrained = models.load_backbone(model, pretrained=True).to(dev).float().eval()
        for subsample in sorted({p["config"].get("train_subsample") for p in payloads}, key=str):
            result = run_baselines(model, pretrained, probe_sets, out_dir, n_probe, token_budget, dev, runs_dir,
                                   subsample, git_commit)
            failed += [f"{model} {kind}: {err}" for kind, err in result["errors"].items()
                       if not err.startswith("no random_init run")]
        del pretrained
    return failed


# ---- analysis across runs ---------------------------------------------------------------------------------------

def frozen_reference(runs: list[dict], ood_splits: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """model -> {split: mean F1 over frozen_last's seeds at its val-best LR, plus `ood`} (rnaft.report rules)."""
    from rnaft.report import chosen_seeds, group_runs

    out = {}
    for (model, arm), by_lr in group_runs(runs).items():
        if arm != REFERENCE_ARM:
            continue
        _, seeds = chosen_seeds(by_lr)
        splits = list(seeds[0]["results"])
        ref = {s: float(np.mean([r["results"][s]["f1"] for r in seeds])) for s in splits}
        ref["ood"] = float(np.mean([ref[s] for s in ood_splits]))
        ref["n_seeds"] = len(seeds)
        out[model] = ref
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rho (NaN if either side is constant or fewer than 3 points)."""
    from scipy.stats import spearmanr

    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman's rho of every row pair of x and y (B, n), with average ranks for ties; NaN for a constant row."""
    from scipy.stats import rankdata

    rx = rankdata(x, axis=1)
    ry = rankdata(y, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (rx * ry).sum(1) / denom, np.nan)


def bootstrap_spearman(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """rho and a 95% percentile interval from resampling runs with replacement (degenerate resamples dropped)."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    draws = spearman_rows(x[idx], y[idx]) if len(x) >= 3 else np.full(n_boot, np.nan)
    finite = draws[np.isfinite(draws)]
    low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (float("nan"), float("nan"))
    return {"spearman": spearman(x, y), "ci_low": float(low), "ci_high": float(high),
            "n_boot_finite": int(len(finite))}


def _rank_residuals(values: np.ndarray, control: np.ndarray | None) -> np.ndarray:
    """Ranks of `values` (average ties) minus their least-squares fit on [1, ranks of control] (or on 1 alone)."""
    from scipy.stats import rankdata

    r = rankdata(values).astype(float)
    design = np.ones((len(r), 1)) if control is None else np.column_stack([np.ones(len(r)), rankdata(control)])
    coef, *_ = np.linalg.lstsq(design, r, rcond=None)
    return r - design @ coef


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    denom = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / denom if denom > 1e-12 else float("nan")


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y controlling for z: the Pearson correlation of the residuals of rank(x) and
    rank(y) after a linear fit on rank(z). NaN with fewer than 4 points or a constant variable."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    if len(x) < 4 or min(np.ptp(x), np.ptp(y), np.ptp(z)) == 0:
        return float("nan")
    return _corr(_rank_residuals(x, z), _rank_residuals(y, z))


def permutation_test(x, y, z=None, n_perm: int = N_PERM, seed: int = 0) -> dict:
    """(Partial) Spearman of x and y (controlling for z if given) with a two-sided permutation p-value.

    Freedman-Lane: the residuals of rank(y) on [1, rank(z)] are permuted and added back to the fitted part, so the
    null keeps y's dependence on z; the statistic is then recomputed. Without z this is a plain permutation of
    rank(y). p = (1 + #{|rho*| >= |rho|}) / (1 + n_perm).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nan = {"rho": float("nan"), "p_perm": float("nan"), "n": len(x), "n_perm": n_perm}
    min_n = 3 if z is None else 4
    if len(x) < min_n or np.ptp(x) == 0 or np.ptp(y) == 0 or (z is not None and np.ptp(np.asarray(z)) == 0):
        return nan
    rx = _rank_residuals(x, z)
    ey = _rank_residuals(y, z)  # residual of rank(y); permuting it and re-residualising is Freedman-Lane
    rho = _corr(rx, ey)
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_perm, len(x))), axis=1)
    e = ey[perms]  # (n_perm, n)
    if z is not None:  # project the permuted residuals off [1, rank(z)] again
        from scipy.stats import rankdata

        design = np.column_stack([np.ones(len(x)), rankdata(z)])
        proj = design @ np.linalg.pinv(design)
        e = e - e @ proj.T
    else:
        e = e - e.mean(axis=1, keepdims=True)
    num = e @ rx
    den = np.sqrt((e * e).sum(1) * float(rx @ rx))
    with np.errstate(invalid="ignore", divide="ignore"):
        null = np.where(den > 1e-12, num / den, 0.0)
    p = (1 + int(np.sum(np.abs(null) >= abs(rho) - 1e-12))) / (1 + n_perm)
    return {"rho": rho, "p_perm": p, "n": len(x), "n_perm": n_perm}


ROBUSTNESS_ROLE = "robustness check of the primary test (kNN drift; not pre-registered)"


def primary_tests(rows: list[dict], n_perm: int = N_PERM, seed: int = 0, measure: str = PRIMARY_MEASURE,
                  role: str = "primary") -> list[dict]:
    """The pre-registered E8 test per model, on the pre-registered arms (PRIMARY_ARMS), plus its retention
    companion (module docstring). With `measure` = ROBUSTNESS_MEASURE and `role` = ROBUSTNESS_ROLE: the same
    statistic on kNN drift, the robustness check; runs whose drift file has no kNN are left out and counted."""
    out = []
    label = measure.split(":", 1)[1]
    for model in sorted({r["model"] for r in rows if r["arm"] in PRIMARY_ARMS}):
        everyone = [r for r in rows if r["model"] == model and r["arm"] in PRIMARY_ARMS]
        sub = everyone if measure == PRIMARY_MEASURE else \
            [r for r in everyone if np.isfinite(r.get(measure, float("nan")))]
        x = np.array([r[measure] for r in sub])
        loss = np.array([r["ood_loss_vs_frozen"] for r in sub])
        gain = np.array([r["id_gain_vs_frozen"] for r in sub])
        ret = np.array([r["retention"] for r in sub])
        main = permutation_test(x, loss, gain, n_perm, seed)
        companion = permutation_test(x, ret, None, n_perm, seed)
        row = {"model": model, "role": role, "measure": measure, "n_runs": len(sub),
               "test": f"partial Spearman(val {label}, OOD loss vs frozen_last | ID gain vs frozen_last)",
               "rho_partial": main["rho"], "p_perm": main["p_perm"],
               "rho_unadjusted": spearman(x, loss) if len(sub) else float("nan"),
               "companion_test": f"Spearman(val {label}, retention = OOD F1 / test_id F1)",
               "rho_retention": companion["rho"], "p_perm_retention": companion["p_perm"],
               "n_perm": n_perm, "arms": ",".join(sorted({r["arm"] for r in sub}))}
        if measure != PRIMARY_MEASURE:
            row["n_runs_without_measure"] = len(everyone) - len(sub)
        out.append(row)
    return out


def within_arm_tests(rows: list[dict], n_perm: int = N_PERM, seed: int = 0) -> list[dict]:
    """Exploratory: the primary measure vs OOD loss within each model x arm (Spearman, permutation p)."""
    out = []
    for model, arm in sorted({(r["model"], r["arm"]) for r in rows}):
        sub = [r for r in rows if r["model"] == model and r["arm"] == arm]
        x = np.array([r[PRIMARY_MEASURE] for r in sub])
        test = permutation_test(x, np.array([r["ood_loss_vs_frozen"] for r in sub]), None, n_perm, seed)
        out.append({"model": model, "arm": arm, "role": "exploratory", "measure": PRIMARY_MEASURE,
                    "n_runs": len(sub), "spearman": test["rho"], "p_perm": test["p_perm"],
                    "lrs": ",".join(f"{lr:g}" for lr in sorted({r["lr"] for r in sub}))})
    return out


def _baseline_values(baselines: dict, model: str, split: str, k: int) -> dict:
    """CKA and kNN of hidden state k on one probe split for both baselines of a model (NaN where absent)."""
    out = {}
    for kind in BASELINE_KINDS:
        record = baselines.get((model, kind))
        out[f"cka_{kind}"] = record["cka"][split]["debiased"][k] if record else float("nan")
        out[f"knn_{kind}"] = record["knn"][split][k] if record else float("nan")
    return out


def cka_profiles(drifts: list[dict], baselines: dict | None = None) -> list[dict]:
    """Per model x arm x probe split x hidden state: mean and sd (ddof 1) over runs of the debiased CKA and of the
    kNN overlap (runs with kNN only), beside both baselines' values (`baselines`: (model, kind) -> record)."""
    baselines = baselines or {}
    groups: dict[tuple[str, str, str], list[list[float]]] = {}
    knn_groups: dict[tuple[str, str, str], list[list[float]]] = {}
    names: dict[str, list[str]] = {}
    for d in drifts:
        model, arm = d["config"]["model"], d["config"]["arm"]
        names[model] = d["hidden_states"]
        for split, c in d["cka"].items():
            groups.setdefault((model, arm, split), []).append(c["debiased"])
            if "knn" in d:
                knn_groups.setdefault((model, arm, split), []).append(d["knn"][split])
    rows = []
    for (model, arm, split), profiles in sorted(groups.items()):
        arr = np.array(profiles, dtype=float)
        knn = np.array(knn_groups.get((model, arm, split), []), dtype=float).reshape(-1, arr.shape[1])
        for k in range(arr.shape[1]):
            rows.append({"model": model, "arm": arm, "probe": split, "layer": k, "hidden_state": names[model][k],
                         "cka_mean": float(arr[:, k].mean()),
                         "cka_sd": float(arr[:, k].std(ddof=1)) if len(arr) > 1 else float("nan"),
                         "n_runs": len(arr),
                         "knn_mean": float(knn[:, k].mean()) if len(knn) else float("nan"),
                         "knn_sd": float(knn[:, k].std(ddof=1)) if len(knn) > 1 else float("nan"),
                         "n_runs_knn": len(knn),
                         **_baseline_values(baselines, model, split, k)})
    return rows


def layer_table(drifts: list[dict], baselines: dict) -> list[dict]:
    """Per run x probe split x hidden state: the run's CKA and kNN overlap beside both baselines' (NaN where a
    value or a baseline is absent)."""
    rows = []
    for d in sorted(drifts, key=lambda d: d["run_name"]):
        model = d["config"]["model"]
        for split, c in d["cka"].items():
            knn = d.get("knn", {}).get(split)
            for k, value in enumerate(c["debiased"]):
                rows.append({"run": d["run_name"], "model": model, "arm": d["config"]["arm"],
                             "lr": d["config"]["lr"], "seed": d["config"]["seed"], "probe": split, "layer": k,
                             "hidden_state": d["hidden_states"][k], "cka": value,
                             "knn": knn[k] if knn else float("nan"),
                             **_baseline_values(baselines, model, split, k)})
    return rows


def baseline_rows(baselines: dict) -> list[dict]:
    """Per model x baseline x probe split: the baseline's drift summaries (1 - mean CKA / kNN over layers 1..L)."""
    rows = []
    for (model, kind), record in sorted(baselines.items()):
        for split, summary in record["summaries"].items():
            rows.append({"model": model, "baseline": kind, "name": record["name"], "run": record.get("run"),
                         "seed": record.get("seed"), "train_subsample": record.get("train_subsample"),
                         "probe": split, **{key: summary[key] for key in CKA_SUMMARIES + KNN_SUMMARIES}})
    return rows


def load_baselines(drift_dir: Path, drifts: list[dict], train_subsample: int | None) -> tuple[dict, list[str]]:
    """(model, kind) -> baseline record for the analysis, and notes on records left out.

    Records come from the drift directory's `*.baseline.json` files (written wherever they could be computed,
    gathered by `fetch`) and from the copies embedded in drift files. A record is used only if it was computed on
    the drift files' probe sets; random_trained only for the analysis' train subsample. Several records for one
    (model, kind): the lowest seed, then name."""
    expected = {s: p["ids_sha256"] for d in drifts for s, p in d["probes"].items()}
    records = [(p.name, json.loads(p.read_text())) for p in sorted(Path(drift_dir).glob("*.baseline.json"))
               if not p.name.startswith(".")]
    for d in drifts:
        for kind in BASELINE_KINDS:
            record = (d.get("baselines") or {}).get(kind)
            if record:
                records.append((f"embedded in {d['run_name']}.drift.json", record))
    present = {d["config"]["model"] for d in drifts}
    chosen: dict[tuple[str, str], tuple[tuple, dict]] = {}
    notes = []
    for source, record in records:
        model, kind = record["model"], record["kind"]
        if model not in present:
            continue
        if {s: p["ids_sha256"] for s, p in record["probes"].items()} != expected:
            notes.append(f"{source}: other probe sets than the drift files; not used")
            continue
        if kind == "random_trained" and record.get("train_subsample") != train_subsample:
            continue
        rank = (record.get("seed") or 0, record["name"])
        if (model, kind) not in chosen or rank < chosen[(model, kind)][0]:
            chosen[(model, kind)] = (rank, record)
    for model in sorted(present):
        for kind in BASELINE_KINDS:
            if (model, kind) not in chosen:
                notes.append(f"{model}: no {kind} baseline (its columns are NaN)")
    return {key: record for key, (_, record) in chosen.items()}, notes


def drift_measures(drift: dict, ood_splits: tuple[str, ...]) -> dict[tuple[str, str], float]:
    """(probe, summary) -> value: per probe split and summary, the OOD probes' mean (`ood`), and the total
    relative weight change (probe `weights`); then the kNN summaries (NaN for a schema-1 file without kNN)."""
    out = {}
    for summary in CKA_SUMMARIES:
        for split in ("val",) + ood_splits:
            out[(split, summary)] = drift["summaries"][split][summary]
        out[("ood", summary)] = float(np.mean([drift["summaries"][s][summary] for s in ood_splits]))
    out[("weights", "rel_change_total")] = drift["weight_change"]["total"]
    for summary in KNN_SUMMARIES:
        for split in ("val",) + ood_splits:
            out[(split, summary)] = drift["summaries"][split].get(summary, float("nan"))
        out[("ood", summary)] = float(np.mean([out[(s, summary)] for s in ood_splits]))
    return out


def analyze(drift_dir: Path, runs_dir: Path, train_subsample: int | None = None, n_boot: int = N_BOOT,
            seed: int = 0, n_perm: int = N_PERM) -> dict:
    """Relate each drift summary to the OOD F1 loss against frozen_last (see the module docstring)."""
    from rnaft.report import load_runs, select_subsample

    drifts = [json.loads(p.read_text()) for p in sorted(Path(drift_dir).glob("*.drift.json"))
              if not p.name.startswith(".")]
    drifts = [d for d in drifts if d["config"].get("train_subsample") == train_subsample]
    if not drifts:
        raise ValueError(f"no drift files for train_subsample={train_subsample} in {drift_dir}")
    datasets = {d["config"]["dataset"] for d in drifts}
    if len(datasets) != 1:
        raise ValueError(f"drift files from several datasets: {sorted(datasets)}")
    ood_splits = OOD_SPLITS[datasets.pop()]
    probe_hashes = {(s, p["ids_sha256"]) for d in drifts for s, p in d["probes"].items()}
    if len(probe_hashes) != len({s for s, _ in probe_hashes}):
        raise ValueError("drift files used different probe sets (n_probe or data differ); recompute them alike")
    references = frozen_reference(select_subsample(load_runs(runs_dir), train_subsample), ood_splits)
    baselines, baseline_notes = load_baselines(drift_dir, drifts, train_subsample)

    rows = []
    for d in drifts:
        model = d["config"]["model"]
        if model not in references:
            raise ValueError(f"no {REFERENCE_ARM} runs of {model} in {runs_dir}")
        ref, scores = references[model], d["run_scores"]
        row = {"run": d["run_name"], "model": model, "arm": d["config"]["arm"], "lr": d["config"]["lr"],
               "seed": d["config"]["seed"], "ood_f1": scores["ood"], "ref_ood_f1": ref["ood"],
               "ood_loss_vs_frozen": ref["ood"] - scores["ood"], "id_gain_vs_frozen": scores["test_id"] - ref["test_id"],
               "retention": scores["ood"] / scores["test_id"] if scores["test_id"] > 0 else float("nan")}
        for (probe, summary), value in drift_measures(d, ood_splits).items():
            row[f"{probe}:{summary}"] = value
        row["in_primary_set"] = d["config"]["arm"] in PRIMARY_ARMS
        row["has_knn"] = "knn" in d
        rows.append(row)

    measure_keys = [k for k in rows[0] if ":" in k]
    pooled = [r for r in rows if r["in_primary_set"]]  # the pre-registered arms; rank arms only per arm
    correlations = []
    late = sorted({r["model"] for r in pooled} & set(LATE_MODELS) - set(STRUCTURE_SUPERVISED_MODELS))
    # "all" pools the originally registered models only, so a late model (RNA-FM, RNAErnie) never changes those rows;
    # with late models present, "all_with_late" pools every sequence-only model (exploratory, like every correlation row);
    # structRFM (structure-supervised) is never pooled, so neither scope changes when its runs arrive
    for scope in ["all"] + sorted({r["model"] for r in pooled}) + (["all_with_late"] if late else []):
        subset = [r for r in pooled if (scope == "all" and r["model"] not in LATE_MODELS)
                  or (scope == "all_with_late" and r["model"] not in STRUCTURE_SUPERVISED_MODELS)
                  or r["model"] == scope]
        for key in measure_keys:
            x = np.array([r[key] for r in subset], dtype=float)
            y = np.array([r["ood_loss_vs_frozen"] for r in subset])
            keep = np.isfinite(x)  # kNN summaries are NaN for schema-1 files; CKA rows keep every run
            if not keep.any():
                continue  # no run has this measure (only schema-1 files): no row
            probe, summary = key.split(":")
            correlations.append({"scope": scope, "probe": probe, "summary": summary, "n_runs": int(keep.sum()),
                                 "warning_signal": probe == "val", "role": "exploratory",
                                 **bootstrap_spearman(x[keep], y[keep], n_boot, seed)})
    return {
        "note": ("Primary (pre-registered, one per model, arms full/lp_ft/lora): partial Spearman of the val-probe "
                 "drift_mean (CKA) with the OOD F1 loss against frozen_last, controlling for the ID gain, "
                 "Freedman-Lane permutation p; companion: drift vs retention. primary_robustness: the same "
                 "statistic with kNN drift, a robustness check, not pre-registered. Baselines (random untrained "
                 "model, trained random_init run) give the scale of drift. Within-arm correlations, profiles, "
                 "layers and every `correlations` row are exploratory. Correlational over a handful of runs, "
                 "not causal."),
        "train_subsample": train_subsample,
        "ood_splits": list(ood_splits),
        "references": references,
        "runs": rows,
        "primary": primary_tests(rows, n_perm, seed),
        "primary_robustness": primary_tests(rows, n_perm, seed, ROBUSTNESS_MEASURE, ROBUSTNESS_ROLE),
        "within_arm": within_arm_tests(rows, n_perm, seed),
        "cka_profiles": cka_profiles(drifts, baselines),
        "baselines": baseline_rows(baselines),
        "baseline_notes": baseline_notes,
        "layers": layer_table(drifts, baselines),
        "correlations": correlations,
    }


def write_analysis(result: dict, out_dir: Path) -> None:
    """analysis.json (everything) and one CSV per table in `out_dir`: analysis_runs, _correlations, _primary,
    _primary_knn (the kNN robustness check), _within_arm, _cka_profiles, _baselines, _layers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_dir / "analysis.json", result)
    for name, key in (("analysis_runs.csv", "runs"), ("analysis_correlations.csv", "correlations"),
                      ("analysis_primary.csv", "primary"), ("analysis_primary_knn.csv", "primary_robustness"),
                      ("analysis_within_arm.csv", "within_arm"), ("analysis_cka_profiles.csv", "cka_profiles"),
                      ("analysis_baselines.csv", "baselines"), ("analysis_layers.csv", "layers")):
        rows = result.get(key) or []
        if not rows:
            continue
        with open(out_dir / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", type=Path, help="one run JSON (full, lp_ft or a LoRA arm, with a checkpoint)")
    target.add_argument("--runs-dir", type=Path, help="batch: every full / lp_ft / LoRA run with a checkpoint")
    parser.add_argument("--analyze", action="store_true",
                        help="with --runs-dir (where frozen_last's runs are): correlate the drift files with OOD loss")
    parser.add_argument("--baselines", action="store_true",
                        help="with --runs-dir: only the random-model baseline files of every model there")
    parser.add_argument("--drift-dir", type=Path, help="default: the runs directory's sibling drift/")
    parser.add_argument("--train-subsample", type=int, help="analysis: the runs' train subsample (CHANRG: 30000)")
    parser.add_argument("--n-probe", type=int, default=DEFAULT_N_PROBE, help="probe sequences per split")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--data-root", type=Path, help="default: the run's data_root, else the dataset's default")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.analyze:
        if not args.runs_dir:
            parser.error("--analyze needs --runs-dir")
        drift_dir = args.drift_dir or args.runs_dir.parent / "drift"
        result = analyze(drift_dir, args.runs_dir, args.train_subsample, args.n_boot)
        write_analysis(result, drift_dir)
        for row in result["primary"]:
            print(f"PRIMARY {row['model']:13s} partial rho {row['rho_partial']:+.2f} p_perm {row['p_perm']:.4f} "
                  f"(n={row['n_runs']}); vs retention rho {row['rho_retention']:+.2f} p_perm "
                  f"{row['p_perm_retention']:.4f}")
        for row in result["primary_robustness"]:
            print(f"ROBUSTNESS (kNN drift, not pre-registered) {row['model']:13s} partial rho "
                  f"{row['rho_partial']:+.2f} p_perm {row['p_perm']:.4f} (n={row['n_runs']}, "
                  f"{row['n_runs_without_measure']} without kNN)")
        print("baselines (1 - mean over layers, val probe):")
        for row in result["baselines"]:
            if row["probe"] == "val":
                print(f"{row['model']:13s} {row['baseline']:17s} CKA drift {row['drift_mean']:.3f}  "
                      f"kNN drift {row['knn_drift_mean']:.3f}")
        for note in result["baseline_notes"]:
            print(f"note: {note}")
        print("exploratory:")
        for row in result["correlations"]:
            if row["scope"] == "all" and row["summary"] in ("drift_mean", "knn_drift_mean", "rel_change_total"):
                print(f"{row['probe']:10s} {row['summary']:18s} rho {row['spearman']:+.2f} "
                      f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] n={row['n_runs']}"
                      f"{'  (warning signal)' if row['warning_signal'] else ''}")
        return
    if args.baselines:
        if not args.runs_dir:
            parser.error("--baselines needs --runs-dir")
        failed = baselines_batch(args.runs_dir, args.n_probe, args.drift_dir, args.data_root, args.device)
        if failed:
            print(f"baselines finished with {len(failed)} failure(s): {'; '.join(failed)}", flush=True)
            raise SystemExit(1)
        return
    if args.run:
        drift_run(args.run, args.n_probe, args.drift_dir, args.data_root, args.device)
        return
    failed = run_batch(args.runs_dir, args.n_probe, args.drift_dir, args.data_root, args.device)
    if failed:
        print(f"drift finished with {len(failed)} failure(s): {', '.join(failed)}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
