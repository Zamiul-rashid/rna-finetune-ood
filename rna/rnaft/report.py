"""Pilot report: result table, paired bootstrap against `full`, and learning curves (SPEC_pilot.md, "Outputs").

Reads every run file in a runs directory (all workers' files gathered in one place) and writes to the
report directory:
    table.csv, table.md   per model x arm at the chosen LR: mean +- sd over seeds of val, test_id and
                          test_ood F1 (exact pairs), test_id / test_ood F1 with +-1 shift, and retention
                          (test_ood F1 / test_id F1, computed per seed, then mean +- sd); plus vienna
    bootstrap.csv         for every arm minus `full` of the same model (onehot and vienna are compared with
                          each model's full): paired bootstrap over sequences of the seed-averaged per-sequence
                          F1, for test_ood F1 and for retention
    learning_curves.png   val F1 per epoch at the chosen LR, one panel per model, every seed drawn

Chosen LR: the val-best seed-0 LR of the screen (rnaft.grid.select_lr), the rule the seeds phase uses.
Paired bootstrap: each of N_BOOT resamples draws test_ood sequences with replacement (and, for retention,
test_id sequences independently, since the two test sets hold different sequences); both arms are scored on
the same draw. Reported: the point estimate on the full sets, the 2.5 / 97.5 percentiles of the resampled
differences, and a two-sided bootstrap p-value (twice the smaller tail mass at zero, capped at 1).

Several OOD splits (CHANRG: test_genA, test_genC, test_genF). The dataset of a runs directory comes from
the run configs (`config.dataset`, absent in bpRNA runs) or, failing that, from the split names in `results`;
mixing datasets in one directory is an error. With one OOD split (bpRNA) every file is exactly the pilot's.
With several, the table has per split F1 and retention ({split}_f1_*, {split}_retention_*), plus the
OOD mean (rnaft metric): per run, the unweighted mean over the OOD splits of the split-level mean F1 (CHANRG's
definition of the OOD mean, Chen et al. 2026, "the unweighted mean across GenA, GenC, and GenF"), then mean +-
sd over seeds; ood_mean retention is that mean divided by test_id F1. It is *not* CHANRG's number: every
per-sequence F1 uses rnaft's metric (one partner per base, |i - j| >= 4, the val-calibrated threshold, a
sequence with no true and no predicted pair scores 1) on rnaft's 512-nt-capped splits, whereas CHANRG thresholds
every cell at 0.5, evaluates at full length and excludes every sequence without reference pairs from the mean
(the author's convention, communication from the authors of CHANRG). A second column,
`ood_mean_f1_no_ref_excluded`, applies only that last convention: it drops, per split, every sequence with no
true pair, whatever was predicted (true pair counts come from the prepared split files under `--data-root`).

bootstrap.csv then has, per arm, `{split}_f1`, `{split}_retention`, `ood_mean_f1` and `ood_mean_retention`;
each OOD split is resampled on its own (the OOD mean is the mean of the three resampled split means), test_id
once per resample, n_ood is the split's size (sum for ood_mean). The sequence-level interval (ci_low, ci_high,
p_two_sided) treats sequences as independent, which they are not within an Rfam family. So every row also
has a family-cluster interval (`ci_low_family`, `ci_high_family`, `p_two_sided_family`): a two-stage bootstrap
that, in every split, draws the split's families with replacement and then each drawn family's sequences with
replacement (paired: both arms share the draw), with the families from the prepared files; n_families_id and
n_families_ood give the cluster counts. `per_family_{split}.csv` (one per OOD split) holds, per model x arm
at the chosen LR, every family's size and mean seed-averaged F1.

**Extended statistics** (audit 2026-11-20, README sections 6 and 9; written by default for CHANRG, for bpRNA only
with `--extended`, so the pilot's report files stay exactly as they were):
    table.csv / table.md  (CHANRG) family-macro F1 next to the sequence-weighted mean: per run, the mean over the
                          split's families of each family's mean per-sequence F1 (every family weighs the same),
                          `{split}_f1_family_macro_*` and `ood_mean_f1_family_macro_*`
    bootstrap_two_level.csv  every arm minus `full`, every metric of bootstrap.csv, with seed variance included: a
                          two-level bootstrap that, in each resample, draws each arm's seeds with replacement and then
                          the sequences (and, CHANRG, the families: `*_family` columns) shared by both arms; also the
                          sd over seeds of the run-level metric for both arms, the Kish effective number of families
                          of the split, and a `role`: primary (see below), descriptive (CHANRG per-split rows: GenF has
                          ~4 effective families, GenC ~5, so their intervals are descriptive), or exploratory
    primary_contrasts.csv the pre-registered primary contrasts (PRIMARY_ARMS minus `full`, per model, on the OOD mean
                          for CHANRG, on test_ood for bpRNA) with Holm-adjusted p-values over the rows of the file;
                          p from the two-level bootstrap (CHANRG: seeds then families; bpRNA: seeds then sequences,
                          as bpRNA-new has no family labels); CHANRG rows also carry the pooled per-family test.
                          Holm families (README section 9 and its RNA-FM addendum): the models of the original
                          pre-registration form one family, exactly as registered; a model registered later
                          (rnaft.grid.LATE_MODELS: RNA-FM, structRFM, RNAErnie) forms its own family over its own
                          rows, so it never changes the registered models' p_holm. When such rows exist, a
                          sensitivity file primary_contrasts_holm_all_models.csv (same columns) adjusts every
                          model's rows at once.
                          Equivalence (pre-registered 2026-11-21, README section 9): a "keeps" / "recovers" /
                          "matches" claim needs TOST with margin EQUIVALENCE_MARGIN = 0.01 F1 on the same paired
                          difference, i.e. the 90% two-level interval (same resamples, same level as p) inside
                          [-0.01, +0.01]: columns equivalence_margin, ci90_low, ci90_high, p_tost, equivalent,
                          equivalence_verdict. bootstrap_two_level.csv carries the same quantities for every F1 row
                          (ci90_*, p_tost, equivalent, and `_family` on CHANRG); retention rows have none (a ratio)
    pooled_family_tests.csv  (CHANRG) per model, every arm minus `full` over all Gen families pooled (GenA, GenC and
                          GenF families, each family once): the family-macro difference, a paired cluster bootstrap
                          over the pooled families, the Wilcoxon signed-rank test, and how many families each side
                          wins (overall and per split, e.g. GenF "k of 10")
    split_families.csv    (CHANRG) per split: sequences, families, Kish effective families ((sum n)^2 / sum n^2) and
                          the largest family's share
Diverged runs (pre-registered rule, rnaft.divergence): whenever the extended statistics are written (CHANRG by
default, bpRNA with `--extended`), a flagged run is never the selected LR (unless every seed-0 run of its cell is
flagged) and is left out of every seed mean, bootstrap and contrast of the report. Without them nothing changes. On
the bpRNA pilot no flagged run sits at a selected LR, so its files are byte-identical either way.
`--analysis` (opt-in, implies `--extended`) also writes the per-LR table, the OOD-oracle sensitivity, the
threshold-free scores, the accuracy-on-the-line figure and the diverged-run table into `<report dir>/extended/`
(rnaft.analysis). It is a separate flag so the report directory's existing file set is unchanged without it.
A CHANRG report without the ViennaRNA run (E6) says so on stderr and in table.md.

Train subsample: runs trained on a family-stratified subsample record `config.train_subsample`; a report
reads only the runs with the requested subsample (`--train-subsample N`, default none), plus vienna, which
trains nothing.

CLI: `python -m rnaft.report` (pilot) or `python -m rnaft.report --smoke` (results/smoke/);
`python -m rnaft.report --dataset chanrg [--train-subsample 30000] [--smoke] [--data-root rna/data/chanrg]`;
`--extended` adds the extended statistics to a bpRNA report; `--analysis` adds `extended/` (either dataset)
reads results/chanrg/runs (results/chanrg/smoke/runs) and writes results/chanrg/report[_tr30000]
(results/chanrg/smoke/report...). The bpRNA report reads no data files and writes exactly the pilot's files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from rnaft.data import DATASETS, DEFAULT_DATASET, OOD_SPLITS, RNA_ROOT, default_data_root, load_split, results_base
from rnaft.divergence import apply_rule, flagged_keys
from rnaft.grid import ARMS, LATE_MODELS, MODELS, SCREEN_SEED, select_lr

PILOT_DIR = RNA_ROOT / "results" / "pilot"
SMOKE_DIR = RNA_ROOT / "results" / "smoke"
N_BOOT = 10_000
BOOT_CHUNK = 500  # resamples drawn at once; bounds memory to BOOT_CHUNK x n_sequences indices
REFERENCE_ARM = "full"

TABLE_COLUMNS = [
    "model", "arm", "lr", "n_seeds", "val_f1_mean", "val_f1_sd", "test_id_f1_mean", "test_id_f1_sd",
    "test_ood_f1_mean", "test_ood_f1_sd", "retention_mean", "retention_sd", "test_id_f1_shift_mean",
    "test_ood_f1_shift_mean", "best_epoch_mean", "epochs_run_mean", "threshold_mean", "threshold_edge_runs",
]
SINGLE_OOD = ("test_ood",)  # bpRNA: the pilot's column and metric names
BOOT_COLUMNS = [
    "model", "arm", "reference", "metric", "estimate", "ci_low", "ci_high", "p_two_sided", "n_id", "n_ood",
    "n_seeds_arm", "n_seeds_reference",
]
# several OOD splits (CHANRG): the family-cluster interval next to the sequence-level one
CLUSTER_BOOT_COLUMNS = BOOT_COLUMNS + [
    "ci_low_family", "ci_high_family", "p_two_sided_family", "n_families_id", "n_families_ood",
]
PER_FAMILY_COLUMNS = ["model", "arm", "lr", "n_seeds", "family", "n", "f1_mean"]
# extended statistics (module docstring)
PRIMARY_ARMS = ("frozen_last", "lp_ft")  # pre-registered primary contrasts: each minus `full`, per model
# Pre-registered equivalence margin (README section 9): a "keeps" / "recovers" / "matches" claim on an F1 difference
# needs the 90% two-level interval inside [-EQUIVALENCE_MARGIN, +EQUIVALENCE_MARGIN] (TOST at alpha 0.05).
EQUIVALENCE_MARGIN = 0.01
TWO_LEVEL_COLUMNS = [
    "model", "arm", "reference", "metric", "role", "estimate", "ci_low", "ci_high", "p_two_sided", "n_id", "n_ood",
    "n_seeds_arm", "n_seeds_reference", "sd_seeds_arm", "sd_seeds_reference",
    "ci90_low", "ci90_high", "p_tost", "equivalent",
]
TWO_LEVEL_FAMILY_COLUMNS = TWO_LEVEL_COLUMNS + ["ci_low_family", "ci_high_family", "p_two_sided_family",
                                                "kish_families_ood", "ci90_low_family", "ci90_high_family",
                                                "p_tost_family", "equivalent_family"]
PRIMARY_COLUMNS = [
    "model", "arm", "reference", "metric", "estimate", "ci_low", "ci_high", "p_two_level", "level", "p_holm",
    "n_seeds_arm", "n_seeds_reference", "sd_seeds_arm", "sd_seeds_reference", "pooled_family_macro_diff",
    "pooled_family_p_wilcoxon", "pooled_family_n",
    "equivalence_margin", "ci90_low", "ci90_high", "p_tost", "equivalent", "equivalence_verdict",
]
POOLED_COLUMNS = [
    "model", "arm", "reference", "role", "n_families", "n_arm_better", "n_reference_better", "n_ties",
    "macro_diff", "ci_low", "ci_high", "p_bootstrap", "wilcoxon_statistic", "p_wilcoxon",
]
SPLIT_FAMILY_COLUMNS = ["split", "n_seqs", "n_families", "kish_effective_families", "largest_family",
                        "largest_family_share"]
CLUSTER_DRAWS_PER_CHUNK = 2_000_000  # bounds the memory of one chunk of family-cluster resamples


def load_runs(runs_dir: Path) -> list[dict]:
    """Every result file in `runs_dir` (temporary files from interrupted writes are ignored)."""
    return [json.loads(path.read_text()) for path in sorted(Path(runs_dir).glob("*.json"))
            if not path.name.startswith(".")]


def run_dataset(run: dict) -> str:
    """Dataset of a run: `config.dataset` if present, else the dataset whose OOD splits are all in `results`
    (bpRNA run files and vienna files carry no dataset key)."""
    if run["config"].get("dataset"):
        return run["config"]["dataset"]
    for dataset in DATASETS:
        if all(split in run["results"] for split in OOD_SPLITS[dataset]):
            return dataset
    raise ValueError(f"{run.get('name', run['config'])}: no known OOD split in {sorted(run['results'])}")


def dataset_of(runs: list[dict]) -> str:
    """The one dataset of the runs; ValueError if they come from more than one."""
    datasets = {run_dataset(run) for run in runs}
    if len(datasets) != 1:
        raise ValueError(f"runs from several datasets in one directory: {sorted(datasets)}")
    return datasets.pop()


def ood_splits_of(runs: list[dict]) -> tuple[str, ...]:
    """The OOD splits of the runs' dataset; ValueError if the runs come from more than one dataset."""
    return OOD_SPLITS[dataset_of(runs)]


def load_split_info(data_root: Path, splits: tuple[str, ...]) -> dict[str, dict[str, tuple[int, str]]]:
    """split -> sequence id -> (number of true pairs, family) from the prepared split files.

    A sequence without a family annotation is its own cluster (family `id:<sequence id>`).
    """
    info = {}
    for split in splits:
        try:
            examples = load_split(split, Path(data_root))
        except FileNotFoundError as err:
            raise FileNotFoundError(f"{err}. The report needs the prepared {split} file for true pair counts and "
                                    f"families; pass --data-root") from None
        info[split] = {ex.id: (len(ex.pairs), (ex.meta or {}).get("family") or f"id:{ex.id}") for ex in examples}
    return info


def lookup(info: dict[str, tuple[int, str]], split: str, ids: list[str]) -> list[tuple[int, str]]:
    """(true pair count, family) of each id; ValueError naming the first id missing from the prepared split."""
    missing = [seq_id for seq_id in ids if seq_id not in info]
    if missing:
        raise ValueError(f"{split}: {len(missing)} run sequence id(s) not in the prepared split file, e.g. "
                         f"{missing[0]!r}: wrong --data-root?")
    return [info[seq_id] for seq_id in ids]


def split_f1_no_ref_excluded(result: dict, split: str, info: dict[str, tuple[int, str]]) -> float:
    """Mean per-sequence F1 of one run's split without the sequences that have no reference (true) pair,
    whatever was predicted: the CHANRG author's convention (communication from the authors of CHANRG). Under
    rnaft's metric those sequences score 1 (no prediction) or 0 (some prediction); both are dropped."""
    n_true = np.array([n for n, _ in lookup(info, split, result["ids"])])
    f1 = np.asarray(result["per_seq_f1"], dtype=float)
    keep = n_true > 0
    return float(f1[keep].mean()) if keep.any() else float("nan")


def ood_mean_no_ref_excluded(run: dict, ood_splits: tuple[str, ...], split_info: dict) -> float:
    """Unweighted mean over the OOD splits of split_f1_no_ref_excluded."""
    return float(np.mean([split_f1_no_ref_excluded(run["results"][split], split, split_info[split])
                          for split in ood_splits]))


def family_macro_f1(result: dict, split: str, info: dict[str, tuple[int, str]]) -> float:
    """Family-macro F1 of one run's split: the mean over families of each family's mean per-sequence F1, so every
    family weighs the same (the sequence-weighted mean is `result["f1"]`)."""
    families = [fam for _, fam in lookup(info, split, result["ids"])]
    by_family: dict[str, list[float]] = defaultdict(list)
    for fam, f1 in zip(families, result["per_seq_f1"]):
        by_family[fam].append(f1)
    return float(np.mean([np.mean(v) for v in by_family.values()]))


def select_subsample(runs: list[dict], train_subsample: int | None) -> list[dict]:
    """Runs trained on the requested train subsample (None: the full train split), plus vienna."""
    return [run for run in runs
            if run["config"]["arm"] == "vienna" or run["config"].get("train_subsample") == train_subsample]


def group_runs(runs: list[dict]) -> dict[tuple[str, str], dict[float, dict[int, dict]]]:
    """(model, arm) -> lr -> seed -> run."""
    grouped: dict[tuple[str, str], dict[float, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for run in runs:
        config = run["config"]
        grouped[(config["model"], config["arm"])][config["lr"]][config["seed"]] = run
    return grouped


def chosen_seeds(by_lr: dict[float, dict[int, dict]]) -> tuple[float, list[dict]]:
    """The val-best seed-0 LR and all seeds run at it (sorted by seed)."""
    screen = {lr: seeds[SCREEN_SEED]["results"]["val"]["f1"] for lr, seeds in by_lr.items() if SCREEN_SEED in seeds}
    lr = select_lr(screen) if screen else min(by_lr)
    return lr, [by_lr[lr][seed] for seed in sorted(by_lr[lr])]


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and sample sd (ddof 1; NaN with fewer than two values)."""
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")


def retention(run: dict, split: str = "test_ood") -> float:
    """OOD-split F1 / test_id F1 of one run (NaN if test_id F1 is 0, as in degenerate smoke runs)."""
    test_id = run["results"]["test_id"]["f1"]
    return run["results"][split]["f1"] / test_id if test_id > 0 else float("nan")


def ood_mean(run: dict, ood_splits: tuple[str, ...]) -> float:
    """OOD mean (rnaft metric) of one run: the unweighted mean of the OOD splits' mean F1 (CHANRG's definition
    of the OOD mean, applied to rnaft's per-sequence F1; see the module docstring)."""
    return float(np.mean([run["results"][split]["f1"] for split in ood_splits]))


def ood_mean_retention(run: dict, ood_splits: tuple[str, ...]) -> float:
    """OOD mean / test_id F1 of one run (NaN if test_id F1 is 0)."""
    test_id = run["results"]["test_id"]["f1"]
    return ood_mean(run, ood_splits) / test_id if test_id > 0 else float("nan")


def retention_key(split: str, ood_splits: tuple[str, ...]) -> str:
    """Column / metric stem of a split's retention: `retention` with one OOD split (the pilot's name),
    `{split}_retention` with several."""
    return "retention" if len(ood_splits) == 1 else f"{split}_retention"


def table_columns(ood_splits: tuple[str, ...] = SINGLE_OOD) -> list[str]:
    """CSV columns: the pilot's TABLE_COLUMNS for bpRNA; per OOD split F1, retention and the OOD mean otherwise."""
    if tuple(ood_splits) == SINGLE_OOD:
        return TABLE_COLUMNS
    columns = ["model", "arm", "lr", "n_seeds", "val_f1_mean", "val_f1_sd", "test_id_f1_mean", "test_id_f1_sd"]
    for split in ood_splits:
        columns += [f"{split}_f1_mean", f"{split}_f1_sd", f"{split}_f1_family_macro_mean",
                    f"{split}_f1_family_macro_sd", f"{split}_retention_mean", f"{split}_retention_sd"]
    columns += ["ood_mean_f1_mean", "ood_mean_f1_sd", "ood_mean_f1_family_macro_mean", "ood_mean_f1_family_macro_sd",
                "ood_mean_retention_mean", "ood_mean_retention_sd",
                "ood_mean_f1_no_ref_excluded_mean", "ood_mean_f1_no_ref_excluded_sd",
                "test_id_f1_shift_mean", *[f"{split}_f1_shift_mean" for split in ood_splits],
                "best_epoch_mean", "epochs_run_mean", "threshold_mean", "threshold_edge_runs"]
    return columns


def cell_order(key: tuple[str, str]) -> tuple[int, int]:
    """Sort key: models in MODELS order (`none` first), arms in ARMS order."""
    model, arm = key
    return (MODELS.index(model) + 1 if model in MODELS else 0, ARMS.index(arm) if arm in ARMS else len(ARMS))


def table_rows(grouped, ood_splits: tuple[str, ...] = SINGLE_OOD, split_info: dict | None = None) -> list[dict]:
    """One row per model x arm at its chosen LR (keys: table_columns(ood_splits)). With several OOD splits,
    `split_info` (load_split_info) gives the OOD mean without no-reference sequences; without it that column is
    NaN."""
    rows = []
    for key in sorted(grouped, key=cell_order):
        lr, runs = chosen_seeds(grouped[key])
        res = [run["results"] for run in runs]
        row = {"model": key[0], "arm": key[1], "lr": lr, "n_seeds": len(runs)}
        for split in ("val", "test_id", *ood_splits):
            row[f"{split}_f1_mean"], row[f"{split}_f1_sd"] = mean_sd([r[split]["f1"] for r in res])
        for split in ood_splits:
            stem = retention_key(split, ood_splits)
            row[f"{stem}_mean"], row[f"{stem}_sd"] = mean_sd([retention(run, split) for run in runs])
        if len(ood_splits) > 1:
            row["ood_mean_f1_mean"], row["ood_mean_f1_sd"] = mean_sd([ood_mean(run, ood_splits) for run in runs])
            row["ood_mean_retention_mean"], row["ood_mean_retention_sd"] = mean_sd(
                [ood_mean_retention(run, ood_splits) for run in runs])
            row["ood_mean_f1_no_ref_excluded_mean"], row["ood_mean_f1_no_ref_excluded_sd"] = (
                mean_sd([ood_mean_no_ref_excluded(run, ood_splits, split_info) for run in runs]) if split_info
                else (float("nan"), float("nan")))
            nan2 = (float("nan"), float("nan"))
            for split in ood_splits:
                row[f"{split}_f1_family_macro_mean"], row[f"{split}_f1_family_macro_sd"] = (
                    mean_sd([family_macro_f1(run["results"][split], split, split_info[split]) for run in runs])
                    if split_info else nan2)
            row["ood_mean_f1_family_macro_mean"], row["ood_mean_f1_family_macro_sd"] = (
                mean_sd([float(np.mean([family_macro_f1(run["results"][s], s, split_info[s]) for s in ood_splits]))
                         for run in runs]) if split_info else nan2)
        for split in ("test_id", *ood_splits):
            row[f"{split}_f1_shift_mean"] = mean_sd([r[split]["f1_shift"] for r in res])[0]
        for field in ("best_epoch", "epochs_run", "threshold"):
            values = [run[field] for run in runs if run.get(field) is not None]
            row[f"{field}_mean"] = mean_sd(values)[0] if values else float("nan")
        # runs whose calibrated threshold is 0.05 or 0.95 (older run files have no flag and count as 0)
        row["threshold_edge_runs"] = sum(bool(run.get("threshold_at_edge")) for run in runs)
        rows.append(row)
    return rows


def seed_averaged(runs: list[dict], split: str) -> dict[str, float]:
    """Sequence id -> per-sequence F1 averaged over the runs (seeds)."""
    per_seed = [dict(zip(run["results"][split]["ids"], run["results"][split]["per_seq_f1"])) for run in runs]
    common = set.intersection(*(set(d) for d in per_seed))
    return {seq_id: float(np.mean([d[seq_id] for d in per_seed])) for seq_id in common}


def aligned(a: dict[str, float], b: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Per-sequence F1 of two arms on the sequences both were scored on, in a fixed order."""
    ids = aligned_ids(a, b)
    return np.array([a[i] for i in ids]), np.array([b[i] for i in ids])


def aligned_ids(a: dict[str, float], b: dict[str, float]) -> list[str]:
    """The sequence ids both arms were scored on, in aligned()'s order."""
    return sorted(set(a) & set(b))


def family_codes(families: list[str]) -> np.ndarray:
    """Integer cluster label per sequence (0 .. n_families - 1)."""
    return np.unique(np.asarray(families, dtype=str), return_inverse=True)[1]


def bootstrap_means(values: list[np.ndarray], n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, len(values)) means of each array over the same resampled indices (all arrays have length n)."""
    out = np.empty((n_boot, len(values)))
    for start in range(0, n_boot, BOOT_CHUNK):
        size = min(BOOT_CHUNK, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        out[start:start + size] = np.stack([v[idx].mean(axis=1) for v in values], axis=1)
    return out


def cluster_bootstrap_means(values: list[np.ndarray], groups: np.ndarray, n_boot: int,
                            rng: np.random.Generator) -> np.ndarray:
    """(n_boot, len(values)) means of each array over the same two-stage family-cluster resample.

    One resample draws K families with replacement from the K families in `groups` (integer labels, one per
    element), then, for every drawn copy of a family of size m, m of its elements with replacement; the mean
    is over all drawn elements (so a resample's size varies with the families drawn). Drawing family f c times
    and m_f elements per copy is the same as drawing c * m_f elements of f with replacement, which is how it is
    computed. All arrays share each resample (paired).
    """
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    _, starts, sizes = np.unique(groups[order], return_index=True, return_counts=True)
    k = len(sizes)
    chunk = max(1, min(BOOT_CHUNK, CLUSTER_DRAWS_PER_CHUNK // max(1, len(groups))))
    out = np.empty((n_boot, len(values)))
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        copies = rng.multinomial(k, np.full(k, 1.0 / k), size=size)  # (size, k) times each family is drawn
        draws = copies * sizes  # elements drawn from each family
        totals = draws.sum(axis=1)
        family = np.repeat(np.tile(np.arange(k), size), draws.ravel())
        boot = np.repeat(np.arange(size), totals)
        pos = order[starts[family] + rng.integers(0, sizes[family])]
        for col, v in enumerate(values):
            out[start:start + size, col] = np.bincount(boot, weights=v[pos], minlength=size) / totals
    return out


def summarize_diff(estimate: float, samples: np.ndarray, margin: float | None = None) -> dict:
    """Point estimate, 95% percentile interval and two-sided bootstrap p-value of a difference; with an
    equivalence `margin`, also the TOST quantities of `equivalence` (90% interval, p_tost, equivalent)."""
    if not np.all(np.isfinite(samples)):
        nan = float("nan")
        out = {"estimate": estimate, "ci_low": nan, "ci_high": nan, "p_two_sided": nan}
        if margin is not None:
            out.update({"ci90_low": nan, "ci90_high": nan, "p_tost": nan, "equivalent": False})
        return out
    low, high = np.percentile(samples, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(samples <= 0), np.mean(samples >= 0)))
    out = {"estimate": estimate, "ci_low": float(low), "ci_high": float(high), "p_two_sided": float(p)}
    if margin is not None:
        out.update(equivalence(samples, margin))
    return out


def equivalence(samples: np.ndarray, margin: float = EQUIVALENCE_MARGIN) -> dict:
    """Two one-sided tests (TOST) of |difference| < `margin` from bootstrap resamples of the difference.

    Pre-registered (README section 9): equivalence is shown when the 90% percentile interval of the resampled
    differences lies inside [-margin, +margin] (TOST at alpha 0.05: each one-sided test at 5%). `p_tost` is the
    larger of the two one-sided bootstrap p-values, P(diff <= -margin) and P(diff >= +margin), for reference.
    """
    low, high = np.percentile(samples, [5.0, 95.0])
    p_tost = max(float(np.mean(samples <= -margin)), float(np.mean(samples >= margin)))
    return {"ci90_low": float(low), "ci90_high": float(high), "p_tost": p_tost,
            "equivalent": bool(-margin <= low and high <= margin)}


def paired_bootstrap(arm_ood, ref_ood, arm_id, ref_id, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict]:
    """Arm minus reference for test_ood mean F1 and for retention (ood mean / id mean), paired by sequence."""
    stats = paired_bootstrap_splits({"test_ood": arm_ood}, {"test_ood": ref_ood}, arm_id, ref_id, n_boot, seed)
    return {"test_ood_f1": stats["test_ood_f1"], "retention": stats["test_ood_retention"]}


def paired_bootstrap_splits(arm_oods: dict[str, np.ndarray], ref_oods: dict[str, np.ndarray], arm_id, ref_id,
                            n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict]:
    """Arm minus reference, paired by sequence, for every OOD split (`{split}_f1`, `{split}_retention`) and,
    with several splits, for the OOD mean (`ood_mean_f1`, `ood_mean_retention`).

    Each OOD split is resampled on its own, in the dict's order, then test_id once (with one split this is
    the pilot's draw order, so the numbers are the pilot's). The OOD mean of a resample is the unweighted
    mean of its split means; retention divides by the same resample's test_id mean.
    """
    rng = np.random.default_rng(seed)
    oods = {split: bootstrap_means([arm_oods[split], ref_oods[split]], len(arm_oods[split]), n_boot, rng)
            for split in arm_oods}
    idd = bootstrap_means([arm_id, ref_id], len(arm_id), n_boot, rng)
    return summarize_resamples(arm_oods, ref_oods, arm_id, ref_id, oods, idd)


def paired_cluster_bootstrap_splits(arm_oods: dict[str, np.ndarray], ref_oods: dict[str, np.ndarray], arm_id,
                                    ref_id, ood_groups: dict[str, np.ndarray], id_groups: np.ndarray,
                                    n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict]:
    """paired_bootstrap_splits with the family-cluster resample (cluster_bootstrap_means) in every split:
    each OOD split with its families `ood_groups[split]`, test_id with `id_groups`. Same metrics and keys."""
    rng = np.random.default_rng(seed)
    oods = {split: cluster_bootstrap_means([arm_oods[split], ref_oods[split]], ood_groups[split], n_boot, rng)
            for split in arm_oods}
    idd = cluster_bootstrap_means([arm_id, ref_id], id_groups, n_boot, rng)
    return summarize_resamples(arm_oods, ref_oods, arm_id, ref_id, oods, idd)


def summarize_resamples(arm_oods, ref_oods, arm_id, ref_id, oods: dict[str, np.ndarray],
                        idd: np.ndarray, margin: float | None = None) -> dict[str, dict]:
    """Point estimates on the full sets and intervals from resampled (arm, reference) means: per OOD split
    F1 and retention, and with several splits the OOD mean F1 and retention. With an equivalence `margin` the F1
    metrics (not the retentions, which are ratios) also get the TOST quantities (summarize_diff)."""
    out: dict[str, dict] = {}
    with np.errstate(divide="ignore", invalid="ignore"):  # a resampled test_id mean of 0 gives NaN/inf
        for split, ood in oods.items():
            arm_mean, ref_mean = arm_oods[split].mean(), ref_oods[split].mean()
            out[f"{split}_f1"] = summarize_diff(float(arm_mean - ref_mean), ood[:, 0] - ood[:, 1], margin)
            ret_point = np.float64(arm_mean) / arm_id.mean() - np.float64(ref_mean) / ref_id.mean()
            out[f"{split}_retention"] = summarize_diff(
                float(ret_point), ood[:, 0] / idd[:, 0] - ood[:, 1] / idd[:, 1])
        if len(oods) > 1:
            arm_res = np.mean([ood[:, 0] for ood in oods.values()], axis=0)
            ref_res = np.mean([ood[:, 1] for ood in oods.values()], axis=0)
            arm_point = np.float64(np.mean([arm_oods[split].mean() for split in oods]))
            ref_point = np.float64(np.mean([ref_oods[split].mean() for split in oods]))
            out["ood_mean_f1"] = summarize_diff(float(arm_point - ref_point), arm_res - ref_res, margin)
            out["ood_mean_retention"] = summarize_diff(
                float(arm_point / arm_id.mean() - ref_point / ref_id.mean()),
                arm_res / idd[:, 0] - ref_res / idd[:, 1])
    return out


def bootstrap_rows(grouped, n_boot: int = N_BOOT, ood_splits: tuple[str, ...] = SINGLE_OOD,
                   split_info: dict | None = None) -> list[dict]:
    """Every arm minus `full` of the same model (backbone-free arms against each model's full). With several
    OOD splits and `split_info`, every row also gets the family-cluster interval."""
    if tuple(ood_splits) != SINGLE_OOD:
        return bootstrap_rows_splits(grouped, n_boot, ood_splits, split_info)
    rows = []
    for model in MODELS:
        if (model, REFERENCE_ARM) not in grouped:
            continue
        _, ref_runs = chosen_seeds(grouped[(model, REFERENCE_ARM)])
        for key in sorted(grouped, key=cell_order):
            if key[0] not in (model, "none") or key[1] == REFERENCE_ARM:
                continue
            _, runs = chosen_seeds(grouped[key])
            arm_ood, ref_ood = aligned(seed_averaged(runs, "test_ood"), seed_averaged(ref_runs, "test_ood"))
            arm_id, ref_id = aligned(seed_averaged(runs, "test_id"), seed_averaged(ref_runs, "test_id"))
            for metric, stats in paired_bootstrap(arm_ood, ref_ood, arm_id, ref_id, n_boot).items():
                rows.append({"model": model, "arm": key[1], "reference": f"{model}:{REFERENCE_ARM}",
                             "metric": metric, **stats, "n_id": len(arm_id), "n_ood": len(arm_ood),
                             "n_seeds_arm": len(runs), "n_seeds_reference": len(ref_runs)})
    return rows


def bootstrap_rows_splits(grouped, n_boot: int, ood_splits: tuple[str, ...],
                          split_info: dict | None = None) -> list[dict]:
    """bootstrap_rows for several OOD splits: per split F1 and retention, then the OOD mean; with
    `split_info`, the family-cluster interval and family counts next to the sequence-level ones."""
    rows = []
    for model in MODELS:
        if (model, REFERENCE_ARM) not in grouped:
            continue
        _, ref_runs = chosen_seeds(grouped[(model, REFERENCE_ARM)])
        for key in sorted(grouped, key=cell_order):
            if key[0] not in (model, "none") or key[1] == REFERENCE_ARM:
                continue
            _, runs = chosen_seeds(grouped[key])
            arm_oods, ref_oods, ood_groups = {}, {}, {}
            for split in ood_splits:
                arm_avg, ref_avg = seed_averaged(runs, split), seed_averaged(ref_runs, split)
                arm_oods[split], ref_oods[split] = aligned(arm_avg, ref_avg)
                if split_info:
                    ids = aligned_ids(arm_avg, ref_avg)
                    ood_groups[split] = family_codes([fam for _, fam in lookup(split_info[split], split, ids)])
            arm_id_avg, ref_id_avg = seed_averaged(runs, "test_id"), seed_averaged(ref_runs, "test_id")
            arm_id, ref_id = aligned(arm_id_avg, ref_id_avg)
            n_ood = {split: len(values) for split, values in arm_oods.items()}
            cluster = {}
            if split_info:
                id_ids = aligned_ids(arm_id_avg, ref_id_avg)
                id_groups = family_codes([fam for _, fam in lookup(split_info["test_id"], "test_id", id_ids)])
                cluster = paired_cluster_bootstrap_splits(arm_oods, ref_oods, arm_id, ref_id, ood_groups, id_groups,
                                                          n_boot)
                n_fam = {split: len(np.unique(groups)) for split, groups in ood_groups.items()}
            for metric, stats in paired_bootstrap_splits(arm_oods, ref_oods, arm_id, ref_id, n_boot).items():
                split = metric.rsplit("_", 1)[0]
                row = {"model": model, "arm": key[1], "reference": f"{model}:{REFERENCE_ARM}",
                       "metric": metric, **stats, "n_id": len(arm_id),
                       "n_ood": n_ood.get(split, sum(n_ood.values())),
                       "n_seeds_arm": len(runs), "n_seeds_reference": len(ref_runs)}
                if cluster:
                    family = cluster[metric]
                    row.update({"ci_low_family": family["ci_low"], "ci_high_family": family["ci_high"],
                                "p_two_sided_family": family["p_two_sided"],
                                "n_families_id": len(np.unique(id_groups)),
                                "n_families_ood": n_fam.get(split, sum(n_fam.values()))})
                rows.append(row)
    return rows


def per_family_rows(grouped, split: str, info: dict[str, tuple[int, str]]) -> list[dict]:
    """Per model x arm at its chosen LR and per family of `split`: the family's size and the mean of its
    sequences' seed-averaged F1 (rnaft metric). Families in order of size (largest first), then name."""
    rows = []
    for key in sorted(grouped, key=cell_order):
        lr, runs = chosen_seeds(grouped[key])
        averaged = seed_averaged(runs, split)
        ids = sorted(averaged)
        by_family: dict[str, list[float]] = defaultdict(list)
        for seq_id, (_, family) in zip(ids, lookup(info, split, ids)):
            by_family[family].append(averaged[seq_id])
        for family in sorted(by_family, key=lambda f: (-len(by_family[f]), f)):
            rows.append({"model": key[0], "arm": key[1], "lr": lr, "n_seeds": len(runs), "family": family,
                         "n": len(by_family[family]), "f1_mean": float(np.mean(by_family[family]))})
    return rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Plain CSV with a header; floats at full precision."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def pm(mean: float, sd: float) -> str:
    """`0.623 +- 0.004`, or the mean alone when sd is undefined (one seed)."""
    return f"{mean:.3f}" if np.isnan(sd) else f"{mean:.3f} ± {sd:.3f}"


def table_markdown(rows: list[dict], ood_splits: tuple[str, ...] = SINGLE_OOD) -> str:
    """The headline table as Markdown (one OOD split: the pilot's layout)."""
    if tuple(ood_splits) != SINGLE_OOD:
        return table_markdown_splits(rows, ood_splits)
    lines = [
        "| model | arm | lr | seeds | val F1 | test_id F1 | test_ood F1 | retention (ood/id) | "
        "test_id F1 ±1 | test_ood F1 ±1 | epochs (best / run) | threshold (runs at edge) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        epochs = "-" if np.isnan(r["best_epoch_mean"]) else f"{r['best_epoch_mean']:.1f} / {r['epochs_run_mean']:.1f}"
        threshold = "n/a" if np.isnan(r["threshold_mean"]) else f"{r['threshold_mean']:.2f} ({r['threshold_edge_runs']})"
        lines.append(
            f"| {r['model']} | {r['arm']} | {r['lr']:g} | {r['n_seeds']} | {pm(r['val_f1_mean'], r['val_f1_sd'])} | "
            f"{pm(r['test_id_f1_mean'], r['test_id_f1_sd'])} | {pm(r['test_ood_f1_mean'], r['test_ood_f1_sd'])} | "
            f"{pm(r['retention_mean'], r['retention_sd'])} | {r['test_id_f1_shift_mean']:.3f} | "
            f"{r['test_ood_f1_shift_mean']:.3f} | {epochs} | {threshold} |"
        )
    return "\n".join(lines) + "\n"


def table_markdown_splits(rows: list[dict], ood_splits: tuple[str, ...]) -> str:
    """Markdown table for several OOD splits: F1 per split, the OOD mean and the retentions (split / test_id)."""
    short = [split.removeprefix("test_") for split in ood_splits]
    header = (["model", "arm", "lr", "seeds", "val F1", "test_id F1"] + [f"{name} F1" for name in short]
              + ["OOD mean (rnaft metric)", "OOD mean, author convention: no-reference seqs excluded",
                 "OOD mean (rnaft metric) / id"]
              + [f"{name} / id" for name in short] + ["epochs (best / run)", "threshold (runs at edge)"])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        epochs = "-" if np.isnan(r["best_epoch_mean"]) else f"{r['best_epoch_mean']:.1f} / {r['epochs_run_mean']:.1f}"
        threshold = "n/a" if np.isnan(r["threshold_mean"]) else f"{r['threshold_mean']:.2f} ({r['threshold_edge_runs']})"
        cells = [r["model"], r["arm"], f"{r['lr']:g}", str(r["n_seeds"]), pm(r["val_f1_mean"], r["val_f1_sd"]),
                 pm(r["test_id_f1_mean"], r["test_id_f1_sd"])]
        cells += [pm(r[f"{split}_f1_mean"], r[f"{split}_f1_sd"]) for split in ood_splits]
        no_ref = ("n/a" if np.isnan(r["ood_mean_f1_no_ref_excluded_mean"])
                  else pm(r["ood_mean_f1_no_ref_excluded_mean"], r["ood_mean_f1_no_ref_excluded_sd"]))
        cells += [pm(r["ood_mean_f1_mean"], r["ood_mean_f1_sd"]), no_ref,
                  pm(r["ood_mean_retention_mean"], r["ood_mean_retention_sd"])]
        cells += [pm(r[f"{split}_retention_mean"], r[f"{split}_retention_sd"]) for split in ood_splits]
        cells += [epochs, threshold]
        lines.append("| " + " | ".join(cells) + " |")
    macro = ["", "Family-macro F1 (every family weighs the same; sequence-weighted above):", "",
             "| " + " | ".join(["model", "arm"] + [f"{name} F1, family-macro" for name in short]
                               + ["OOD mean, family-macro"]) + " |", "|" + "---|" * (len(short) + 3)]
    for r in rows:
        if "ood_mean_f1_family_macro_mean" not in r or np.isnan(r["ood_mean_f1_family_macro_mean"]):
            continue
        macro.append("| " + " | ".join([r["model"], r["arm"]]
                                       + [pm(r[f"{s}_f1_family_macro_mean"], r[f"{s}_f1_family_macro_sd"])
                                          for s in ood_splits]
                                       + [pm(r["ood_mean_f1_family_macro_mean"], r["ood_mean_f1_family_macro_sd"])])
                     + " |")
    text = "\n".join(lines) + "\n"
    if len(macro) > 5:
        text += "\n".join(macro) + "\n"
    return text + MULTI_OOD_NOTE


MULTI_OOD_NOTE = """
OOD mean (rnaft metric): unweighted mean of the OOD splits' mean per-sequence F1, CHANRG's definition of the
OOD mean but not its metric: rnaft decoding (one partner per base, |i - j| >= 4, val-calibrated threshold),
splits capped at 512 nt, and a sequence with no true and no predicted pair scores 1. "Author convention:
no-reference seqs excluded" drops every sequence without a reference pair instead, whatever was predicted (CHANRG's
rule, communication from the authors of CHANRG); decoding and cap stay rnaft's. Neither
column is comparable with CHANRG's published OOD means without rescoring.
"""


# ---- extended statistics (module docstring) ---------------------------------------------------------------------

def kish_effective(sizes) -> float:
    """Kish's effective number of clusters, (sum n)^2 / sum n^2."""
    sizes = np.asarray(list(sizes), dtype=float)
    return float(sizes.sum() ** 2 / (sizes ** 2).sum()) if len(sizes) else float("nan")


def split_family_rows(split_info: dict, splits: tuple[str, ...]) -> list[dict]:
    """Per split: sequences, families, Kish effective families and the largest family's share."""
    rows = []
    for split in splits:
        counts: dict[str, int] = defaultdict(int)
        for _, fam in split_info[split].values():
            counts[fam] += 1
        largest = max(counts, key=lambda f: (counts[f], f))
        n = sum(counts.values())
        rows.append({"split": split, "n_seqs": n, "n_families": len(counts),
                     "kish_effective_families": kish_effective(counts.values()), "largest_family": largest,
                     "largest_family_share": counts[largest] / n})
    return rows


def per_seed_matrix(runs: list[dict], ids: list[str], split: str) -> np.ndarray:
    """(n_runs, n_ids) per-sequence F1 of each run on `ids`."""
    out = []
    for run in runs:
        lookup_f1 = dict(zip(run["results"][split]["ids"], run["results"][split]["per_seq_f1"]))
        out.append([lookup_f1[i] for i in ids])
    return np.asarray(out, dtype=float)


def common_ids(runs: list[dict], split: str) -> list[str]:
    """Sequence ids every run was scored on, sorted (aligned()'s order)."""
    return sorted(set.intersection(*(set(run["results"][split]["ids"]) for run in runs)))


def two_level_bootstrap(arm_runs: list[dict], ref_runs: list[dict], ood_splits: tuple[str, ...],
                        n_boot: int = N_BOOT, seed: int = 0, split_info: dict | None = None,
                        margin: float | None = None) -> dict[str, dict]:
    """Arm minus reference with seed variance: each resample draws each arm's seeds with replacement (the same draw
    for every split), then resamples the sequences of every split (with `split_info`: the families, two-stage as in
    cluster_bootstrap_means), shared by both arms. Point estimates are those of the seed-averaged comparison.

    The mean of a seed-weighted average over resampled sequences equals the seed-weighted average of each seed's
    resampled mean, so the sequence (or family) resample is drawn once for all seeds and combined with the seed
    weights. Keys as summarize_resamples; `margin` adds the equivalence (TOST) quantities to the F1 metrics.
    """
    rng = np.random.default_rng(seed)
    n_a, n_r = len(arm_runs), len(ref_runs)
    w_a = rng.multinomial(n_a, np.full(n_a, 1.0 / n_a), size=n_boot) / n_a
    w_r = rng.multinomial(n_r, np.full(n_r, 1.0 / n_r), size=n_boot) / n_r
    point_arm, point_ref, resampled = {}, {}, {}
    for split in (*ood_splits, "test_id"):
        ids = common_ids(arm_runs + ref_runs, split)
        a, r = per_seed_matrix(arm_runs, ids, split), per_seed_matrix(ref_runs, ids, split)
        values = list(a) + list(r)
        if split_info is None:
            means = bootstrap_means(values, len(ids), n_boot, rng)
        else:
            groups = family_codes([fam for _, fam in lookup(split_info[split], split, ids)])
            means = cluster_bootstrap_means(values, groups, n_boot, rng)
        arm_mean = (means[:, :n_a] * w_a).sum(1)
        ref_mean = (means[:, n_a:] * w_r).sum(1)
        point_arm[split], point_ref[split] = a.mean(0), r.mean(0)
        resampled[split] = np.stack([arm_mean, ref_mean], axis=1)
    oods = {split: resampled[split] for split in ood_splits}
    return summarize_resamples({s: point_arm[s] for s in ood_splits}, {s: point_ref[s] for s in ood_splits},
                               point_arm["test_id"], point_ref["test_id"], oods, resampled["test_id"], margin)


def run_metric(run: dict, metric: str, ood_splits: tuple[str, ...]) -> float:
    """Run-level value of a bootstrap metric (`{split}_f1`, `{split}_retention`, `ood_mean_f1`,
    `ood_mean_retention`, and the pilot's `retention`)."""
    if metric == "ood_mean_f1":
        return ood_mean(run, ood_splits)
    if metric == "ood_mean_retention":
        return ood_mean_retention(run, ood_splits)
    if metric == "retention":
        return retention(run, ood_splits[0])
    split, kind = metric.rsplit("_", 1)
    return run["results"][split]["f1"] if kind == "f1" else retention(run, split)


def primary_metric(ood_splits: tuple[str, ...]) -> str:
    return "test_ood_f1" if tuple(ood_splits) == SINGLE_OOD else "ood_mean_f1"


def metric_role(arm: str, metric: str, ood_splits: tuple[str, ...]) -> str:
    """primary (pre-registered), descriptive (CHANRG per-split rows: few effective families) or exploratory."""
    if arm in PRIMARY_ARMS and metric == primary_metric(ood_splits):
        return "primary"
    if tuple(ood_splits) != SINGLE_OOD and not metric.startswith("ood_mean"):
        return "descriptive"
    return "exploratory"


def comparisons(grouped):
    """(model, arm key, arm runs, reference runs) for every arm minus `full` of the same model (backbone-free arms
    against each model's full), in the order of bootstrap.csv."""
    for model in MODELS:
        if (model, REFERENCE_ARM) not in grouped:
            continue
        _, ref_runs = chosen_seeds(grouped[(model, REFERENCE_ARM)])
        for key in sorted(grouped, key=cell_order):
            if key[0] not in (model, "none") or key[1] == REFERENCE_ARM:
                continue
            yield model, key, chosen_seeds(grouped[key])[1], ref_runs


def two_level_rows(grouped, n_boot: int, ood_splits: tuple[str, ...], split_info: dict | None = None) -> list[dict]:
    """bootstrap_two_level.csv: every arm minus `full`, every metric, seed variance included (module docstring)."""
    single = tuple(ood_splits) == SINGLE_OOD
    kish = {}
    if split_info:
        kish = {r["split"]: r["kish_effective_families"] for r in split_family_rows(split_info, ood_splits)}
    rows = []
    for model, key, runs, ref_runs in comparisons(grouped):
        seq = two_level_bootstrap(runs, ref_runs, ood_splits, n_boot, margin=EQUIVALENCE_MARGIN)
        fam = (two_level_bootstrap(runs, ref_runs, ood_splits, n_boot, split_info=split_info,
                                   margin=EQUIVALENCE_MARGIN) if split_info else {})
        n_id = len(common_ids(runs + ref_runs, "test_id"))
        for metric, stats in seq.items():
            name = "retention" if single and metric == "test_ood_retention" else metric
            split = metric.rsplit("_", 1)[0]
            n_ood = (len(common_ids(runs + ref_runs, split)) if split in ood_splits
                     else sum(len(common_ids(runs + ref_runs, s)) for s in ood_splits))
            row = {"model": model, "arm": key[1], "reference": f"{model}:{REFERENCE_ARM}", "metric": name,
                   "role": metric_role(key[1], name, ood_splits), **stats, "n_id": n_id, "n_ood": n_ood,
                   "n_seeds_arm": len(runs), "n_seeds_reference": len(ref_runs),
                   "sd_seeds_arm": mean_sd([run_metric(r, name, ood_splits) for r in runs])[1],
                   "sd_seeds_reference": mean_sd([run_metric(r, name, ood_splits) for r in ref_runs])[1]}
            if fam:
                row.update({"ci_low_family": fam[metric]["ci_low"], "ci_high_family": fam[metric]["ci_high"],
                            "p_two_sided_family": fam[metric]["p_two_sided"],
                            "kish_families_ood": kish.get(split, float("nan"))})
                if "ci90_low" in fam[metric]:  # F1 metrics only
                    row.update({f"{k}_family": fam[metric][k]
                                for k in ("ci90_low", "ci90_high", "p_tost", "equivalent")})
            rows.append(row)
    return rows


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values (step-down, monotone); NaN stays NaN and does not count towards m."""
    p = np.asarray(pvalues, dtype=float)
    finite = np.flatnonzero(np.isfinite(p))
    out = np.full(len(p), np.nan)
    m = len(finite)
    running = 0.0
    for rank, idx in enumerate(finite[np.argsort(p[finite], kind="stable")]):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out.tolist()


def family_means(runs: list[dict], split: str, info: dict) -> dict[str, float]:
    """family -> mean of its sequences' seed-averaged F1."""
    averaged = seed_averaged(runs, split)
    ids = sorted(averaged)
    by_family: dict[str, list[float]] = defaultdict(list)
    for seq_id, (_, fam) in zip(ids, lookup(info, split, ids)):
        by_family[fam].append(averaged[seq_id])
    return {fam: float(np.mean(v)) for fam, v in by_family.items()}


def pooled_family_test(arm_runs: list[dict], ref_runs: list[dict], ood_splits: tuple[str, ...], split_info: dict,
                       n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Arm minus reference over every family of every OOD split pooled (each (split, family) once): the
    family-macro difference, a paired cluster bootstrap over the pooled families (95% percentile interval,
    two-sided p), the Wilcoxon signed-rank test, and the families each side wins, overall and per split."""
    from scipy.stats import wilcoxon

    diffs, splits = [], []
    for split in ood_splits:
        a, r = family_means(arm_runs, split, split_info[split]), family_means(ref_runs, split, split_info[split])
        for fam in sorted(set(a) & set(r)):
            diffs.append(a[fam] - r[fam])
            splits.append(split)
    d = np.asarray(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    out = {"n_families": len(d), "n_arm_better": int((d > 0).sum()), "n_reference_better": int((d < 0).sum()),
           "n_ties": int((d == 0).sum()), **{k: v for k, v in summarize_diff(float(d.mean()), boot).items()}}
    out["macro_diff"] = out.pop("estimate")
    out["p_bootstrap"] = out.pop("p_two_sided")
    try:
        test = wilcoxon(d)
        out["wilcoxon_statistic"], out["p_wilcoxon"] = float(test.statistic), float(test.pvalue)
    except ValueError:  # every difference is 0
        out["wilcoxon_statistic"], out["p_wilcoxon"] = float("nan"), float("nan")
    for split in ood_splits:
        sub = d[np.asarray(splits) == split]
        out[f"{split}_arm_better"] = f"{int((sub > 0).sum())} of {len(sub)}"
    return out


def pooled_family_rows(grouped, n_boot: int, ood_splits: tuple[str, ...], split_info: dict) -> list[dict]:
    """pooled_family_tests.csv: one row per model and arm minus `full`."""
    rows = []
    for model, key, runs, ref_runs in comparisons(grouped):
        test = pooled_family_test(runs, ref_runs, ood_splits, split_info, n_boot)
        rows.append({"model": model, "arm": key[1], "reference": f"{model}:{REFERENCE_ARM}",
                     "role": "primary (corroboration)" if key[1] in PRIMARY_ARMS else "exploratory", **test})
    return rows


def primary_rows(two_level: list[dict], pooled: list[dict] | None, ood_splits: tuple[str, ...]) -> list[dict]:
    """primary_contrasts.csv: the pre-registered contrasts with Holm-adjusted p over the rows (module docstring)."""
    family = tuple(ood_splits) != SINGLE_OOD and any("p_two_sided_family" in r for r in two_level)
    pooled_by = {(r["model"], r["arm"]): r for r in pooled or []}
    rows = []
    for r in two_level:
        if r["role"] != "primary" or r["model"] == "none":
            continue
        p = r["p_two_sided_family"] if family else r["p_two_sided"]
        lo, hi = (r["ci_low_family"], r["ci_high_family"]) if family else (r["ci_low"], r["ci_high"])
        pool = pooled_by.get((r["model"], r["arm"]), {})
        suffix = "_family" if family else ""
        equivalent = r[f"equivalent{suffix}"]
        rows.append({"model": r["model"], "arm": r["arm"], "reference": r["reference"], "metric": r["metric"],
                     "estimate": r["estimate"], "ci_low": lo, "ci_high": hi, "p_two_level": p,
                     "level": "seeds, then families" if family else "seeds, then sequences",
                     "n_seeds_arm": r["n_seeds_arm"], "n_seeds_reference": r["n_seeds_reference"],
                     "sd_seeds_arm": r["sd_seeds_arm"], "sd_seeds_reference": r["sd_seeds_reference"],
                     "pooled_family_macro_diff": pool.get("macro_diff", float("nan")),
                     "pooled_family_p_wilcoxon": pool.get("p_wilcoxon", float("nan")),
                     "pooled_family_n": pool.get("n_families", ""),
                     "equivalence_margin": EQUIVALENCE_MARGIN, "ci90_low": r[f"ci90_low{suffix}"],
                     "ci90_high": r[f"ci90_high{suffix}"], "p_tost": r[f"p_tost{suffix}"], "equivalent": equivalent,
                     "equivalence_verdict": (f"equivalent to full within +-{EQUIVALENCE_MARGIN:g} F1 (90% two-level "
                                             "interval inside the margin): keeps / matches may be claimed"
                                             if equivalent else
                                             f"equivalence within +-{EQUIVALENCE_MARGIN:g} F1 not shown: no keeps / "
                                             "recovers / matches claim")})
    for family in holm_families(rows):
        members = [row for row in rows if holm_family(row["model"]) == family]
        for row, adjusted in zip(members, holm([row["p_two_level"] for row in members])):
            row["p_holm"] = adjusted
    return rows


def holm_family(model: str) -> str:
    """The Holm family of a model's primary rows: `registered` for the models of the original pre-registration,
    the model itself for one registered later (rnaft.grid.LATE_MODELS, e.g. RNA-FM, README section 9 addendum)."""
    return model if model in LATE_MODELS else "registered"


def holm_families(rows: list[dict]) -> list[str]:
    """The Holm families present in `rows`, in row order."""
    return list(dict.fromkeys(holm_family(row["model"]) for row in rows))


def holm_sensitivity_rows(primary: list[dict]) -> list[dict]:
    """primary_contrasts_holm_all_models.csv (sensitivity, not pre-registered): the primary rows with p_holm taken
    over every model's rows at once, as if the late models had joined the registered family."""
    rows = [dict(row) for row in primary]
    for row, adjusted in zip(rows, holm([row["p_two_level"] for row in rows])):
        row["p_holm"] = adjusted
    return rows


def plot_learning_curves(grouped, path: Path) -> None:
    """Val F1 per epoch at each cell's chosen LR: one panel per model, all seeds, onehot in every panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    trained = [arm for arm in ARMS if arm != "vienna"]
    colors = dict(zip(trained, plt.get_cmap("tab10").colors))
    models = [m for m in MODELS if any(key[0] == m for key in grouped)] or ["none"]
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        for arm in trained:
            key = ("none", arm) if arm == "onehot" else (model, arm)
            if key not in grouped:
                continue
            lr, runs = chosen_seeds(grouped[key])
            for k, run in enumerate(runs):
                epochs = [c["epoch"] for c in run["curves"]]
                f1 = [c["val_f1"] for c in run["curves"]]
                ax.plot(epochs, f1, marker="o", ms=2.5, lw=1.2, color=colors[arm], alpha=1.0 if k == 0 else 0.45,
                        label=f"{arm} (lr {lr:g})" if k == 0 else None)
        ax.set_title(model)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("val F1 (best threshold)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(runs_dir: Path, out_dir: Path, n_boot: int = N_BOOT,
                 train_subsample: int | None = None, data_root: Path | None = None,
                 extended: bool | None = None, analysis: bool = False) -> list[dict]:
    """Write table.csv, table.md, bootstrap.csv and learning_curves.png; returns the table rows.

    Only runs trained on `train_subsample` (None: the full train split) are read, plus vienna. With several
    OOD splits (CHANRG) the prepared split files under `data_root` (default: the dataset's) supply true pair
    counts and families: the table gains the no-reference-excluded OOD mean, bootstrap.csv the family-cluster
    interval, and one per_family_{split}.csv is written per OOD split. With one OOD split (bpRNA) no data is
    read. `extended` (default: on for several OOD splits, off for bpRNA) writes the extended statistics and applies
    the pre-registered diverged-run rule (rnaft.divergence) to every output: flagged runs are never the selected LR
    and are left out of the seed means and contrasts. `analysis` (opt-in; implies `extended`) also writes the
    per-LR, OOD-oracle, threshold-free and accuracy-on-the-line outputs into `out_dir/extended/`
    (rnaft.analysis); the bpRNA report then reads the prepared split files for true pairs.
    """
    runs = select_subsample(load_runs(runs_dir), train_subsample)
    all_grouped = group_runs(runs)
    if not all_grouped:
        raise SystemExit(f"no run files in {runs_dir}" + (f" with train_subsample {train_subsample}"
                                                          if train_subsample else ""))
    dataset = dataset_of(runs)
    ood_splits = OOD_SPLITS[dataset]
    extended_on = analysis or (extended if extended is not None else tuple(ood_splits) != SINGLE_OOD)
    # Without the extended statistics the bpRNA pilot path is untouched (its files stay byte-identical).
    grouped = apply_rule(all_grouped, flagged_keys(runs)) if extended_on else all_grouped
    split_info = None
    if tuple(ood_splits) != SINGLE_OOD:
        split_info = load_split_info(data_root or default_data_root(dataset), ("test_id", *ood_splits))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = table_rows(grouped, ood_splits, split_info)
    write_csv(out_dir / "table.csv", rows, table_columns(ood_splits))
    (out_dir / "table.md").write_text(table_markdown(rows, ood_splits))
    write_csv(out_dir / "bootstrap.csv", bootstrap_rows(grouped, n_boot, ood_splits, split_info),
              BOOT_COLUMNS if split_info is None else CLUSTER_BOOT_COLUMNS)
    if split_info is not None:
        for split in ood_splits:
            write_csv(out_dir / f"per_family_{split}.csv", per_family_rows(grouped, split, split_info[split]),
                      PER_FAMILY_COLUMNS)
    multi = tuple(ood_splits) != SINGLE_OOD
    if ("none", "vienna") not in grouped:
        print(f"WARNING: no ViennaRNA (vienna) run in {runs_dir}: the table has no vienna row. For CHANRG run E6 "
              "(rna/launch_chanrg.sh vienna, or python -m rnaft.grid --dataset chanrg --cells vienna --phase screen)",
              file=sys.stderr)
        if multi:
            with (out_dir / "table.md").open("a") as handle:
                handle.write("\nNo ViennaRNA (vienna) run in this runs directory: the vienna row is missing (E6).\n")
    if extended_on:
        two_level = two_level_rows(grouped, n_boot, ood_splits, split_info)
        write_csv(out_dir / "bootstrap_two_level.csv", two_level,
                  TWO_LEVEL_FAMILY_COLUMNS if split_info is not None else TWO_LEVEL_COLUMNS)
        pooled = None
        if split_info is not None:
            pooled = pooled_family_rows(grouped, n_boot, ood_splits, split_info)
            write_csv(out_dir / "pooled_family_tests.csv", pooled,
                      POOLED_COLUMNS + [f"{split}_arm_better" for split in ood_splits])
            write_csv(out_dir / "split_families.csv", split_family_rows(split_info, ("test_id", *ood_splits)),
                      SPLIT_FAMILY_COLUMNS)
        primary = primary_rows(two_level, pooled, ood_splits)
        write_csv(out_dir / "primary_contrasts.csv", primary, PRIMARY_COLUMNS)
        if any(row["model"] in LATE_MODELS for row in primary):  # only then: the usual file set stays as it was
            write_csv(out_dir / "primary_contrasts_holm_all_models.csv", holm_sensitivity_rows(primary),
                      PRIMARY_COLUMNS)
    plot_learning_curves(grouped, out_dir / "learning_curves.png")
    if analysis:
        from rnaft.analysis import write_analysis  # lazy: rnaft.analysis imports this module

        write_analysis(runs, runs_dir, out_dir / "extended", dataset, data_root or default_data_root(dataset),
                       n_boot)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="read results/smoke/runs, write results/smoke/report")
    parser.add_argument("--dataset", choices=DATASETS, default=DEFAULT_DATASET,
                        help="chanrg: results/chanrg/runs (results/chanrg/smoke/runs with --smoke)")
    parser.add_argument("--train-subsample", type=int, help="report the runs trained on this subsample size")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--data-root", type=Path,
                        help="prepared splits for true pair counts and families (several OOD splits only; "
                             "default rna/data/chanrg)")
    parser.add_argument("--extended", action="store_true",
                        help="bpRNA: also write the extended statistics (two-level bootstrap, primary contrasts with "
                             "Holm and equivalence, the diverged-run rule); always on for CHANRG")
    parser.add_argument("--analysis", action="store_true",
                        help="also write the pre-registered analysis outputs into <out-dir>/extended/ (per-LR table, "
                             "OOD-oracle sensitivity, threshold-free scores, accuracy on the line, diverged runs); "
                             "implies --extended")
    args = parser.parse_args(argv)
    base = results_base(args.dataset, args.smoke)
    suffix = f"_tr{args.train_subsample}" if args.train_subsample else ""
    out_dir = args.out_dir or base / f"report{suffix}"
    write_report(args.runs_dir or base / "runs", out_dir, args.n_boot, args.train_subsample, args.data_root,
                 extended=True if args.extended else None, analysis=args.analysis)
    print((out_dir / "table.md").read_text())
    with (out_dir / "bootstrap.csv").open() as handle:
        for row in csv.DictReader(handle):
            family = (f"  family [{float(row['ci_low_family']):+.4f}, {float(row['ci_high_family']):+.4f}] "
                      f"p={float(row['p_two_sided_family']):.4f}" if row.get("ci_low_family") else "")
            print(f"{row['model']:13s} {row['arm']:12s} - full  {row['metric']:12s} "
                  f"{float(row['estimate']):+.4f} [{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}] "
                  f"p={float(row['p_two_sided']):.4f}{family}")
    if (out_dir / "primary_contrasts.csv").exists():
        with (out_dir / "primary_contrasts.csv").open() as handle:
            for row in csv.DictReader(handle):
                print(f"PRIMARY {row['model']:13s} {row['arm']:12s} - full  {row['metric']:12s} "
                      f"{float(row['estimate']):+.4f} [{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}] "
                      f"p={float(row['p_two_level']):.4f} Holm {float(row['p_holm']):.4f} ({row['level']}); "
                      f"90% [{float(row['ci90_low']):+.4f}, {float(row['ci90_high']):+.4f}] "
                      f"equivalent within +-{row['equivalence_margin']}: {row['equivalent']}")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
