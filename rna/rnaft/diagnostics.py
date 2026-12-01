"""Diagnostics the pre-launch science audit asked for (2026-11-20; README section 9), from finished run files only.

Every diagnostic reads the run JSONs (per-sequence F1 with sequence ids), their `.cand.npz` candidate sidecars and the
prepared split files; nothing is retrained and no model is loaded, so all of it runs on a CPU. Runs are taken at
each cell's chosen LR, all seeds (rnaft.report.chosen_seeds), and numbers are means over seeds; the pre-registered
diverged-run rule (rnaft.divergence) applies as in the report: a flagged run is never the chosen LR (unless the
cell's seed-0 runs are all flagged) and is left out of the seeds. None of these is used for any selection; they are
reported as robustness checks next to the main tables.

    pk_free_id.csv        (both datasets) test_id F1 on all sequences, on the pseudoknot-free ones and on the
                          pseudoknotted ones (reference pairs that cross). bpRNA-new has no pseudoknots while the ID
                          splits are ~9% pseudoknotted, so the ID-vs-OOD gap is also shown on a like-for-like ID subset
    crossing_pairs.csv    (both; arms with a sidecar) per eval split: predicted pairs per sequence, the share of
                          sequences with at least one predicted crossing (pseudoknotted) pair, and crossing pairs per
                          sequence, at the run's own threshold. On bpRNA-new every predicted crossing pair is wrong
    fine_threshold.csv    (arms in `--fine-threshold-arms`, default random_init) the threshold re-chosen on val over
                          a finer low grid (0.005 .. 0.05 by 0.005) plus the training grid, and every split re-scored
                          at it, next to the stored numbers: is a run whose threshold sits at the grid edge (0.05)
                          under-scored? Diagnostic only; the stored numbers stay the reported ones
    gena_shared_clans.csv (CHANRG) GenA F1 on all rows, without the rows whose Rfam clan also occurs in Train
                          (391 rows, 3.2%, in the prepared files) and on those rows only
    length_matched.csv    (CHANRG) F1 on the sequences of 50-200 nt of test_id and each Gen split, and their OOD
                          mean: the analogue of CHANRG's length-matched table (paper: 0.7016 Test / 0.2074 OOD mean
                          for foundation models), on our metric and splits

CLI: python -m rnaft.diagnostics [--dataset bprna|chanrg] [--train-subsample 30000] [--runs-dir ...]
     [--data-root ...] [--out-dir ...]       (default out: results/<base>/diagnostics[_tr{N}])
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rnaft.data import (
    DATASETS,
    DEFAULT_DATASET,
    OOD_SPLITS,
    default_data_root,
    has_pseudoknot,
    load_split,
    results_base,
)
from rnaft.divergence import apply_rule, flagged_keys
from rnaft.report import cell_order, chosen_seeds, group_runs, select_subsample
from rnaft.train import (
    THRESHOLDS,
    candidates_path,
    f1_by_threshold,
    load_candidates,
    score,
    select_threshold,
    threshold_pairs,
)

FINE_THRESHOLDS = tuple(round(0.005 * k, 3) for k in range(1, 10))  # 0.005 .. 0.045, below the training grid
LENGTH_RANGE = (50, 200)  # CHANRG's length-matched comparison, inclusive
DEFAULT_FINE_ARMS = ("random_init",)


def load_runs_with_paths(runs_dir: Path) -> list[dict]:
    """Every run file in `runs_dir`, each with its path under the key `_path`."""
    runs = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        if path.name.startswith("."):
            continue
        payload = json.loads(path.read_text())
        payload["_path"] = str(path)
        runs.append(payload)
    return runs


def crossing_mask(pairs: np.ndarray) -> np.ndarray:
    """Boolean per pair: does it cross (i < k < j < l, or k < i < l < j) any other pair?"""
    pairs = np.asarray(pairs).reshape(-1, 2)
    if len(pairs) < 2:
        return np.zeros(len(pairs), dtype=bool)
    i, j = pairs[:, 0][:, None], pairs[:, 1][:, None]
    k, l = pairs[:, 0][None, :], pairs[:, 1][None, :]
    cross = ((i < k) & (k < j) & (j < l)) | ((k < i) & (i < l) & (l < j))
    return cross.any(axis=1)


def mean_over(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def per_seq(run: dict, split: str) -> dict[str, float]:
    result = run["results"][split]
    return dict(zip(result["ids"], result["per_seq_f1"]))


def subset_f1(run: dict, split: str, keep) -> tuple[float, int]:
    """Mean per-sequence F1 of a run's split over the ids for which keep(id) is true, and their number."""
    values = [f1 for seq_id, f1 in per_seq(run, split).items() if keep(seq_id)]
    return mean_over(values), len(values)


def chosen(runs: list[dict]) -> list[tuple[tuple[str, str], float, list[dict]]]:
    """((model, arm), chosen LR, its runs) per cell, with the diverged-run rule applied."""
    grouped = apply_rule(group_runs(runs), flagged_keys(runs))
    return [(key, *chosen_seeds(grouped[key])) for key in sorted(grouped, key=cell_order)]


def pk_free_rows(cells, id_examples) -> list[dict]:
    pk = {ex.id: has_pseudoknot(ex.pairs) for ex in id_examples}
    rows = []
    for (model, arm), lr, runs in cells:
        out = {"model": model, "arm": arm, "lr": lr, "n_seeds": len(runs)}
        for name, keep in (("all", lambda i: i in pk), ("pk_free", lambda i: pk.get(i) is False),
                           ("pk", lambda i: pk.get(i) is True)):
            values = [subset_f1(run, "test_id", keep) for run in runs]
            out[f"test_id_f1_{name}"] = mean_over([v for v, _ in values])
            out[f"n_{name}"] = values[0][1]
        rows.append(out)
    return rows


def crossing_rows(cells, splits: tuple[str, ...]) -> list[dict]:
    rows = []
    for (model, arm), lr, runs in cells:
        stats = defaultdict(list)
        n_used = 0
        for run in runs:
            path = candidates_path(Path(run["_path"]))
            if run.get("threshold") is None or not path.exists():
                continue
            n_used += 1
            cands = load_candidates(path)
            for split in splits:
                if split not in cands:
                    continue
                preds = threshold_pairs([(p, s) for _, p, s in cands[split]], run["threshold"])
                masks = [crossing_mask(p) for p in preds]
                stats[f"{split}_pairs_per_seq"].append(np.mean([len(p) for p in preds]))
                stats[f"{split}_frac_seqs_with_crossing"].append(np.mean([m.any() for m in masks]))
                stats[f"{split}_crossing_pairs_per_seq"].append(np.mean([m.sum() for m in masks]))
        if n_used:
            rows.append({"model": model, "arm": arm, "lr": lr, "n_seeds": n_used,
                         **{k: float(np.mean(v)) for k, v in stats.items()}})
    return rows


def fine_threshold_rows(cells, data_root: Path, splits: tuple[str, ...], arms: tuple[str, ...]) -> list[dict]:
    """Threshold re-chosen on val over FINE_THRESHOLDS + THRESHOLDS; every split re-scored at it."""
    grid = tuple(sorted(set(FINE_THRESHOLDS) | set(THRESHOLDS)))
    examples = {}
    rows = []
    for (model, arm), lr, runs in cells:
        if arm not in arms:
            continue
        for run in runs:
            path = candidates_path(Path(run["_path"]))
            if not path.exists():
                continue
            cands = load_candidates(path)
            row = {"model": model, "arm": arm, "lr": lr, "seed": run["config"]["seed"],
                   "stored_threshold": run["threshold"]}
            for split in ("val", *splits):
                if split not in examples:
                    examples[split] = {ex.id: ex for ex in load_split(split, data_root)}
            val_exs = [examples["val"][i] for i, _, _ in cands["val"]]
            by_t = f1_by_threshold(val_exs, [(p, s) for _, p, s in cands["val"]], grid)
            new_t = select_threshold(by_t)
            row.update({"fine_threshold": new_t, "fine_threshold_at_edge": new_t == grid[0]})
            for split in ("val", *splits):
                exs = [examples[split][i] for i, _, _ in cands[split]]
                scored = score(exs, [(p, s) for _, p, s in cands[split]], new_t)
                row[f"{split}_f1_stored"] = run["results"][split]["f1"]
                row[f"{split}_f1_fine"] = scored["f1"]
            rows.append(row)
    return rows


def gena_rows(cells, data_root: Path) -> list[dict]:
    train_clans = {ex.meta.get("clan") for ex in load_split("train", data_root) if ex.meta} - {None}
    gena = {ex.id: (ex.meta or {}).get("clan") in train_clans for ex in load_split("test_genA", data_root)}
    rows = []
    for (model, arm), lr, runs in cells:
        out = {"model": model, "arm": arm, "lr": lr, "n_seeds": len(runs)}
        for name, keep in (("all", lambda i: i in gena), ("without_shared_clans", lambda i: gena.get(i) is False),
                           ("shared_clans_only", lambda i: gena.get(i) is True)):
            values = [subset_f1(run, "test_genA", keep) for run in runs]
            out[f"genA_f1_{name}"] = mean_over([v for v, _ in values])
            out[f"n_{name}"] = values[0][1]
        rows.append(out)
    return rows


def length_rows(cells, data_root: Path, ood_splits: tuple[str, ...]) -> list[dict]:
    lo, hi = LENGTH_RANGE
    inside = {}
    for split in ("test_id", *ood_splits):
        inside[split] = {ex.id: lo <= len(ex.seq) <= hi for ex in load_split(split, data_root)}
    rows = []
    for (model, arm), lr, runs in cells:
        out = {"model": model, "arm": arm, "lr": lr, "n_seeds": len(runs)}
        for split in ("test_id", *ood_splits):
            values = [subset_f1(run, split, lambda i, s=split: inside[s].get(i, False)) for run in runs]
            out[f"{split}_f1_len{lo}_{hi}"] = mean_over([v for v, _ in values])
            out[f"n_{split}"] = values[0][1]
        out[f"ood_mean_f1_len{lo}_{hi}"] = mean_over([out[f"{s}_f1_len{lo}_{hi}"] for s in ood_splits])
        rows.append(out)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_diagnostics(runs_dir: Path, out_dir: Path, dataset: str = DEFAULT_DATASET, data_root: Path | None = None,
                    train_subsample: int | None = None, fine_arms: tuple[str, ...] = DEFAULT_FINE_ARMS) -> list[str]:
    """Write every diagnostic of the dataset into `out_dir`; returns the file names written."""
    data_root = Path(data_root or default_data_root(dataset))
    ood_splits = OOD_SPLITS[dataset]
    runs = select_subsample(load_runs_with_paths(runs_dir), train_subsample)
    if not runs:
        raise SystemExit(f"no run files in {runs_dir}")
    cells = chosen(runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "pk_free_id.csv": pk_free_rows(cells, load_split("test_id", data_root)),
        "crossing_pairs.csv": crossing_rows(cells, ("test_id", *ood_splits)),
        "fine_threshold.csv": fine_threshold_rows(cells, data_root, ("test_id", *ood_splits), fine_arms),
    }
    if dataset == "chanrg":
        files["gena_shared_clans.csv"] = gena_rows(cells, data_root)
        files["length_matched.csv"] = length_rows(cells, data_root, ood_splits)
    written = []
    for name, rows in files.items():
        if rows:
            write_csv(out_dir / name, rows)
            written.append(name)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, default=DEFAULT_DATASET)
    parser.add_argument("--train-subsample", type=int)
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--fine-threshold-arms", default=",".join(DEFAULT_FINE_ARMS))
    args = parser.parse_args(argv)
    base = results_base(args.dataset)
    suffix = f"_tr{args.train_subsample}" if args.train_subsample else ""
    out_dir = args.out_dir or base / f"diagnostics{suffix}"
    written = run_diagnostics(args.runs_dir or base / "runs", out_dir, args.dataset, args.data_root,
                              args.train_subsample, tuple(a for a in args.fine_threshold_arms.split(",") if a))
    print(f"wrote {', '.join(written)} to {out_dir}")


if __name__ == "__main__":
    main()
