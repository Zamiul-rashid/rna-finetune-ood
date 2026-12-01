"""Pre-registered analysis outputs beyond the headline table (README section 9; lit review changes 2, 3, 5, 6).

Written by `python -m rnaft.report --analysis` (opt-in, so the pilot's report files and the default report's file
set stay as they were) into `<report dir>/extended/`. Every file reads the run JSONs (and, for the threshold-free
scores, the `.cand.npz` sidecars and the prepared split files); nothing is retrained. "OOD F1" below is test_ood F1
on bpRNA (bpRNA-new) and the OOD mean (rnaft metric, unweighted mean of GenA, GenC, GenF) on CHANRG.

    diverged_runs.csv     the pre-registered diverged-run rule (rnaft.divergence) applied to every trained run: its
                          inputs, C1 / C2, the flag, whether the run is at its cell's selected LR, and what the flag
                          does to it. Flagged runs are never the selected LR (unless a cell's seed-0 runs are all
                          flagged) and are left out of seed means, the oracle and the line fit
    lr_sweep.csv          (change 2) one row per model x arm x LR: seed-0 val, test_id, every OOD split, the OOD mean
                          and retention; the mean over the LR's unflagged seeds; which LR validation selected; where
                          the LR sits in the arm's grid and whether the selected LR is at a grid edge (threat 1)
    ood_oracle_sensitivity.csv / .md  (change 2, threat 3) SENSITIVITY ANALYSIS THAT USES TEST DATA: per arm the LR
                          whose seed-0 OOD F1 is highest (unflagged seed-0 runs), its numbers, the difference from the
                          val-selected LR's seed-0 numbers, and each arm's OOD rank among its model's arms under both
                          protocols. Never used for any claim of the primary analysis (ORACLE_LABEL, in every row)
    ood_vs_lr.png         OOD F1 against LR for every arm at every screened LR, one panel per model; full and lp_ft
                          drawn heavier; selected LR circled, flagged runs as crosses, ViennaRNA as a line
    threshold_free.csv    (change 3) per run with a sidecar: F1 next to the candidate-set AP, a partial PR curve
                          (rnaft.auprc, (a): `_cand_ap_partial*`, recall capped by the candidate set, reported as
                          `_cand_recall_ceiling`), per eval split and the OOD mean; plus the full-map AUPRC from
                          `rnaft.auprc` (b) where its JSON exists (`<runs dir>/../auprc/`)
    threshold_free_cells.csv  the same at each cell's selected LR, mean over its unflagged seeds
    accuracy_on_the_line.csv / _fit.csv / .png  (change 5, threat 8) see ACCURACY ON THE LINE below

ACCURACY ON THE LINE (Miller et al., ICML 2021, "Accuracy on the line"). One panel per model: every run of the model
(all arms, LRs and seeds) at (test_id F1, OOD F1), arms marked; the backbone-free references (onehot runs and
ViennaRNA) are drawn in every panel. Both axes are probit-transformed (Phi^-1 of F1, clipped to [1e-4, 1 - 1e-4]), as
Miller et al. do, and a least-squares line is fitted there. **Runs that define the line**: the model's unflagged runs
of every arm except `full` and `random_init` (frozen_last, frozen_mix, lora, lp_ft, and any LoRA-rank arm). Why: the
question is whether full fine-tuning sits off the ID-OOD trend that the other ways of adapting the same pretrained
backbone follow, so `full` must not pull the line toward itself; random_init has no pretrained features, so it is a
different model, not another adaptation; onehot and ViennaRNA are not runs of the model. Each arm's mean residual
(probit units, and in F1 units: OOD F1 minus the line's OOD F1 at the run's test_id F1) gets a 95% bootstrap interval
over runs: each resample draws every arm's runs with replacement (within arm), refits the line on the resampled
line-defining runs and recomputes every arm's mean residual. The residuals of line-defining arms are partly fitted
by construction (role `line-defining`); `full` and `random_init` are the arms tested against the line.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from rnaft.data import OOD_SPLITS, load_split
from rnaft.divergence import FLAG_COLUMNS, RULE_TEXT, apply_rule, cell_all_flagged, flag_rows, run_key
from rnaft.grid import LR_GRID, MODELS, SCREEN_SEED
from rnaft.report import N_BOOT, SINGLE_OOD, cell_order, chosen_seeds, group_runs, mean_sd, ood_mean

ORACLE_LABEL = ("SENSITIVITY ANALYSIS THAT USES TEST DATA: the LR is chosen on the unseen-family test splits, "
                "which a deployed method could not do. Never used for any claim of the primary analysis.")
LINE_EXCLUDED_ARMS = ("full", "random_init")  # arms tested against the line, never part of it
REFERENCE_ARMS = ("onehot", "vienna")  # backbone-free: drawn in every model's panel, not runs of the model
PROBIT_CLIP = 1e-4
# Okabe-Ito colours (colour-blind safe) with a distinct marker per arm, so the arms differ without colour as well
ARM_STYLE = {
    "frozen_last": ("#0072B2", "o"), "frozen_mix": ("#56B4E9", "s"), "lora": ("#009E73", "^"),
    "lora_r4": ("#009E73", "<"), "lora_r64": ("#009E73", ">"), "full": ("#D55E00", "D"),
    "lp_ft": ("#CC79A7", "P"), "random_init": ("#E69F00", "v"), "onehot": ("#888888", "p"),
    "vienna": ("#000000", "*"),
}
DEFAULT_STYLE = ("#999999", "h")


def primary_ood(run: dict, ood_splits: tuple[str, ...]) -> float:
    """The run's OOD F1: test_ood (bpRNA) or the OOD mean (CHANRG)."""
    return run["results"][ood_splits[0]]["f1"] if tuple(ood_splits) == SINGLE_OOD else ood_mean(run, ood_splits)


def ood_label(ood_splits: tuple[str, ...]) -> str:
    return "test_ood (bpRNA-new) F1" if tuple(ood_splits) == SINGLE_OOD else "OOD mean F1 (GenA, GenC, GenF)"


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """CSV with a header: `columns`, or every key in first-seen order."""
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ---- the diverged-run rule, annotated with its consequences ---------------------------------------------------

def selected_lrs(grouped_rule: dict) -> dict[tuple[str, str], float]:
    """(model, arm) -> the LR the report selects once the rule is applied (rnaft.report.chosen_seeds)."""
    return {key: chosen_seeds(by_lr)[0] for key, by_lr in grouped_rule.items()}


def diverged_rows(runs: list[dict], grouped_all: dict, flagged: set, selected: dict) -> list[dict]:
    """flag_rows plus, per run, whether it is at its cell's selected LR and what the flag does to it."""
    rows = []
    for row in flag_rows(runs):
        key = (row["model"], row["arm"])
        whole = cell_all_flagged(grouped_all[key], flagged)
        at_selected = row["lr"] == selected.get(key)
        if not row["flagged"]:
            consequence = ""
        elif whole:
            consequence = "every seed-0 run of the cell is flagged: cell kept as is and reported as all flagged"
        elif row["seed"] == SCREEN_SEED:
            consequence = "not eligible for LR selection; left out of seed means, the oracle and the line fit"
        else:
            consequence = "left out of its LR's seed means (and, at the selected LR, of the contrasts)"
        rows.append({**row, "at_selected_lr": at_selected, "consequence": consequence})
    return rows


# ---- change 2: every screened LR, and the OOD-oracle sensitivity -----------------------------------------------

def grid_position(arm: str, lr: float) -> str:
    """Where `lr` sits in the arm's LR grid (rnaft.grid.LR_GRID): `low edge`, `high edge`, `inside`, `off grid`, or
    `no grid` (an arm without a grid, or with a single LR such as vienna). An edge is threat 1's warning sign: the
    best LR may lie beyond the screened range."""
    grid = LR_GRID.get(arm)
    if not grid or len(grid) == 1:
        return "no grid"
    if lr not in grid:
        return "off grid"
    return "low edge" if lr == min(grid) else "high edge" if lr == max(grid) else "inside"


def split_values(run: dict, ood_splits: tuple[str, ...], prefix: str) -> dict:
    """val, test_id, every OOD split, the OOD mean (several splits) and OOD retention of one run, keys prefixed."""
    res = run["results"]
    out = {f"{prefix}val_f1": res["val"]["f1"], f"{prefix}test_id_f1": res["test_id"]["f1"]}
    for split in ood_splits:
        out[f"{prefix}{split}_f1"] = res[split]["f1"]
    ood = primary_ood(run, ood_splits)
    if tuple(ood_splits) != SINGLE_OOD:
        out[f"{prefix}ood_mean_f1"] = ood
    test_id = res["test_id"]["f1"]
    out[f"{prefix}ood_retention"] = ood / test_id if test_id > 0 else float("nan")
    return out


def lr_sweep_rows(grouped_all: dict, flagged: set, selected: dict, ood_splits: tuple[str, ...]) -> list[dict]:
    """lr_sweep.csv: one row per model x arm x LR (module docstring)."""
    rows = []
    for key in sorted(grouped_all, key=cell_order):
        if key[1] == "vienna":
            continue
        by_lr = grouped_all[key]
        chosen = selected[key]
        for lr in sorted(by_lr):
            seeds = by_lr[lr]
            kept = [run for _, run in sorted(seeds.items()) if run_key(run) not in flagged]
            row = {"model": key[0], "arm": key[1], "lr": lr, "val_selected": lr == chosen,
                   "grid_position": grid_position(key[1], lr),
                   "selected_lr_at_grid_edge": grid_position(key[1], chosen).endswith("edge"),
                   "n_runs": len(seeds), "n_flagged": len(seeds) - len(kept),
                   "seeds": " ".join(str(s) for s in sorted(seeds))}
            seed0 = seeds.get(SCREEN_SEED)
            row["seed0_flagged"] = seed0 is not None and run_key(seed0) in flagged
            if seed0 is not None:
                row.update(split_values(seed0, ood_splits, "seed0_"))
            if kept:
                for name, values in (("val_f1", [r["results"]["val"]["f1"] for r in kept]),
                                     ("test_id_f1", [r["results"]["test_id"]["f1"] for r in kept]),
                                     ("ood_f1", [primary_ood(r, ood_splits) for r in kept])):
                    row[f"{name}_mean_unflagged"], row[f"{name}_sd_unflagged"] = mean_sd(values)
                row["n_seeds_unflagged"] = len(kept)
            rows.append(row)
    return rows


def oracle_rows(grouped_all: dict, flagged: set, selected: dict, ood_splits: tuple[str, ...]) -> list[dict]:
    """ood_oracle_sensitivity.csv: per model x arm, the OOD-oracle LR against the val-selected one (seed 0 both)."""
    rows = []
    for key in sorted(grouped_all, key=cell_order):
        if key[1] == "vienna":
            continue
        by_lr = grouped_all[key]
        screen = {lr: seeds[SCREEN_SEED] for lr, seeds in by_lr.items() if SCREEN_SEED in seeds}
        eligible = {lr: run for lr, run in screen.items() if run_key(run) not in flagged} or screen
        if not eligible:
            continue
        oracle_lr = max(sorted(eligible), key=lambda lr: (primary_ood(eligible[lr], ood_splits), -lr))
        chosen = selected[key]
        sel_run = screen.get(chosen)
        row = {"analysis": ORACLE_LABEL, "model": key[0], "arm": key[1], "n_lrs_screened": len(screen),
               "val_selected_lr": chosen, "oracle_lr": oracle_lr, "same_lr": oracle_lr == chosen}
        if sel_run is not None:
            row.update(split_values(sel_run, ood_splits, "val_selected_seed0_"))
        row.update(split_values(eligible[oracle_lr], ood_splits, "oracle_seed0_"))
        oods = {"val_selected": primary_ood(sel_run, ood_splits) if sel_run is not None else float("nan"),
                "oracle": primary_ood(eligible[oracle_lr], ood_splits)}
        if sel_run is not None:
            row["ood_f1_oracle_minus_selected"] = oods["oracle"] - oods["val_selected"]
            row["test_id_f1_oracle_minus_selected"] = (eligible[oracle_lr]["results"]["test_id"]["f1"]
                                                       - sel_run["results"]["test_id"]["f1"])
        rows.append((row, oods))
    # each arm's OOD rank among its model's arms (onehot ranked on its own), under both protocols (1 = best)
    for protocol in ("val_selected", "oracle"):
        by_model: dict[str, list[tuple[float, dict]]] = defaultdict(list)
        for row, oods in rows:
            if np.isfinite(oods[protocol]):
                by_model[row["model"]].append((oods[protocol], row))
        for entries in by_model.values():
            for rank, (_, row) in enumerate(sorted(entries, key=lambda e: -e[0]), start=1):
                row[f"rank_ood_{protocol}"] = rank
    return [row for row, _ in rows]


def oracle_markdown(rows: list[dict], ood_splits: tuple[str, ...]) -> str:
    """The oracle table as Markdown, headed by the label."""
    lines = [f"# OOD-oracle learning-rate sensitivity\n", f"**{ORACLE_LABEL}**\n",
             f"OOD F1 = {ood_label(ood_splits)}; seed-0 runs at both LRs; flagged (diverged) runs are not eligible.\n",
             "| model | arm | val-selected LR | its OOD F1 | oracle LR | its OOD F1 | OOD gain | test_id change | "
             "OOD rank (val / oracle) |", "|---|---|---|---|---|---|---|---|---|"]
    ood_key = f"{ood_splits[0]}_f1" if tuple(ood_splits) == SINGLE_OOD else "ood_mean_f1"
    fmt = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.3f}"  # noqa: E731
    for r in rows:
        lines.append(f"| {r['model']} | {r['arm']} | {r['val_selected_lr']:g} | "
                     f"{fmt(r.get(f'val_selected_seed0_{ood_key}'))} | {r['oracle_lr']:g} | "
                     f"{fmt(r.get(f'oracle_seed0_{ood_key}'))} | {fmt(r.get('ood_f1_oracle_minus_selected'))} | "
                     f"{fmt(r.get('test_id_f1_oracle_minus_selected'))} | {r.get('rank_ood_val_selected', '-')} / "
                     f"{r.get('rank_ood_oracle', '-')} |")
    return "\n".join(lines) + "\n"


# ---- change 3: threshold-free scores -----------------------------------------------------------------------

def threshold_free_rows(runs: list[dict], runs_dir: Path, data_root: Path, flagged: set, selected: dict,
                        ood_splits: tuple[str, ...]) -> list[dict]:
    """threshold_free.csv: per trained run with a sidecar, F1 and the candidate-set AP per split (and the full-map
    AUPRC where rnaft.auprc wrote it)."""
    import json

    from rnaft.auprc import candidate_ap
    from rnaft.auprc import output_path as auprc_path
    from rnaft.train import candidates_path, load_candidates, result_name

    multi = tuple(ood_splits) != SINGLE_OOD
    true_pairs: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    for run in runs:
        config = run["config"]
        if config["arm"] == "vienna":
            continue
        name = run.get("name") or Path(result_name(config["model"], config["arm"], config["lr"], config["seed"],
                                                   config.get("train_subsample"))).stem
        path = candidates_path(Path(runs_dir) / f"{name}.json")
        if not path.exists():
            continue
        cands = load_candidates(path)
        row = {"model": config["model"], "arm": config["arm"], "lr": config["lr"], "seed": config["seed"],
               "flagged": run_key(run) in flagged, "at_selected_lr": config["lr"] == selected.get(
                   (config["model"], config["arm"])), "threshold": run.get("threshold")}
        for split in run["results"]:
            if split not in cands:
                continue
            if split not in true_pairs:
                true_pairs[split] = {ex.id: ex.pairs for ex in load_split(split, data_root)}
            stats = candidate_ap(cands[split], true_pairs[split])
            row[f"{split}_f1"] = run["results"][split]["f1"]
            for k in ("cand_ap_partial", "cand_ap_partial_seqmean", "cand_recall_ceiling"):
                row[f"{split}_{k}"] = stats[k]
        if multi:
            row["ood_mean_f1"] = ood_mean(run, ood_splits)
            for k in ("cand_ap_partial", "cand_ap_partial_seqmean"):
                values = [row.get(f"{s}_{k}", float("nan")) for s in ood_splits]
                row[f"ood_mean_{k}"] = float(np.mean(values))
        full_map = auprc_path(Path(runs_dir) / f"{name}.json")
        if full_map.exists():
            payload = json.loads(full_map.read_text())
            for split, stats in payload["splits"].items():
                for k in ("auprc_fullmap", "auprc_fullmap_seqmean"):
                    row[f"{split}_{k}"] = float("nan") if stats[k] is None else stats[k]
            row["fullmap_f1_check_exact"] = all(s["f1_check"]["exact"] for s in payload["splits"].values())
            if multi and all(s in payload["splits"] for s in ood_splits):
                for k in ("auprc_fullmap", "auprc_fullmap_seqmean"):
                    row[f"ood_mean_{k}"] = float(np.mean([row[f"{s}_{k}"] for s in ood_splits]))
        rows.append(row)
    rows.sort(key=lambda r: (cell_order((r["model"], r["arm"])), r["lr"], r["seed"]))
    return rows


def threshold_free_cell_rows(rows: list[dict]) -> list[dict]:
    """threshold_free_cells.csv: per cell, the mean over the unflagged runs at the selected LR of every score."""
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["at_selected_lr"] and not row["flagged"]:
            by_cell[(row["model"], row["arm"])].append(row)
    out = []
    skip = {"model", "arm", "lr", "seed", "flagged", "at_selected_lr", "threshold", "fullmap_f1_check_exact"}
    for (model, arm), cell in by_cell.items():
        keys = [k for k in dict.fromkeys(k for r in cell for k in r) if k not in skip]
        summary = {"model": model, "arm": arm, "lr": cell[0]["lr"], "n_runs": len(cell)}
        for k in keys:
            values = [r[k] for r in cell if k in r and r[k] is not None and np.isfinite(r[k])]
            summary[k] = float(np.mean(values)) if values else float("nan")
        out.append(summary)
    return out


# ---- change 5: accuracy on the line ---------------------------------------------------------------------------

def probit(f1) -> np.ndarray:
    """Phi^-1 of F1, clipped to [PROBIT_CLIP, 1 - PROBIT_CLIP]."""
    from scipy.stats import norm

    return norm.ppf(np.clip(np.asarray(f1, dtype=float), PROBIT_CLIP, 1 - PROBIT_CLIP))


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares (intercept, slope) of y on x; NaN with fewer than 3 points or no spread in x."""
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    return float(intercept), float(slope)


def line_points(runs: list[dict], model: str, flagged: set, ood_splits: tuple[str, ...]) -> list[dict]:
    """Every trained run of `model`: arm, test_id F1, OOD F1, flag, and whether it defines the line."""
    points = []
    for run in runs:
        c = run["config"]
        if c["model"] != model or c["arm"] in REFERENCE_ARMS:
            continue
        is_flagged = run_key(run) in flagged
        points.append({"arm": c["arm"], "lr": c["lr"], "seed": c["seed"], "id": run["results"]["test_id"]["f1"],
                       "ood": primary_ood(run, ood_splits), "flagged": is_flagged,
                       "defines_line": c["arm"] not in LINE_EXCLUDED_ARMS and not is_flagged})
    return points


def arm_residuals(points: list[dict], intercept: float, slope: float) -> dict[str, tuple[float, float]]:
    """arm -> (mean probit residual, mean F1 residual) over its unflagged points."""
    from scipy.stats import norm

    by_arm: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for p in points:
        if p["flagged"]:
            continue
        predicted = intercept + slope * probit(p["id"])
        by_arm[p["arm"]].append((float(probit(p["ood"]) - predicted), float(p["ood"] - norm.cdf(predicted))))
    return {arm: (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
            for arm, vals in by_arm.items()}


def line_bootstrap(points: list[dict], n_boot: int, seed: int = 0) -> dict[str, np.ndarray]:
    """arm -> (n_boot, 2) resampled mean residuals (probit, F1): every arm's unflagged runs drawn with replacement
    within the arm, the line refitted on the resampled line-defining runs (module docstring)."""
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    kept = [p for p in points if not p["flagged"]]
    arms = sorted({p["arm"] for p in kept})
    data = {arm: (probit([p["id"] for p in kept if p["arm"] == arm]), probit([p["ood"] for p in kept
                                                                             if p["arm"] == arm]),
                  np.array([p["ood"] for p in kept if p["arm"] == arm]))
            for arm in arms}
    line_arms = [arm for arm in arms if arm not in LINE_EXCLUDED_ARMS]
    out = {arm: np.full((n_boot, 2), np.nan) for arm in arms}
    for b in range(n_boot):
        draws = {arm: rng.integers(0, len(data[arm][0]), len(data[arm][0])) for arm in arms}
        x = np.concatenate([data[a][0][draws[a]] for a in line_arms]) if line_arms else np.zeros(0)
        y = np.concatenate([data[a][1][draws[a]] for a in line_arms]) if line_arms else np.zeros(0)
        intercept, slope = fit_line(x, y)
        if not np.isfinite(slope):
            continue
        for arm in arms:
            px, py, f1 = (v[draws[arm]] for v in data[arm])
            predicted = intercept + slope * px
            out[arm][b] = (np.mean(py - predicted), np.mean(f1 - norm.cdf(predicted)))
    return out


def accuracy_on_line(runs: list[dict], flagged: set, ood_splits: tuple[str, ...], n_boot: int
                     ) -> tuple[list[dict], list[dict], dict]:
    """(residual rows, fit rows, per-model points for the plot) of the accuracy-on-the-line analysis."""
    from scipy.stats import norm

    models = [m for m in MODELS if any(r["config"]["model"] == m for r in runs)]
    vienna = [r for r in runs if r["config"]["arm"] == "vienna"]
    residual_rows, fit_rows, panels = [], [], {}
    for model in models:
        points = line_points(runs, model, flagged, ood_splits)
        line = [p for p in points if p["defines_line"]]
        x, y = probit([p["id"] for p in line]), probit([p["ood"] for p in line])
        intercept, slope = fit_line(x, y)
        panels[model] = {"points": points, "intercept": intercept, "slope": slope}
        fit = {"model": model, "ood": ood_label(ood_splits), "n_line_runs": len(line),
               "line_arms": " ".join(sorted({p["arm"] for p in line})), "intercept_probit": intercept,
               "slope_probit": slope, "r_probit": float(np.corrcoef(x, y)[0, 1]) if len(line) > 2 else float("nan"),
               "excluded_from_line": "full, random_init (tested against the line); flagged runs; onehot, vienna "
                                     "(not runs of the model)"}
        if vienna and np.isfinite(slope):
            v = vienna[0]
            predicted = intercept + slope * probit(v["results"]["test_id"]["f1"])
            fit["vienna_residual_probit"] = float(probit(primary_ood(v, ood_splits)) - predicted)
            fit["vienna_residual_f1"] = float(primary_ood(v, ood_splits) - norm.cdf(predicted))
        fit_rows.append(fit)
        if not np.isfinite(slope):
            continue
        point_means = arm_residuals(points, intercept, slope)
        boot = line_bootstrap(points, n_boot)
        for arm in sorted(point_means, key=lambda a: cell_order((model, a))):
            samples = boot[arm]
            finite = samples[np.all(np.isfinite(samples), axis=1)]
            lo, hi = (np.percentile(finite, [2.5, 97.5], axis=0) if len(finite)
                      else (np.full(2, np.nan), np.full(2, np.nan)))
            arm_points = [p for p in points if p["arm"] == arm]
            residual_rows.append({
                "model": model, "arm": arm,
                "role": "line-defining" if arm not in LINE_EXCLUDED_ARMS else "tested against the line",
                "n_runs": sum(not p["flagged"] for p in arm_points),
                "n_flagged_excluded": sum(p["flagged"] for p in arm_points),
                "mean_residual_probit": point_means[arm][0], "ci_low_probit": float(lo[0]),
                "ci_high_probit": float(hi[0]), "mean_residual_f1": point_means[arm][1],
                "ci_low_f1": float(lo[1]), "ci_high_f1": float(hi[1]), "n_boot_valid": len(finite)})
    return residual_rows, fit_rows, {"panels": panels, "vienna": vienna,
                                     "onehot": [r for r in runs if r["config"]["arm"] == "onehot"]}


# ---- figures ------------------------------------------------------------------------------------------------

def style(arm: str) -> tuple[str, str]:
    return ARM_STYLE.get(arm, DEFAULT_STYLE)


def plot_ood_vs_lr(grouped_all: dict, flagged: set, selected: dict, ood_splits: tuple[str, ...], vienna: list[dict],
                   path: Path) -> None:
    """OOD F1 against LR for every arm at every screened LR (seed 0 joined by a line, other seeds as small
    points), one panel per model; full and lp_ft heavier; the selected LR circled; flagged runs as grey crosses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in MODELS if any(k[0] == m for k in grouped_all)] or ["none"]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.3), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        for key in sorted(grouped_all, key=cell_order):
            if key[0] not in (model, "none") or key[1] == "vienna":
                continue
            arm = key[1]
            color, marker = style(arm)
            heavy = arm in ("full", "lp_ft")
            by_lr = grouped_all[key]
            lrs = sorted(lr for lr in by_lr if SCREEN_SEED in by_lr[lr])
            ys = [primary_ood(by_lr[lr][SCREEN_SEED], ood_splits) for lr in lrs]
            ax.plot(lrs, ys, color=color, marker=marker, lw=2.4 if heavy else 1.0, ms=7 if heavy else 5,
                    ls="--" if arm == "onehot" else "-", alpha=1.0 if heavy else 0.8, label=arm,
                    zorder=3 if heavy else 2)
            for lr, seeds in by_lr.items():
                for seed, run in seeds.items():
                    y = primary_ood(run, ood_splits)
                    if run_key(run) in flagged:
                        ax.plot([lr], [y], marker="x", color="#444444", ms=8, mew=1.5, zorder=4)
                    elif seed != SCREEN_SEED:
                        ax.plot([lr], [y], marker=marker, color=color, ms=3, alpha=0.6, ls="none")
            if selected.get(key) in by_lr:
                lr = selected[key]
                y = np.mean([primary_ood(r, ood_splits) for r in by_lr[lr].values() if run_key(r) not in flagged]
                            or [primary_ood(r, ood_splits) for r in by_lr[lr].values()])
                ax.plot([lr], [y], marker="o", ms=13, mfc="none", mec=color, mew=1.5, zorder=5)
        if vienna:
            ax.axhline(primary_ood(vienna[0], ood_splits), color="black", ls=":", lw=1, label="ViennaRNA")
        ax.set_xscale("log")
        ax.set_title(model)
        ax.set_xlabel("learning rate")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    axes[0][0].set_ylabel(f"{ood_label(ood_splits)}, seed 0")
    fig.text(0.5, 0.005, "Lines: seed 0 at every screened LR (head LR for onehot and the frozen arms, backbone or "
             "adapter LR otherwise); small points: other seeds; circle: val-selected LR (mean of its unflagged seeds); "
             "x: diverged run (pre-registered rule); dotted: ViennaRNA.", ha="center", va="bottom", fontsize=7,
             wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy_on_line(data: dict, ood_splits: tuple[str, ...], path: Path) -> None:
    """test_id F1 (x) against OOD F1 (y) on probit axes, every run, one panel per model, the fitted line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    panels = data["panels"]
    models = list(panels) or ["none"]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 5), squeeze=False)
    for ax, model in zip(axes[0], models):
        panel = panels.get(model, {"points": [], "intercept": float("nan"), "slope": float("nan")})
        points = panel["points"]
        for arm in sorted({p["arm"] for p in points}, key=lambda a: cell_order((model, a))):
            color, marker = style(arm)
            mine = [p for p in points if p["arm"] == arm and not p["flagged"]]
            if mine:
                ax.scatter(probit([p["id"] for p in mine]), probit([p["ood"] for p in mine]), color=color,
                           marker=marker, s=40, label=arm + ("" if arm not in LINE_EXCLUDED_ARMS else " (not in fit)"),
                           edgecolor="white", linewidth=0.5, zorder=3)
        refs = [(run["results"]["test_id"]["f1"], primary_ood(run, ood_splits))
                for run in data["onehot"] + data["vienna"]]
        shown = [(p["id"], p["ood"]) for p in points if not p["flagged"]] + refs
        if shown:  # axes fit the unflagged runs and the references; a diverged run far below is not drawn
            xs, ys = probit([v[0] for v in shown]), probit([v[1] for v in shown])
            pad_x, pad_y = 0.1 * max(np.ptp(xs), 0.1), 0.1 * max(np.ptp(ys), 0.1)
            box = (xs.min() - pad_x, xs.max() + pad_x, ys.min() - pad_y, ys.max() + pad_y)
        bad = [p for p in points if p["flagged"]]
        if bad:
            bx, by = probit([p["id"] for p in bad]), probit([p["ood"] for p in bad])
            inside = (bx >= box[0]) & (bx <= box[1]) & (by >= box[2]) & (by <= box[3]) if shown else bx == bx
            ax.scatter(bx[inside], by[inside], marker="x", color="#444444", s=40, zorder=3,
                       label=f"diverged (excluded; {int((~inside).sum())} outside the axes)")
        for run in data["onehot"]:
            ax.scatter(probit(run["results"]["test_id"]["f1"]), probit(primary_ood(run, ood_splits)),
                       color=style("onehot")[0], marker=style("onehot")[1], s=40, zorder=3,
                       label="onehot (reference)" if run is data["onehot"][0] else None)
        for run in data["vienna"]:
            ax.scatter(probit(run["results"]["test_id"]["f1"]), probit(primary_ood(run, ood_splits)),
                       color="black", marker="*", s=160, zorder=4, label="ViennaRNA (reference)")
        if shown:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
        if np.isfinite(panel["slope"]):
            xs = np.array(ax.get_xlim())
            ax.plot(xs, panel["intercept"] + panel["slope"] * xs, color="black", lw=1,
                    label=f"line (probit fit; slope {panel['slope']:.2f})")
            ax.set_xlim(xs)
        lims = ax.get_xlim(), ax.get_ylim()
        lo, hi = min(lims[0][0], lims[1][0]), max(lims[0][1], lims[1][1])
        ax.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=0.8, ls="--", label="y = x", zorder=1)
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
        for setter, labels, lim in ((ax.set_xticks, ax.set_xticklabels, lims[0]),
                                    (ax.set_yticks, ax.set_yticklabels, lims[1])):
            span = norm.cdf(lim[1]) - norm.cdf(lim[0])  # visible F1 range: finer ticks when zoomed in
            ticks = np.round(np.arange(0.05, 0.951, 0.05 if span < 0.4 else 0.1), 2)
            setter(probit(ticks))
            labels([f"{t:g}" for t in ticks])
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
        ax.set_title(model)
        ax.set_xlabel("familiar-family F1 (test_id), probit scale")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    axes[0][0].set_ylabel(f"unseen-family F1: {ood_label(ood_splits)}, probit scale")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- everything ----------------------------------------------------------------------------------------------

def write_analysis(runs: list[dict], runs_dir: Path, out_dir: Path, dataset: str, data_root: Path,
                   n_boot: int = N_BOOT) -> list[str]:
    """Write every file of the module docstring into `out_dir`; returns their names. `runs` are the report's runs
    (one train subsample, vienna included)."""
    import sys

    ood_splits = OOD_SPLITS[dataset]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped_all = group_runs(runs)
    flags = flag_rows(runs)
    flagged = {(r["model"], r["arm"], r["lr"], r["seed"], r["train_subsample"]) for r in flags if r["flagged"]}
    grouped_rule = apply_rule(grouped_all, flagged)
    selected = selected_lrs(grouped_rule)
    written = []

    write_csv(out_dir / "diverged_runs.csv", diverged_rows(runs, grouped_all, flagged, selected), FLAG_COLUMNS)
    written.append("diverged_runs.csv")
    write_csv(out_dir / "lr_sweep.csv", lr_sweep_rows(grouped_all, flagged, selected, ood_splits))
    oracle = oracle_rows(grouped_all, flagged, selected, ood_splits)
    write_csv(out_dir / "ood_oracle_sensitivity.csv", oracle)
    (out_dir / "ood_oracle_sensitivity.md").write_text(oracle_markdown(oracle, ood_splits))
    vienna = [r for r in runs if r["config"]["arm"] == "vienna"]
    plot_ood_vs_lr(grouped_all, flagged, selected, ood_splits, vienna, out_dir / "ood_vs_lr.png")
    written += ["lr_sweep.csv", "ood_oracle_sensitivity.csv", "ood_oracle_sensitivity.md", "ood_vs_lr.png"]

    try:
        free = threshold_free_rows(runs, runs_dir, data_root, flagged, selected, ood_splits)
    except FileNotFoundError as err:  # the prepared split files are needed for the reference pairs
        print(f"WARNING: threshold-free scores skipped: {err} (pass --data-root)", file=sys.stderr)
        free = []
    if free:
        write_csv(out_dir / "threshold_free.csv", free)
        write_csv(out_dir / "threshold_free_cells.csv", threshold_free_cell_rows(free))
        written += ["threshold_free.csv", "threshold_free_cells.csv"]

    residuals, fits, panels = accuracy_on_line(runs, flagged, ood_splits, n_boot)
    write_csv(out_dir / "accuracy_on_the_line.csv", residuals)
    write_csv(out_dir / "accuracy_on_the_line_fit.csv", fits)
    plot_accuracy_on_line(panels, ood_splits, out_dir / "accuracy_on_the_line.png")
    written += ["accuracy_on_the_line.csv", "accuracy_on_the_line_fit.csv", "accuracy_on_the_line.png"]

    (out_dir / "index.md").write_text(index_text(written, ood_splits))
    return written + ["index.md"]


def index_text(written: list[str], ood_splits: tuple[str, ...]) -> str:
    """What the extended directory holds and the rules it applies (written next to the files)."""
    return "\n".join([
        "# Extended analysis outputs (rnaft.analysis; README section 9)", "",
        f"OOD F1 here: {ood_label(ood_splits)}.", "",
        f"Diverged-run rule (pre-registered): {RULE_TEXT}. Flagged runs are never the selected LR unless every seed-0 "
        "run of the cell is flagged, and are left out of seed means, contrasts, the oracle and the line fit "
        "(diverged_runs.csv).", "",
        f"ood_oracle_sensitivity.*: {ORACLE_LABEL}", "",
        "threshold_free.csv: `*_cand_ap_partial*` is the candidate-set AP, a partial precision-recall curve over the "
        "decoder's mutual-max candidate pairs only (recall capped at `*_cand_recall_ceiling`); `*_auprc_fullmap*` is "
        "the full-map AUPRC from rnaft.auprc (GPU), present only where its JSON exists.", "",
        "accuracy_on_the_line.*: probit axes; the line is fitted on the model's unflagged runs of every arm except "
        "full and random_init; residual intervals: bootstrap over runs (rnaft.analysis docstring).", "",
        "Files: " + ", ".join(written), ""])
