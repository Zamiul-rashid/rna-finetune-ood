"""Pre-registered rule for diverged runs (README section 9; fixed 2026-11-21, before any CHANRG result was seen).

Why: a run whose optimisation failed (the loss blew up, or the model never learned) is not evidence about an
adaptation method, yet a failed run can look like a fine-tuning effect (lit/scope.md section 4, threat 4). Which
runs count as failed is decided by a mechanical rule written down before the CHANRG results, not by looking at them.

**The rule.** A trained run is *diverged* when either holds:
- C1 (never learned): its best val F1 (`results.val.f1`, the kept state) is below DIVERGED_RATIO = 0.5 times the
  median best val F1 of the other runs in the same cell (same model, arm and train subsample; every LR and seed);
- C2 (collapsed late): the val F1 of its last epoch is more than DIVERGED_DROP = 0.10 below the best val F1 of the
  same training stage (for lp_ft, stage 2: the stage whose state is kept).
ViennaRNA (no training) and runs without curves are never flagged by C2; a cell with a single run cannot apply C1.

**What a flag does** (everything else keeps every run):
- LR selection: a flagged seed-0 screen run is not eligible, so the val-selected LR is never a flagged run, unless
  every seed-0 run of the cell is flagged; then the cell is left exactly as it is and reported as "all flagged";
- means over seeds, bootstraps and contrasts: a flagged run at the selected LR is left out (unless the whole cell
  is flagged, as above);
- the per-LR table shows every run with its flag; its seed means, the OOD-oracle sensitivity, the
  accuracy-on-the-line fit and the arm residuals leave flagged runs out (they stay in the plots, marked).

Checked on the bpRNA pilot (results/pilot/runs on worker_a, 2026-11-21 00:10, 54 trained runs): the rule flags exactly
ERNIE-RNA random_init 1e-4 (C2), 3e-4 and 1e-3 (C1), RiNALMo-mega random_init 1e-4, 3e-4, 1e-3 (C2) and
RiNALMo-mega lora 1e-3 (C2), all seed 0; no run at a selected LR, so no pilot number changes. The unflagged runs
are far from both thresholds: largest last-epoch drop 0.015, smallest ratio to the cell median 0.95.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

DIVERGED_RATIO = 0.5  # C1: best val F1 below this fraction of the cell's median (other runs)
DIVERGED_DROP = 0.10  # C2: last-epoch val F1 more than this below the stage's best
SCREEN_SEED = 0  # rnaft.grid.SCREEN_SEED (not imported: this module must stay import-light)

RULE_TEXT = (f"diverged = best val F1 < {DIVERGED_RATIO} x the median best val F1 of the other runs of the cell "
             f"(C1), or last-epoch val F1 more than {DIVERGED_DROP:.2f} below the stage's best (C2); "
             "pre-registered 2026-11-21, before the CHANRG results")

FLAG_COLUMNS = ["model", "arm", "lr", "seed", "train_subsample", "best_val_f1", "last_val_f1", "val_drop",
                "cell_median_val_f1_others", "ratio_to_cell_median", "c1_never_learned", "c2_late_collapse",
                "flagged", "at_selected_lr", "consequence"]


def run_key(run: dict) -> tuple:
    """(model, arm, lr, seed, train_subsample): identifies a run within one runs directory."""
    c = run["config"]
    return c["model"], c["arm"], c["lr"], c["seed"], c.get("train_subsample")


def final_stage_val_curve(run: dict) -> list[float]:
    """Val F1 per epoch of the stage whose state is kept (lp_ft: stage 2, after `stage_boundary`)."""
    curves = run.get("curves") or []
    boundary = run.get("stage_boundary") or 0
    return [entry["val_f1"] for entry in curves[boundary:]]


def flag_rows(runs: list[dict]) -> list[dict]:
    """One row per trained run (vienna excluded): the quantities of the rule, C1, C2 and the flag."""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for run in runs:
        if run["config"]["arm"] == "vienna":
            continue
        c = run["config"]
        cells[(c["model"], c["arm"], c.get("train_subsample"))].append(run)
    rows = []
    for (model, arm, subsample), cell in cells.items():
        bests = [run["results"]["val"]["f1"] for run in cell]
        for k, run in enumerate(cell):
            others = bests[:k] + bests[k + 1:]
            median = float(np.median(others)) if others else float("nan")
            best = bests[k]
            curve = final_stage_val_curve(run)
            last = curve[-1] if curve else float("nan")
            drop = (max(curve) - last) if curve else float("nan")
            c1 = bool(others) and best < DIVERGED_RATIO * median
            c2 = bool(curve) and drop > DIVERGED_DROP
            rows.append({"model": model, "arm": arm, "lr": run["config"]["lr"], "seed": run["config"]["seed"],
                         "train_subsample": subsample, "best_val_f1": best, "last_val_f1": last, "val_drop": drop,
                         "cell_median_val_f1_others": median,
                         "ratio_to_cell_median": best / median if others and median > 0 else float("nan"),
                         "c1_never_learned": c1, "c2_late_collapse": c2, "flagged": c1 or c2})
    rows.sort(key=lambda r: (r["model"], r["arm"], r["lr"], r["seed"]))
    return rows


def flagged_keys(runs: list[dict]) -> set[tuple]:
    """run_key of every run the rule flags."""
    return {(r["model"], r["arm"], r["lr"], r["seed"], r["train_subsample"]) for r in flag_rows(runs) if r["flagged"]}


def cell_all_flagged(by_lr: dict[float, dict[int, dict]], flagged: set[tuple]) -> bool:
    """True when every seed-0 run of the cell is flagged (or, for a cell without seed-0 runs, every run)."""
    runs = [seeds[SCREEN_SEED] for seeds in by_lr.values() if SCREEN_SEED in seeds]
    runs = runs or [run for seeds in by_lr.values() for run in seeds.values()]
    return bool(runs) and all(run_key(run) in flagged for run in runs)


def apply_rule(grouped: dict, flagged: set[tuple]) -> dict:
    """grouped ((model, arm) -> lr -> seed -> run, rnaft.report.group_runs) without the flagged runs, cell by cell;
    a cell whose seed-0 runs are all flagged is kept whole. LRs left without runs disappear, so
    rnaft.report.chosen_seeds then selects among unflagged seed-0 runs and averages unflagged seeds only."""
    out: dict = {}
    for key, by_lr in grouped.items():
        if not flagged or cell_all_flagged(by_lr, flagged):
            out[key] = by_lr
            continue
        kept = {}
        for lr, seeds in by_lr.items():
            remaining = {seed: run for seed, run in seeds.items() if run_key(run) not in flagged}
            if remaining:
                kept[lr] = remaining
        out[key] = kept
    return out
