"""E10 (bpRNA; README section 6): descriptive summary, never pooled with the registered cells.
(a) full, seeds 1-2 at the two unselected LRs; (b) full at 3e-6, seeds 0-2; (c) the primary-contrast cells
repeated on one GPU model (RTX 4080 SUPER), results/pilot/e10_gpu; since 2026-11-26 also the E10c replacement seeds
(launcher cells e10r/*: RiNALMo-mega full 1e-4 seeds 3, 4 and LP-FT 1e-4 seed 3, same directory and GPU model),
marked `replacement` = True (2026-11-28 copy; n_replacement per cell).
Diverged-run rule (rnaft.divergence) per run: C2 on the run's own curve, C1 against the median best val F1 of the
main-grid runs (runs_bprna) of the same model and arm. Flagged runs stay in e10_runs.csv and are left out of the
cell means in e10_cells.csv (n_flagged says how many).
Reference columns (not pooled): the main grid's seed-0 run at the same LR, and the main grid's selected cell."""
import csv, glob, json
from collections import defaultdict
import numpy as np
from rnaft.divergence import DIVERGED_DROP, DIVERGED_RATIO, apply_rule, final_stage_val_curve, flagged_keys
from rnaft.report import chosen_seeds, group_runs, load_runs

RES = "rna/results"
OUT = f"{RES}/analysis_2026-11-28"
main = load_runs(f"{OUT}/runs_bprna")
grouped = group_runs(main)
chosen = {k: chosen_seeds(v) for k, v in apply_rule(group_runs(main), flagged_keys(main)).items()}
best = defaultdict(list)
for r in main:
    best[(r["config"]["model"], r["config"]["arm"])].append(r["results"]["val"]["f1"])


def write(path, rows):
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


runs = []
for p in sorted(glob.glob(f"{RES}/fleet/*/results/pilot/e10*/runs/*.json")):
    r = json.load(open(p))
    c = r["config"]
    part = "c (one GPU model)" if "/e10_gpu/" in p else "b (lr 3e-6)" if c["lr"] == 3e-6 else "a (unselected LRs)"
    curve = final_stage_val_curve(r)
    v = r["results"]["val"]["f1"]
    med = float(np.median(best[(c["model"], c["arm"])]))
    c1, c2 = v < DIVERGED_RATIO * med, bool(curve) and max(curve) - curve[-1] > DIVERGED_DROP
    tid, ood = r["results"]["test_id"]["f1"], r["results"]["test_ood"]["f1"]
    runs.append({"part": part, "model": c["model"], "arm": c["arm"], "lr": c["lr"], "seed": c["seed"],
                 "gpu": r.get("gpu_name"), "host": r.get("host"), "val_f1": v, "test_id_f1": tid,
                 "test_ood_f1": ood, "retention": ood / tid, "best_epoch": r.get("best_epoch"),
                 "epochs_run": r.get("epochs_run"), "c1": c1, "c2": c2, "flagged": c1 or c2,
                 "replacement": "/e10_gpu/" in p and c["seed"] >= 3,
                 "file": p.replace(RES + "/", "")})
__import__("os").makedirs(f"{OUT}/e10", exist_ok=True)
write(f"{OUT}/e10/e10_runs.csv", runs)

cells = defaultdict(list)
for r in runs:
    cells[(r["part"], r["model"], r["arm"], r["lr"])].append(r)
rows = []
for (part, model, arm, lr), rs in sorted(cells.items()):
    ok = [r for r in rs if not r["flagged"]]
    row = {"part": part, "model": model, "arm": arm, "lr": lr, "n_runs": len(rs), "n_flagged": len(rs) - len(ok),
           "n_replacement": sum(r["replacement"] for r in rs),
           "seeds": " ".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"])),
           "gpus": ";".join(sorted({r["gpu"] for r in rs}))}
    for k in ("val_f1", "test_id_f1", "test_ood_f1", "retention"):
        x = np.array([r[k] for r in ok])
        row[f"{k}_mean"] = x.mean() if len(x) else None
        row[f"{k}_sd"] = x.std(ddof=1) if len(x) > 1 else None
    s0 = grouped.get((model, arm), {}).get(lr, {}).get(0)
    row["main_seed0_test_ood_f1"] = s0["results"]["test_ood"]["f1"] if s0 else None
    sel_lr, sel = chosen.get((model, arm), (None, []))
    row["main_selected_lr"] = sel_lr
    row["main_selected_n_seeds"] = len(sel)
    row["main_selected_test_id_f1_mean"] = float(np.mean([r["results"]["test_id"]["f1"] for r in sel])) if sel else None
    row["main_selected_test_ood_f1_mean"] = float(np.mean([r["results"]["test_ood"]["f1"] for r in sel])) if sel else None
    row["main_selected_gpus"] = ";".join(sorted({r.get("gpu_name") or "?" for r in sel}))
    rows.append(row)
write(f"{OUT}/e10/e10_cells.csv", rows)
for r in rows:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
