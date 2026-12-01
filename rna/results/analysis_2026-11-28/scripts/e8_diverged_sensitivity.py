"""E8 sensitivity (not pre-registered): rnaft.drift --analyze does not apply the diverged-run rule. Flag each drift
run with the rule of rnaft.divergence (C1 against the cell's runs in runs_<ds>/, C2 on the run's own curve, read
from the run JSON whose checkpoint the drift used: runs_ckpt/ on the drift file's host first, else runs/), then
redo the primary test (rnaft.drift.primary_tests) without the flagged runs.
Writes drift_<ds>/e8_run_flags.csv and e8_primary_excluding_diverged.csv (both datasets)."""
import csv, json, os
from collections import defaultdict
import numpy as np
from rnaft.divergence import DIVERGED_RATIO, DIVERGED_DROP, final_stage_val_curve
from rnaft.drift import primary_tests, PRIMARY_MEASURE, ROBUSTNESS_MEASURE, ROBUSTNESS_ROLE
from rnaft.report import load_runs

OUT = "rna/results/analysis_2026-11-28"
out_rows = []
for ds, sub in (("bprna", "pilot"), ("chanrg", "chanrg")):
    cells = defaultdict(list)
    for r in load_runs(f"{OUT}/runs_{ds}"):
        c = r["config"]
        cells[(c["model"], c["arm"])].append(r["results"]["val"]["f1"])
    result = json.load(open(f"{OUT}/drift_{ds}/analysis.json"))
    flags = []
    for row in result["runs"]:
        target = os.path.realpath(f"{OUT}/drift_{ds}/{row['run']}.drift.json")
        host = target.split(f"/results/{sub}/drift/")[0]
        name = row["run"] + ".json"
        cands = [f"{host}/results/{sub}/runs_ckpt/{name}", f"{host}/results/{sub}/runs/{name}", f"{OUT}/runs_{ds}/{name}"]
        path = next((p for p in cands if os.path.exists(p)), None)
        run = json.load(open(path))
        curve = final_stage_val_curve(run)
        best = run["results"]["val"]["f1"]
        others = [v for v in cells[(row["model"], row["arm"])] if v != best]
        med = float(np.median(others)) if others else float("nan")
        c1 = bool(others) and best < DIVERGED_RATIO * med
        c2 = bool(curve) and max(curve) - curve[-1] > DIVERGED_DROP
        row["flagged"] = c1 or c2
        flags.append({"dataset": ds, "run": row["run"], "arm": row["arm"], "run_json": path.replace(OUT + "/", ""),
                      "best_val_f1": best, "last_val_f1": curve[-1] if curve else None, "c1": c1, "c2": c2,
                      "flagged": c1 or c2, "ood_f1": row["ood_f1"], "id_gain_vs_frozen": row["id_gain_vs_frozen"]})
    with open(f"{OUT}/drift_{ds}/e8_run_flags.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(flags[0])); w.writeheader(); w.writerows(flags)
    kept = [r for r in result["runs"] if not r["flagged"]]
    for t in primary_tests(kept) + primary_tests(kept, measure=ROBUSTNESS_MEASURE, role=ROBUSTNESS_ROLE):
        out_rows.append({"dataset": ds, "n_flagged_dropped": sum(1 for r in result["runs"] if r["flagged"]
                                                                 and r["model"] == t["model"] and r["in_primary_set"]),
                         **{k: t[k] for k in ("model", "role", "measure", "n_runs", "rho_partial", "p_perm",
                                              "rho_retention", "p_perm_retention")}})
with open(f"{OUT}/e8_primary_excluding_diverged.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
for r in out_rows:
    print(r)

# E7 with the same flags: e7_wiseft_runs.csv gains `flagged` (same checkpoint as the drift file of that run name);
# e7_wiseft_cells_excluding_diverged.csv = the cell means without flagged runs.
import pandas as pd
flags = pd.concat(pd.read_csv(f"{OUT}/drift_{ds}/e8_run_flags.csv") for ds in ("bprna", "chanrg"))
flags["key"] = flags.run.str.replace("__tr30000", "")
runs7 = pd.read_csv(f"{OUT}/e7_wiseft_runs.csv").drop(columns="flagged", errors="ignore")
runs7["key"] = runs7.source.str.split("/").str[-1].str.replace(".wiseft.json", "").str.replace("__tr30000", "")
runs7 = runs7.merge(flags[["dataset", "key", "flagged"]], on=["dataset", "key"], how="left").drop(columns="key")
assert runs7.flagged.notna().all(), "a wiseft run without a drift flag"
runs7.to_csv(f"{OUT}/e7_wiseft_runs.csv", index=False)
cols = ["alpha", "val_f1", "test_id_f1", "ood_f1", "ood_f1_minus_alpha1", "test_id_f1_minus_alpha1"]
g = runs7[~runs7.flagged].groupby(["dataset", "model", "arm", "lr", "variant", "rule"])
cells7 = g[cols].agg(["mean", "std"])
cells7.columns = [f"{a}_{b}" for a, b in cells7.columns]
cells7.insert(0, "seeds", g.seed.apply(lambda s: " ".join(map(str, sorted(s)))))
cells7.insert(0, "n_seeds", g.size())
cells7.reset_index().to_csv(f"{OUT}/e7_wiseft_cells_excluding_diverged.csv", index=False)
print(runs7[runs7.flagged][["dataset", "model", "arm", "lr", "seed"]].drop_duplicates())
