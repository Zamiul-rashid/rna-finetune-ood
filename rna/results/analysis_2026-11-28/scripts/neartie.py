"""Near-tie sensitivity for ERNIE-RNA's whole-encoder cells at lr 3e-5 (reviews/2026-11-27/decisions.md D5, M1/DA-C1;
post hoc, not pre-registered; never part of the registered run set).

CHANRG: full and LP-FT at 3e-5, seed 0 = the grid's screen run (runs_chanrg), seeds 1, 2 = results/chanrg/runs_neartie
(worker_d, worker_c: full; worker_e: LP-FT). bpRNA: full at 3e-5, seed 0 = grid screen run (runs_bprna), seeds 1, 2 = E10a
(results/pilot/e10/runs); LP-FT at 3e-5: seed 0 = grid screen run, seeds 1, 2 = results/pilot/runs_neartie
(worker_e, added 2026-11-28; was seed 0 only).
Diverged-run rule (rnaft.divergence.flag_rows) applied to the cell's registered runs plus the extra runs (C1 against
the median best val F1 of the other runs of the same model x arm, every LR; C2 on the run's own curve).

Contrasts "as if 3e-5 had been selected": rnaft.report.two_level_bootstrap, the registered primary bootstrap, called
unchanged (seed 0, N_BOOT = 10,000; CHANRG: seeds then families, OOD mean; bpRNA: seeds then sequences, bpRNA-new),
so intervals and p are on the registered footing. Not Holm-adjusted (post hoc, descriptive). Check: the same call on
the registered selected cells reproduces primary_contrasts.csv exactly (`check` rows).
Writes neartie/neartie_runs.csv (one row per run), neartie/neartie_cells.csv (per benchmark x arm x lr: seed means)
and neartie/neartie_contrasts.csv."""
import csv, glob, json, os
import numpy as np
from rnaft.data import OOD_SPLITS
from rnaft.divergence import apply_rule, flag_rows, flagged_keys
from rnaft.report import (EQUIVALENCE_MARGIN, N_BOOT, chosen_seeds, group_runs, load_runs, load_split_info,
                          ood_mean, select_subsample, two_level_bootstrap)

RES = "rna/results"
OUT = f"{RES}/analysis_2026-11-28"
LR = 3e-5
DATA = {"bprna": None, "chanrg": "/workers/worker_a/rna/data/chanrg"}
EXTRA = {"chanrg": [f"{RES}/fleet/*/results/chanrg/runs_neartie/ernierna__*__lr3e-05__s*__tr30000.json"],
         "bprna": [f"{RES}/fleet/*/results/pilot/e10/runs/ernierna__full__lr3e-05__s*.json",
                   # 2026-11-28 post hoc: bpRNA LP-FT seeds 1, 2 at 3e-5 (worker_e, RTX 3080 Ti, as its seed 0)
                   f"{RES}/fleet/*/results/pilot/runs_neartie/ernierna__lp_ft__lr3e-05__s*.json"]}


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


run_rows, cell_rows, con_rows = [], [], []
for ds in ("chanrg", "bprna"):
    splits = OOD_SPLITS[ds]
    sub = 30000 if ds == "chanrg" else None
    main = select_subsample(load_runs(f"{OUT}/runs_{ds}"), sub)
    extra_paths = sorted(p for g in EXTRA[ds] for p in glob.glob(g))
    extra = [json.load(open(p)) for p in extra_paths]
    names = [r["name"] for r in extra]
    assert len(set(names)) == len(names), names
    reg = {k: chosen_seeds(v) for k, v in apply_rule(group_runs(main), flagged_keys(main)).items()}
    flags = {(r["model"], r["arm"], r["lr"], r["seed"]): r for r in flag_rows(
        [r for r in main if r["config"]["model"] == "ernierna"] + extra)}
    src = {id(r): "registered grid (seed-0 screen)" for r in main}
    src.update({id(r): p.replace(RES + "/", "") for r, p in zip(extra, extra_paths)})
    by = group_runs([r for r in main if r["config"]["model"] == "ernierna"] + extra)
    sets = {}
    for arm in ("full", "lp_ft"):
        runs = [by[("ernierna", arm)][LR][s] for s in sorted(by[("ernierna", arm)][LR])]
        sets[arm] = runs
        for r in runs:
            c, res = r["config"], r["results"]
            f = flags[("ernierna", arm, LR, c["seed"])]
            row = {"dataset": ds, "model": "ernierna", "arm": arm, "lr": LR, "seed": c["seed"],
                   "source": src[id(r)], "gpu": r.get("gpu_name"), "val_f1": res["val"]["f1"],
                   "test_id_f1": res["test_id"]["f1"],
                   **{f"{s}_f1": res[s]["f1"] for s in splits}, "ood_mean_f1": ood_mean(r, splits),
                   "best_epoch": r.get("best_epoch"), "epochs_run": r.get("epochs_run"),
                   "c1": f["c1_never_learned"], "c2": f["c2_late_collapse"], "flagged": f["flagged"]}
            run_rows.append(row)
    for arm, lr_ in (("full", LR), ("lp_ft", LR), ("full", None), ("lp_ft", None), ("frozen_last", None)):
        if lr_ is None:
            lr_, runs = reg[("ernierna", arm)]
            what = "registered (val-selected LR)"
        else:
            runs = sets[arm]
            what = "near-tie: 3e-5"
        ok = [r for r in runs if not flags.get(("ernierna", arm, r["config"]["lr"], r["config"]["seed"]),
                                               {"flagged": False})["flagged"]]
        row = {"dataset": ds, "model": "ernierna", "arm": arm, "lr": lr_, "what": what, "n": len(ok),
               "n_flagged": len(runs) - len(ok), "seeds": " ".join(str(r["config"]["seed"]) for r in ok)}
        for k, fn in [("test_id_f1", lambda r: r["results"]["test_id"]["f1"])] + \
                [(f"{s}_f1", (lambda s: lambda r: r["results"][s]["f1"])(s)) for s in splits] + \
                ([("ood_mean_f1", lambda r: ood_mean(r, splits))] if len(splits) > 1 else []):
            x = np.array([fn(r) for r in ok])
            row[f"{k}_mean"], row[f"{k}_sd"] = x.mean(), (x.std(ddof=1) if len(x) > 1 else None)
        cell_rows.append(row)
        if what.startswith("near"):
            sets[arm] = ok

    info = load_split_info(DATA[ds], ("test_id", *splits)) if DATA[ds] else None
    metric = "ood_mean_f1" if len(splits) > 1 else "test_ood_f1"
    probe = reg[("ernierna", "frozen_last")][1]
    full_reg = reg[("ernierna", "full")][1]
    lpft_reg = reg[("ernierna", "lp_ft")][1]
    todo = [("check: registered frozen_last - full (must equal primary_contrasts.csv)", "frozen_last", probe, full_reg),
            ("check: registered lp_ft - full (must equal primary_contrasts.csv)", "lp_ft", lpft_reg, full_reg),
            ("frozen_last (selected) - full at 3e-5", "frozen_last", probe, sets["full"])]
    if len(sets["lp_ft"]) > 1:
        todo.append(("lp_ft at 3e-5 - full at 3e-5", "lp_ft", sets["lp_ft"], sets["full"]))
    for label, arm, a, r in todo:
        res = two_level_bootstrap(a, r, splits, N_BOOT, split_info=info, margin=EQUIVALENCE_MARGIN)[metric]
        con_rows.append({"dataset": ds, "contrast": label, "arm": arm, "metric": metric,
                         "level": "seeds, then families" if info else "seeds, then sequences",
                         "n_seeds_arm": len(a), "n_seeds_reference": len(r),
                         "arm_lr": a[0]["config"]["lr"], "reference_lr": r[0]["config"]["lr"],
                         **{k: res[k] for k in ("estimate", "ci_low", "ci_high", "p_two_sided")},
                         "role": "post hoc sensitivity (decisions.md D5); no Holm" if not label.startswith("check")
                         else "check"})

write(f"{OUT}/neartie/neartie_runs.csv", run_rows)
write(f"{OUT}/neartie/neartie_cells.csv", cell_rows)
write(f"{OUT}/neartie/neartie_contrasts.csv", con_rows)
pc = {(ds, r["model"], r["arm"]): r for ds in ("bprna", "chanrg")
      for r in csv.DictReader(open(f"{OUT}/{ds}/report/primary_contrasts.csv"))}
for c in con_rows:
    if c["contrast"].startswith("check"):
        p = pc[(c["dataset"], "ernierna", c["arm"])]
        same = all(abs(float(p[k]) - c[k2]) < 1e-12 for k, k2 in (("estimate", "estimate"), ("ci_low", "ci_low"),
                                                                 ("ci_high", "ci_high"), ("p_two_level", "p_two_sided")))
        print("CHECK", c["dataset"], c["arm"], "reproduces primary_contrasts.csv:", same)
        assert same
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()})
print("wrote", f"{OUT}/neartie")
