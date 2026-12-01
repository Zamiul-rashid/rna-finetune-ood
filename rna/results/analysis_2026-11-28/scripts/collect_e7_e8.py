"""Gather the fleet's E7 (wiseft) and E8 (drift) files for the six encoders (2026-11-28 copy: structrfm, rnaernie added).

E8: one symlink per file name in drift_<ds>/ (rnaft.drift --analyze then runs on it). A name present on several
hosts: the schema-2 copy (kNN + baselines) wins, then the first host in sorted order.
E7: e7_wiseft_runs.csv (one row per run x variant x rule: the pre-registered alpha = 0.5 point and the val-tolerance
point), e7_wiseft_curves.csv (every alpha), e7_wiseft_cells.csv (seed means per dataset/model/arm/lr/variant/rule).
"""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np

RES = "rna/results"
OUT = f"{RES}/analysis_2026-11-28"
MODELS = {"ernierna", "rinalmo-mega", "rinalmo-micro", "rnafm", "structrfm", "rnaernie"}
DS = {"pilot": "bprna", "chanrg": "chanrg"}


def pick(paths):
    def key(p):
        d = json.load(open(p))
        return (d.get("schema") != 2, p)
    return sorted(paths, key=key)[0]


def gather(ds, kind):
    by = defaultdict(list)
    for p in glob.glob(f"{RES}/fleet/**/results/{ds}/{kind}/*.json", recursive=True):
        name = os.path.basename(p)
        if name.split("__")[0] in MODELS:
            by[name].append(p)
    return {n: pick(ps) for n, ps in sorted(by.items())}


def write(path, rows):
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


runs, curves = [], []
for ds, name in DS.items():
    d = f"{OUT}/drift_{name}"
    os.makedirs(d, exist_ok=True)
    for n, p in gather(ds, "drift").items():
        if not os.path.lexists(f"{d}/{n}"):
            os.symlink(p, f"{d}/{n}")
    for n, p in gather(ds, "wiseft").items():
        w = json.load(open(p))
        c = w["config"]
        base = {"dataset": name, "model": c["model"], "arm": c["arm"], "lr": c["lr"], "seed": c["seed"],
                "source": p.replace(RES + "/", ""), "alpha1_exact": all(v.get("exact") for v in w["alpha1_check"].values())}
        for variant, s in w["summary"].items():
            for rule, key in (("alpha0.5_fixed (primary)", "primary_fixed_alpha"),
                              ("val_tolerance_0.005 (secondary)", "secondary_val_tolerance")):
                pt = s.get(key) or {}
                runs.append(base | {"variant": variant, "variant_role": s["role"], "rule": rule,
                                    **{k: pt.get(k) for k in ("alpha", "threshold", "val_f1", "test_id_f1", "ood_f1",
                                                              "retention", "ood_f1_minus_alpha1",
                                                              "test_id_f1_minus_alpha1")}})
        for variant, pts in w["variants"].items():
            for pt in pts:
                r = pt["results"]
                ood = pt.get("ood_mean_f1", r.get("test_ood", {}).get("f1"))
                curves.append(base | {"variant": variant, "alpha": pt["alpha"], "threshold": pt["threshold"],
                                      "val_f1": r.get("val", {}).get("f1"), "test_id_f1": r["test_id"]["f1"],
                                      "ood_f1": ood, **{f"{k}_f1": v["f1"] for k, v in r.items()
                                                        if k.startswith("test_gen")}})

write(f"{OUT}/e7_wiseft_runs.csv", runs)
write(f"{OUT}/e7_wiseft_curves.csv", curves)
cells = defaultdict(list)
for r in runs:
    cells[(r["dataset"], r["model"], r["arm"], r["lr"], r["variant"], r["rule"])].append(r)
rows = []
for (ds, m, a, lr, v, rule), rs in sorted(cells.items()):
    row = {"dataset": ds, "model": m, "arm": a, "lr": lr, "variant": v, "rule": rule, "n_seeds": len(rs),
           "seeds": " ".join(str(r["seed"]) for r in rs)}
    for k in ("alpha", "val_f1", "test_id_f1", "ood_f1", "ood_f1_minus_alpha1", "test_id_f1_minus_alpha1"):
        x = np.array([r[k] for r in rs], float)
        row[f"{k}_mean"], row[f"{k}_sd"] = x.mean(), (x.std(ddof=1) if len(x) > 1 else float("nan"))
    rows.append(row)
write(f"{OUT}/e7_wiseft_cells.csv", rows)
print(len(runs), "run rows,", len(curves), "curve rows,", len(rows), "cells", file=sys.stderr)
