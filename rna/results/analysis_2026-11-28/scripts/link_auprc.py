"""Full-map AUPRC reader fix (2026-11-28, post hoc GPU jobs): rnaft.analysis.threshold_free_rows reads
`<runs dir>/../auprc/<run>.auprc.json` (rnaft.auprc.output_path), i.e. `bprna/auprc/` and `chanrg/auprc/` here, which
did not exist, so no full-map AUPRC was merged. This script fills those two folders with symlinks to the fleet's
`*.auprc.json`, then `rnaft.report --analysis` (unchanged) merges them into `report/extended/threshold_free*.csv`.

Sources: `fleet/<host>/results/{pilot,chanrg}/auprc/` (native: scored on the GPU that trained the run) and
`fleet/<host>/results/from_{worker_e,worker_a}/[worker_b/]{pilot,chanrg}/auprc/` (moved: scored on another GPU;
posthoc_eval/moved_runs.csv). A run name present both natively and moved takes the native file (then the first path
in sorted order); duplicates are counted and printed. `auprc_runs_ckpt/` (bpRNA checkpointed repeats, other weights
than the registered run of the same name) is never linked here; it is listed in `auprc/runs_ckpt_auprc.csv`.
Only names of runs in `<ds>/runs` are linked. Writes `<ds>/auprc/`, `auprc_sources.csv`."""
import csv, glob, hashlib, json, os

RES = "rna/results"
OUT = f"{RES}/analysis_2026-11-28"
DS_DIR = {"bprna": "pilot", "chanrg": "chanrg"}

rows, ckpt_rows = [], []
for ds, sub in DS_DIR.items():
    runs = {os.path.basename(p)[:-5] for p in glob.glob(f"{OUT}/{ds}/runs/*.json")}
    paths = sorted(glob.glob(f"{RES}/fleet/*/results/{sub}/auprc/*.auprc.json")
                   + glob.glob(f"{RES}/fleet/*/results/from_*/{sub}/auprc/*.auprc.json")
                   + glob.glob(f"{RES}/fleet/*/results/from_*/worker_b/{sub}/auprc/*.auprc.json"))
    by = {}
    for p in paths:
        by.setdefault(os.path.basename(p)[:-len(".auprc.json")], []).append(p)
    os.makedirs(f"{OUT}/{ds}/auprc", exist_ok=True)
    for f in glob.glob(f"{OUT}/{ds}/auprc/*.auprc.json"):
        os.remove(f)
    n_dup = n_dup_identical = 0
    for name, ps in sorted(by.items()):
        ps = sorted(ps, key=lambda p: ("/from_" in p, p))  # native first
        if len(ps) > 1:
            n_dup += 1
            n_dup_identical += len({hashlib.sha256(open(p, "rb").read()).hexdigest() for p in ps}) == 1
        d = json.load(open(ps[0]))
        exact = all(s["f1_check"]["exact"] for s in d["splits"].values())
        diff = max(abs(s["f1_check"]["recomputed_f1"] - s["f1_check"]["stored_f1"]) for s in d["splits"].values())
        linked = name in runs
        if linked:
            os.symlink(os.path.relpath(ps[0], f"{OUT}/{ds}/auprc"), f"{OUT}/{ds}/auprc/{name}.auprc.json")
        rows.append({"dataset": ds, "run": name, "linked": linked, "source": ps[0].replace(RES + "/", ""),
                     "moved": "/from_" in ps[0], "n_copies": len(ps), "gpu_name": d.get("gpu_name"),
                     "f1_check_exact": exact, "max_abs_split_f1_diff": diff})
    print(ds, "files", len(paths), "names", len(by), "linked", sum(r["linked"] for r in rows if r["dataset"] == ds),
          "not in runs", [n for n in by if n not in runs], "native+moved duplicates", n_dup,
          "(identical", n_dup_identical, ")")
    for p in sorted(glob.glob(f"{RES}/fleet/*/results/{sub}/auprc_runs_ckpt/*.auprc.json")
                    + glob.glob(f"{RES}/fleet/*/results/from_*/{sub}/auprc_runs_ckpt/*.auprc.json")):
        d = json.load(open(p))
        c = d["config"]
        ckpt_rows.append({"dataset": ds, "run": d["run_name"], "model": c["model"], "arm": c["arm"], "lr": c["lr"],
                          "seed": c["seed"], "source": p.replace(RES + "/", ""), "gpu_name": d.get("gpu_name"),
                          **{f"{s}_{k}": v[k] for s, v in d["splits"].items() for k in ("auprc_fullmap",
                                                                                         "auprc_fullmap_seqmean")},
                          **{f"{s}_f1": v["f1_check"]["stored_f1"] for s, v in d["splits"].items()}})


def write(path, rs):
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
        w.writeheader()
        w.writerows(rs)


os.makedirs(f"{OUT}/auprc", exist_ok=True)
write(f"{OUT}/auprc/auprc_sources.csv", rows)
write(f"{OUT}/auprc/runs_ckpt_auprc.csv", ckpt_rows)
print("f1_check exact:", sum(r["f1_check_exact"] for r in rows), "of", len(rows), "; max split F1 diff",
      max(r["max_abs_split_f1_diff"] for r in rows), "; moved", sum(r["moved"] for r in rows),
      "; runs_ckpt files", len(ckpt_rows))
print("exit 0")
