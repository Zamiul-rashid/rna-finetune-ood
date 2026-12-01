"""2026-11-28 post hoc: for every full-map AUPRC file linked into <ds>/auprc/ and every *.newsets.json used by
scripts/unexposed_sets.py, the GPU that trained the run (run JSON gpu_name) against the GPU that scored it, so the
cross-GPU outputs are counted whatever folder they sit in (moved_runs.csv lists only the moved jobs).
Writes auprc/gpu_crosscheck.csv; prints counts per (trained, scored) pair and the max |recomputed - stored| F1."""
import csv, glob, json, os, collections
RES = "rna/results"
OUT = f"{RES}/analysis_2026-11-28"
rows = []
for ds in ("bprna", "chanrg"):
    for p in sorted(glob.glob(f"{OUT}/{ds}/auprc/*.auprc.json")):
        d = json.load(open(p))
        name = os.path.basename(p)[:-len(".auprc.json")]
        run = json.load(open(f"{OUT}/{ds}/runs/{name}.json"))
        diff = max(abs(s["f1_check"]["recomputed_f1"] - s["f1_check"]["stored_f1"]) for s in d["splits"].values())
        rows.append({"kind": "auprc", "dataset": ds, "run": name, "trained_gpu": run.get("gpu_name"),
                     "scored_gpu": d.get("gpu_name"), "max_abs_split_f1_diff": diff,
                     "source": os.path.realpath(p).replace(RES + "/", "")})
files = {}
for p in sorted(glob.glob(f"{RES}/fleet/**/*.newsets.json", recursive=True), key=lambda p: ("/from_" in p, p)):
    files.setdefault(os.path.basename(p), p)
for n, p in sorted(files.items()):
    d = json.load(open(p))
    run_path = d["run"]
    # the run JSON next to the checkpoint on the worker; its fleet copy has the same relative path under results/
    rel = run_path.split("/results/", 1)[1] if "/results/" in run_path else None
    cand = glob.glob(f"{RES}/fleet/*/results/{rel}") if rel else []
    if not cand:  # fall back to the registered run of that name (the run set's symlink)
        ds_ = d["config"].get("dataset") or "bprna"
        cand = glob.glob(f"{OUT}/{ds_}/runs/{n[:-len('.newsets.json')]}.json")
        print("no fleet copy of", run_path, "-> registered run" if cand else "-> unknown")
    tg = json.load(open(cand[0])).get("gpu_name") if cand else None
    rows.append({"kind": "newsets", "dataset": d["config"].get("dataset") or "bprna", "run": n, "trained_gpu": tg,
                 "scored_gpu": d.get("gpu_name"), "max_abs_split_f1_diff": abs(d["val_check"]["f1"] - d["val_check"]["stored_f1"]),
                 "source": p.replace(RES + "/", "")})
os.makedirs(f"{OUT}/auprc", exist_ok=True)
with open(f"{OUT}/auprc/gpu_crosscheck.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
c = collections.Counter((r["kind"], r["trained_gpu"], r["scored_gpu"]) for r in rows)
for k, v in sorted(c.items(), key=str):
    print(v, k)
cross = [r for r in rows if r["trained_gpu"] != r["scored_gpu"]]
print("cross-GPU outputs", len(cross), "of", len(rows), "; unknown trained GPU", sum(r["trained_gpu"] is None for r in rows))
print("max split-mean F1 diff, cross-GPU", max(r["max_abs_split_f1_diff"] for r in cross),
      "; same GPU", max([r["max_abs_split_f1_diff"] for r in rows if r not in cross] or [0]))
print("exit 0")
