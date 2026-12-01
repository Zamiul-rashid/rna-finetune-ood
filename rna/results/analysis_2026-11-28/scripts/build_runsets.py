"""Run sets of the 2026-11-28 analysis (six encoders): <out>/bprna/runs and <out>/chanrg/runs, one symlink per run
JSON and its .cand.npz sidecar, into the local fleet copy (rna/results/fleet).

Selection = the paper's pooling, by import of paper-tmlr/scripts/paperdata.discover (not edited): every JSON in a
`runs` directory of any host plus the workers' seed-0 screen copies (COPY_DIRS), minus EXCLUDE_PATTERNS (smoke,
runs_ckpt, e10*), CHANRG only on the 30k subsample (+ ViennaRNA); here with PENDING_MODELS and PENDING_CELLS emptied
in memory, so structRFM, RNAErnie and bpRNA RiNALMo-micro LP-FT join. runs_neartie is never read (parent is not
`runs`). A run present in several places: the copy in a `runs` directory wins, then the first path in sorted order;
copies are compared by paperdata.fingerprint (config + every split F1 + best epoch) and by sha256 of the bytes.

--legacy reproduces the 2026-11-25 scope (four encoders, micro bpRNA LP-FT pending) and only prints the names, for
the check against analysis_2026-11-25.
Writes <out>/runset_manifest.csv (dataset, name, model, arm, lr, seed, canonical path, n copies, hosts,
bytes_identical, fingerprint_identical) and prints conflicts."""
import csv, hashlib, json, os, sys
from pathlib import Path

REPO = Path(".")
sys.path.insert(0, str(REPO / "rna/paper-tmlr/scripts"))
import paperdata as P  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
legacy = "--legacy" in sys.argv
if not legacy:
    P.set_pending(())
    P.PENDING_CELLS = set()
try:
    pool = P.discover()
    conflicts = []
except SystemExit as e:  # paperdata stops on a fingerprint conflict; report it instead
    print("CONFLICT", e, file=sys.stderr)
    raise

if legacy:
    for ds in P.DATASETS:
        for r in sorted(pool["runs"][ds], key=lambda r: r["name"]):
            print(ds, r["name"])
    sys.exit(0)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


rows = []
for ds in P.DATASETS:
    d = OUT / ds / "runs"
    d.mkdir(parents=True, exist_ok=True)
    for r in sorted(pool["runs"][ds], key=lambda r: r["name"]):
        paths = [REPO / p for p in r["_paths"]]
        canon = paths[0]
        digests = {sha(p) for p in paths}
        fps = {P.fingerprint(json.loads(p.read_text())) for p in paths}
        os.symlink(canon, d / canon.name)
        npz = canon.with_name(canon.stem + ".cand.npz")
        npz_src = next((p.with_name(p.stem + ".cand.npz") for p in paths
                        if p.with_name(p.stem + ".cand.npz").exists()), None)
        if npz_src is not None:
            os.symlink(npz_src, d / npz.name)
        c = r["config"]
        rows.append({"dataset": ds, "name": r["name"], "model": c["model"], "arm": c["arm"], "lr": c["lr"],
                     "seed": c["seed"], "train_subsample": c.get("train_subsample"),
                     "canonical": canon.relative_to(REPO).as_posix(),
                     "cand_npz": npz_src.relative_to(REPO).as_posix() if npz_src else "",
                     "n_copies": len(paths), "hosts": ";".join(sorted({p.relative_to(REPO / "rna/results/fleet").parts[0]
                                                                       for p in paths})),
                     "bytes_identical": len(digests) == 1, "fingerprint_identical": len(fps) == 1,
                     "all_paths": ";".join(p.relative_to(REPO).as_posix() for p in paths)})
with open(OUT / "runset_manifest.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("excluded:", json.dumps(pool["excluded"], indent=1))
print("not pooled (dirs):", json.dumps(pool["not_pooled"], indent=1))
print("duplicates across hosts:", len(pool["duplicates"]))
for ds in P.DATASETS:
    print(ds, "runs:", sum(r["dataset"] == ds for r in rows))
print("copies not byte-identical:", sum(not r["bytes_identical"] for r in rows),
      "fingerprint conflicts:", sum(not r["fingerprint_identical"] for r in rows))
print("runs without .cand.npz:", [r["name"] for r in rows if not r["cand_npz"]])
