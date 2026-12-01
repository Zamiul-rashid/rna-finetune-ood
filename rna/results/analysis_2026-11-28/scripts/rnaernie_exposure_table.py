"""RNAErnie's exposure table as `rnaft.exposure analyze` needs it (a `rnaernie` corpus column), without editing rnaft.

The measured table (fleet/worker_c/e5_rnaernie/exposure_sequences.csv, rnaft.exposure_rnaernie build, 2026-11-25) has
no `rnaernie` column: it was built without --primary (the owner's choice of release, never made). Its columns are
rnaernie_r16/r17/r18/r21 (length-filtered RNAcentral releases, inferred) and rnaernie_authors_file (the authors'
published pretraining FASTA, < 512 nt), the column the paper's exposure figure and supplement already use for RNAErnie.
This copy relabels the rnaernie_authors_file rows as corpus `rnaernie` (tiers unchanged, nothing recomputed) and keeps
the four release columns, which analyze reports as labelled sensitivity rows. Benchmark rows only (bprna, chanrg).
corpus_basis of the `rnaernie` rows is corrected afterwards by fix_rnaernie_basis() (analyze would call it
"inferred RNAcentral release")."""
import csv, sys
from pathlib import Path

SRC = Path("rna/results/fleet/worker_c/e5_rnaernie/exposure_sequences.csv")
OUT = Path(__file__).resolve().parents[1] / "exposure_inputs" / "rnaernie_exposure_sequences_authors_as_primary.csv"
BASIS = "authors' published file (not verified to be the exact pretraining file); relabelled `rnaernie` by scripts/rnaernie_exposure_table.py"


def build():
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with SRC.open() as f, OUT.open("w", newline="") as g:
        r = csv.DictReader(f)
        w = csv.DictWriter(g, fieldnames=r.fieldnames)
        w.writeheader()
        for row in r:
            if row["dataset"] not in ("bprna", "chanrg"):
                continue
            if row["corpus"] == "rnaernie_authors_file":
                row["corpus"] = "rnaernie"
            w.writerow(row)
            n += 1
    print(f"wrote {OUT} ({n} rows)")


def fix_rnaernie_basis(exp_dir: Path):
    path = exp_dir / "exposure_contrasts.csv"
    rows = list(csv.DictReader(path.open()))
    for row in rows:
        if row["corpus"] == "rnaernie":
            row["corpus_basis"] = BASIS
    with path.open("w", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"corpus_basis of {sum(r['corpus'] == 'rnaernie' for r in rows)} rnaernie rows corrected in {path}")


if __name__ == "__main__":
    fix_rnaernie_basis(Path(sys.argv[2])) if sys.argv[1:2] == ["fix"] else build()
