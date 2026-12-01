"""Sanity check (a), generic: for every CSV under analysis_2026-11-25/<ds>/{report,diagnostics} (recursively), how many
of its rows reappear verbatim (every column, as text) in the same file of analysis_2026-11-28; the rows that do not
are listed by their first columns. Columns are matched by name (new-only columns ignored)."""
import csv, sys
from pathlib import Path
OLD, NEW = Path(sys.argv[1]), Path(sys.argv[2])
for ds in ("bprna", "chanrg"):
    for f in sorted((OLD / ds).rglob("*.csv")):
        if "/runs/" in str(f):
            continue
        rel = f.relative_to(OLD)
        g = NEW / rel
        if not g.exists():
            print(f"{rel}: MISSING in new"); continue
        a = list(csv.DictReader(f.open())); b = list(csv.DictReader(g.open()))
        cols = list(a[0]) if a else []
        newset = {tuple(r.get(c) for c in cols) for r in b}
        miss = [r for r in a if tuple(r.get(c) for c in cols) not in newset]
        print(f"{rel}: old {len(a)} new {len(b)} old rows not verbatim in new: {len(miss)}")
        for r in miss[:40]:
            print("    ", {c: r[c] for c in cols[:5]})
        if len(miss) > 40:
            print(f"     ... {len(miss) - 40} more")
