"""Sanity check (a): every row of <old>/<ds>/report/<file> (and the same row in the new folder) compared cell by cell.
Prints, per file, rows only in old / only in new, and every (row, column) whose value differs (exact string compare,
then numeric |diff|). Usage: compare_tables.py OLD_DIR NEW_DIR file.csv [key columns...]"""
import sys
import pandas as pd
old, new, name, *keys = sys.argv[1:]
for ds in ("bprna", "chanrg"):
    try:
        a = pd.read_csv(f"{old}/{ds}/{name}", dtype=str, keep_default_na=False)
        b = pd.read_csv(f"{new}/{ds}/{name}", dtype=str, keep_default_na=False)
    except FileNotFoundError as e:
        print(ds, name, "missing:", e.filename); continue
    k = keys or ["model", "arm"]
    a, b = a.set_index(k), b.set_index(k)
    only_old, only_new = a.index.difference(b.index), b.index.difference(a.index)
    common = a.index.intersection(b.index)
    cols = [c for c in a.columns if c in b.columns]
    changed = []
    for i in common:
        for c in cols:
            x, y = a.at[i, c], b.at[i, c]
            if x != y:
                try:
                    d = abs(float(x) - float(y))
                except ValueError:
                    d = None
                changed.append((i, c, x, y, d))
    print(f"== {ds} {name}: old rows {len(a)}, new rows {len(b)}, common {len(common)}, columns compared {len(cols)}"
          f" (new-only columns: {[c for c in b.columns if c not in a.columns]})")
    print("  rows only in new:", list(only_new))
    print("  rows only in old:", list(only_old))
    rows = sorted({c[0] for c in changed})
    print(f"  changed rows: {len(rows)}")
    for r in rows:
        cs = [c for c in changed if c[0] == r]
        print(f"   {r}: {len(cs)} values, max |diff| {max((c[4] or 0) for c in cs):.3g}; e.g. {cs[0][1]} {cs[0][2]} -> {cs[0][3]}")
