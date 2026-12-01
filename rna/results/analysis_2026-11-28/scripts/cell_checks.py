"""Sanity check (b): per dataset x model x arm, the registered selection (paper-tmlr/scripts/paperdata.build_cells, not
edited; PENDING_* emptied in memory) on the same pool as build_runsets.py. Writes cells_check.csv (selected LR, kept
seeds, flags, screened LRs, edge-of-grid, selection margin and seed SD of val F1) and flagged_runs.csv."""
import csv, sys
from pathlib import Path

sys.path.insert(0, "rna/paper-tmlr/scripts")
import paperdata as P  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
P.set_pending(())
P.PENDING_CELLS = set()
built = P.build_cells(P.discover())
rows = []
for key, c in sorted(built["cells"].items()):
    scr = c["screened_lrs"]
    edge = ""
    if len(scr) > 1:
        edge = "low" if c["selected_lr"] == min(scr) else "high" if c["selected_lr"] == max(scr) else "interior"
    planned = 1 if c["arm"] == "vienna" else 3
    rows.append({"dataset": c["dataset"], "model": c["model"], "arm": c["arm"], "selected_lr": c["selected_lr"],
                 "n_seeds": c["n"], "planned_seeds": planned, "short": c["n"] < planned,
                 "kept_seeds": " ".join(map(str, c["kept_seeds"])), "nflag_selected": c["nflag_selected"],
                 "nflag_cell": c["nflag_cell"], "all_flagged": c["all_flagged"],
                 "screened_lrs": " ".join(f"{x:g}" for x in scr), "grid": " ".join(f"{x:g}" for x in c["grid"]),
                 "screen_complete": c["screen_complete"], "edge": edge or "not screened here (transferred LR)",
                 "margin": c["margin"], "runnerup_lr": c["runnerup_lr"], "val_sd": c["stats"].get("valsd"),
                 "neartie_margin_lt_valsd": (c["margin"] is not None and c["stats"].get("valsd") is not None
                                             and c["margin"] < c["stats"]["valsd"]),
                 "n_at_epoch_cap_kept": c["n_cap_kept"], "gpus_kept": ";".join(c["gpus_kept"]),
                 "id": c["stats"]["id"], "ood": c["stats"]["ood"]})
with open(OUT / "cells_check.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(OUT / "flagged_runs.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(built["flagged"][0]))
    w.writeheader()
    w.writerows(built["flagged"])
print("cells", len(rows), "short:", [(r["dataset"], r["model"], r["arm"], r["n_seeds"]) for r in rows if r["short"]])
print("edge:", [(r["dataset"], r["model"], r["arm"], r["selected_lr"], r["edge"]) for r in rows if r["edge"] in ("low", "high")])
print("flagged runs:", len(built["flagged"]))
for f in built["flagged"]:
    print(" ", f["dataset"], f["model"], f["arm"], f["lr"], f["seed"], "c1" if f["c1"] else "", "c2" if f["c2"] else "",
          "AT SELECTED LR" if f["at_selected_lr"] else "")
