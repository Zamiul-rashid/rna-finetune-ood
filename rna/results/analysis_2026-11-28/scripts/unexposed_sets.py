"""Unexposed test sets (README section 9, rule 3), from score files that already exist; no inference.

Part A, sets 1 and 3: the fleet's *.newsets.json (rnaft.newsets.evaluate score) restricted to the rows that the
manifest (newsets/manifest.csv, rnaft.newsets.evaluate manifest) includes for the model's corpus.
  -> newsets/newsets_f1.csv, newsets/newsets_contrasts.csv
Part B, set 2: the existing CHANRG run files (runs_chanrg, val-selected LR, diverged-run rule) restricted to the
`unexposed_primary_both` lists (rnaft.exposure subset; worker_a rna-unexposed/screen/exposure_subsets/chanrg), and, as
a sensitivity, to those also unexposed to RNA-FM's corpus (worker_c e5_rnafm table, column `rnafm`); 2026-11-28 copy: the
same for structRFM (e5_structrfm, `structrfm`) and RNAErnie (e5_rnaernie, `rnaernie_authors_file`).
  -> set2/set2_f1.csv, set2/set2_contrasts.csv
F1 = mean over sequences of the seed-averaged per-sequence F1. Contrast = arm - full on the same sequences; 95%
interval from rnaft.report.cluster_bootstrap_means (clusters, then sequences within them; 10,000 draws); clusters =
PDB 80% cluster, designed target_group, CHANRG family. A set with < 20 clusters, pdb_long and designed_secondary:
descriptive, no interval. OOD mean (set 2) = mean of the GenA, GenC, GenF values; its interval averages the three
splits' bootstrap draws (disjoint families, drawn independently)."""
import csv, glob, json, os
from collections import defaultdict
import numpy as np
from rnaft.divergence import apply_rule, flagged_keys
from rnaft.newsets.evaluate import CORPUS_OF_MODEL
from rnaft.report import (chosen_seeds, cluster_bootstrap_means, family_codes, group_runs, load_runs,
                          load_split_info, lookup, select_subsample, seed_averaged, summarize_diff)

RES = "rna/results"
OUT = f"{RES}/analysis_2026-11-28"
N_BOOT, MIN_CLUSTERS = 10_000, 20
SECONDARY = ("frozen_last", "lp_ft")


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def contrast(a, r, groups, intervals, rng):
    d = a - r
    est = float(d.mean())
    if not intervals:
        return {"estimate": est, "ci_low": None, "ci_high": None, "p_two_sided": None}, None
    draws = cluster_bootstrap_means([d], groups, N_BOOT, rng)[:, 0]
    return summarize_diff(est, draws), draws


# ---- Part A --------------------------------------------------------------------------------------------------
manifest = defaultdict(dict)  # (set, corpus) -> id -> (cluster, synthetic)
for m in csv.DictReader(open(f"{OUT}/newsets/manifest.csv")):
    if m["included"] == "1":
        manifest[(m["set"], m["corpus"])][m["id"]] = (m["cluster"], m["synthetic"] == "1")
VIEWS = [  # (label, result key, manifest set, synthetic only, descriptive by rule)
    ("pdb", "pdb", "pdb", False, False), ("pdb_long", "pdb", "pdb_long", False, True),
    ("designed_strong", "designed_strong", "designed_strong", False, False),
    ("designed_strong_synthetic", "designed_strong", "designed_strong", True, False),
    ("designed_strong_region", "designed_strong_region", "designed_strong", False, False),
    ("designed_secondary", "designed_secondary", "designed_secondary", False, True),
    ("designed_secondary_region", "designed_secondary_region", "designed_secondary", False, True)]
# 2026-11-28 post hoc rerun: a run scored both natively and moved (`from_worker_e/`, `from_worker_a/`: scored on another GPU,
# posthoc_eval/moved_runs.csv) takes the native file, then the first path in sorted order; runs removed by the
# diverged-run rule at the selected LR (flagged_runs.csv) are left out, as in every registered cell.
files, n_dup = {}, 0
for p in sorted(glob.glob(f"{RES}/fleet/**/*.newsets.json", recursive=True), key=lambda p: ("/from_" in p, p)):
    n_dup += os.path.basename(p) in files
    files.setdefault(os.path.basename(p), p)
flagged = {r["name"] for r in csv.DictReader(open(f"{OUT}/flagged_runs.csv")) if r["at_selected_lr"] == "True"}
dropped = sorted(n for n in files if n[:-len(".newsets.json")] in flagged)
print("newsets files", len(files), "native+moved duplicates", n_dup, "moved used",
      sum("/from_" in p for p in files.values()), "left out (flagged)", dropped)
cells = defaultdict(list)
for name, p in files.items():
    if name in dropped:
        continue
    d = json.load(open(p))
    c = d["config"]
    cells[(c.get("dataset") or "bprna", c["model"], c["arm"], c["lr"])].append(d)
f1_rows, con_rows = [], []
rng = np.random.default_rng(0)
for (ds, model, arm, lr), runs in sorted(cells.items()):
    corpora = [CORPUS_OF_MODEL[model]] if model != "none" else ["ernierna", "rinalmo"]
    for corpus in corpora:
        for label, key, mset, synth, descr in VIEWS:
            keep = {i: v for i, v in manifest[(mset, corpus)].items() if v[1] or not synth}
            per = [dict(zip(r["results"][key]["ids"], r["results"][key]["per_seq_f1"])) for r in runs]
            ids = sorted(set(keep).intersection(*per))
            if not ids:  # pdb_long for structRFM and RNAErnie (scored on pdb_le512): not scored
                continue
            seeds_f1 = [float(np.mean([s[i] for i in ids])) for s in per]
            nclu = len({keep[i][0] for i in ids})
            f1_rows.append({"dataset": ds, "model": model, "arm": arm, "lr": lr, "n_seeds": len(runs),
                            "seeds": " ".join(str(r["config"]["seed"]) for r in sorted(runs, key=lambda r: r["config"]["seed"])),
                            "corpus": corpus, "set": label, "n_seqs": len(ids), "n_clusters": nclu,
                            "n_manifest": len(keep), "f1_mean": float(np.mean(seeds_f1)),
                            "f1_sd_seeds": float(np.std(seeds_f1, ddof=1)) if len(runs) > 1 else None})
for (ds, model, arm, lr), runs in sorted(cells.items()):
    ref = [k for k in cells if k[:3] == (ds, model, "full")]
    if arm == "full" or not ref or model == "none":
        continue
    corpus = CORPUS_OF_MODEL[model]
    for label, key, mset, synth, descr in VIEWS:
        keep = {i: v for i, v in manifest[(mset, corpus)].items() if v[1] or not synth}
        a = [dict(zip(r["results"][key]["ids"], r["results"][key]["per_seq_f1"])) for r in runs]
        b = [dict(zip(r["results"][key]["ids"], r["results"][key]["per_seq_f1"])) for r in cells[ref[0]]]
        ids = sorted(set(keep).intersection(*a, *b))
        if not ids:
            continue
        av =np.array([np.mean([s[i] for s in a]) for i in ids])
        bv = np.array([np.mean([s[i] for s in b]) for i in ids])
        groups = family_codes([keep[i][0] for i in ids])
        nclu = int(groups.max()) + 1
        intervals = not descr and nclu >= MIN_CLUSTERS
        stats, _ = contrast(av, bv, groups, intervals, rng)
        con_rows.append({"dataset": ds, "model": model, "arm": arm, "lr": lr, "ref_lr": ref[0][3],
                         "n_seeds": len(runs), "ref_n_seeds": len(cells[ref[0]]), "corpus": corpus, "set": label,
                         "n_seqs": len(ids), "n_clusters": nclu, "f1_arm": float(av.mean()), "f1_full": float(bv.mean()),
                         **stats, "role": ("descriptive (no interval)" if not intervals else
                                           "secondary (pre-registered, descriptive; no Holm)" if arm in SECONDARY
                                           else "exploratory")})
write(f"{OUT}/newsets/newsets_f1.csv", f1_rows)
write(f"{OUT}/newsets/newsets_contrasts.csv", con_rows)
if os.environ.get("PART_A_ONLY"):  # 2026-11-28 post hoc rerun: set 2 inputs unchanged, its files are kept as they are
    print("done (part A only)", len(f1_rows), len(con_rows))
    raise SystemExit(0)

# ---- Part B --------------------------------------------------------------------------------------------------
SUB = f"{RES}/fleet/worker_a/rna-unexposed/screen/exposure_subsets/chanrg"
SPLITS = ("test_id", "test_genA", "test_genC", "test_genF")
# 2026-11-28 copy: the same sensitivity subset for structRFM (its exact corpus) and RNAErnie (column
# rnaernie_authors_file, the column the manifest and the paper use for RNAErnie)
LATE_TABLES = {"rnafm": ("e5_rnafm", "rnafm"), "structrfm": ("e5_structrfm", "structrfm"),
               "rnaernie": ("e5_rnaernie", "rnaernie_authors_file")}
late_exposed = {m: {(r["split"], r["id"]) for r in csv.DictReader(open(f"{RES}/fleet/worker_c/{d}/exposure_sequences.csv"))
                    if r["dataset"] == "chanrg" and r["corpus"] == col and r["exposed"] == "1"}
                for m, (d, col) in LATE_TABLES.items()}
SUBSETS = ("unexposed_primary_both", *(f"unexposed_primary_both_and_{m}" for m in LATE_TABLES), "all")
subsets = {}
for split in SPLITS:
    both = set(open(f"{SUB}/{split}.unexposed_primary_both.txt").read().split())
    subsets[(split, "unexposed_primary_both")] = both
    for m, exp in late_exposed.items():
        subsets[(split, f"unexposed_primary_both_and_{m}")] = {i for i in both if (split, i) not in exp}
    subsets[(split, "all")] = None
runs = select_subsample(load_runs(f"{OUT}/runs_chanrg"), 30000)
chosen = {k: chosen_seeds(v) for k, v in apply_rule(group_runs(runs), flagged_keys(runs)).items()}
info = load_split_info("/workers/worker_a/rna/data/chanrg", SPLITS)
avg = {(k, s): seed_averaged(r, s) for k, (_, r) in chosen.items() for s in SPLITS}
s_rows, c_rows = [], []
for sub in SUBSETS:
    for (model, arm), (lr, rs) in sorted(chosen.items()):
        vals = {}
        for s in SPLITS:
            f1 = avg[((model, arm), s)]
            ids = [i for i in f1 if subsets[(s, sub)] is None or i in subsets[(s, sub)]]
            vals[s] = float(np.mean([f1[i] for i in ids]))
            fams = {fam for _, fam in lookup(info[s], s, ids)}
            s_rows.append({"model": model, "arm": arm, "lr": lr, "n_seeds": len(rs), "subset": sub, "split": s,
                           "n_seqs": len(ids), "n_families": len(fams), "f1_mean": vals[s]})
        s_rows.append({"model": model, "arm": arm, "lr": lr, "n_seeds": len(rs), "subset": sub, "split": "ood_mean",
                       "n_seqs": None, "n_families": None, "f1_mean": float(np.mean([vals[s] for s in SPLITS[1:]]))})
        if arm == "full" or (model, "full") not in chosen or model == "none":
            continue
        draws_ood, est_ood = [], []
        for s in SPLITS:
            a, r = avg[((model, arm), s)], avg[((model, "full"), s)]
            ids = sorted(i for i in set(a) & set(r) if subsets[(s, sub)] is None or i in subsets[(s, sub)])
            av, rv = np.array([a[i] for i in ids]), np.array([r[i] for i in ids])
            groups = family_codes([fam for _, fam in lookup(info[s], s, ids)])
            stats, draws = contrast(av, rv, groups, True, rng)
            if s != "test_id":
                draws_ood.append(draws); est_ood.append(stats["estimate"])
            c_rows.append({"model": model, "arm": arm, "lr": lr, "ref_lr": chosen[(model, "full")][0], "subset": sub,
                           "split": s, "n_seqs": len(ids), "n_families": int(groups.max()) + 1,
                           "f1_arm": float(av.mean()), "f1_full": float(rv.mean()), **stats,
                           "role": "secondary (pre-registered, descriptive; no Holm)" if arm in SECONDARY else "exploratory"})
        c_rows.append({"model": model, "arm": arm, "lr": lr, "ref_lr": chosen[(model, "full")][0], "subset": sub,
                       "split": "ood_mean", **summarize_diff(float(np.mean(est_ood)), np.mean(draws_ood, axis=0)),
                       "role": "secondary (pre-registered, descriptive; no Holm)" if arm in SECONDARY else "exploratory"})
write(f"{OUT}/set2/set2_f1.csv", s_rows)
write(f"{OUT}/set2/set2_contrasts.csv", c_rows)
print("done", len(f1_rows), len(con_rows), len(s_rows), len(c_rows))
