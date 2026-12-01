# Split manifests

Identifier lists only: no sequences, no structures. The datasets must be obtained from their sources (root README.md) and prepared with `python -m rnaft.data --prepare [--dataset chanrg]`, which produces the splits these lists describe (cleaning rules in `rna/docs/data_report.md` and `rna/docs/chanrg_data.md`).

| file | columns | rows |
|---|---|---|
| `bprna_splits.csv` | `id`, `split` | 18,820 |
| `chanrg_splits.csv` | `id`, `split`, `family` (CHANRG annotation) | 162,557 |
| `chanrg_train_subsample30000.csv` | `id`, `family` | 30000 ids |

Rows per split after cleaning (the sizes of `rna/docs/data_report.md`):

- bprna: TR0 10,814, VL0 1,300, TS0 1,305, bpRNA-new 5,401
- chanrg: Train 117,531, Validation 13,266, Test 13,213, GenA 12,326, GenC 4,424, GenF 1,797

`chanrg_train_subsample30000.csv` is the family-stratified 30,000-sequence training subset used by every CHANRG run of the study (`rnaft.data.family_stratified_subsample`, seed 0, all 3,707 families kept).
The new test sets (post-cutoff PDB chains, designed RNAs) and the unexposed subsets are listed in `rna/results/analysis_2026-11-28/newsets/manifest.csv` and `rna/results/fleet/worker_a/rna-unexposed/screen/exposure_subsets/`.
