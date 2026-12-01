# analysis_2026-11-28: the full analysis for all six encoders (all runs finished)

Built on 2026-11-28 on worker_a (CPU only; the GPU was in use), from the local fleet copy `rna/results/fleet` after a fresh
sync from worker_f. Code: the repo's `rnaft` (PYTHONPATH = `rna/`), unchanged, run with
`/workers/worker_a/rna/.venv/bin/python`; glue scripts in `scripts/` (copies of `analysis_2026-11-26/scripts` with the
model lists widened, plus new ones). Nothing under `rna/rnaft/` or `rna/paper-tmlr/` was edited; nothing was committed.
Six encoders: ERNIE-RNA, RiNALMo-micro, RiNALMo-mega, RNA-FM, RNAErnie (sequence-only) and structRFM
(structure-supervised: never pooled with the others, but inside the all-six Holm family, decisions.md D4).

This folder holds **both** earlier layouts, so `paperdata.ANALYSIS` and `paperdata.ANALYSIS2` can both point here:
- the `analysis_2026-11-25` layout: `bprna/`, `chanrg/` with `runs/` (symlinks), `report/` (incl. `extended/`),
  `diagnostics/`;
- the `analysis_2026-11-26` layout: `runs_bprna`, `runs_chanrg` (symlinks to `bprna/runs`, `chanrg/runs`),
  `exposure_*`, `drift_*`, `e7_*`, `e8_*`, `aol_residuals.csv`, `newsets/`, `set2/`, `e10/`, `scripts/`.
Every file the paper scripts read from either pointer exists here (checked against `make_generated.py`,
`make_supplement.py`, `paperdata.py`). New here: `neartie/`, `cells_check.csv`, `flagged_runs.csv`,
`runset_manifest.csv`, `exposure_inputs/`, `rows_verbatim_vs_1125.log`.

Not here: the near-duplicate screen TR0 vs bpRNA-new stays in the worker tree,
`/workers/worker_a/rna/results/analysis_neardup_2026-11-27` (not touched).

## 1. Inputs

- **Fleet sync** (`rsync_fleet.log`, exit 0): `rsync -a --exclude '*.safetensors'
  worker_f:/workers/worker_f/repo/rna/results/fleet/ rna/results/fleet/` (no `--delete`; 8,580 files, 1.6 GB new;
  fleet now 5.3 GB). The 26 worker_g run files in worker_a's own mirrors (`/workers/worker_a/rna/results/{worker_g_mirror,
  worker_g2_mirror,worker_g2}`) are all present in `fleet/worker_g` and byte-identical, so no worker_g file was
  missing.
- **Data**: `/workers/worker_a/rna/data` (bpRNA) and `.../data/chanrg`; sha256 of every split file equals worker_f's
  `rna/data` (checked today). There is no `rna/data` in this clone, so bpRNA commands get `--data-root` explicitly.
- **Exposure tables**: `fleet/worker_a/results/exposure/exposure_sequences.csv` (ERNIE-RNA, RiNALMo),
  `fleet/worker_c/e5_rnafm/exposure_sequences.csv` (RNA-FM), `fleet/worker_c/e5_structrfm/exposure_sequences.csv` (structRFM,
  exact published corpus), RNAErnie: see section 4.
- **New sets**: `fleet/worker_a/rna-unexposed/{pdb,designed}`, `.../screen/newsets_exposure/` (exposure, train overlap),
  scores `fleet/*/**/*.newsets.json` (54 files, the same as on 2026-11-26).

## 2. Run sets (`scripts/build_runsets.py`, `build_runsets.log`, `runset_manifest.csv`)

Selection = the paper's own pooling, imported from `paper-tmlr/scripts/paperdata.py` (read only): every run JSON in a
`runs` directory of any host plus the workers' seed-0 screen copies (`COPY_DIRS`), minus `EXCLUDE_PATTERNS` (smoke,
`runs_ckpt`, `e10*`), CHANRG only on the 30k subsample (+ ViennaRNA); with `PENDING_MODELS` and `PENDING_CELLS`
emptied in memory, so structRFM, RNAErnie and bpRNA RiNALMo-micro LP-FT join. `results/chanrg/runs_neartie` is never
read. The registered replacement seed (`worker_d/results/pilot/replace/runs`, RiNALMo-mega LP-FT bpRNA seed 3) is in, as
on 11-25; it is the only registered replacement seed (no structRFM or RNAErnie run at a selected LR is flagged). The
E10c replacement seeds (`e10r`) are E10 runs and stay out (section 7).
- With `--legacy` (four encoders, micro bpRNA LP-FT pending) the same code returns exactly the 140 bpRNA and 92 CHANRG
  run names of `analysis_2026-11-25` (0 differences), so the selection logic is the one used before.
- A name on several hosts: 130 runs have copies on more than one host; **all copies are byte-identical** (sha256) and
  fingerprint-identical (config, every split F1, best epoch). 0 conflicts. The copy in a `runs` directory wins, then
  the first path in sorted order. Each symlink has its `.cand.npz` sidecar (ViennaRNA has none, as before).
- 209 bpRNA runs (417 links), 136 CHANRG runs (271 links); no broken link.

Runs per encoder x arm (sanity check d):

| bpRNA | frozen_last | frozen_mix | lora | lp_ft | full | random_init | lora_r4 | lora_r64 | total |
|---|---|---|---|---|---|---|---|---|---|
| ernierna | 5 | 5 | 5 | 5 | 5 | 7 | | | 32 |
| rinalmo-micro | 5 | 5 | 5 | 5 | 5 | 7 | | | 32 |
| rinalmo-mega | 5 | 5 | 5 | 6 | 5 | 7 | 5 | 5 | 43 |
| rnafm | 5 | 5 | 5 | 5 | 5 | 7 | | | 32 |
| rnaernie | 5 | 5 | 5 | 5 | 5 | 7 | | | 32 |
| structrfm | 5 | 5 | 5 | 5 | 5 | 7 | | | 32 |
| none | onehot 5, vienna 1 | | | | | | | | 6 |

bpRNA: 3 screened LRs at seed 0 + seeds 1, 2 at the selected LR (random_init: 5 LRs + 2); mega LP-FT has the
replacement seed 3 (6 runs). CHANRG: every encoder 22 runs = frozen_last, frozen_mix, lora, random_init 3 each (LR
transferred from the encoder's bpRNA screen, seeds 0-2), full and lp_ft 5 each (CHANRG screen of 3 LRs + seeds 1, 2);
none: onehot 3, vienna 1.

## 3. Registered analysis (`run_all.sh`, `run_all.log`)

Same commands as `analysis_2026-11-25/run_all.sh`, local paths, four jobs in parallel (`nice -n 10`):

```
python -m rnaft.report --runs-dir bprna/runs --out-dir bprna/report --data-root /workers/worker_a/rna/data --analysis
python -m rnaft.report --dataset chanrg --train-subsample 30000 --runs-dir chanrg/runs --out-dir chanrg/report --data-root /workers/worker_a/rna/data/chanrg --analysis
python -m rnaft.diagnostics --runs-dir bprna/runs --data-root /workers/worker_a/rna/data --out-dir bprna/diagnostics
python -m rnaft.diagnostics --dataset chanrg --train-subsample 30000 --runs-dir chanrg/runs --data-root /workers/worker_a/rna/data/chanrg --out-dir chanrg/diagnostics
```

Outputs as on 11-25 (`report/`: table, bootstrap, bootstrap_two_level, primary_contrasts, per-family tables, pooled
family tests, split families; `report/extended/`: lr_sweep, ood_oracle_sensitivity, threshold_free, accuracy on the
line, diverged runs; `diagnostics/`). With RNA-FM, structRFM and RNAErnie present, `primary_contrasts.csv` carries the
**registered** Holm families (`rnaft.report.holm_family`: ERNIE-RNA, RiNALMo-micro, RiNALMo-mega together, now with
micro's bpRNA LP-FT row; each later encoder alone) and `primary_contrasts_holm_all_models.csv` the **one family per
benchmark over all six encoders** (12 rows), which is the primary adjustment since decisions.md D3.

### Primary contrasts (arm minus full; bpRNA: bpRNA-new F1, seeds then sequences; CHANRG: OOD mean, seeds then families)

bpRNA (10,000 draws; p = 0 means no draw at or beyond zero, i.e. p < 1e-4):

| encoder | frozen_last - full [95%] | lp_ft - full [95%] | p two-level | p Holm all six | p Holm registered |
|---|---|---|---|---|---|
| ERNIE-RNA | +0.119 [+0.108, +0.132] | +0.032 [+0.024, +0.041] | 0, 0 | 0, 0 | 0, 0 |
| RiNALMo-mega | +0.060 [+0.041, +0.076] | +0.034 [+0.016, +0.047] | 0, 0 | 0, 0 | 0, 0 |
| RiNALMo-micro | +0.058 [+0.045, +0.071] | +0.034 [+0.025, +0.043] (new) | 0, 0 | 0, 0 | 0, 0 |
| RNA-FM | +0.059 [+0.049, +0.068] | +0.034 [+0.029, +0.039] | 0, 0 | 0, 0 | 0, 0 |
| RNAErnie | +0.047 [+0.033, +0.060] | +0.037 [+0.030, +0.044] | 0, 0 | 0, 0 | 0, 0 |
| structRFM | +0.042 [+0.029, +0.056] | +0.020 [+0.011, +0.030] | 0, 0 | 0, 0 | 0, 0 |

All 12 bpRNA contrasts are supported under both adjustments. None is "equivalent" (TOST, +-0.01).

CHANRG:

| encoder | contrast | estimate [95%] | p two-level | p Holm all six | p Holm registered |
|---|---|---|---|---|---|
| ERNIE-RNA | frozen_last | +0.062 [+0.000, +0.140] | 0.050 | 0.546 | 0.298 |
| ERNIE-RNA | lp_ft | +0.008 [-0.003, +0.020] | 0.136 | 0.815 | 0.407 |
| RiNALMo-mega | frozen_last | +0.030 [-0.001, +0.074] | 0.061 | 0.551 | 0.306 |
| RiNALMo-mega | lp_ft | +0.015 [-0.003, +0.035] | 0.093 | 0.741 | 0.370 |
| RiNALMo-micro | frozen_last | +0.002 [-0.044, +0.060] | 0.737 | 1 | 0.737 |
| RiNALMo-micro | lp_ft | +0.007 [-0.010, +0.024] | 0.296 | 1 | 0.592 |
| RNA-FM | frozen_last | +0.029 [+0.006, +0.061] | 0.013 | 0.158 | **0.026** |
| RNA-FM | lp_ft | +0.009 [-0.003, +0.019] | 0.108 | 0.753 | 0.108 |
| RNAErnie | frozen_last | +0.003 [-0.014, +0.024] | 0.705 | 1 | 0.705 |
| RNAErnie | lp_ft | +0.010 [-0.000, +0.019] | 0.052 | 0.546 | 0.105 |
| structRFM | frozen_last | +0.004 [-0.034, +0.055] | 0.764 | 1 | 1 |
| structRFM | lp_ft | +0.003 [-0.007, +0.013] | 0.543 | 1 | 1 |

CHANRG: 0 of 12 supported under the all-six family (smallest adjusted p 0.158, RNA-FM probe; it was 0.106 with four
encoders); 1 of 12 under the registered families (RNA-FM probe, 0.026, unchanged). Every estimate is positive.

## 4. Exposure, stratified (`run_exposure.sh`, `exposure_bprna/`, `exposure_chanrg/`)

```
python -m rnaft.exposure analyze --runs-dir runs_<ds> [--train-subsample 30000 --data-root .../data/chanrg]
  --table fleet/worker_a/results/exposure/exposure_sequences.csv --extra-table fleet/worker_c/e5_rnafm/exposure_sequences.csv
  --extra-table fleet/worker_c/e5_structrfm/exposure_sequences.csv
  --extra-table exposure_inputs/rnaernie_exposure_sequences_authors_as_primary.csv --out exposure_<ds>
python scripts/rnaernie_exposure_table.py fix exposure_<ds>
```

Files and columns as on 11-26 (`stratified_f1.csv`, `exposure_contrasts.csv`, `exposure_contrasts.md`).

**RNAErnie's column (a choice made here, not by the owner).** `fleet/worker_c/e5_rnaernie/exposure_sequences.csv` has
the columns `rnaernie_r16`, `rnaernie_r17`, `rnaernie_r18`, `rnaernie_r21` (length-filtered RNAcentral releases,
inferred) and `rnaernie_authors_file` (the authors' published pretraining FASTA, 25.9 M records, 18.0 M < 512 nt), but
**no `rnaernie` column**: it was built without `--primary` (the owner's choice of release, never made;
`corpus_stats.json` names r16 as closest to "about 23 million"). `exposure analyze` refuses RNAErnie without
`rnaernie`, and building it the registered way (`rnaft.exposure_rnaernie build --primary R`) needs the build's work
directory, which is on worker_c (`/workers/worker_c/e5_rnaernie/out/work`), not here. Instead,
`scripts/rnaernie_exposure_table.py` writes a copy of the table (benchmark rows only) in which the
`rnaernie_authors_file` rows are relabelled `rnaernie` (tiers unchanged, nothing recomputed), the column the paper's
exposure figure, supplement and the new-set manifest (`--rnaernie-column rnaernie_authors_file`) already use. The four
release columns stay as labelled sensitivity rows. `corpus_basis` of the `rnaernie` rows is then corrected in
`exposure_contrasts.csv` (analyze would call it an inferred release); the `.md` file keeps the module's wording. If the
owner prefers a release (e.g. r16), the `rnaernie_r16` sensitivity rows already hold it.

Highlights (probe minus full, unexposed stratum, own corpus): bpRNA-new: ERNIE-RNA -0.020 [-0.047, +0.007] (78
sequences), RNA-FM +0.049 [+0.025, +0.073] (78), **structRFM +0.043 [+0.022, +0.064] (79, interaction -0.001)**,
**RNAErnie +0.009 [-0.017, +0.036] (85, interaction +0.038, p 0.005)**; with r16 instead, RNAErnie +0.019 [-0.006,
+0.044]. So RNAErnie's bpRNA probe advantage, like ERNIE-RNA's, rests on the exposed sequences.

## 5. E7, E8, accuracy on the line

- `scripts/collect_e7_e8.py` (MODELS + structrfm, rnaernie): `drift_<ds>/` symlinks (bpRNA 92, CHANRG 93 files; the
  four earlier encoders' links point to exactly the same files as on 11-26) and `e7_wiseft_{runs,curves,cells}.csv`
  (93 wiseft files; `alpha1_exact` true for all). bpRNA now has RiNALMo-micro drift and wiseft files for its LP-FT
  (5 runs); micro has no bpRNA full/LoRA checkpoints.
  Drift/wiseft files present on several hosts: wiseft copies all identical; 26 drift names differ across hosts
  (schema-1 vs schema-2 copies, and the random-untrained baselines recomputed per host); the 11-26 rule applies
  (schema 2 first, then the first host in sorted order).
- `python -m rnaft.drift --analyze --runs-dir runs_<ds> --drift-dir drift_<ds> [--train-subsample 30000]` -> `drift_<ds>/
  analysis.json`, `analysis_*.csv` (logs `drift_<ds>.log`, exit 0; this mode prints no "wrote" line, as on 11-26).
- `scripts/e8_diverged_sensitivity.py` -> `drift_<ds>/e8_run_flags.csv`, `e8_primary_excluding_diverged.csv`, and the
  `flagged` column of `e7_wiseft_runs.csv` + `e7_wiseft_cells_excluding_diverged.csv`. Flagged drift runs: the seven
  of 11-26 plus **structRFM LoRA 1e-3 s0 on bpRNA** (C2; an unselected LR).
- E8 primary test (`analysis_primary.csv`, partial rho, permutation p): bpRNA structRFM +0.56 (p 0.040), RNAErnie
  +0.16 (p 0.62); CHANRG structRFM +0.60 (p 0.040), RNAErnie +0.52 (p 0.079). **bpRNA RiNALMo-micro: n = 5 LP-FT runs
  only, `rho_partial` NaN with `p_perm` 0.0001: degenerate output, do not report** (see Gaps).
- `scripts/aol_extract.py` -> `aol_residuals.csv` (full and random_init rows, both benchmarks). New and notable:
  **RNAErnie's random_init is not below its line on either benchmark** (bpRNA +0.001 [-0.009, +0.012], CHANRG -0.004
  [-0.012, +0.004]) while its full fine-tuning is (bpRNA -0.034, CHANRG -0.012, both intervals below 0).

## 6. Unexposed test sets (`newsets/`, `set2/`)

- Manifest (`newsets_manifest.log`): `python -m rnaft.newsets.evaluate manifest --pdb .../pdb --designed .../designed
  --exposure .../newsets_exposure/exposure_sequences.csv --exposure fleet/worker_c/e5_rnafm/exposure_sequences.csv
  --exposure fleet/worker_c/e5_structrfm/exposure_sequences.csv --exposure fleet/worker_c/e5_rnaernie/exposure_sequences.csv
  --rnaernie-column rnaernie_authors_file --train-overlap .../train_overlap/train_overlap.csv --out newsets/manifest.csv`.
  Now with RNAErnie rows (pdb 376 sequences / 279 clusters; designed_strong 6,528 / 60); the rows of the other four
  corpora are identical to 11-26.
- `scripts/unexposed_sets.py` (2026-11-28 copy): part A (`newsets/newsets_f1.csv`, `newsets_contrasts.csv`) is
  **byte-identical to 11-26**: no new `*.newsets.json` exists (no scoring was started). Part B (`set2/`) now covers
  six encoders and two more sensitivity subsets, `unexposed_primary_both_and_structrfm` (GenA 6,186 of 6,304; GenF 795
  of 802) and `unexposed_primary_both_and_rnaernie` (column `rnaernie_authors_file`; identical to the registered set 2,
  like RNA-FM's).
- Score files that exist (unchanged): CHANRG ERNIE-RNA and RiNALMo-mega all six arms, RiNALMo-micro frozen_mix, full,
  lora, one-hot (3 seeds each); bpRNA ERNIE-RNA and RiNALMo-mega full. **Missing** (would need GPU scoring of the
  selected checkpoints, `rnaft.newsets.evaluate score`): CHANRG RiNALMo-micro frozen_last, lp_ft, random_init;
  CHANRG RNA-FM, structRFM, RNAErnie, all six arms each; bpRNA every arm of every encoder except ERNIE-RNA and
  RiNALMo-mega full (i.e. RiNALMo-micro, RNA-FM, structRFM, RNAErnie all arms; ERNIE-RNA and RiNALMo-mega the five
  non-full arms). The checkpoints are on the workers (safetensors were not synced).

## 7. E10 (`e10/`, `scripts/e10_summary.py`)

42 runs = 21 (a 12, b 9) + 21 (c 18 + the 3 E10c replacement seeds of `e10r`, all in `results/pilot/e10_gpu/runs`,
RTX 4080 SUPER, worker_c). New column `replacement` (runs) and `n_replacement` (cells). No duplicate run names. The
replacement seeds are not flagged, so part c now has three unflagged seeds in every cell: RiNALMo-mega full 1e-4 (seeds
2, 3, 4; bpRNA-new 0.4269 +- 0.0021, was seed 2 alone 0.4293) and LP-FT 1e-4 (seeds 0, 1, 3; 0.4583 +- 0.0031, was
0.4599 from seeds 0, 1). Flagged as before: mega full s0, s1 and LP-FT s2 (C2).

## 8. Near-tie sensitivity (`neartie/`)

See `neartie/README.md` (post hoc, not registered, not in any run set). Headline: had validation chosen 3e-5 for
ERNIE-RNA full fine-tuning, CHANRG probe - full would be -0.011 [-0.042, +0.026] (registered +0.062 [+0.000, +0.140])
and LP-FT - full (both at 3e-5) +0.003 [-0.016, +0.020]; bpRNA probe - full +0.018 [+0.009, +0.029] (registered
+0.119). Intervals from the registered two-level bootstrap, called unchanged (the same call reproduces
`primary_contrasts.csv` exactly). No near-tie run is flagged.

## 9. Sanity checks (all run; results)

(a) **Earlier cells reproduce.** `scripts/compare_tables.py` and `scripts/rows_verbatim.py`
(`rows_verbatim_vs_1125.log`): every row of every CSV in `analysis_2026-11-25/<ds>/{report,diagnostics}` reappears
verbatim (every column, as text) here, except the rows listed under "Changed" below. `table.csv`: 0 changed values in
the 27 bpRNA and 26 CHANRG old rows. The 11-26 outputs: exposure (`stratified_f1`, `exposure_contrasts`, both
benchmarks), E7 (runs, cells, cells excluding diverged), E8 (`analysis_runs/primary/primary_knn/within_arm/
baselines/cka_profiles/layers`, `e8_run_flags`, `e8_primary_excluding_diverged`), E10 runs, `newsets/*`: every old row
identical. Exposure `stratum = all` rows reproduce `table.csv` for all six encoders (max |diff| 2e-16, same LR and
seed count in 192 bpRNA and 376 CHANRG rows); `set2` subset `all` reproduces `table.csv` and the primary point
estimates (max |diff| 2e-16).

**Changed versus 11-25 / 11-26, and why:**
- bpRNA RiNALMo-micro LP-FT: a new cell (new runs) in every bpRNA file; joins the registered bpRNA family (its p and
  every other bpRNA adjusted p are 0, so no bpRNA adjusted p changed).
- bpRNA RiNALMo-micro, accuracy on the line: LP-FT is now one of micro's line-defining arms (14 -> 19 line runs), so
  micro's line fit and the residuals of all five micro rows change (`extended/accuracy_on_the_line*.csv`,
  `aol_residuals.csv`: full -0.0275 -> -0.0281, random_init -0.0640 -> -0.0646; `below_line_95` unchanged).
- bpRNA RiNALMo-micro, `extended/ood_oracle_sensitivity.csv`: the OOD ranks of micro's lora, full, random_init shift
  by one (one more arm in the cell set).
- CHANRG `primary_contrasts_holm_all_models.csv`: all 8 old rows' `p_holm` change (family of 8 -> 12 rows), e.g.
  RNA-FM probe 0.106 -> 0.158, ERNIE-RNA probe 0.347 -> 0.546.
- E8 pooled scopes (`analysis_correlations.csv`): bpRNA `all` gains micro's LP-FT runs; `all_with_late` gains RNAErnie
  (both benchmarks). Per-encoder rows unchanged.
- E10 part c, RiNALMo-mega full and LP-FT: replacement seeds added (section 7).
- `set2/set2_contrasts.csv`: point estimates of the old rows identical; their interval bounds move by up to 0.0025 F1
  (one random stream is shared across cells in that script, and new cells and subsets change its order).
- New rows everywhere for structRFM and RNAErnie.

(b) **Seeds, flags, grid edges** (`scripts/cell_checks.py` -> `cells_check.csv`, `flagged_runs.csv`). No cell
(78 dataset x model x arm) has fewer than the planned seeds (3; ViennaRNA 1). 22 flagged runs, one at a selected LR:
bpRNA RiNALMo-mega LP-FT 1e-4 s2 (C2), already replaced by seed 3. New flags for the new encoders, all at unselected
LRs: bpRNA RNAErnie random_init 1e-4, 3e-4, 1e-3 s0; structRFM random_init 1e-4, 1e-3 s0 and LoRA 1e-3 s0. Selected
LR at the edge of its screened grid: every whole-encoder cell on both benchmarks sits at the top rate 1e-4 except
RiNALMo-mega on CHANRG (3e-5: its 1e-4 seed-0 runs are flagged); bpRNA frozen_mix of every encoder and one-hot at the
top (3e-3), RiNALMo-micro frozen_last at 3e-3, RNA-FM LoRA at 1e-3; low edge: RiNALMo-mega LoRA rank 64 (1e-4) and
RNAErnie random_init (1e-5, the bottom of its five-rate grid). CHANRG probe, LoRA and random_init cells are not
screened on CHANRG (LR transferred). Selection margin below the seed SD of val F1 (near tie): 2 of 20 sequence-only
whole-encoder cells, both ERNIE-RNA full (CHANRG 0.00018 < 0.00092; bpRNA 0.00132 < 0.00268).

(c) **Logs.** `bprna_report.log`, `chanrg_report.log`, `bprna_diag.log`, `chanrg_diag.log`, `exposure_<ds>.log` end
with their "wrote" line; `run_all.log` records exit 0 for all four jobs; every glue-script log ends with `exit 0`
(`build_runsets`, `collect_e7_e8`, `e8_diverged_sensitivity`, `e10_summary`, `unexposed_sets`, `aol_extract`,
`neartie`, `newsets_manifest`, `exposure_*` (then the corpus_basis fix line), `drift_*` (no "wrote" line in this
mode)).

(d) Run counts: section 2.

## 10b. Post hoc GPU jobs (finished 2026-11-28 12:25): resync and three reruns

Everything in this section is post hoc (owner-approved evaluation only, no training) and was run on worker_a, CPU only.
Sections 6, 8 and Gaps 2 and 4 above describe the state before it; where they disagree, this section holds.

- **Resync.** worker_f's puller (`~/ops/pull_results.sh`, already running, not restarted) completed its cycle of
  12:33:48 (every worker tree ok; worker_g unreachable, as since Nov 22), then the established local sync
  `rsync -a --exclude '*.safetensors' --exclude 'cache/' worker_f:/workers/worker_f/repo/rna/results/fleet/
  rna/results/fleet/` (log `rsync_fleet_2026-11-28b.log`, exit 0: 475 files, 1.1 GB; fleet 6.7 GB). Checked: every
  row of the three `posthoc_eval/moved_runs.csv` (worker_c 64, worker_d 45, worker_e 13 = 122) has its output locally; 127
  `from_worker_e` and 91 `from_worker_a` JSONs are present; the near-tie runs `fleet/worker_e/results/pilot/runs_neartie/
  ernierna__lp_ft__lr3e-05__s{1,2}.{json,cand.npz}` are present (checkpoints not needed, not fetched).
- **Moved runs (GPU disclosure).** 122 jobs were scored on another GPU than the one that trained them
  (`moved_runs.csv`): trained on worker_e's RTX 3080 Ti and scored on an RTX 4080 SUPER (worker_c 46, worker_d 28); trained on
  worker_a/worker_b's RTX 4090 and scored on an RTX 4080 SUPER (worker_c 18, worker_d 16) or worker_e's RTX 3080 Ti (12); trained on the
  worker_g RTX PRO 6000 (2 RiNALMo-micro runs) and scored on worker_d's 4080 SUPER or worker_e's 3080 Ti. Kinds: 84 AUPRC,
  38 Sets 1 and 3. The recomputed F1 is not bit-exact (119 of 122 `exact = False`); the largest split-mean F1
  difference is 6.5e-4 (rule: 1e-3). 119 of the 122 outputs are used below (the 3 others are AUPRC files of bpRNA
  checkpointed repeats, `auprc_runs_ckpt/`, not merged). `scripts/gpu_crosscheck.py` (-> `auprc/gpu_crosscheck.csv`,
  `gpu_crosscheck.log`) compares trained and scoring GPU for every output used, wherever it sits: 128 of 370 are
  cross-GPU = the 119 moved + 9 AUPRC files in worker_a's own folder (RiNALMo-micro CHANRG frozen_mix, full, LoRA, trained
  on the RTX PRO 6000 and scored on worker_a's 4090; max diff 5.6e-4, not listed in `moved_runs.csv`). Every same-GPU
  output reproduces the stored F1 exactly (max diff 0).
- **(a) Sets 1 and 3** (`scripts/unexposed_sets.py`, part A only: `PART_A_ONLY=1`, log `unexposed_sets_posthoc.log`).
  Script changes: native file before a moved one of the same name (0 duplicates found; 38 of 165 files used are
  moved); runs flagged at the selected LR left out (`flagged_runs.csv`: bpRNA RiNALMo-mega LP-FT s2, so that cell has
  seeds 0, 1; its replacement seed 3 saved no checkpoint); views with no scored sequence skipped (`pdb_long` for
  structRFM and RNAErnie, scored on `rna-unexposed/pdb_le512`, which keeps every manifest `pdb` row). Part B (Set 2)
  was not rerun: its inputs did not change and `set2/` is kept byte-identical. Coverage now: CHANRG every encoder x
  six arms + one-hot (3 seeds each); bpRNA the arms that saved weights: LP-FT, full, LoRA of ERNIE-RNA, RiNALMo-mega,
  RNA-FM, RNAErnie, structRFM, RiNALMo-micro LP-FT only, RiNALMo-mega LoRA r4/r64 (ERNIE-RNA and RiNALMo-mega full and
  LoRA are the checkpointed repeats `runs_ckpt`). Never scorable (no checkpoint: `rnaft.train` saves none on bpRNA
  by default): bpRNA probes, random init, one-hot, ViennaRNA, RiNALMo-micro full and LoRA. Old rows: every F1 and
  every point estimate identical; interval bounds moved by up to 0.0013 and p by up to 0.023 (one random stream is
  shared across cells, so new cells shift the draws, as in section 9a). Headline (CHANRG, arm - full): Set 1 probe
  positive 6/6, interval excludes 0 for 5/6 (RNAErnie +0.017 [-0.002, +0.035]); LP-FT positive 5/6 (RNA-FM -0.001),
  excludes 0 for 4/6; Set 3 (designed strong, synthetic, region) both contrasts exclude 0 for 6/6.
- **(b) Full-map AUPRC.** `scripts/link_auprc.py` (log `link_auprc.log`) fills `bprna/auprc/` and `chanrg/auprc/`
  (the folder `rnaft.analysis.threshold_free_rows` reads, `<runs dir>/../auprc/`) with symlinks to the fleet's native
  and moved `*.auprc.json`, native first: 0 runs exist both natively and moved. Linked: CHANRG 135 of 135 runs, bpRNA
  70 of 208 (the runs with checkpoints). `auprc/auprc_sources.csv` lists each file's source, GPU and F1 check;
  `auprc/runs_ckpt_auprc.csv` the 16 bpRNA checkpointed-repeat files (not merged: other weights than the run of the
  same name). Then `run_auprc_report.sh` reran `rnaft.report --analysis` unchanged for both benchmarks into scratch
  folders: every output is byte-identical except `extended/threshold_free.csv` and `threshold_free_cells.csv`, which
  gain the `*_auprc_fullmap*` columns (0 old values changed); those two were copied into `report/extended/`. Note:
  `threshold_free_cells.csv` averages AUPRC over the runs that have it, so bpRNA RiNALMo-mega LP-FT is a 2-run mean
  (seed 3 has no checkpoint); the paper prints a cell only when every kept run has it. Headline (CHANRG OOD mean,
  full-map AUPRC): probe above full for 1 of 6 encoders (ERNIE-RNA 0.213 vs 0.184; F1 and candidate AP favour the
  probe more often), LP-FT above full for 6 of 6; bpRNA LP-FT above full for 3 of 3 encoders with both cells.
- **(c) Near tie** (`scripts/neartie.py`, `neartie/README.md`): bpRNA ERNIE-RNA LP-FT at 3e-5 now has seeds 0, 1, 2
  (all RTX 3080 Ti, none flagged): bpRNA-new 0.646 (ID 0.751); LP-FT - full, both at 3e-5: +0.016 [+0.013, +0.020],
  p < 1e-4. Every other row is unchanged and the checks still reproduce `primary_contrasts.csv` exactly.

## 10. Surprises a writer should know

- RNAErnie: random init is above full fine-tuning on bpRNA-new (0.458 vs 0.419) and on the CHANRG OOD mean (0.237 vs
  0.234), and on the line (section 5); its bpRNA probe advantage disappears on the unexposed stratum (section 4); its
  CHANRG probe contrast is ~0 (+0.003) while its LP-FT contrast is the closest CHANRG call (p 0.052).
- structRFM: the smallest bpRNA contrasts of the six (+0.042, +0.020), CHANRG contrasts ~0; its bpRNA probe advantage
  does not depend on exposure (interaction -0.001); random init ~ full on bpRNA-new (0.445 vs 0.446).
- CHANRG: no primary contrast survives the all-six family.

## Gaps

1. **RNAErnie exposure, primary column**: no `rnaernie` column exists; the stratified analysis here uses
   `rnaernie_authors_file` relabelled (section 4), my choice, not an owner decision. To do it the registered way:
   owner picks `--primary` release(s), then `python -m rnaft.exposure_rnaernie build ... --primary <R>` on worker_c (work
   dir `/workers/worker_c/e5_rnaernie/out/work`, no new search needed), copy the table, rerun `run_exposure.sh` with it.
2. **New-set scores (sets 1 and 3)**: done 2026-11-28 (section 10b). Left unscored, because no checkpoint exists:
   bpRNA probes, random init, one-hot, RiNALMo-micro full and LoRA, and RiNALMo-mega LP-FT seed 3.
3. **E8, bpRNA RiNALMo-micro**: only its 5 LP-FT runs have drift files (no full/LoRA checkpoints on bpRNA), and
   `rnaft.drift --analyze` returns `rho_partial` NaN with `p_perm` 0.0001 for it. The p is an artefact of a NaN
   statistic. Smallest fix I would propose (not applied, `rnaft/` is frozen): in `rnaft.drift.primary_tests`, return
   `p_perm` NaN whenever the observed statistic is not finite. Treat the row as not computed.
4. **bpRNA LP-FT at 3e-5 for ERNIE-RNA**: seeds 1, 2 done 2026-11-28 (section 10b); the contrast is computed.
5. (Superseded 2026-11-28: the paper was regenerated from this folder.) Paper numbers are not regenerated here (`paperdata.ANALYSIS`/`ANALYSIS2`, `PENDING_MODELS`, `PENDING_CELLS` still
   point at the old state; `rna/paper-tmlr/` was out of scope).

## Known label issue

- `exposure_bprna/exposure_contrasts.csv` labels every bpRNA row `role = "secondary (pre-registered, descriptive; no
  Holm)"`. That label comes from the registered module (`rnaft.exposure`), which writes it for every dataset; the
  pre-specified stratified exposure analysis covers CHANRG only, and the bpRNA strata were not pre-specified (the paper
  reports them as an analysis beyond the plan). The CSV is the module's output and is left unchanged; read the bpRNA
  rows as not pre-specified. (Noted 2026-11-28 by the paper's numbers check, appendix audit item A11.)
