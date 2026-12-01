# Near-tie sensitivity: ERNIE-RNA whole-encoder cells at lr 3e-5 (post hoc)

`reviews/2026-11-27/decisions.md` D5 (M1/DA-C1). Post hoc, labelled as such; not pre-registered, not in any Holm
family, never part of the registered run sets (`../bprna/runs`, `../chanrg/runs` do not contain the extra runs).
Script: `../scripts/neartie.py` (log `../neartie.log`, exit 0).

## Why

ERNIE-RNA's full fine-tuning is the one sequence-only whole-encoder cell whose validation selection is a near tie on
both benchmarks (`../cells_check.csv`: selection margin = seed-0 val F1 of 1e-4 minus that of 3e-5 = 0.00018 on
CHANRG, 0.00132 on bpRNA, below the seed SD of val F1 at 1e-4, 0.00092 and 0.00268). Every other sequence-only
whole-encoder cell has margin > val SD (2 of 20 cells are near ties, both ERNIE-RNA full).

## Inputs

| benchmark | arm | lr | seed 0 | seeds 1, 2 |
|---|---|---|---|---|
| CHANRG | full | 3e-5 | grid screen run (`../chanrg/runs`, RTX 4080 SUPER) | `fleet/worker_d/.../runs_neartie` (s1), `fleet/worker_c/.../runs_neartie` (s2), both RTX 4080 SUPER |
| CHANRG | lp_ft | 3e-5 | grid screen run (RTX 3080 Ti) | `fleet/worker_e/.../runs_neartie` (s1, s2), RTX 3080 Ti |
| bpRNA | full | 3e-5 | grid screen run (`../bprna/runs`, RTX 4080 SUPER) | E10a, `fleet/worker_a/results/pilot/e10/runs` (RTX 4090) |
| bpRNA | lp_ft | 3e-5 | grid screen run (RTX 3080 Ti) | `fleet/worker_e/results/pilot/runs_neartie` (s1, s2), RTX 3080 Ti (added 2026-11-28) |

The bpRNA full cell mixes GPU models (seed 0 on a 4080 SUPER, seeds 1, 2 on the 4090); the CHANRG cells and the bpRNA
LP-FT cell do not.
Diverged-run rule (`rnaft.divergence.flag_rows`, every ERNIE-RNA run of the cell plus the extra runs): no run flagged.

## Files

- `neartie_runs.csv`: one row per run: val, ID (`test_id_f1`), per-split OOD (`test_gen{A,C,F}_f1` on CHANRG,
  `test_ood_f1` on bpRNA), `ood_mean_f1` (CHANRG: unweighted mean of GenA, GenC, GenF; bpRNA: bpRNA-new), epochs,
  c1, c2, flagged, source file, GPU.
- `neartie_cells.csv`: per benchmark x arm x lr, seed mean and SD (unflagged runs), `n`, seeds; rows `near-tie: 3e-5`
  and, for reference, the registered val-selected cells (full, lp_ft, frozen_last).
- `neartie_contrasts.csv`: "as if 3e-5 had been selected", with the registered bootstrap (`rnaft.report.two_level_bootstrap`
  called unchanged: seed 0, 10,000 draws; CHANRG seeds then families, OOD mean; bpRNA seeds then sequences,
  bpRNA-new). `check` rows run the same call on the registered cells and reproduce `primary_contrasts.csv` exactly
  (estimate, interval and p; asserted in the script). No Holm.

## Results (F1; seed mean over n = 3 unless stated)

| benchmark | cell | ID | GenA | GenC | GenF | OOD mean |
|---|---|---|---|---|---|---|
| CHANRG | full 3e-5 | 0.726 | 0.371 | 0.356 | 0.264 | 0.330 |
| CHANRG | lp_ft 3e-5 | 0.727 | 0.380 | 0.365 | 0.254 | 0.333 |
| CHANRG | full 1e-4 (registered) | 0.726 | 0.229 | 0.283 | 0.261 | 0.258 |
| CHANRG | lp_ft 1e-4 (registered) | 0.728 | 0.238 | 0.291 | 0.268 | 0.265 |
| CHANRG | frozen_last 1e-3 (registered) | 0.649 | 0.374 | 0.351 | 0.233 | 0.319 |
| bpRNA | full 3e-5 | 0.749 | | | | 0.629 (bpRNA-new) |
| bpRNA | lp_ft 3e-5 | 0.751 | | | | 0.646 |
| bpRNA | full 1e-4 (registered) | 0.749 | | | | 0.528 |
| bpRNA | frozen_last 1e-3 (registered) | 0.664 | | | | 0.647 |

| contrast (OOD metric of the primary analysis) | estimate | 95% interval | p (two-level) |
|---|---|---|---|
| CHANRG frozen_last (selected) - full at 3e-5 | -0.011 | [-0.042, +0.026] | 0.70 |
| CHANRG lp_ft at 3e-5 - full at 3e-5 | +0.003 | [-0.016, +0.020] | 0.67 |
| bpRNA frozen_last (selected) - full at 3e-5 | +0.018 | [+0.009, +0.029] | < 1e-4 (no draw at or below 0) |
| bpRNA lp_ft at 3e-5 - full at 3e-5 (new 2026-11-28) | +0.016 | [+0.013, +0.020] | < 1e-4 |
| registered, for comparison: CHANRG frozen_last - full (1e-4) | +0.062 | [+0.000, +0.140] | 0.050 |
| registered: CHANRG lp_ft - full (1e-4) | +0.008 | [-0.003, +0.020] | 0.136 |
| registered: bpRNA frozen_last - full (1e-4) | +0.119 | [+0.108, +0.132] | < 1e-4 |

Reading: had validation picked 3e-5 for ERNIE-RNA's full fine-tuning, its CHANRG probe contrast would change sign
(+0.062 to -0.011, interval covering zero either way) and its LP-FT contrast would shrink to +0.003; on bpRNA the probe
advantage stays positive with an interval above zero but drops from +0.119 to +0.018. ID F1 is the same at both rates.
2026-11-28 (post hoc GPU jobs): bpRNA LP-FT at 3e-5 now has seeds 0, 1, 2 (OOD 0.646 +- 0.002, seeds 0.645, 0.644,
0.647; ID 0.751), so its contrast is computed: LP-FT - full, both at 3e-5, +0.016 [+0.013, +0.020] (registered, both
at 1e-4: +0.032 [+0.024, +0.041]). No new run is flagged; every other row is unchanged.
