# Extended analysis outputs (rnaft.analysis; README section 9)

OOD F1 here: OOD mean F1 (GenA, GenC, GenF).

Diverged-run rule (pre-registered): diverged = best val F1 < 0.5 x the median best val F1 of the other runs of the cell (C1), or last-epoch val F1 more than 0.10 below the stage's best (C2); pre-registered 2026-11-21, before the CHANRG results. Flagged runs are never the selected LR unless every seed-0 run of the cell is flagged, and are left out of seed means, contrasts, the oracle and the line fit (diverged_runs.csv).

ood_oracle_sensitivity.*: SENSITIVITY ANALYSIS THAT USES TEST DATA: the LR is chosen on the unseen-family test splits, which a deployed method could not do. Never used for any claim of the primary analysis.

threshold_free.csv: `*_cand_ap_partial*` is the candidate-set AP, a partial precision-recall curve over the decoder's mutual-max candidate pairs only (recall capped at `*_cand_recall_ceiling`); `*_auprc_fullmap*` is the full-map AUPRC from rnaft.auprc (GPU), present only where its JSON exists.

accuracy_on_the_line.*: probit axes; the line is fitted on the model's unflagged runs of every arm except full and random_init; residual intervals: bootstrap over runs (rnaft.analysis docstring).

Files: diverged_runs.csv, lr_sweep.csv, ood_oracle_sensitivity.csv, ood_oracle_sensitivity.md, ood_vs_lr.png, threshold_free.csv, threshold_free_cells.csv, accuracy_on_the_line.csv, accuracy_on_the_line_fit.csv, accuracy_on_the_line.png
