# OOD-oracle learning-rate sensitivity

**SENSITIVITY ANALYSIS THAT USES TEST DATA: the LR is chosen on the unseen-family test splits, which a deployed method could not do. Never used for any claim of the primary analysis.**

OOD F1 = test_ood (bpRNA-new) F1; seed-0 runs at both LRs; flagged (diverged) runs are not eligible.

| model | arm | val-selected LR | its OOD F1 | oracle LR | its OOD F1 | OOD gain | test_id change | OOD rank (val / oracle) |
|---|---|---|---|---|---|---|---|---|
| none | onehot | 0.003 | 0.512 | 0.0003 | 0.525 | 0.013 | -0.008 | 1 / 1 |
| ernierna | frozen_last | 0.001 | 0.640 | 0.001 | 0.640 | 0.000 | 0.000 | 1 / 3 |
| ernierna | frozen_mix | 0.003 | 0.632 | 0.003 | 0.632 | 0.000 | 0.000 | 3 / 5 |
| ernierna | lora | 0.0003 | 0.637 | 0.0001 | 0.645 | 0.007 | -0.010 | 2 / 2 |
| ernierna | full | 0.0001 | 0.531 | 1e-05 | 0.640 | 0.109 | -0.020 | 5 / 4 |
| ernierna | random_init | 3e-05 | 0.407 | 1e-05 | 0.418 | 0.011 | -0.018 | 6 / 6 |
| ernierna | lp_ft | 0.0001 | 0.563 | 1e-05 | 0.651 | 0.088 | -0.025 | 4 / 1 |
| rinalmo-mega | frozen_last | 0.001 | 0.486 | 0.001 | 0.486 | 0.000 | 0.000 | 2 / 3 |
| rinalmo-mega | frozen_mix | 0.003 | 0.502 | 0.003 | 0.502 | 0.000 | 0.000 | 1 / 1 |
| rinalmo-mega | lora | 0.0003 | 0.462 | 0.0001 | 0.471 | 0.010 | -0.014 | 4 / 5 |
| rinalmo-mega | full | 0.0001 | 0.414 | 1e-05 | 0.448 | 0.034 | -0.033 | 7 / 6 |
| rinalmo-mega | random_init | 3e-05 | 0.411 | 1e-05 | 0.444 | 0.033 | -0.036 | 8 / 8 |
| rinalmo-mega | lp_ft | 0.0001 | 0.458 | 1e-05 | 0.474 | 0.016 | -0.033 | 5 / 4 |
| rinalmo-mega | lora_r4 | 0.0003 | 0.480 | 0.0001 | 0.496 | 0.015 | -0.010 | 3 / 2 |
| rinalmo-mega | lora_r64 | 0.0001 | 0.448 | 0.0001 | 0.448 | 0.000 | 0.000 | 6 / 7 |
| rinalmo-micro | frozen_last | 0.003 | 0.479 | 0.001 | 0.500 | 0.022 | 0.004 | 2 / 2 |
| rinalmo-micro | frozen_mix | 0.003 | 0.507 | 0.003 | 0.507 | 0.000 | 0.000 | 1 / 1 |
| rinalmo-micro | lora | 0.0003 | 0.470 | 0.0001 | 0.485 | 0.015 | -0.013 | 3 / 5 |
| rinalmo-micro | full | 0.0001 | 0.432 | 1e-05 | 0.476 | 0.044 | -0.043 | 5 / 6 |
| rinalmo-micro | random_init | 0.0001 | 0.393 | 1e-05 | 0.495 | 0.102 | -0.097 | 6 / 3 |
| rinalmo-micro | lp_ft | 0.0001 | 0.457 | 1e-05 | 0.489 | 0.033 | -0.056 | 4 / 4 |
| rnafm | frozen_last | 0.001 | 0.478 | 0.0003 | 0.511 | 0.033 | -0.012 | 1 / 2 |
| rnafm | frozen_mix | 0.003 | 0.460 | 0.001 | 0.461 | 0.001 | -0.001 | 3 / 6 |
| rnafm | lora | 0.001 | 0.453 | 0.0001 | 0.491 | 0.037 | -0.015 | 4 / 5 |
| rnafm | full | 0.0001 | 0.430 | 1e-05 | 0.493 | 0.063 | -0.036 | 6 / 4 |
| rnafm | random_init | 3e-05 | 0.432 | 0.001 | 0.541 | 0.109 | -0.040 | 5 / 1 |
| rnafm | lp_ft | 0.0001 | 0.463 | 1e-05 | 0.497 | 0.033 | -0.034 | 2 / 3 |
| structrfm | frozen_last | 0.001 | 0.499 | 0.001 | 0.499 | 0.000 | 0.000 | 1 / 1 |
| structrfm | frozen_mix | 0.003 | 0.443 | 0.0003 | 0.461 | 0.018 | 0.005 | 5 / 6 |
| structrfm | lora | 0.0003 | 0.478 | 0.0001 | 0.484 | 0.006 | -0.019 | 2 / 5 |
| structrfm | full | 0.0001 | 0.447 | 1e-05 | 0.489 | 0.042 | -0.036 | 4 / 3 |
| structrfm | random_init | 3e-05 | 0.434 | 0.0003 | 0.484 | 0.050 | -0.161 | 6 / 4 |
| structrfm | lp_ft | 0.0001 | 0.465 | 1e-05 | 0.490 | 0.025 | -0.031 | 3 / 2 |
| rnaernie | frozen_last | 0.001 | 0.453 | 0.0003 | 0.489 | 0.036 | -0.001 | 3 / 1 |
| rnaernie | frozen_mix | 0.003 | 0.440 | 0.0003 | 0.470 | 0.030 | -0.009 | 5 / 5 |
| rnaernie | lora | 0.0003 | 0.443 | 0.001 | 0.483 | 0.040 | -0.002 | 4 / 2 |
| rnaernie | full | 0.0001 | 0.413 | 1e-05 | 0.445 | 0.032 | -0.039 | 6 / 6 |
| rnaernie | random_init | 1e-05 | 0.457 | 3e-05 | 0.476 | 0.019 | -0.004 | 1 / 3 |
| rnaernie | lp_ft | 0.0001 | 0.457 | 1e-05 | 0.475 | 0.018 | -0.043 | 2 / 4 |
