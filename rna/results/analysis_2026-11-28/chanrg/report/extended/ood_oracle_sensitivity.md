# OOD-oracle learning-rate sensitivity

**SENSITIVITY ANALYSIS THAT USES TEST DATA: the LR is chosen on the unseen-family test splits, which a deployed method could not do. Never used for any claim of the primary analysis.**

OOD F1 = OOD mean F1 (GenA, GenC, GenF); seed-0 runs at both LRs; flagged (diverged) runs are not eligible.

| model | arm | val-selected LR | its OOD F1 | oracle LR | its OOD F1 | OOD gain | test_id change | OOD rank (val / oracle) |
|---|---|---|---|---|---|---|---|---|
| none | onehot | 0.003 | 0.226 | 0.003 | 0.226 | 0.000 | 0.000 | 1 / 1 |
| ernierna | frozen_last | 0.001 | 0.312 | 0.001 | 0.312 | 0.000 | 0.000 | 3 / 5 |
| ernierna | frozen_mix | 0.003 | 0.343 | 0.003 | 0.343 | 0.000 | 0.000 | 1 / 2 |
| ernierna | lora | 0.0003 | 0.341 | 0.0003 | 0.341 | 0.000 | 0.000 | 2 / 3 |
| ernierna | full | 0.0001 | 0.256 | 1e-05 | 0.351 | 0.095 | -0.014 | 5 / 1 |
| ernierna | random_init | 3e-05 | 0.220 | 3e-05 | 0.220 | 0.000 | 0.000 | 6 / 6 |
| ernierna | lp_ft | 0.0001 | 0.258 | 1e-05 | 0.335 | 0.077 | -0.017 | 4 / 4 |
| rinalmo-mega | frozen_last | 0.001 | 0.279 | 0.001 | 0.279 | 0.000 | 0.000 | 1 / 1 |
| rinalmo-mega | frozen_mix | 0.003 | 0.274 | 0.003 | 0.274 | 0.000 | 0.000 | 2 / 2 |
| rinalmo-mega | lora | 0.0003 | 0.267 | 0.0003 | 0.267 | 0.000 | 0.000 | 3 / 3 |
| rinalmo-mega | full | 3e-05 | 0.237 | 1e-05 | 0.255 | 0.018 | -0.018 | 5 / 5 |
| rinalmo-mega | random_init | 3e-05 | 0.212 | 3e-05 | 0.212 | 0.000 | 0.000 | 6 / 6 |
| rinalmo-mega | lp_ft | 3e-05 | 0.256 | 1e-05 | 0.267 | 0.010 | -0.019 | 4 / 4 |
| rinalmo-micro | frozen_last | 0.003 | 0.234 | 0.003 | 0.234 | 0.000 | 0.000 | 4 / 5 |
| rinalmo-micro | frozen_mix | 0.003 | 0.249 | 0.003 | 0.249 | 0.000 | 0.000 | 2 / 3 |
| rinalmo-micro | lora | 0.0003 | 0.262 | 0.0003 | 0.262 | 0.000 | 0.000 | 1 / 1 |
| rinalmo-micro | full | 0.0001 | 0.231 | 1e-05 | 0.253 | 0.022 | -0.031 | 5 / 2 |
| rinalmo-micro | random_init | 0.0001 | 0.211 | 0.0001 | 0.211 | 0.000 | 0.000 | 6 / 6 |
| rinalmo-micro | lp_ft | 0.0001 | 0.238 | 1e-05 | 0.245 | 0.007 | -0.033 | 3 / 4 |
| rnafm | frozen_last | 0.001 | 0.262 | 0.001 | 0.262 | 0.000 | 0.000 | 3 / 5 |
| rnafm | frozen_mix | 0.003 | 0.269 | 0.003 | 0.269 | 0.000 | 0.000 | 2 / 4 |
| rnafm | lora | 0.001 | 0.272 | 0.001 | 0.272 | 0.000 | 0.000 | 1 / 3 |
| rnafm | full | 0.0001 | 0.250 | 1e-05 | 0.287 | 0.037 | -0.031 | 4 / 2 |
| rnafm | random_init | 3e-05 | 0.235 | 3e-05 | 0.235 | 0.000 | 0.000 | 6 / 6 |
| rnafm | lp_ft | 0.0001 | 0.250 | 1e-05 | 0.289 | 0.039 | -0.033 | 5 / 1 |
| structrfm | frozen_last | 0.001 | 0.248 | 0.001 | 0.248 | 0.000 | 0.000 | 4 / 5 |
| structrfm | frozen_mix | 0.003 | 0.254 | 0.003 | 0.254 | 0.000 | 0.000 | 1 / 3 |
| structrfm | lora | 0.0003 | 0.251 | 0.0003 | 0.251 | 0.000 | 0.000 | 2 / 4 |
| structrfm | full | 0.0001 | 0.241 | 1e-05 | 0.263 | 0.022 | -0.024 | 5 / 2 |
| structrfm | random_init | 3e-05 | 0.215 | 3e-05 | 0.215 | 0.000 | 0.000 | 6 / 6 |
| structrfm | lp_ft | 0.0001 | 0.250 | 1e-05 | 0.268 | 0.018 | -0.028 | 3 / 1 |
| rnaernie | frozen_last | 0.001 | 0.239 | 0.001 | 0.239 | 0.000 | 0.000 | 4 / 4 |
| rnaernie | frozen_mix | 0.003 | 0.249 | 0.003 | 0.249 | 0.000 | 0.000 | 2 / 3 |
| rnaernie | lora | 0.0003 | 0.255 | 0.0003 | 0.255 | 0.000 | 0.000 | 1 / 1 |
| rnaernie | full | 0.0001 | 0.237 | 0.0001 | 0.237 | 0.000 | 0.000 | 5 / 5 |
| rnaernie | random_init | 1e-05 | 0.229 | 1e-05 | 0.229 | 0.000 | 0.000 | 6 / 6 |
| rnaernie | lp_ft | 0.0001 | 0.247 | 1e-05 | 0.251 | 0.004 | -0.038 | 3 / 2 |
