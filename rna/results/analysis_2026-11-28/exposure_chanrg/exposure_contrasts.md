# E5 stratified analysis (chanrg)

Secondary, descriptive analysis (pre-registered 2026-11-21, README section 9; no Holm). Exposed = exact/contained or >= 95% identity over >= 80% of the test sequence, against the model's own corpus (models without pretraining: both corpora, as controls). F1 = seed mean at the val-selected LR (diverged-run rule applied). Interval: 95% bootstrap (families then sequences).

## Contrasts with `full` within each stratum

| split | model | arm | corpus | n exp / unexp | arm - full, exposed | arm - full, unexposed | interaction (exp - unexp) | role |
|---|---|---|---|---|---|---|---|---|
| CHANRG Test | ernierna | frozen_last | ernierna | 6291 / 6922 | -0.077 [-0.086, -0.071] | -0.077 [-0.095, -0.062] | -0.001 [-0.013, +0.015] | secondary |
| CHANRG Test | ernierna | frozen_mix | ernierna | 6291 / 6922 | -0.067 [-0.078, -0.058] | -0.069 [-0.089, -0.053] | +0.003 [-0.009, +0.017] | exploratory |
| CHANRG Test | ernierna | lora | ernierna | 6291 / 6922 | -0.015 [-0.020, -0.011] | -0.020 [-0.028, -0.014] | +0.005 [-0.001, +0.013] | exploratory |
| CHANRG Test | ernierna | random_init | ernierna | 6291 / 6922 | -0.160 [-0.216, -0.121] | -0.145 [-0.200, -0.105] | -0.015 [-0.035, +0.000] | exploratory |
| CHANRG Test | ernierna | lp_ft | ernierna | 6291 / 6922 | +0.001 [-0.001, +0.004] | +0.002 [-0.000, +0.005] | -0.001 [-0.003, +0.003] | secondary |
| CHANRG Test | rinalmo-mega | frozen_last | rinalmo | 7007 / 6206 | -0.104 [-0.128, -0.086] | -0.091 [-0.120, -0.070] | -0.013 [-0.022, -0.002] | secondary |
| CHANRG Test | rinalmo-mega | frozen_mix | rinalmo | 7007 / 6206 | -0.091 [-0.114, -0.074] | -0.079 [-0.105, -0.060] | -0.012 [-0.022, -0.002] | exploratory |
| CHANRG Test | rinalmo-mega | lora | rinalmo | 7007 / 6206 | -0.019 [-0.027, -0.013] | -0.017 [-0.025, -0.011] | -0.002 [-0.007, +0.003] | exploratory |
| CHANRG Test | rinalmo-mega | random_init | rinalmo | 7007 / 6206 | -0.087 [-0.120, -0.064] | -0.084 [-0.119, -0.060] | -0.003 [-0.014, +0.010] | exploratory |
| CHANRG Test | rinalmo-mega | lp_ft | rinalmo | 7007 / 6206 | +0.002 [-0.000, +0.004] | +0.001 [-0.002, +0.004] | +0.001 [-0.002, +0.005] | secondary |
| CHANRG Test | rinalmo-micro | frozen_last | rinalmo | 7007 / 6206 | -0.108 [-0.136, -0.086] | -0.104 [-0.137, -0.078] | -0.004 [-0.015, +0.007] | secondary |
| CHANRG Test | rinalmo-micro | frozen_mix | rinalmo | 7007 / 6206 | -0.095 [-0.122, -0.073] | -0.090 [-0.120, -0.066] | -0.005 [-0.016, +0.006] | exploratory |
| CHANRG Test | rinalmo-micro | lora | rinalmo | 7007 / 6206 | -0.029 [-0.041, -0.020] | -0.027 [-0.038, -0.018] | -0.002 [-0.009, +0.003] | exploratory |
| CHANRG Test | rinalmo-micro | random_init | rinalmo | 7007 / 6206 | -0.067 [-0.094, -0.047] | -0.062 [-0.089, -0.043] | -0.005 [-0.016, +0.006] | exploratory |
| CHANRG Test | rinalmo-micro | lp_ft | rinalmo | 7007 / 6206 | +0.003 [+0.000, +0.005] | +0.003 [-0.000, +0.006] | +0.000 [-0.003, +0.003] | secondary |
| CHANRG Test | rnafm | frozen_last | rnafm | 6224 / 6989 | -0.091 [-0.117, -0.071] | -0.093 [-0.127, -0.066] | +0.002 [-0.010, +0.015] | secondary |
| CHANRG Test | rnafm | frozen_last | rnafm_r17 | 6200 / 7013 | -0.091 [-0.117, -0.070] | -0.093 [-0.127, -0.066] | +0.002 [-0.010, +0.015] | sensitivity |
| CHANRG Test | rnafm | frozen_last | rnafm_r18 | 6224 / 6989 | -0.091 [-0.117, -0.071] | -0.093 [-0.127, -0.066] | +0.002 [-0.010, +0.015] | sensitivity |
| CHANRG Test | rnafm | frozen_last | rnafm_r16 | 6026 / 7187 | -0.091 [-0.117, -0.072] | -0.092 [-0.126, -0.065] | +0.001 [-0.011, +0.014] | sensitivity |
| CHANRG Test | rnafm | frozen_last | rnafm_r21 | 6387 / 6826 | -0.091 [-0.117, -0.071] | -0.093 [-0.127, -0.065] | +0.002 [-0.011, +0.015] | sensitivity |
| CHANRG Test | rnafm | frozen_mix | rnafm | 6224 / 6989 | -0.085 [-0.108, -0.066] | -0.089 [-0.121, -0.063] | +0.004 [-0.008, +0.017] | exploratory |
| CHANRG Test | rnafm | frozen_mix | rnafm_r17 | 6200 / 7013 | -0.085 [-0.108, -0.066] | -0.089 [-0.120, -0.064] | +0.004 [-0.007, +0.017] | sensitivity |
| CHANRG Test | rnafm | frozen_mix | rnafm_r18 | 6224 / 6989 | -0.085 [-0.108, -0.066] | -0.089 [-0.121, -0.063] | +0.004 [-0.008, +0.017] | sensitivity |
| CHANRG Test | rnafm | frozen_mix | rnafm_r16 | 6026 / 7187 | -0.085 [-0.108, -0.067] | -0.088 [-0.120, -0.063] | +0.003 [-0.008, +0.016] | sensitivity |
| CHANRG Test | rnafm | frozen_mix | rnafm_r21 | 6387 / 6826 | -0.085 [-0.107, -0.067] | -0.089 [-0.121, -0.063] | +0.004 [-0.008, +0.018] | sensitivity |
| CHANRG Test | rnafm | lora | rnafm | 6224 / 6989 | -0.023 [-0.036, -0.014] | -0.022 [-0.034, -0.013] | -0.001 [-0.007, +0.004] | exploratory |
| CHANRG Test | rnafm | lora | rnafm_r17 | 6200 / 7013 | -0.023 [-0.036, -0.014] | -0.022 [-0.034, -0.013] | -0.001 [-0.007, +0.004] | sensitivity |
| CHANRG Test | rnafm | lora | rnafm_r18 | 6224 / 6989 | -0.023 [-0.036, -0.014] | -0.022 [-0.034, -0.013] | -0.001 [-0.007, +0.004] | sensitivity |
| CHANRG Test | rnafm | lora | rnafm_r16 | 6026 / 7187 | -0.024 [-0.036, -0.014] | -0.022 [-0.034, -0.012] | -0.002 [-0.008, +0.003] | sensitivity |
| CHANRG Test | rnafm | lora | rnafm_r21 | 6387 / 6826 | -0.023 [-0.035, -0.014] | -0.022 [-0.034, -0.013] | -0.001 [-0.007, +0.004] | sensitivity |
| CHANRG Test | rnafm | random_init | rnafm | 6224 / 6989 | -0.137 [-0.188, -0.099] | -0.124 [-0.173, -0.087] | -0.013 [-0.031, +0.001] | exploratory |
| CHANRG Test | rnafm | random_init | rnafm_r17 | 6200 / 7013 | -0.137 [-0.188, -0.099] | -0.124 [-0.173, -0.087] | -0.013 [-0.032, +0.001] | sensitivity |
| CHANRG Test | rnafm | random_init | rnafm_r18 | 6224 / 6989 | -0.137 [-0.188, -0.099] | -0.124 [-0.173, -0.087] | -0.013 [-0.031, +0.001] | sensitivity |
| CHANRG Test | rnafm | random_init | rnafm_r16 | 6026 / 7187 | -0.138 [-0.188, -0.100] | -0.124 [-0.173, -0.087] | -0.014 [-0.031, -0.000] | sensitivity |
| CHANRG Test | rnafm | random_init | rnafm_r21 | 6387 / 6826 | -0.136 [-0.186, -0.100] | -0.125 [-0.175, -0.087] | -0.012 [-0.029, +0.003] | sensitivity |
| CHANRG Test | rnafm | lp_ft | rnafm | 6224 / 6989 | +0.004 [+0.001, +0.008] | +0.002 [-0.001, +0.005] | +0.002 [-0.002, +0.006] | secondary |
| CHANRG Test | rnafm | lp_ft | rnafm_r17 | 6200 / 7013 | +0.004 [+0.001, +0.008] | +0.002 [-0.001, +0.005] | +0.002 [-0.002, +0.006] | sensitivity |
| CHANRG Test | rnafm | lp_ft | rnafm_r18 | 6224 / 6989 | +0.004 [+0.001, +0.008] | +0.002 [-0.001, +0.005] | +0.002 [-0.002, +0.006] | sensitivity |
| CHANRG Test | rnafm | lp_ft | rnafm_r16 | 6026 / 7187 | +0.004 [+0.001, +0.008] | +0.002 [-0.001, +0.006] | +0.001 [-0.002, +0.006] | sensitivity |
| CHANRG Test | rnafm | lp_ft | rnafm_r21 | 6387 / 6826 | +0.004 [+0.001, +0.008] | +0.002 [-0.001, +0.005] | +0.002 [-0.002, +0.006] | sensitivity |
| CHANRG Test | structrfm | frozen_last | structrfm | 6423 / 6790 | -0.081 [-0.102, -0.065] | -0.080 [-0.109, -0.057] | -0.001 [-0.012, +0.011] | secondary |
| CHANRG Test | structrfm | frozen_mix | structrfm | 6423 / 6790 | -0.071 [-0.092, -0.056] | -0.072 [-0.100, -0.050] | +0.001 [-0.009, +0.011] | exploratory |
| CHANRG Test | structrfm | lora | structrfm | 6423 / 6790 | -0.022 [-0.031, -0.015] | -0.022 [-0.033, -0.012] | -0.000 [-0.006, +0.005] | exploratory |
| CHANRG Test | structrfm | random_init | structrfm | 6423 / 6790 | -0.109 [-0.147, -0.082] | -0.101 [-0.143, -0.069] | -0.008 [-0.022, +0.005] | exploratory |
| CHANRG Test | structrfm | lp_ft | structrfm | 6423 / 6790 | +0.005 [+0.003, +0.009] | +0.007 [+0.005, +0.011] | -0.002 [-0.006, +0.001] | secondary |
| CHANRG Test | rnaernie | frozen_last | rnaernie | 6114 / 7099 | -0.121 [-0.152, -0.096] | -0.123 [-0.159, -0.094] | +0.002 [-0.014, +0.015] | secondary |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r16 | 5855 / 7358 | -0.121 [-0.152, -0.096] | -0.123 [-0.158, -0.094] | +0.002 [-0.013, +0.014] | sensitivity |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r17 | 6018 / 7195 | -0.121 [-0.153, -0.096] | -0.123 [-0.158, -0.095] | +0.002 [-0.015, +0.014] | sensitivity |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r18 | 6043 / 7170 | -0.121 [-0.152, -0.096] | -0.123 [-0.158, -0.094] | +0.002 [-0.015, +0.014] | sensitivity |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r21 | 6195 / 7018 | -0.121 [-0.152, -0.096] | -0.123 [-0.159, -0.094] | +0.002 [-0.014, +0.015] | sensitivity |
| CHANRG Test | rnaernie | frozen_mix | rnaernie | 6114 / 7099 | -0.098 [-0.125, -0.076] | -0.102 [-0.134, -0.077] | +0.004 [-0.011, +0.016] | exploratory |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r16 | 5855 / 7358 | -0.098 [-0.125, -0.076] | -0.102 [-0.134, -0.076] | +0.004 [-0.011, +0.015] | sensitivity |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r17 | 6018 / 7195 | -0.098 [-0.126, -0.076] | -0.102 [-0.133, -0.077] | +0.003 [-0.012, +0.015] | sensitivity |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r18 | 6043 / 7170 | -0.099 [-0.126, -0.076] | -0.102 [-0.133, -0.076] | +0.003 [-0.012, +0.015] | sensitivity |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r21 | 6195 / 7018 | -0.098 [-0.125, -0.076] | -0.102 [-0.134, -0.076] | +0.004 [-0.011, +0.017] | sensitivity |
| CHANRG Test | rnaernie | lora | rnaernie | 6114 / 7099 | -0.028 [-0.040, -0.019] | -0.030 [-0.043, -0.020] | +0.002 [-0.005, +0.008] | exploratory |
| CHANRG Test | rnaernie | lora | rnaernie_r16 | 5855 / 7358 | -0.028 [-0.040, -0.019] | -0.030 [-0.043, -0.020] | +0.002 [-0.005, +0.007] | sensitivity |
| CHANRG Test | rnaernie | lora | rnaernie_r17 | 6018 / 7195 | -0.028 [-0.040, -0.019] | -0.030 [-0.043, -0.020] | +0.002 [-0.006, +0.008] | sensitivity |
| CHANRG Test | rnaernie | lora | rnaernie_r18 | 6043 / 7170 | -0.028 [-0.040, -0.019] | -0.030 [-0.043, -0.020] | +0.002 [-0.005, +0.008] | sensitivity |
| CHANRG Test | rnaernie | lora | rnaernie_r21 | 6195 / 7018 | -0.028 [-0.040, -0.019] | -0.030 [-0.044, -0.020] | +0.002 [-0.005, +0.008] | sensitivity |
| CHANRG Test | rnaernie | random_init | rnaernie | 6114 / 7099 | -0.093 [-0.126, -0.070] | -0.094 [-0.131, -0.066] | +0.001 [-0.012, +0.012] | exploratory |
| CHANRG Test | rnaernie | random_init | rnaernie_r16 | 5855 / 7358 | -0.094 [-0.127, -0.070] | -0.094 [-0.130, -0.066] | +0.000 [-0.012, +0.011] | sensitivity |
| CHANRG Test | rnaernie | random_init | rnaernie_r17 | 6018 / 7195 | -0.093 [-0.127, -0.069] | -0.094 [-0.130, -0.066] | +0.001 [-0.012, +0.011] | sensitivity |
| CHANRG Test | rnaernie | random_init | rnaernie_r18 | 6043 / 7170 | -0.093 [-0.127, -0.070] | -0.094 [-0.130, -0.066] | +0.000 [-0.012, +0.011] | sensitivity |
| CHANRG Test | rnaernie | random_init | rnaernie_r21 | 6195 / 7018 | -0.093 [-0.126, -0.070] | -0.094 [-0.131, -0.066] | +0.001 [-0.011, +0.012] | sensitivity |
| CHANRG Test | rnaernie | lp_ft | rnaernie | 6114 / 7099 | +0.005 [+0.002, +0.008] | +0.005 [+0.002, +0.008] | -0.000 [-0.004, +0.003] | secondary |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r16 | 5855 / 7358 | +0.005 [+0.003, +0.009] | +0.005 [+0.002, +0.008] | +0.001 [-0.003, +0.004] | sensitivity |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r17 | 6018 / 7195 | +0.005 [+0.002, +0.008] | +0.005 [+0.002, +0.008] | -0.000 [-0.003, +0.003] | sensitivity |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r18 | 6043 / 7170 | +0.005 [+0.002, +0.008] | +0.005 [+0.002, +0.008] | -0.000 [-0.003, +0.003] | sensitivity |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r21 | 6195 / 7018 | +0.005 [+0.002, +0.008] | +0.005 [+0.002, +0.008] | -0.000 [-0.003, +0.003] | sensitivity |
| GenA | ernierna | frozen_last | ernierna | 4822 / 7504 | +0.108 [+0.059, +0.170] | +0.168 [+0.049, +0.292] | -0.060 [-0.159, +0.041] | secondary |
| GenA | ernierna | frozen_mix | ernierna | 4822 / 7504 | +0.101 [+0.056, +0.159] | +0.160 [+0.043, +0.284] | -0.059 [-0.159, +0.042] | exploratory |
| GenA | ernierna | lora | ernierna | 4822 / 7504 | +0.120 [+0.063, +0.185] | +0.164 [+0.051, +0.275] | -0.044 [-0.138, +0.049] | exploratory |
| GenA | ernierna | random_init | ernierna | 4822 / 7504 | -0.063 [-0.108, -0.026] | -0.042 [-0.081, -0.020] | -0.021 [-0.045, -0.000] | exploratory |
| GenA | ernierna | lp_ft | ernierna | 4822 / 7504 | +0.009 [+0.004, +0.015] | +0.008 [-0.000, +0.014] | +0.001 [-0.004, +0.010] | secondary |
| GenA | rinalmo-mega | frozen_last | rinalmo | 6022 / 6304 | +0.082 [+0.036, +0.129] | +0.081 [+0.032, +0.134] | +0.001 [-0.015, +0.016] | secondary |
| GenA | rinalmo-mega | frozen_mix | rinalmo | 6022 / 6304 | +0.076 [+0.035, +0.123] | +0.077 [+0.029, +0.131] | -0.001 [-0.016, +0.015] | exploratory |
| GenA | rinalmo-mega | lora | rinalmo | 6022 / 6304 | +0.015 [-0.003, +0.039] | +0.012 [-0.005, +0.034] | +0.003 [-0.005, +0.011] | exploratory |
| GenA | rinalmo-mega | random_init | rinalmo | 6022 / 6304 | -0.097 [-0.167, -0.024] | -0.082 [-0.157, -0.011] | -0.015 [-0.038, +0.007] | exploratory |
| GenA | rinalmo-mega | lp_ft | rinalmo | 6022 / 6304 | +0.034 [+0.012, +0.064] | +0.034 [+0.007, +0.069] | +0.001 [-0.008, +0.009] | secondary |
| GenA | rinalmo-micro | frozen_last | rinalmo | 6022 / 6304 | +0.067 [+0.033, +0.099] | +0.064 [+0.027, +0.101] | +0.003 [-0.008, +0.014] | secondary |
| GenA | rinalmo-micro | frozen_mix | rinalmo | 6022 / 6304 | +0.064 [+0.036, +0.090] | +0.061 [+0.031, +0.091] | +0.003 [-0.007, +0.013] | exploratory |
| GenA | rinalmo-micro | lora | rinalmo | 6022 / 6304 | +0.037 [+0.019, +0.060] | +0.028 [+0.013, +0.052] | +0.008 [+0.001, +0.016] | exploratory |
| GenA | rinalmo-micro | random_init | rinalmo | 6022 / 6304 | -0.025 [-0.049, -0.007] | -0.015 [-0.041, +0.002] | -0.010 [-0.017, -0.002] | exploratory |
| GenA | rinalmo-micro | lp_ft | rinalmo | 6022 / 6304 | +0.016 [+0.007, +0.027] | +0.015 [+0.004, +0.029] | +0.001 [-0.005, +0.008] | secondary |
| GenA | rnafm | frozen_last | rnafm | 4658 / 7668 | +0.059 [+0.022, +0.105] | +0.051 [+0.024, +0.078] | +0.008 [-0.015, +0.030] | secondary |
| GenA | rnafm | frozen_last | rnafm_r17 | 4648 / 7678 | +0.059 [+0.022, +0.105] | +0.051 [+0.024, +0.078] | +0.008 [-0.015, +0.030] | sensitivity |
| GenA | rnafm | frozen_last | rnafm_r18 | 4658 / 7668 | +0.059 [+0.022, +0.105] | +0.051 [+0.024, +0.078] | +0.008 [-0.015, +0.030] | sensitivity |
| GenA | rnafm | frozen_last | rnafm_r16 | 4588 / 7738 | +0.059 [+0.022, +0.106] | +0.050 [+0.024, +0.078] | +0.009 [-0.015, +0.032] | sensitivity |
| GenA | rnafm | frozen_last | rnafm_r21 | 4827 / 7499 | +0.061 [+0.024, +0.105] | +0.049 [+0.023, +0.076] | +0.012 [-0.011, +0.032] | sensitivity |
| GenA | rnafm | frozen_mix | rnafm | 4658 / 7668 | +0.055 [+0.021, +0.098] | +0.040 [+0.019, +0.068] | +0.015 [-0.004, +0.037] | exploratory |
| GenA | rnafm | frozen_mix | rnafm_r17 | 4648 / 7678 | +0.055 [+0.021, +0.098] | +0.040 [+0.019, +0.068] | +0.015 [-0.004, +0.037] | sensitivity |
| GenA | rnafm | frozen_mix | rnafm_r18 | 4658 / 7668 | +0.055 [+0.021, +0.098] | +0.040 [+0.019, +0.068] | +0.015 [-0.004, +0.037] | sensitivity |
| GenA | rnafm | frozen_mix | rnafm_r16 | 4588 / 7738 | +0.056 [+0.022, +0.098] | +0.039 [+0.019, +0.068] | +0.016 [-0.004, +0.038] | sensitivity |
| GenA | rnafm | frozen_mix | rnafm_r21 | 4827 / 7499 | +0.056 [+0.023, +0.097] | +0.039 [+0.018, +0.068] | +0.017 [-0.001, +0.038] | sensitivity |
| GenA | rnafm | lora | rnafm | 4658 / 7668 | +0.005 [-0.011, +0.024] | +0.011 [-0.002, +0.022] | -0.007 [-0.017, +0.006] | exploratory |
| GenA | rnafm | lora | rnafm_r17 | 4648 / 7678 | +0.005 [-0.011, +0.024] | +0.011 [-0.002, +0.022] | -0.006 [-0.017, +0.006] | sensitivity |
| GenA | rnafm | lora | rnafm_r18 | 4658 / 7668 | +0.005 [-0.011, +0.024] | +0.011 [-0.002, +0.022] | -0.007 [-0.017, +0.006] | sensitivity |
| GenA | rnafm | lora | rnafm_r16 | 4588 / 7738 | +0.005 [-0.011, +0.024] | +0.011 [-0.002, +0.022] | -0.006 [-0.017, +0.006] | sensitivity |
| GenA | rnafm | lora | rnafm_r21 | 4827 / 7499 | +0.006 [-0.010, +0.025] | +0.011 [-0.003, +0.021] | -0.004 [-0.015, +0.007] | sensitivity |
| GenA | rnafm | random_init | rnafm | 4658 / 7668 | -0.011 [-0.022, -0.002] | -0.001 [-0.012, +0.012] | -0.010 [-0.022, -0.002] | exploratory |
| GenA | rnafm | random_init | rnafm_r17 | 4648 / 7678 | -0.011 [-0.022, -0.001] | -0.001 [-0.012, +0.012] | -0.010 [-0.022, -0.002] | sensitivity |
| GenA | rnafm | random_init | rnafm_r18 | 4658 / 7668 | -0.011 [-0.022, -0.002] | -0.001 [-0.012, +0.012] | -0.010 [-0.022, -0.002] | sensitivity |
| GenA | rnafm | random_init | rnafm_r16 | 4588 / 7738 | -0.011 [-0.022, -0.001] | -0.001 [-0.012, +0.012] | -0.010 [-0.022, -0.002] | sensitivity |
| GenA | rnafm | random_init | rnafm_r21 | 4827 / 7499 | -0.009 [-0.021, +0.001] | -0.002 [-0.012, +0.011] | -0.008 [-0.020, +0.001] | sensitivity |
| GenA | rnafm | lp_ft | rnafm | 4658 / 7668 | +0.007 [+0.002, +0.013] | +0.010 [+0.003, +0.015] | -0.003 [-0.008, +0.004] | secondary |
| GenA | rnafm | lp_ft | rnafm_r17 | 4648 / 7678 | +0.007 [+0.002, +0.013] | +0.010 [+0.003, +0.015] | -0.003 [-0.008, +0.004] | sensitivity |
| GenA | rnafm | lp_ft | rnafm_r18 | 4658 / 7668 | +0.007 [+0.002, +0.013] | +0.010 [+0.003, +0.015] | -0.003 [-0.008, +0.004] | sensitivity |
| GenA | rnafm | lp_ft | rnafm_r16 | 4588 / 7738 | +0.007 [+0.002, +0.013] | +0.010 [+0.003, +0.015] | -0.002 [-0.008, +0.004] | sensitivity |
| GenA | rnafm | lp_ft | rnafm_r21 | 4827 / 7499 | +0.008 [+0.002, +0.014] | +0.009 [+0.003, +0.015] | -0.002 [-0.007, +0.005] | sensitivity |
| GenA | structrfm | frozen_last | structrfm | 5752 / 6574 | +0.089 [+0.020, +0.179] | +0.085 [+0.017, +0.177] | +0.004 [-0.009, +0.018] | secondary |
| GenA | structrfm | frozen_mix | structrfm | 5752 / 6574 | +0.070 [+0.015, +0.148] | +0.069 [+0.012, +0.153] | +0.000 [-0.014, +0.013] | exploratory |
| GenA | structrfm | lora | structrfm | 5752 / 6574 | +0.079 [+0.022, +0.148] | +0.073 [+0.019, +0.144] | +0.007 [-0.005, +0.020] | exploratory |
| GenA | structrfm | random_init | structrfm | 5752 / 6574 | -0.042 [-0.076, -0.016] | -0.030 [-0.058, -0.011] | -0.012 [-0.023, -0.001] | exploratory |
| GenA | structrfm | lp_ft | structrfm | 5752 / 6574 | +0.013 [+0.003, +0.022] | +0.011 [+0.003, +0.019] | +0.002 [-0.004, +0.009] | secondary |
| GenA | rnaernie | frozen_last | rnaernie | 4790 / 7536 | +0.021 [+0.011, +0.035] | +0.037 [+0.015, +0.056] | -0.016 [-0.030, +0.003] | secondary |
| GenA | rnaernie | frozen_last | rnaernie_r16 | 4574 / 7752 | +0.019 [+0.010, +0.032] | +0.038 [+0.015, +0.057] | -0.019 [-0.032, -0.000] | sensitivity |
| GenA | rnaernie | frozen_last | rnaernie_r17 | 4631 / 7695 | +0.019 [+0.010, +0.032] | +0.038 [+0.015, +0.057] | -0.019 [-0.032, -0.000] | sensitivity |
| GenA | rnaernie | frozen_last | rnaernie_r18 | 4641 / 7685 | +0.019 [+0.010, +0.032] | +0.038 [+0.015, +0.057] | -0.019 [-0.032, -0.000] | sensitivity |
| GenA | rnaernie | frozen_last | rnaernie_r21 | 4809 / 7517 | +0.021 [+0.011, +0.035] | +0.037 [+0.015, +0.056] | -0.017 [-0.030, +0.002] | sensitivity |
| GenA | rnaernie | frozen_mix | rnaernie | 4790 / 7536 | +0.024 [+0.014, +0.037] | +0.034 [+0.016, +0.049] | -0.010 [-0.020, +0.004] | exploratory |
| GenA | rnaernie | frozen_mix | rnaernie_r16 | 4574 / 7752 | +0.022 [+0.013, +0.035] | +0.034 [+0.017, +0.050] | -0.012 [-0.022, +0.002] | sensitivity |
| GenA | rnaernie | frozen_mix | rnaernie_r17 | 4631 / 7695 | +0.022 [+0.013, +0.035] | +0.034 [+0.017, +0.050] | -0.012 [-0.022, +0.002] | sensitivity |
| GenA | rnaernie | frozen_mix | rnaernie_r18 | 4641 / 7685 | +0.022 [+0.013, +0.035] | +0.034 [+0.017, +0.050] | -0.012 [-0.022, +0.002] | sensitivity |
| GenA | rnaernie | frozen_mix | rnaernie_r21 | 4809 / 7517 | +0.024 [+0.014, +0.037] | +0.034 [+0.016, +0.049] | -0.010 [-0.020, +0.004] | sensitivity |
| GenA | rnaernie | lora | rnaernie | 4790 / 7536 | +0.015 [+0.008, +0.025] | +0.018 [+0.008, +0.026] | -0.003 [-0.011, +0.006] | exploratory |
| GenA | rnaernie | lora | rnaernie_r16 | 4574 / 7752 | +0.014 [+0.007, +0.024] | +0.018 [+0.009, +0.027] | -0.004 [-0.012, +0.005] | sensitivity |
| GenA | rnaernie | lora | rnaernie_r17 | 4631 / 7695 | +0.014 [+0.007, +0.024] | +0.019 [+0.009, +0.027] | -0.004 [-0.012, +0.005] | sensitivity |
| GenA | rnaernie | lora | rnaernie_r18 | 4641 / 7685 | +0.014 [+0.007, +0.024] | +0.018 [+0.009, +0.026] | -0.004 [-0.012, +0.006] | sensitivity |
| GenA | rnaernie | lora | rnaernie_r21 | 4809 / 7517 | +0.015 [+0.008, +0.025] | +0.018 [+0.009, +0.026] | -0.003 [-0.011, +0.006] | sensitivity |
| GenA | rnaernie | random_init | rnaernie | 4790 / 7536 | +0.004 [-0.007, +0.017] | +0.019 [+0.000, +0.033] | -0.015 [-0.029, +0.001] | exploratory |
| GenA | rnaernie | random_init | rnaernie_r16 | 4574 / 7752 | +0.001 [-0.008, +0.012] | +0.020 [+0.001, +0.035] | -0.019 [-0.032, -0.003] | sensitivity |
| GenA | rnaernie | random_init | rnaernie_r17 | 4631 / 7695 | +0.001 [-0.008, +0.012] | +0.020 [+0.001, +0.035] | -0.019 [-0.032, -0.002] | sensitivity |
| GenA | rnaernie | random_init | rnaernie_r18 | 4641 / 7685 | +0.001 [-0.008, +0.012] | +0.020 [+0.001, +0.035] | -0.019 [-0.032, -0.002] | sensitivity |
| GenA | rnaernie | random_init | rnaernie_r21 | 4809 / 7517 | +0.004 [-0.007, +0.017] | +0.019 [+0.001, +0.034] | -0.015 [-0.029, +0.001] | sensitivity |
| GenA | rnaernie | lp_ft | rnaernie | 4790 / 7536 | +0.010 [+0.005, +0.017] | +0.013 [+0.005, +0.021] | -0.003 [-0.009, +0.004] | secondary |
| GenA | rnaernie | lp_ft | rnaernie_r16 | 4574 / 7752 | +0.010 [+0.005, +0.016] | +0.014 [+0.005, +0.021] | -0.004 [-0.010, +0.003] | sensitivity |
| GenA | rnaernie | lp_ft | rnaernie_r17 | 4631 / 7695 | +0.010 [+0.005, +0.016] | +0.014 [+0.005, +0.021] | -0.004 [-0.010, +0.003] | sensitivity |
| GenA | rnaernie | lp_ft | rnaernie_r18 | 4641 / 7685 | +0.010 [+0.005, +0.016] | +0.014 [+0.005, +0.021] | -0.004 [-0.010, +0.004] | sensitivity |
| GenA | rnaernie | lp_ft | rnaernie_r21 | 4809 / 7517 | +0.010 [+0.005, +0.017] | +0.013 [+0.005, +0.021] | -0.003 [-0.009, +0.004] | sensitivity |
| GenC | ernierna | frozen_last | ernierna | 1460 / 2964 | -0.009 [-0.108, +0.247] | +0.106 [-0.038, +0.248] | -0.115 [-0.135, +0.015] | secondary |
| GenC | ernierna | frozen_mix | ernierna | 1460 / 2964 | +0.014 [-0.076, +0.252] | +0.112 [-0.019, +0.244] | -0.098 [-0.117, +0.022] | exploratory |
| GenC | ernierna | lora | ernierna | 1460 / 2964 | +0.034 [-0.037, +0.219] | +0.102 [+0.005, +0.198] | -0.068 [-0.085, +0.035] | exploratory |
| GenC | ernierna | random_init | ernierna | 1460 / 2964 | -0.085 [-0.131, -0.066] | -0.066 [-0.095, -0.028] | -0.019 [-0.069, +0.005] | exploratory |
| GenC | ernierna | lp_ft | ernierna | 1460 / 2964 | +0.013 [-0.009, +0.021] | +0.007 [-0.001, +0.016] | +0.006 [-0.017, +0.015] | secondary |
| GenC | rinalmo-mega | frozen_last | rinalmo | 2415 / 2009 | +0.021 [-0.046, +0.114] | +0.016 [-0.047, +0.118] | +0.006 [-0.020, +0.018] | secondary |
| GenC | rinalmo-mega | frozen_mix | rinalmo | 2415 / 2009 | +0.020 [-0.044, +0.118] | +0.017 [-0.047, +0.125] | +0.004 [-0.024, +0.016] | exploratory |
| GenC | rinalmo-mega | lora | rinalmo | 2415 / 2009 | +0.042 [+0.024, +0.083] | +0.035 [+0.012, +0.081] | +0.007 [-0.010, +0.017] | exploratory |
| GenC | rinalmo-mega | random_init | rinalmo | 2415 / 2009 | -0.027 [-0.059, -0.010] | -0.025 [-0.042, +0.005] | -0.003 [-0.041, +0.015] | exploratory |
| GenC | rinalmo-mega | lp_ft | rinalmo | 2415 / 2009 | -0.000 [-0.015, +0.027] | -0.007 [-0.022, +0.027] | +0.006 [-0.011, +0.015] | secondary |
| GenC | rinalmo-micro | frozen_last | rinalmo | 2415 / 2009 | +0.017 [-0.057, +0.109] | +0.011 [-0.057, +0.115] | +0.006 [-0.014, +0.017] | secondary |
| GenC | rinalmo-micro | frozen_mix | rinalmo | 2415 / 2009 | +0.033 [-0.027, +0.109] | +0.019 [-0.043, +0.112] | +0.013 [-0.015, +0.026] | exploratory |
| GenC | rinalmo-micro | lora | rinalmo | 2415 / 2009 | +0.048 [+0.028, +0.084] | +0.044 [+0.021, +0.081] | +0.005 [-0.010, +0.015] | exploratory |
| GenC | rinalmo-micro | random_init | rinalmo | 2415 / 2009 | -0.025 [-0.039, -0.005] | -0.028 [-0.048, +0.004] | +0.003 [-0.022, +0.015] | exploratory |
| GenC | rinalmo-micro | lp_ft | rinalmo | 2415 / 2009 | +0.015 [-0.000, +0.042] | +0.011 [-0.004, +0.039] | +0.004 [-0.009, +0.013] | secondary |
| GenC | rnafm | frozen_last | rnafm | 741 / 3683 | +0.041 [-0.001, +0.088] | +0.021 [-0.023, +0.092] | +0.021 [-0.021, +0.038] | secondary |
| GenC | rnafm | frozen_last | rnafm_r17 | 738 / 3686 | +0.041 [-0.001, +0.088] | +0.021 [-0.023, +0.092] | +0.021 [-0.021, +0.038] | sensitivity |
| GenC | rnafm | frozen_last | rnafm_r18 | 741 / 3683 | +0.041 [-0.001, +0.088] | +0.021 [-0.023, +0.092] | +0.021 [-0.021, +0.038] | sensitivity |
| GenC | rnafm | frozen_last | rnafm_r16 | 721 / 3703 | +0.041 [-0.001, +0.088] | +0.021 [-0.023, +0.092] | +0.021 [-0.021, +0.039] | sensitivity |
| GenC | rnafm | frozen_last | rnafm_r21 | 1475 / 2949 | -0.003 [-0.036, +0.087] | +0.037 [-0.008, +0.092] | -0.040 [-0.054, +0.012] | sensitivity |
| GenC | rnafm | frozen_mix | rnafm | 741 / 3683 | +0.038 [+0.004, +0.079] | +0.030 [+0.004, +0.080] | +0.008 [-0.017, +0.022] | exploratory |
| GenC | rnafm | frozen_mix | rnafm_r17 | 738 / 3686 | +0.038 [+0.004, +0.079] | +0.030 [+0.004, +0.080] | +0.008 [-0.017, +0.022] | sensitivity |
| GenC | rnafm | frozen_mix | rnafm_r18 | 741 / 3683 | +0.038 [+0.004, +0.079] | +0.030 [+0.004, +0.080] | +0.008 [-0.017, +0.022] | sensitivity |
| GenC | rnafm | frozen_mix | rnafm_r16 | 721 / 3703 | +0.037 [+0.003, +0.078] | +0.030 [+0.004, +0.081] | +0.007 [-0.019, +0.022] | sensitivity |
| GenC | rnafm | frozen_mix | rnafm_r21 | 1475 / 2949 | +0.013 [-0.009, +0.078] | +0.040 [+0.013, +0.080] | -0.027 [-0.040, +0.013] | sensitivity |
| GenC | rnafm | lora | rnafm | 741 / 3683 | +0.052 [+0.030, +0.071] | +0.046 [+0.031, +0.058] | +0.006 [-0.013, +0.022] | exploratory |
| GenC | rnafm | lora | rnafm_r17 | 738 / 3686 | +0.052 [+0.030, +0.071] | +0.046 [+0.032, +0.058] | +0.006 [-0.013, +0.021] | sensitivity |
| GenC | rnafm | lora | rnafm_r18 | 741 / 3683 | +0.052 [+0.030, +0.071] | +0.046 [+0.031, +0.058] | +0.006 [-0.013, +0.022] | sensitivity |
| GenC | rnafm | lora | rnafm_r16 | 721 / 3703 | +0.053 [+0.031, +0.071] | +0.045 [+0.031, +0.058] | +0.007 [-0.013, +0.022] | sensitivity |
| GenC | rnafm | lora | rnafm_r21 | 1475 / 2949 | +0.051 [+0.030, +0.060] | +0.044 [+0.031, +0.059] | +0.007 [-0.013, +0.016] | sensitivity |
| GenC | rnafm | random_init | rnafm | 741 / 3683 | -0.023 [-0.067, +0.024] | -0.035 [-0.075, +0.022] | +0.013 [-0.022, +0.030] | exploratory |
| GenC | rnafm | random_init | rnafm_r17 | 738 / 3686 | -0.022 [-0.067, +0.025] | -0.035 [-0.075, +0.022] | +0.013 [-0.021, +0.031] | sensitivity |
| GenC | rnafm | random_init | rnafm_r18 | 741 / 3683 | -0.023 [-0.067, +0.024] | -0.035 [-0.075, +0.022] | +0.013 [-0.022, +0.030] | sensitivity |
| GenC | rnafm | random_init | rnafm_r16 | 721 / 3703 | -0.023 [-0.067, +0.026] | -0.035 [-0.075, +0.022] | +0.012 [-0.021, +0.031] | sensitivity |
| GenC | rnafm | random_init | rnafm_r21 | 1475 / 2949 | -0.060 [-0.091, +0.023] | -0.020 [-0.060, +0.022] | -0.040 [-0.050, +0.010] | sensitivity |
| GenC | rnafm | lp_ft | rnafm | 741 / 3683 | +0.004 [-0.017, +0.019] | +0.020 [+0.010, +0.028] | -0.017 [-0.035, -0.001] | secondary |
| GenC | rnafm | lp_ft | rnafm_r17 | 738 / 3686 | +0.003 [-0.017, +0.019] | +0.020 [+0.011, +0.028] | -0.017 [-0.035, -0.002] | sensitivity |
| GenC | rnafm | lp_ft | rnafm_r18 | 741 / 3683 | +0.004 [-0.017, +0.019] | +0.020 [+0.010, +0.028] | -0.017 [-0.035, -0.001] | sensitivity |
| GenC | rnafm | lp_ft | rnafm_r16 | 721 / 3703 | +0.003 [-0.017, +0.018] | +0.020 [+0.010, +0.028] | -0.018 [-0.036, -0.002] | sensitivity |
| GenC | rnafm | lp_ft | rnafm_r21 | 1475 / 2949 | +0.012 [-0.011, +0.020] | +0.021 [+0.010, +0.029] | -0.009 [-0.028, +0.000] | sensitivity |
| GenC | structrfm | frozen_last | structrfm | 1551 / 2873 | -0.076 [-0.126, +0.043] | -0.022 [-0.083, +0.046] | -0.054 [-0.069, +0.008] | secondary |
| GenC | structrfm | frozen_mix | structrfm | 1551 / 2873 | -0.097 [-0.156, +0.034] | -0.039 [-0.110, +0.033] | -0.058 [-0.074, +0.013] | exploratory |
| GenC | structrfm | lora | structrfm | 1551 / 2873 | -0.051 [-0.092, +0.044] | -0.014 [-0.067, +0.042] | -0.037 [-0.050, +0.014] | exploratory |
| GenC | structrfm | random_init | structrfm | 1551 / 2873 | -0.057 [-0.082, -0.024] | -0.050 [-0.077, -0.017] | -0.007 [-0.024, +0.011] | exploratory |
| GenC | structrfm | lp_ft | structrfm | 1551 / 2873 | -0.008 [-0.018, +0.010] | +0.001 [-0.008, +0.013] | -0.009 [-0.019, +0.005] | secondary |
| GenC | rnaernie | frozen_last | rnaernie | 1451 / 2973 | -0.033 [-0.060, +0.043] | +0.002 [-0.030, +0.035] | -0.035 [-0.045, +0.014] | secondary |
| GenC | rnaernie | frozen_last | rnaernie_r16 | 556 / 3868 | +0.016 [-0.018, +0.045] | -0.014 [-0.045, +0.035] | +0.030 [-0.020, +0.062] | sensitivity |
| GenC | rnaernie | frozen_last | rnaernie_r17 | 574 / 3850 | +0.018 [-0.017, +0.046] | -0.014 [-0.045, +0.035] | +0.031 [-0.019, +0.063] | sensitivity |
| GenC | rnaernie | frozen_last | rnaernie_r18 | 606 / 3818 | +0.012 [-0.025, +0.044] | -0.013 [-0.044, +0.035] | +0.025 [-0.019, +0.049] | sensitivity |
| GenC | rnaernie | frozen_last | rnaernie_r21 | 1457 / 2967 | -0.033 [-0.060, +0.042] | +0.002 [-0.030, +0.035] | -0.035 [-0.045, +0.013] | sensitivity |
| GenC | rnaernie | frozen_mix | rnaernie | 1451 / 2973 | -0.025 [-0.048, +0.043] | +0.000 [-0.022, +0.025] | -0.025 [-0.036, +0.024] | exploratory |
| GenC | rnaernie | frozen_mix | rnaernie_r16 | 556 / 3868 | +0.019 [-0.013, +0.047] | -0.012 [-0.035, +0.026] | +0.031 [-0.009, +0.059] | sensitivity |
| GenC | rnaernie | frozen_mix | rnaernie_r17 | 574 / 3850 | +0.019 [-0.011, +0.047] | -0.012 [-0.035, +0.026] | +0.031 [-0.008, +0.059] | sensitivity |
| GenC | rnaernie | frozen_mix | rnaernie_r18 | 606 / 3818 | +0.014 [-0.020, +0.045] | -0.011 [-0.034, +0.026] | +0.025 [-0.008, +0.047] | sensitivity |
| GenC | rnaernie | frozen_mix | rnaernie_r21 | 1457 / 2967 | -0.025 [-0.048, +0.042] | +0.000 [-0.022, +0.025] | -0.025 [-0.036, +0.023] | sensitivity |
| GenC | rnaernie | lora | rnaernie | 1451 / 2973 | +0.040 [-0.005, +0.055] | +0.022 [+0.001, +0.038] | +0.018 [-0.014, +0.026] | exploratory |
| GenC | rnaernie | lora | rnaernie_r16 | 556 / 3868 | +0.011 [-0.009, +0.030] | +0.031 [+0.001, +0.046] | -0.019 [-0.038, +0.006] | sensitivity |
| GenC | rnaernie | lora | rnaernie_r17 | 574 / 3850 | +0.011 [-0.009, +0.030] | +0.031 [+0.001, +0.046] | -0.020 [-0.038, +0.006] | sensitivity |
| GenC | rnaernie | lora | rnaernie_r18 | 606 / 3818 | +0.015 [-0.007, +0.037] | +0.030 [+0.001, +0.046] | -0.015 [-0.029, +0.006] | sensitivity |
| GenC | rnaernie | lora | rnaernie_r21 | 1457 / 2967 | +0.040 [-0.005, +0.055] | +0.023 [+0.001, +0.038] | +0.018 [-0.014, +0.026] | sensitivity |
| GenC | rnaernie | random_init | rnaernie | 1451 / 2973 | -0.023 [-0.041, +0.005] | -0.006 [-0.027, +0.018] | -0.016 [-0.033, -0.002] | exploratory |
| GenC | rnaernie | random_init | rnaernie_r16 | 556 / 3868 | -0.015 [-0.054, +0.011] | -0.011 [-0.027, +0.018] | -0.004 [-0.036, +0.016] | sensitivity |
| GenC | rnaernie | random_init | rnaernie_r17 | 574 / 3850 | -0.015 [-0.054, +0.011] | -0.011 [-0.027, +0.017] | -0.004 [-0.036, +0.017] | sensitivity |
| GenC | rnaernie | random_init | rnaernie_r18 | 606 / 3818 | -0.014 [-0.050, +0.011] | -0.011 [-0.027, +0.017] | -0.003 [-0.034, +0.016] | sensitivity |
| GenC | rnaernie | random_init | rnaernie_r21 | 1457 / 2967 | -0.022 [-0.041, +0.005] | -0.006 [-0.027, +0.018] | -0.016 [-0.032, -0.002] | sensitivity |
| GenC | rnaernie | lp_ft | rnaernie | 1451 / 2973 | +0.007 [-0.020, +0.018] | +0.004 [-0.011, +0.017] | +0.002 [-0.015, +0.010] | secondary |
| GenC | rnaernie | lp_ft | rnaernie_r16 | 556 / 3868 | -0.003 [-0.024, +0.024] | +0.006 [-0.010, +0.016] | -0.010 [-0.025, +0.012] | sensitivity |
| GenC | rnaernie | lp_ft | rnaernie_r17 | 574 / 3850 | -0.003 [-0.023, +0.023] | +0.006 [-0.010, +0.016] | -0.009 [-0.025, +0.012] | sensitivity |
| GenC | rnaernie | lp_ft | rnaernie_r18 | 606 / 3818 | -0.003 [-0.023, +0.022] | +0.006 [-0.011, +0.016] | -0.010 [-0.025, +0.011] | sensitivity |
| GenC | rnaernie | lp_ft | rnaernie_r21 | 1457 / 2967 | +0.007 [-0.019, +0.018] | +0.004 [-0.011, +0.017] | +0.002 [-0.015, +0.010] | sensitivity |
| GenF | ernierna | frozen_last | ernierna | 836 / 961 | -0.012 [-0.069, +0.018] | -0.042 [-0.097, +0.027] | +0.030 [-0.019, +0.068] | secondary |
| GenF | ernierna | frozen_mix | ernierna | 836 / 961 | -0.004 [-0.031, +0.037] | +0.009 [-0.013, +0.038] | -0.013 [-0.038, +0.022] | exploratory |
| GenF | ernierna | lora | ernierna | 836 / 961 | -0.007 [-0.050, +0.049] | +0.047 [-0.007, +0.067] | -0.054 [-0.092, +0.008] | exploratory |
| GenF | ernierna | random_init | ernierna | 836 / 961 | -0.002 [-0.029, +0.028] | +0.033 [-0.017, +0.062] | -0.035 [-0.069, +0.004] | exploratory |
| GenF | ernierna | lp_ft | ernierna | 836 / 961 | +0.008 [-0.005, +0.033] | +0.006 [-0.005, +0.026] | +0.002 [-0.011, +0.018] | secondary |
| GenF | rinalmo-mega | frozen_last | rinalmo | 995 / 802 | +0.007 [-0.018, +0.039] | -0.028 [-0.064, +0.026] | +0.035 [-0.016, +0.071] | secondary |
| GenF | rinalmo-mega | frozen_mix | rinalmo | 995 / 802 | +0.008 [-0.028, +0.038] | -0.050 [-0.094, +0.026] | +0.058 [-0.002, +0.102] | exploratory |
| GenF | rinalmo-mega | lora | rinalmo | 995 / 802 | +0.026 [-0.001, +0.045] | +0.028 [+0.016, +0.043] | -0.002 [-0.033, +0.021] | exploratory |
| GenF | rinalmo-mega | random_init | rinalmo | 995 / 802 | +0.026 [-0.016, +0.062] | +0.035 [-0.023, +0.061] | -0.010 [-0.052, +0.043] | exploratory |
| GenF | rinalmo-mega | lp_ft | rinalmo | 995 / 802 | +0.017 [-0.010, +0.046] | +0.009 [-0.006, +0.040] | +0.008 [-0.019, +0.030] | secondary |
| GenF | rinalmo-micro | frozen_last | rinalmo | 995 / 802 | -0.029 [-0.111, +0.017] | -0.133 [-0.235, +0.033] | +0.104 [-0.024, +0.196] | secondary |
| GenF | rinalmo-micro | frozen_mix | rinalmo | 995 / 802 | -0.008 [-0.083, +0.045] | -0.122 [-0.212, +0.049] | +0.115 [-0.015, +0.208] | exploratory |
| GenF | rinalmo-micro | lora | rinalmo | 995 / 802 | +0.010 [-0.015, +0.028] | -0.021 [-0.043, +0.041] | +0.031 [-0.018, +0.051] | exploratory |
| GenF | rinalmo-micro | random_init | rinalmo | 995 / 802 | +0.015 [-0.024, +0.054] | -0.031 [-0.062, +0.029] | +0.046 [-0.007, +0.092] | exploratory |
| GenF | rinalmo-micro | lp_ft | rinalmo | 995 / 802 | +0.008 [-0.017, +0.023] | -0.026 [-0.053, +0.020] | +0.033 [-0.008, +0.062] | secondary |
| GenF | rnafm | frozen_last | rnafm | 311 / 1486 | +0.026 [-0.007, +0.057] | +0.007 [-0.020, +0.038] | +0.019 [-0.024, +0.062] | secondary |
| GenF | rnafm | frozen_last | rnafm_r17 | 311 / 1486 | +0.026 [-0.007, +0.057] | +0.007 [-0.020, +0.038] | +0.019 [-0.024, +0.062] | sensitivity |
| GenF | rnafm | frozen_last | rnafm_r18 | 311 / 1486 | +0.026 [-0.007, +0.057] | +0.007 [-0.020, +0.038] | +0.019 [-0.024, +0.062] | sensitivity |
| GenF | rnafm | frozen_last | rnafm_r16 | 314 / 1483 | +0.026 [-0.007, +0.057] | +0.007 [-0.020, +0.038] | +0.018 [-0.024, +0.062] | sensitivity |
| GenF | rnafm | frozen_last | rnafm_r21 | 851 / 946 | +0.019 [-0.003, +0.045] | +0.003 [-0.025, +0.037] | +0.015 [-0.016, +0.036] | sensitivity |
| GenF | rnafm | frozen_mix | rnafm | 311 / 1486 | +0.031 [+0.004, +0.056] | -0.008 [-0.062, +0.049] | +0.039 [-0.014, +0.094] | exploratory |
| GenF | rnafm | frozen_mix | rnafm_r17 | 311 / 1486 | +0.031 [+0.004, +0.056] | -0.008 [-0.062, +0.049] | +0.039 [-0.014, +0.094] | sensitivity |
| GenF | rnafm | frozen_mix | rnafm_r18 | 311 / 1486 | +0.031 [+0.004, +0.056] | -0.008 [-0.062, +0.049] | +0.039 [-0.014, +0.094] | sensitivity |
| GenF | rnafm | frozen_mix | rnafm_r16 | 314 / 1483 | +0.030 [+0.004, +0.056] | -0.008 [-0.062, +0.049] | +0.038 [-0.015, +0.093] | sensitivity |
| GenF | rnafm | frozen_mix | rnafm_r21 | 851 / 946 | +0.015 [-0.025, +0.054] | -0.016 [-0.074, +0.047] | +0.031 [-0.024, +0.063] | sensitivity |
| GenF | rnafm | lora | rnafm | 311 / 1486 | +0.036 [+0.009, +0.072] | +0.008 [-0.003, +0.033] | +0.028 [+0.006, +0.056] | exploratory |
| GenF | rnafm | lora | rnafm_r17 | 311 / 1486 | +0.036 [+0.009, +0.072] | +0.008 [-0.003, +0.033] | +0.028 [+0.006, +0.056] | sensitivity |
| GenF | rnafm | lora | rnafm_r18 | 311 / 1486 | +0.036 [+0.009, +0.072] | +0.008 [-0.003, +0.033] | +0.028 [+0.006, +0.056] | sensitivity |
| GenF | rnafm | lora | rnafm_r16 | 314 / 1483 | +0.035 [+0.009, +0.071] | +0.008 [-0.003, +0.034] | +0.028 [+0.005, +0.056] | sensitivity |
| GenF | rnafm | lora | rnafm_r21 | 851 / 946 | +0.014 [+0.001, +0.045] | +0.011 [-0.003, +0.054] | +0.003 [-0.028, +0.020] | sensitivity |
| GenF | rnafm | random_init | rnafm | 311 / 1486 | +0.031 [-0.009, +0.065] | -0.012 [-0.049, +0.031] | +0.043 [-0.008, +0.094] | exploratory |
| GenF | rnafm | random_init | rnafm_r17 | 311 / 1486 | +0.031 [-0.009, +0.065] | -0.012 [-0.049, +0.031] | +0.043 [-0.008, +0.094] | sensitivity |
| GenF | rnafm | random_init | rnafm_r18 | 311 / 1486 | +0.031 [-0.009, +0.065] | -0.012 [-0.049, +0.031] | +0.043 [-0.008, +0.094] | sensitivity |
| GenF | rnafm | random_init | rnafm_r16 | 314 / 1483 | +0.030 [-0.009, +0.065] | -0.012 [-0.049, +0.031] | +0.043 [-0.008, +0.093] | sensitivity |
| GenF | rnafm | random_init | rnafm_r21 | 851 / 946 | +0.005 [-0.025, +0.033] | -0.014 [-0.055, +0.054] | +0.019 [-0.037, +0.046] | sensitivity |
| GenF | rnafm | lp_ft | rnafm | 311 / 1486 | +0.015 [-0.008, +0.041] | -0.002 [-0.017, +0.021] | +0.016 [-0.006, +0.041] | secondary |
| GenF | rnafm | lp_ft | rnafm_r17 | 311 / 1486 | +0.015 [-0.008, +0.041] | -0.002 [-0.017, +0.021] | +0.016 [-0.006, +0.041] | sensitivity |
| GenF | rnafm | lp_ft | rnafm_r18 | 311 / 1486 | +0.015 [-0.008, +0.041] | -0.002 [-0.017, +0.021] | +0.016 [-0.006, +0.041] | sensitivity |
| GenF | rnafm | lp_ft | rnafm_r16 | 314 / 1483 | +0.015 [-0.008, +0.041] | -0.002 [-0.016, +0.021] | +0.016 [-0.006, +0.040] | sensitivity |
| GenF | rnafm | lp_ft | rnafm_r21 | 851 / 946 | +0.005 [-0.009, +0.022] | -0.002 [-0.020, +0.035] | +0.007 [-0.023, +0.018] | sensitivity |
| GenF | structrfm | frozen_last | structrfm | 990 / 807 | -0.019 [-0.057, +0.018] | -0.051 [-0.103, +0.016] | +0.032 [-0.039, +0.084] | secondary |
| GenF | structrfm | frozen_mix | structrfm | 990 / 807 | +0.026 [+0.013, +0.049] | +0.044 [+0.019, +0.068] | -0.019 [-0.040, +0.007] | exploratory |
| GenF | structrfm | lora | structrfm | 990 / 807 | +0.005 [-0.031, +0.033] | +0.031 [+0.003, +0.054] | -0.026 [-0.068, +0.012] | exploratory |
| GenF | structrfm | random_init | structrfm | 990 / 807 | +0.015 [-0.018, +0.038] | -0.008 [-0.045, +0.040] | +0.022 [-0.024, +0.051] | exploratory |
| GenF | structrfm | lp_ft | structrfm | 990 / 807 | -0.006 [-0.015, +0.006] | +0.003 [-0.038, +0.011] | -0.008 [-0.020, +0.030] | secondary |
| GenF | rnaernie | frozen_last | rnaernie | 835 / 962 | -0.020 [-0.048, +0.009] | -0.006 [-0.035, +0.021] | -0.014 [-0.039, +0.010] | secondary |
| GenF | rnaernie | frozen_last | rnaernie_r16 | 255 / 1542 | -0.031 [-0.071, +0.035] | -0.010 [-0.039, +0.011] | -0.022 [-0.064, +0.039] | sensitivity |
| GenF | rnaernie | frozen_last | rnaernie_r17 | 252 / 1545 | -0.032 [-0.073, +0.036] | -0.010 [-0.039, +0.011] | -0.022 [-0.066, +0.041] | sensitivity |
| GenF | rnaernie | frozen_last | rnaernie_r18 | 252 / 1545 | -0.032 [-0.073, +0.036] | -0.010 [-0.039, +0.011] | -0.022 [-0.066, +0.041] | sensitivity |
| GenF | rnaernie | frozen_last | rnaernie_r21 | 836 / 961 | -0.020 [-0.048, +0.009] | -0.006 [-0.035, +0.021] | -0.014 [-0.039, +0.010] | sensitivity |
| GenF | rnaernie | frozen_mix | rnaernie | 835 / 962 | -0.007 [-0.032, +0.024] | +0.009 [-0.006, +0.024] | -0.016 [-0.038, +0.015] | exploratory |
| GenF | rnaernie | frozen_mix | rnaernie_r16 | 255 / 1542 | -0.009 [-0.034, +0.044] | +0.004 [-0.027, +0.019] | -0.013 [-0.040, +0.037] | sensitivity |
| GenF | rnaernie | frozen_mix | rnaernie_r17 | 252 / 1545 | -0.009 [-0.035, +0.046] | +0.004 [-0.027, +0.019] | -0.013 [-0.042, +0.038] | sensitivity |
| GenF | rnaernie | frozen_mix | rnaernie_r18 | 252 / 1545 | -0.009 [-0.035, +0.046] | +0.004 [-0.027, +0.019] | -0.013 [-0.042, +0.038] | sensitivity |
| GenF | rnaernie | frozen_mix | rnaernie_r21 | 836 / 961 | -0.007 [-0.032, +0.024] | +0.009 [-0.006, +0.024] | -0.016 [-0.038, +0.015] | sensitivity |
| GenF | rnaernie | lora | rnaernie | 835 / 962 | +0.006 [-0.018, +0.032] | -0.018 [-0.057, +0.035] | +0.024 [-0.020, +0.049] | exploratory |
| GenF | rnaernie | lora | rnaernie_r16 | 255 / 1542 | +0.025 [-0.006, +0.058] | -0.012 [-0.048, +0.023] | +0.037 [-0.004, +0.082] | sensitivity |
| GenF | rnaernie | lora | rnaernie_r17 | 252 / 1545 | +0.026 [-0.006, +0.059] | -0.012 [-0.048, +0.023] | +0.038 [-0.004, +0.083] | sensitivity |
| GenF | rnaernie | lora | rnaernie_r18 | 252 / 1545 | +0.026 [-0.006, +0.059] | -0.012 [-0.048, +0.023] | +0.038 [-0.004, +0.083] | sensitivity |
| GenF | rnaernie | lora | rnaernie_r21 | 836 / 961 | +0.006 [-0.018, +0.032] | -0.018 [-0.057, +0.035] | +0.024 [-0.020, +0.049] | sensitivity |
| GenF | rnaernie | random_init | rnaernie | 835 / 962 | +0.006 [-0.029, +0.036] | +0.007 [-0.026, +0.032] | -0.001 [-0.024, +0.022] | exploratory |
| GenF | rnaernie | random_init | rnaernie_r16 | 255 / 1542 | -0.015 [-0.072, +0.036] | +0.011 [-0.019, +0.031] | -0.026 [-0.083, +0.024] | sensitivity |
| GenF | rnaernie | random_init | rnaernie_r17 | 252 / 1545 | -0.016 [-0.073, +0.037] | +0.011 [-0.019, +0.031] | -0.027 [-0.086, +0.025] | sensitivity |
| GenF | rnaernie | random_init | rnaernie_r18 | 252 / 1545 | -0.016 [-0.073, +0.037] | +0.011 [-0.019, +0.031] | -0.027 [-0.086, +0.025] | sensitivity |
| GenF | rnaernie | random_init | rnaernie_r21 | 836 / 961 | +0.006 [-0.029, +0.036] | +0.007 [-0.026, +0.032] | -0.001 [-0.024, +0.022] | sensitivity |
| GenF | rnaernie | lp_ft | rnaernie | 835 / 962 | +0.005 [-0.009, +0.015] | +0.019 [+0.008, +0.025] | -0.014 [-0.028, -0.002] | secondary |
| GenF | rnaernie | lp_ft | rnaernie_r16 | 255 / 1542 | -0.001 [-0.028, +0.013] | +0.015 [+0.002, +0.022] | -0.016 [-0.045, +0.003] | sensitivity |
| GenF | rnaernie | lp_ft | rnaernie_r17 | 252 / 1545 | -0.001 [-0.029, +0.013] | +0.015 [+0.002, +0.022] | -0.016 [-0.046, +0.003] | sensitivity |
| GenF | rnaernie | lp_ft | rnaernie_r18 | 252 / 1545 | -0.001 [-0.029, +0.013] | +0.015 [+0.002, +0.022] | -0.016 [-0.046, +0.003] | sensitivity |
| GenF | rnaernie | lp_ft | rnaernie_r21 | 836 / 961 | +0.005 [-0.009, +0.015] | +0.019 [+0.007, +0.025] | -0.014 [-0.027, -0.002] | sensitivity |

## Seed-mean F1 by stratum

| split | model | arm | corpus | exposed (n) | unexposed (n) | all |
|---|---|---|---|---|---|---|
| CHANRG Test | none | vienna | ernierna | 0.310 (6291) | 0.304 (6922) | 0.307 |
| CHANRG Test | none | vienna | rinalmo | 0.312 (7007) | 0.301 (6206) | 0.307 |
| CHANRG Test | none | vienna | rnafm | 0.309 (6224) | 0.305 (6989) | 0.307 |
| CHANRG Test | none | vienna | structrfm | 0.313 (6423) | 0.301 (6790) | 0.307 |
| CHANRG Test | none | vienna | rnaernie | 0.310 (6114) | 0.304 (7099) | 0.307 |
| CHANRG Test | none | onehot | ernierna | 0.507 (6291) | 0.512 (6922) | 0.509 |
| CHANRG Test | none | onehot | rinalmo | 0.507 (7007) | 0.512 (6206) | 0.509 |
| CHANRG Test | none | onehot | rnafm | 0.506 (6224) | 0.513 (6989) | 0.509 |
| CHANRG Test | none | onehot | structrfm | 0.506 (6423) | 0.512 (6790) | 0.509 |
| CHANRG Test | none | onehot | rnaernie | 0.507 (6114) | 0.512 (7099) | 0.509 |
| CHANRG Test | ernierna | frozen_last | ernierna | 0.654 (6291) | 0.645 (6922) | 0.649 |
| CHANRG Test | ernierna | frozen_mix | ernierna | 0.665 (6291) | 0.653 (6922) | 0.658 |
| CHANRG Test | ernierna | lora | ernierna | 0.716 (6291) | 0.702 (6922) | 0.709 |
| CHANRG Test | ernierna | full | ernierna | 0.731 (6291) | 0.722 (6922) | 0.726 |
| CHANRG Test | ernierna | random_init | ernierna | 0.571 (6291) | 0.577 (6922) | 0.574 |
| CHANRG Test | ernierna | lp_ft | ernierna | 0.733 (6291) | 0.724 (6922) | 0.728 |
| CHANRG Test | rinalmo-mega | frozen_last | rinalmo | 0.613 (7007) | 0.617 (6206) | 0.615 |
| CHANRG Test | rinalmo-mega | frozen_mix | rinalmo | 0.626 (7007) | 0.629 (6206) | 0.627 |
| CHANRG Test | rinalmo-mega | lora | rinalmo | 0.697 (7007) | 0.691 (6206) | 0.694 |
| CHANRG Test | rinalmo-mega | full | rinalmo | 0.717 (7007) | 0.708 (6206) | 0.712 |
| CHANRG Test | rinalmo-mega | random_init | rinalmo | 0.630 (7007) | 0.624 (6206) | 0.627 |
| CHANRG Test | rinalmo-mega | lp_ft | rinalmo | 0.718 (7007) | 0.709 (6206) | 0.714 |
| CHANRG Test | rinalmo-micro | frozen_last | rinalmo | 0.594 (7007) | 0.592 (6206) | 0.593 |
| CHANRG Test | rinalmo-micro | frozen_mix | rinalmo | 0.608 (7007) | 0.606 (6206) | 0.607 |
| CHANRG Test | rinalmo-micro | lora | rinalmo | 0.673 (7007) | 0.669 (6206) | 0.671 |
| CHANRG Test | rinalmo-micro | full | rinalmo | 0.702 (7007) | 0.696 (6206) | 0.699 |
| CHANRG Test | rinalmo-micro | random_init | rinalmo | 0.636 (7007) | 0.634 (6206) | 0.635 |
| CHANRG Test | rinalmo-micro | lp_ft | rinalmo | 0.705 (7007) | 0.698 (6206) | 0.702 |
| CHANRG Test | rnafm | frozen_last | rnafm | 0.598 (6224) | 0.592 (6989) | 0.595 |
| CHANRG Test | rnafm | frozen_last | rnafm_r17 | 0.598 (6200) | 0.592 (7013) | 0.595 |
| CHANRG Test | rnafm | frozen_last | rnafm_r18 | 0.598 (6224) | 0.592 (6989) | 0.595 |
| CHANRG Test | rnafm | frozen_last | rnafm_r16 | 0.598 (6026) | 0.592 (7187) | 0.595 |
| CHANRG Test | rnafm | frozen_last | rnafm_r21 | 0.597 (6387) | 0.593 (6826) | 0.595 |
| CHANRG Test | rnafm | frozen_mix | rnafm | 0.604 (6224) | 0.596 (6989) | 0.600 |
| CHANRG Test | rnafm | frozen_mix | rnafm_r17 | 0.605 (6200) | 0.596 (7013) | 0.600 |
| CHANRG Test | rnafm | frozen_mix | rnafm_r18 | 0.604 (6224) | 0.596 (6989) | 0.600 |
| CHANRG Test | rnafm | frozen_mix | rnafm_r16 | 0.604 (6026) | 0.596 (7187) | 0.600 |
| CHANRG Test | rnafm | frozen_mix | rnafm_r21 | 0.603 (6387) | 0.597 (6826) | 0.600 |
| CHANRG Test | rnafm | lora | rnafm | 0.666 (6224) | 0.662 (6989) | 0.664 |
| CHANRG Test | rnafm | lora | rnafm_r17 | 0.666 (6200) | 0.662 (7013) | 0.664 |
| CHANRG Test | rnafm | lora | rnafm_r18 | 0.666 (6224) | 0.662 (6989) | 0.664 |
| CHANRG Test | rnafm | lora | rnafm_r16 | 0.665 (6026) | 0.663 (7187) | 0.664 |
| CHANRG Test | rnafm | lora | rnafm_r21 | 0.665 (6387) | 0.663 (6826) | 0.664 |
| CHANRG Test | rnafm | full | rnafm | 0.689 (6224) | 0.685 (6989) | 0.687 |
| CHANRG Test | rnafm | full | rnafm_r17 | 0.689 (6200) | 0.684 (7013) | 0.687 |
| CHANRG Test | rnafm | full | rnafm_r18 | 0.689 (6224) | 0.685 (6989) | 0.687 |
| CHANRG Test | rnafm | full | rnafm_r16 | 0.689 (6026) | 0.685 (7187) | 0.687 |
| CHANRG Test | rnafm | full | rnafm_r21 | 0.688 (6387) | 0.685 (6826) | 0.687 |
| CHANRG Test | rnafm | random_init | rnafm | 0.552 (6224) | 0.560 (6989) | 0.556 |
| CHANRG Test | rnafm | random_init | rnafm_r17 | 0.552 (6200) | 0.560 (7013) | 0.556 |
| CHANRG Test | rnafm | random_init | rnafm_r18 | 0.552 (6224) | 0.560 (6989) | 0.556 |
| CHANRG Test | rnafm | random_init | rnafm_r16 | 0.551 (6026) | 0.561 (7187) | 0.556 |
| CHANRG Test | rnafm | random_init | rnafm_r21 | 0.552 (6387) | 0.561 (6826) | 0.556 |
| CHANRG Test | rnafm | lp_ft | rnafm | 0.693 (6224) | 0.687 (6989) | 0.690 |
| CHANRG Test | rnafm | lp_ft | rnafm_r17 | 0.693 (6200) | 0.687 (7013) | 0.690 |
| CHANRG Test | rnafm | lp_ft | rnafm_r18 | 0.693 (6224) | 0.687 (6989) | 0.690 |
| CHANRG Test | rnafm | lp_ft | rnafm_r16 | 0.693 (6026) | 0.687 (7187) | 0.690 |
| CHANRG Test | rnafm | lp_ft | rnafm_r21 | 0.692 (6387) | 0.688 (6826) | 0.690 |
| CHANRG Test | structrfm | frozen_last | structrfm | 0.604 (6423) | 0.602 (6790) | 0.603 |
| CHANRG Test | structrfm | frozen_mix | structrfm | 0.613 (6423) | 0.609 (6790) | 0.611 |
| CHANRG Test | structrfm | lora | structrfm | 0.663 (6423) | 0.660 (6790) | 0.661 |
| CHANRG Test | structrfm | full | structrfm | 0.684 (6423) | 0.681 (6790) | 0.683 |
| CHANRG Test | structrfm | random_init | structrfm | 0.576 (6423) | 0.581 (6790) | 0.578 |
| CHANRG Test | structrfm | lp_ft | structrfm | 0.690 (6423) | 0.689 (6790) | 0.689 |
| CHANRG Test | rnaernie | frozen_last | rnaernie | 0.534 (6114) | 0.535 (7099) | 0.534 |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r16 | 0.534 (5855) | 0.534 (7358) | 0.534 |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r17 | 0.535 (6018) | 0.534 (7195) | 0.534 |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r18 | 0.535 (6043) | 0.534 (7170) | 0.534 |
| CHANRG Test | rnaernie | frozen_last | rnaernie_r21 | 0.534 (6195) | 0.534 (7018) | 0.534 |
| CHANRG Test | rnaernie | frozen_mix | rnaernie | 0.557 (6114) | 0.556 (7099) | 0.556 |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r16 | 0.557 (5855) | 0.556 (7358) | 0.556 |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r17 | 0.558 (6018) | 0.555 (7195) | 0.556 |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r18 | 0.558 (6043) | 0.555 (7170) | 0.556 |
| CHANRG Test | rnaernie | frozen_mix | rnaernie_r21 | 0.558 (6195) | 0.555 (7018) | 0.556 |
| CHANRG Test | rnaernie | lora | rnaernie | 0.627 (6114) | 0.628 (7099) | 0.627 |
| CHANRG Test | rnaernie | lora | rnaernie_r16 | 0.627 (5855) | 0.628 (7358) | 0.627 |
| CHANRG Test | rnaernie | lora | rnaernie_r17 | 0.628 (6018) | 0.627 (7195) | 0.627 |
| CHANRG Test | rnaernie | lora | rnaernie_r18 | 0.628 (6043) | 0.627 (7170) | 0.627 |
| CHANRG Test | rnaernie | lora | rnaernie_r21 | 0.627 (6195) | 0.627 (7018) | 0.627 |
| CHANRG Test | rnaernie | full | rnaernie | 0.655 (6114) | 0.658 (7099) | 0.657 |
| CHANRG Test | rnaernie | full | rnaernie_r16 | 0.656 (5855) | 0.658 (7358) | 0.657 |
| CHANRG Test | rnaernie | full | rnaernie_r17 | 0.656 (6018) | 0.657 (7195) | 0.657 |
| CHANRG Test | rnaernie | full | rnaernie_r18 | 0.656 (6043) | 0.657 (7170) | 0.657 |
| CHANRG Test | rnaernie | full | rnaernie_r21 | 0.656 (6195) | 0.658 (7018) | 0.657 |
| CHANRG Test | rnaernie | random_init | rnaernie | 0.562 (6114) | 0.564 (7099) | 0.563 |
| CHANRG Test | rnaernie | random_init | rnaernie_r16 | 0.562 (5855) | 0.564 (7358) | 0.563 |
| CHANRG Test | rnaernie | random_init | rnaernie_r17 | 0.563 (6018) | 0.563 (7195) | 0.563 |
| CHANRG Test | rnaernie | random_init | rnaernie_r18 | 0.563 (6043) | 0.563 (7170) | 0.563 |
| CHANRG Test | rnaernie | random_init | rnaernie_r21 | 0.562 (6195) | 0.564 (7018) | 0.563 |
| CHANRG Test | rnaernie | lp_ft | rnaernie | 0.660 (6114) | 0.663 (7099) | 0.662 |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r16 | 0.661 (5855) | 0.662 (7358) | 0.662 |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r17 | 0.661 (6018) | 0.662 (7195) | 0.662 |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r18 | 0.661 (6043) | 0.662 (7170) | 0.662 |
| CHANRG Test | rnaernie | lp_ft | rnaernie_r21 | 0.660 (6195) | 0.663 (7018) | 0.662 |
| GenA | none | vienna | ernierna | 0.311 (4822) | 0.265 (7504) | 0.283 |
| GenA | none | vienna | rinalmo | 0.307 (6022) | 0.260 (6304) | 0.283 |
| GenA | none | vienna | rnafm | 0.305 (4658) | 0.269 (7668) | 0.283 |
| GenA | none | vienna | structrfm | 0.308 (5752) | 0.261 (6574) | 0.283 |
| GenA | none | vienna | rnaernie | 0.311 (4790) | 0.265 (7536) | 0.283 |
| GenA | none | onehot | ernierna | 0.231 (4822) | 0.219 (7504) | 0.224 |
| GenA | none | onehot | rinalmo | 0.237 (6022) | 0.211 (6304) | 0.224 |
| GenA | none | onehot | rnafm | 0.229 (4658) | 0.220 (7668) | 0.224 |
| GenA | none | onehot | structrfm | 0.236 (5752) | 0.212 (6574) | 0.224 |
| GenA | none | onehot | rnaernie | 0.231 (4790) | 0.219 (7536) | 0.224 |
| GenA | ernierna | frozen_last | ernierna | 0.360 (4822) | 0.383 (7504) | 0.374 |
| GenA | ernierna | frozen_mix | ernierna | 0.353 (4822) | 0.374 (7504) | 0.366 |
| GenA | ernierna | lora | ernierna | 0.373 (4822) | 0.379 (7504) | 0.376 |
| GenA | ernierna | full | ernierna | 0.252 (4822) | 0.214 (7504) | 0.229 |
| GenA | ernierna | random_init | ernierna | 0.189 (4822) | 0.172 (7504) | 0.179 |
| GenA | ernierna | lp_ft | ernierna | 0.261 (4822) | 0.222 (7504) | 0.238 |
| GenA | rinalmo-mega | frozen_last | rinalmo | 0.348 (6022) | 0.312 (6304) | 0.329 |
| GenA | rinalmo-mega | frozen_mix | rinalmo | 0.342 (6022) | 0.307 (6304) | 0.324 |
| GenA | rinalmo-mega | lora | rinalmo | 0.281 (6022) | 0.243 (6304) | 0.261 |
| GenA | rinalmo-mega | full | rinalmo | 0.266 (6022) | 0.231 (6304) | 0.248 |
| GenA | rinalmo-mega | random_init | rinalmo | 0.169 (6022) | 0.149 (6304) | 0.159 |
| GenA | rinalmo-mega | lp_ft | rinalmo | 0.300 (6022) | 0.265 (6304) | 0.282 |
| GenA | rinalmo-micro | frozen_last | rinalmo | 0.263 (6022) | 0.228 (6304) | 0.245 |
| GenA | rinalmo-micro | frozen_mix | rinalmo | 0.259 (6022) | 0.225 (6304) | 0.242 |
| GenA | rinalmo-micro | lora | rinalmo | 0.232 (6022) | 0.192 (6304) | 0.212 |
| GenA | rinalmo-micro | full | rinalmo | 0.195 (6022) | 0.164 (6304) | 0.179 |
| GenA | rinalmo-micro | random_init | rinalmo | 0.170 (6022) | 0.149 (6304) | 0.159 |
| GenA | rinalmo-micro | lp_ft | rinalmo | 0.212 (6022) | 0.179 (6304) | 0.195 |
| GenA | rnafm | frozen_last | rnafm | 0.272 (4658) | 0.238 (7668) | 0.251 |
| GenA | rnafm | frozen_last | rnafm_r17 | 0.272 (4648) | 0.238 (7678) | 0.251 |
| GenA | rnafm | frozen_last | rnafm_r18 | 0.272 (4658) | 0.238 (7668) | 0.251 |
| GenA | rnafm | frozen_last | rnafm_r16 | 0.274 (4588) | 0.237 (7738) | 0.251 |
| GenA | rnafm | frozen_last | rnafm_r21 | 0.273 (4827) | 0.237 (7499) | 0.251 |
| GenA | rnafm | frozen_mix | rnafm | 0.268 (4658) | 0.227 (7668) | 0.243 |
| GenA | rnafm | frozen_mix | rnafm_r17 | 0.269 (4648) | 0.227 (7678) | 0.243 |
| GenA | rnafm | frozen_mix | rnafm_r18 | 0.268 (4658) | 0.227 (7668) | 0.243 |
| GenA | rnafm | frozen_mix | rnafm_r16 | 0.270 (4588) | 0.227 (7738) | 0.243 |
| GenA | rnafm | frozen_mix | rnafm_r21 | 0.269 (4827) | 0.226 (7499) | 0.243 |
| GenA | rnafm | lora | rnafm | 0.218 (4658) | 0.199 (7668) | 0.206 |
| GenA | rnafm | lora | rnafm_r17 | 0.219 (4648) | 0.199 (7678) | 0.206 |
| GenA | rnafm | lora | rnafm_r18 | 0.218 (4658) | 0.199 (7668) | 0.206 |
| GenA | rnafm | lora | rnafm_r16 | 0.220 (4588) | 0.198 (7738) | 0.206 |
| GenA | rnafm | lora | rnafm_r21 | 0.219 (4827) | 0.198 (7499) | 0.206 |
| GenA | rnafm | full | rnafm | 0.214 (4658) | 0.188 (7668) | 0.197 |
| GenA | rnafm | full | rnafm_r17 | 0.214 (4648) | 0.187 (7678) | 0.197 |
| GenA | rnafm | full | rnafm_r18 | 0.214 (4658) | 0.188 (7668) | 0.197 |
| GenA | rnafm | full | rnafm_r16 | 0.215 (4588) | 0.187 (7738) | 0.197 |
| GenA | rnafm | full | rnafm_r21 | 0.213 (4827) | 0.188 (7499) | 0.197 |
| GenA | rnafm | random_init | rnafm | 0.202 (4658) | 0.187 (7668) | 0.193 |
| GenA | rnafm | random_init | rnafm_r17 | 0.203 (4648) | 0.187 (7678) | 0.193 |
| GenA | rnafm | random_init | rnafm_r18 | 0.202 (4658) | 0.187 (7668) | 0.193 |
| GenA | rnafm | random_init | rnafm_r16 | 0.204 (4588) | 0.186 (7738) | 0.193 |
| GenA | rnafm | random_init | rnafm_r21 | 0.203 (4827) | 0.186 (7499) | 0.193 |
| GenA | rnafm | lp_ft | rnafm | 0.221 (4658) | 0.197 (7668) | 0.206 |
| GenA | rnafm | lp_ft | rnafm_r17 | 0.221 (4648) | 0.197 (7678) | 0.206 |
| GenA | rnafm | lp_ft | rnafm_r18 | 0.221 (4658) | 0.197 (7668) | 0.206 |
| GenA | rnafm | lp_ft | rnafm_r16 | 0.222 (4588) | 0.197 (7738) | 0.206 |
| GenA | rnafm | lp_ft | rnafm_r21 | 0.220 (4827) | 0.197 (7499) | 0.206 |
| GenA | structrfm | frozen_last | structrfm | 0.314 (5752) | 0.275 (6574) | 0.294 |
| GenA | structrfm | frozen_mix | structrfm | 0.295 (5752) | 0.260 (6574) | 0.277 |
| GenA | structrfm | lora | structrfm | 0.305 (5752) | 0.263 (6574) | 0.283 |
| GenA | structrfm | full | structrfm | 0.226 (5752) | 0.191 (6574) | 0.207 |
| GenA | structrfm | random_init | structrfm | 0.184 (5752) | 0.161 (6574) | 0.171 |
| GenA | structrfm | lp_ft | structrfm | 0.239 (5752) | 0.202 (6574) | 0.219 |
| GenA | rnaernie | frozen_last | rnaernie | 0.221 (4790) | 0.206 (7536) | 0.212 |
| GenA | rnaernie | frozen_last | rnaernie_r16 | 0.221 (4574) | 0.207 (7752) | 0.212 |
| GenA | rnaernie | frozen_last | rnaernie_r17 | 0.220 (4631) | 0.207 (7695) | 0.212 |
| GenA | rnaernie | frozen_last | rnaernie_r18 | 0.220 (4641) | 0.207 (7685) | 0.212 |
| GenA | rnaernie | frozen_last | rnaernie_r21 | 0.222 (4809) | 0.206 (7517) | 0.212 |
| GenA | rnaernie | frozen_mix | rnaernie | 0.225 (4790) | 0.203 (7536) | 0.211 |
| GenA | rnaernie | frozen_mix | rnaernie_r16 | 0.225 (4574) | 0.203 (7752) | 0.211 |
| GenA | rnaernie | frozen_mix | rnaernie_r17 | 0.224 (4631) | 0.204 (7695) | 0.211 |
| GenA | rnaernie | frozen_mix | rnaernie_r18 | 0.224 (4641) | 0.204 (7685) | 0.211 |
| GenA | rnaernie | frozen_mix | rnaernie_r21 | 0.225 (4809) | 0.203 (7517) | 0.211 |
| GenA | rnaernie | lora | rnaernie | 0.216 (4790) | 0.187 (7536) | 0.198 |
| GenA | rnaernie | lora | rnaernie_r16 | 0.217 (4574) | 0.188 (7752) | 0.198 |
| GenA | rnaernie | lora | rnaernie_r17 | 0.216 (4631) | 0.188 (7695) | 0.198 |
| GenA | rnaernie | lora | rnaernie_r18 | 0.216 (4641) | 0.188 (7685) | 0.198 |
| GenA | rnaernie | lora | rnaernie_r21 | 0.216 (4809) | 0.187 (7517) | 0.198 |
| GenA | rnaernie | full | rnaernie | 0.201 (4790) | 0.169 (7536) | 0.182 |
| GenA | rnaernie | full | rnaernie_r16 | 0.203 (4574) | 0.169 (7752) | 0.182 |
| GenA | rnaernie | full | rnaernie_r17 | 0.202 (4631) | 0.169 (7695) | 0.182 |
| GenA | rnaernie | full | rnaernie_r18 | 0.202 (4641) | 0.169 (7685) | 0.182 |
| GenA | rnaernie | full | rnaernie_r21 | 0.201 (4809) | 0.169 (7517) | 0.182 |
| GenA | rnaernie | random_init | rnaernie | 0.205 (4790) | 0.188 (7536) | 0.195 |
| GenA | rnaernie | random_init | rnaernie_r16 | 0.204 (4574) | 0.189 (7752) | 0.195 |
| GenA | rnaernie | random_init | rnaernie_r17 | 0.203 (4631) | 0.190 (7695) | 0.195 |
| GenA | rnaernie | random_init | rnaernie_r18 | 0.203 (4641) | 0.190 (7685) | 0.195 |
| GenA | rnaernie | random_init | rnaernie_r21 | 0.205 (4809) | 0.188 (7517) | 0.195 |
| GenA | rnaernie | lp_ft | rnaernie | 0.211 (4790) | 0.183 (7536) | 0.194 |
| GenA | rnaernie | lp_ft | rnaernie_r16 | 0.212 (4574) | 0.183 (7752) | 0.194 |
| GenA | rnaernie | lp_ft | rnaernie_r17 | 0.211 (4631) | 0.183 (7695) | 0.194 |
| GenA | rnaernie | lp_ft | rnaernie_r18 | 0.211 (4641) | 0.183 (7685) | 0.194 |
| GenA | rnaernie | lp_ft | rnaernie_r21 | 0.211 (4809) | 0.182 (7517) | 0.194 |
| GenC | none | vienna | ernierna | 0.262 (1460) | 0.321 (2964) | 0.301 |
| GenC | none | vienna | rinalmo | 0.312 (2415) | 0.289 (2009) | 0.301 |
| GenC | none | vienna | rnafm | 0.388 (741) | 0.284 (3683) | 0.301 |
| GenC | none | vienna | structrfm | 0.272 (1551) | 0.317 (2873) | 0.301 |
| GenC | none | vienna | rnaernie | 0.261 (1451) | 0.321 (2973) | 0.301 |
| GenC | none | onehot | ernierna | 0.195 (1460) | 0.235 (2964) | 0.221 |
| GenC | none | onehot | rinalmo | 0.228 (2415) | 0.214 (2009) | 0.221 |
| GenC | none | onehot | rnafm | 0.289 (741) | 0.208 (3683) | 0.221 |
| GenC | none | onehot | structrfm | 0.204 (1551) | 0.231 (2873) | 0.221 |
| GenC | none | onehot | rnaernie | 0.194 (1451) | 0.235 (2973) | 0.221 |
| GenC | ernierna | frozen_last | ernierna | 0.292 (1460) | 0.380 (2964) | 0.351 |
| GenC | ernierna | frozen_mix | ernierna | 0.315 (1460) | 0.386 (2964) | 0.362 |
| GenC | ernierna | lora | ernierna | 0.335 (1460) | 0.375 (2964) | 0.362 |
| GenC | ernierna | full | ernierna | 0.301 (1460) | 0.273 (2964) | 0.283 |
| GenC | ernierna | random_init | ernierna | 0.216 (1460) | 0.207 (2964) | 0.210 |
| GenC | ernierna | lp_ft | ernierna | 0.314 (1460) | 0.280 (2964) | 0.291 |
| GenC | rinalmo-mega | frozen_last | rinalmo | 0.259 (2415) | 0.257 (2009) | 0.258 |
| GenC | rinalmo-mega | frozen_mix | rinalmo | 0.258 (2415) | 0.258 (2009) | 0.258 |
| GenC | rinalmo-mega | lora | rinalmo | 0.280 (2415) | 0.277 (2009) | 0.279 |
| GenC | rinalmo-mega | full | rinalmo | 0.238 (2415) | 0.242 (2009) | 0.240 |
| GenC | rinalmo-mega | random_init | rinalmo | 0.211 (2415) | 0.217 (2009) | 0.214 |
| GenC | rinalmo-mega | lp_ft | rinalmo | 0.238 (2415) | 0.235 (2009) | 0.236 |
| GenC | rinalmo-micro | frozen_last | rinalmo | 0.254 (2415) | 0.249 (2009) | 0.252 |
| GenC | rinalmo-micro | frozen_mix | rinalmo | 0.269 (2415) | 0.257 (2009) | 0.264 |
| GenC | rinalmo-micro | lora | rinalmo | 0.285 (2415) | 0.282 (2009) | 0.283 |
| GenC | rinalmo-micro | full | rinalmo | 0.236 (2415) | 0.238 (2009) | 0.237 |
| GenC | rinalmo-micro | random_init | rinalmo | 0.211 (2415) | 0.210 (2009) | 0.211 |
| GenC | rinalmo-micro | lp_ft | rinalmo | 0.252 (2415) | 0.249 (2009) | 0.250 |
| GenC | rnafm | frozen_last | rnafm | 0.321 (741) | 0.270 (3683) | 0.279 |
| GenC | rnafm | frozen_last | rnafm_r17 | 0.321 (738) | 0.270 (3686) | 0.279 |
| GenC | rnafm | frozen_last | rnafm_r18 | 0.321 (741) | 0.270 (3683) | 0.279 |
| GenC | rnafm | frozen_last | rnafm_r16 | 0.323 (721) | 0.270 (3703) | 0.279 |
| GenC | rnafm | frozen_last | rnafm_r21 | 0.278 (1475) | 0.279 (2949) | 0.279 |
| GenC | rnafm | frozen_mix | rnafm | 0.317 (741) | 0.280 (3683) | 0.286 |
| GenC | rnafm | frozen_mix | rnafm_r17 | 0.317 (738) | 0.280 (3686) | 0.286 |
| GenC | rnafm | frozen_mix | rnafm_r18 | 0.317 (741) | 0.280 (3683) | 0.286 |
| GenC | rnafm | frozen_mix | rnafm_r16 | 0.318 (721) | 0.280 (3703) | 0.286 |
| GenC | rnafm | frozen_mix | rnafm_r21 | 0.294 (1475) | 0.282 (2949) | 0.286 |
| GenC | rnafm | lora | rnafm | 0.331 (741) | 0.295 (3683) | 0.301 |
| GenC | rnafm | lora | rnafm_r17 | 0.332 (738) | 0.295 (3686) | 0.301 |
| GenC | rnafm | lora | rnafm_r18 | 0.331 (741) | 0.295 (3683) | 0.301 |
| GenC | rnafm | lora | rnafm_r16 | 0.334 (721) | 0.295 (3703) | 0.301 |
| GenC | rnafm | lora | rnafm_r21 | 0.332 (1475) | 0.286 (2949) | 0.301 |
| GenC | rnafm | full | rnafm | 0.279 (741) | 0.250 (3683) | 0.255 |
| GenC | rnafm | full | rnafm_r17 | 0.280 (738) | 0.250 (3686) | 0.255 |
| GenC | rnafm | full | rnafm_r18 | 0.279 (741) | 0.250 (3683) | 0.255 |
| GenC | rnafm | full | rnafm_r16 | 0.281 (721) | 0.250 (3703) | 0.255 |
| GenC | rnafm | full | rnafm_r21 | 0.281 (1475) | 0.242 (2949) | 0.255 |
| GenC | rnafm | random_init | rnafm | 0.257 (741) | 0.214 (3683) | 0.222 |
| GenC | rnafm | random_init | rnafm_r17 | 0.257 (738) | 0.214 (3686) | 0.222 |
| GenC | rnafm | random_init | rnafm_r18 | 0.257 (741) | 0.214 (3683) | 0.222 |
| GenC | rnafm | random_init | rnafm_r16 | 0.258 (721) | 0.214 (3703) | 0.222 |
| GenC | rnafm | random_init | rnafm_r21 | 0.221 (1475) | 0.222 (2949) | 0.222 |
| GenC | rnafm | lp_ft | rnafm | 0.283 (741) | 0.270 (3683) | 0.272 |
| GenC | rnafm | lp_ft | rnafm_r17 | 0.283 (738) | 0.270 (3686) | 0.272 |
| GenC | rnafm | lp_ft | rnafm_r18 | 0.283 (741) | 0.270 (3683) | 0.272 |
| GenC | rnafm | lp_ft | rnafm_r16 | 0.284 (721) | 0.270 (3703) | 0.272 |
| GenC | rnafm | lp_ft | rnafm_r21 | 0.292 (1475) | 0.262 (2949) | 0.272 |
| GenC | structrfm | frozen_last | structrfm | 0.202 (1551) | 0.230 (2873) | 0.220 |
| GenC | structrfm | frozen_mix | structrfm | 0.182 (1551) | 0.213 (2873) | 0.202 |
| GenC | structrfm | lora | structrfm | 0.228 (1551) | 0.238 (2873) | 0.234 |
| GenC | structrfm | full | structrfm | 0.278 (1551) | 0.252 (2873) | 0.261 |
| GenC | structrfm | random_init | structrfm | 0.221 (1551) | 0.202 (2873) | 0.209 |
| GenC | structrfm | lp_ft | structrfm | 0.270 (1551) | 0.254 (2873) | 0.259 |
| GenC | rnaernie | frozen_last | rnaernie | 0.227 (1451) | 0.242 (2973) | 0.237 |
| GenC | rnaernie | frozen_last | rnaernie_r16 | 0.316 (556) | 0.226 (3868) | 0.237 |
| GenC | rnaernie | frozen_last | rnaernie_r17 | 0.315 (574) | 0.225 (3850) | 0.237 |
| GenC | rnaernie | frozen_last | rnaernie_r18 | 0.307 (606) | 0.226 (3818) | 0.237 |
| GenC | rnaernie | frozen_last | rnaernie_r21 | 0.228 (1457) | 0.241 (2967) | 0.237 |
| GenC | rnaernie | frozen_mix | rnaernie | 0.236 (1451) | 0.241 (2973) | 0.239 |
| GenC | rnaernie | frozen_mix | rnaernie_r16 | 0.319 (556) | 0.228 (3868) | 0.239 |
| GenC | rnaernie | frozen_mix | rnaernie_r17 | 0.317 (574) | 0.227 (3850) | 0.239 |
| GenC | rnaernie | frozen_mix | rnaernie_r18 | 0.310 (606) | 0.228 (3818) | 0.239 |
| GenC | rnaernie | frozen_mix | rnaernie_r21 | 0.237 (1457) | 0.240 (2967) | 0.239 |
| GenC | rnaernie | lora | rnaernie | 0.301 (1451) | 0.263 (2973) | 0.275 |
| GenC | rnaernie | lora | rnaernie_r16 | 0.311 (556) | 0.270 (3868) | 0.275 |
| GenC | rnaernie | lora | rnaernie_r17 | 0.309 (574) | 0.270 (3850) | 0.275 |
| GenC | rnaernie | lora | rnaernie_r18 | 0.311 (606) | 0.269 (3818) | 0.275 |
| GenC | rnaernie | lora | rnaernie_r21 | 0.302 (1457) | 0.262 (2967) | 0.275 |
| GenC | rnaernie | full | rnaernie | 0.261 (1451) | 0.240 (2973) | 0.247 |
| GenC | rnaernie | full | rnaernie_r16 | 0.300 (556) | 0.239 (3868) | 0.247 |
| GenC | rnaernie | full | rnaernie_r17 | 0.298 (574) | 0.239 (3850) | 0.247 |
| GenC | rnaernie | full | rnaernie_r18 | 0.296 (606) | 0.239 (3818) | 0.247 |
| GenC | rnaernie | full | rnaernie_r21 | 0.262 (1457) | 0.240 (2967) | 0.247 |
| GenC | rnaernie | random_init | rnaernie | 0.238 (1451) | 0.234 (2973) | 0.235 |
| GenC | rnaernie | random_init | rnaernie_r16 | 0.285 (556) | 0.228 (3868) | 0.235 |
| GenC | rnaernie | random_init | rnaernie_r17 | 0.283 (574) | 0.228 (3850) | 0.235 |
| GenC | rnaernie | random_init | rnaernie_r18 | 0.282 (606) | 0.228 (3818) | 0.235 |
| GenC | rnaernie | random_init | rnaernie_r21 | 0.239 (1457) | 0.233 (2967) | 0.235 |
| GenC | rnaernie | lp_ft | rnaernie | 0.267 (1451) | 0.244 (2973) | 0.252 |
| GenC | rnaernie | lp_ft | rnaernie_r16 | 0.297 (556) | 0.245 (3868) | 0.252 |
| GenC | rnaernie | lp_ft | rnaernie_r17 | 0.295 (574) | 0.245 (3850) | 0.252 |
| GenC | rnaernie | lp_ft | rnaernie_r18 | 0.292 (606) | 0.245 (3818) | 0.252 |
| GenC | rnaernie | lp_ft | rnaernie_r21 | 0.268 (1457) | 0.244 (2967) | 0.252 |
| GenF | none | vienna | ernierna | 0.358 (836) | 0.221 (961) | 0.285 |
| GenF | none | vienna | rinalmo | 0.368 (995) | 0.181 (802) | 0.285 |
| GenF | none | vienna | rnafm | 0.419 (311) | 0.256 (1486) | 0.285 |
| GenF | none | vienna | structrfm | 0.374 (990) | 0.175 (807) | 0.285 |
| GenF | none | vienna | rnaernie | 0.358 (835) | 0.221 (962) | 0.285 |
| GenF | none | onehot | ernierna | 0.329 (836) | 0.175 (961) | 0.247 |
| GenF | none | onehot | rinalmo | 0.331 (995) | 0.142 (802) | 0.247 |
| GenF | none | onehot | rnafm | 0.347 (311) | 0.226 (1486) | 0.247 |
| GenF | none | onehot | structrfm | 0.336 (990) | 0.137 (807) | 0.247 |
| GenF | none | onehot | rnaernie | 0.329 (835) | 0.175 (962) | 0.247 |
| GenF | ernierna | frozen_last | ernierna | 0.327 (836) | 0.151 (961) | 0.233 |
| GenF | ernierna | frozen_mix | ernierna | 0.335 (836) | 0.202 (961) | 0.264 |
| GenF | ernierna | lora | ernierna | 0.332 (836) | 0.240 (961) | 0.283 |
| GenF | ernierna | full | ernierna | 0.339 (836) | 0.193 (961) | 0.261 |
| GenF | ernierna | random_init | ernierna | 0.337 (836) | 0.226 (961) | 0.278 |
| GenF | ernierna | lp_ft | ernierna | 0.347 (836) | 0.199 (961) | 0.268 |
| GenF | rinalmo-mega | frozen_last | rinalmo | 0.323 (995) | 0.107 (802) | 0.227 |
| GenF | rinalmo-mega | frozen_mix | rinalmo | 0.324 (995) | 0.085 (802) | 0.217 |
| GenF | rinalmo-mega | lora | rinalmo | 0.343 (995) | 0.163 (802) | 0.263 |
| GenF | rinalmo-mega | full | rinalmo | 0.317 (995) | 0.135 (802) | 0.236 |
| GenF | rinalmo-mega | random_init | rinalmo | 0.342 (995) | 0.170 (802) | 0.265 |
| GenF | rinalmo-mega | lp_ft | rinalmo | 0.334 (995) | 0.144 (802) | 0.249 |
| GenF | rinalmo-micro | frozen_last | rinalmo | 0.310 (995) | 0.087 (802) | 0.211 |
| GenF | rinalmo-micro | frozen_mix | rinalmo | 0.332 (995) | 0.098 (802) | 0.228 |
| GenF | rinalmo-micro | lora | rinalmo | 0.349 (995) | 0.199 (802) | 0.282 |
| GenF | rinalmo-micro | full | rinalmo | 0.339 (995) | 0.221 (802) | 0.286 |
| GenF | rinalmo-micro | random_init | rinalmo | 0.354 (995) | 0.190 (802) | 0.281 |
| GenF | rinalmo-micro | lp_ft | rinalmo | 0.347 (995) | 0.195 (802) | 0.279 |
| GenF | rnafm | frozen_last | rnafm | 0.368 (311) | 0.271 (1486) | 0.287 |
| GenF | rnafm | frozen_last | rnafm_r17 | 0.368 (311) | 0.271 (1486) | 0.287 |
| GenF | rnafm | frozen_last | rnafm_r18 | 0.368 (311) | 0.271 (1486) | 0.287 |
| GenF | rnafm | frozen_last | rnafm_r16 | 0.367 (314) | 0.271 (1483) | 0.287 |
| GenF | rnafm | frozen_last | rnafm_r21 | 0.352 (851) | 0.230 (946) | 0.287 |
| GenF | rnafm | frozen_mix | rnafm | 0.372 (311) | 0.256 (1486) | 0.276 |
| GenF | rnafm | frozen_mix | rnafm_r17 | 0.372 (311) | 0.256 (1486) | 0.276 |
| GenF | rnafm | frozen_mix | rnafm_r18 | 0.372 (311) | 0.256 (1486) | 0.276 |
| GenF | rnafm | frozen_mix | rnafm_r16 | 0.371 (314) | 0.256 (1483) | 0.276 |
| GenF | rnafm | frozen_mix | rnafm_r21 | 0.348 (851) | 0.211 (946) | 0.276 |
| GenF | rnafm | lora | rnafm | 0.378 (311) | 0.271 (1486) | 0.290 |
| GenF | rnafm | lora | rnafm_r17 | 0.378 (311) | 0.271 (1486) | 0.290 |
| GenF | rnafm | lora | rnafm_r18 | 0.378 (311) | 0.271 (1486) | 0.290 |
| GenF | rnafm | lora | rnafm_r16 | 0.376 (314) | 0.271 (1483) | 0.290 |
| GenF | rnafm | lora | rnafm_r21 | 0.347 (851) | 0.238 (946) | 0.290 |
| GenF | rnafm | full | rnafm | 0.342 (311) | 0.264 (1486) | 0.277 |
| GenF | rnafm | full | rnafm_r17 | 0.342 (311) | 0.264 (1486) | 0.277 |
| GenF | rnafm | full | rnafm_r18 | 0.342 (311) | 0.264 (1486) | 0.277 |
| GenF | rnafm | full | rnafm_r16 | 0.341 (314) | 0.264 (1483) | 0.277 |
| GenF | rnafm | full | rnafm_r21 | 0.333 (851) | 0.227 (946) | 0.277 |
| GenF | rnafm | random_init | rnafm | 0.373 (311) | 0.251 (1486) | 0.272 |
| GenF | rnafm | random_init | rnafm_r17 | 0.373 (311) | 0.251 (1486) | 0.272 |
| GenF | rnafm | random_init | rnafm_r18 | 0.373 (311) | 0.251 (1486) | 0.272 |
| GenF | rnafm | random_init | rnafm_r16 | 0.372 (314) | 0.251 (1483) | 0.272 |
| GenF | rnafm | random_init | rnafm_r21 | 0.339 (851) | 0.213 (946) | 0.272 |
| GenF | rnafm | lp_ft | rnafm | 0.357 (311) | 0.262 (1486) | 0.278 |
| GenF | rnafm | lp_ft | rnafm_r17 | 0.357 (311) | 0.262 (1486) | 0.278 |
| GenF | rnafm | lp_ft | rnafm_r18 | 0.357 (311) | 0.262 (1486) | 0.278 |
| GenF | rnafm | lp_ft | rnafm_r16 | 0.356 (314) | 0.262 (1483) | 0.278 |
| GenF | rnafm | lp_ft | rnafm_r21 | 0.338 (851) | 0.225 (946) | 0.278 |
| GenF | structrfm | frozen_last | structrfm | 0.315 (990) | 0.125 (807) | 0.229 |
| GenF | structrfm | frozen_mix | structrfm | 0.359 (990) | 0.220 (807) | 0.297 |
| GenF | structrfm | lora | structrfm | 0.338 (990) | 0.206 (807) | 0.279 |
| GenF | structrfm | full | structrfm | 0.334 (990) | 0.176 (807) | 0.263 |
| GenF | structrfm | random_init | structrfm | 0.348 (990) | 0.168 (807) | 0.267 |
| GenF | structrfm | lp_ft | structrfm | 0.328 (990) | 0.178 (807) | 0.261 |
| GenF | rnaernie | frozen_last | rnaernie | 0.321 (835) | 0.210 (962) | 0.262 |
| GenF | rnaernie | frozen_last | rnaernie_r16 | 0.405 (255) | 0.238 (1542) | 0.262 |
| GenF | rnaernie | frozen_last | rnaernie_r17 | 0.407 (252) | 0.238 (1545) | 0.262 |
| GenF | rnaernie | frozen_last | rnaernie_r18 | 0.407 (252) | 0.238 (1545) | 0.262 |
| GenF | rnaernie | frozen_last | rnaernie_r21 | 0.321 (836) | 0.210 (961) | 0.262 |
| GenF | rnaernie | frozen_mix | rnaernie | 0.334 (835) | 0.225 (962) | 0.276 |
| GenF | rnaernie | frozen_mix | rnaernie_r16 | 0.427 (255) | 0.251 (1542) | 0.276 |
| GenF | rnaernie | frozen_mix | rnaernie_r17 | 0.429 (252) | 0.251 (1545) | 0.276 |
| GenF | rnaernie | frozen_mix | rnaernie_r18 | 0.429 (252) | 0.251 (1545) | 0.276 |
| GenF | rnaernie | frozen_mix | rnaernie_r21 | 0.335 (836) | 0.225 (961) | 0.276 |
| GenF | rnaernie | lora | rnaernie | 0.347 (835) | 0.198 (962) | 0.267 |
| GenF | rnaernie | lora | rnaernie_r16 | 0.461 (255) | 0.235 (1542) | 0.267 |
| GenF | rnaernie | lora | rnaernie_r17 | 0.464 (252) | 0.235 (1545) | 0.267 |
| GenF | rnaernie | lora | rnaernie_r18 | 0.464 (252) | 0.235 (1545) | 0.267 |
| GenF | rnaernie | lora | rnaernie_r21 | 0.347 (836) | 0.198 (961) | 0.267 |
| GenF | rnaernie | full | rnaernie | 0.341 (835) | 0.216 (962) | 0.274 |
| GenF | rnaernie | full | rnaernie_r16 | 0.436 (255) | 0.247 (1542) | 0.274 |
| GenF | rnaernie | full | rnaernie_r17 | 0.438 (252) | 0.247 (1545) | 0.274 |
| GenF | rnaernie | full | rnaernie_r18 | 0.438 (252) | 0.247 (1545) | 0.274 |
| GenF | rnaernie | full | rnaernie_r21 | 0.341 (836) | 0.216 (961) | 0.274 |
| GenF | rnaernie | random_init | rnaernie | 0.348 (835) | 0.223 (962) | 0.281 |
| GenF | rnaernie | random_init | rnaernie_r16 | 0.420 (255) | 0.258 (1542) | 0.281 |
| GenF | rnaernie | random_init | rnaernie_r17 | 0.422 (252) | 0.258 (1545) | 0.281 |
| GenF | rnaernie | random_init | rnaernie_r18 | 0.422 (252) | 0.258 (1545) | 0.281 |
| GenF | rnaernie | random_init | rnaernie_r21 | 0.348 (836) | 0.223 (961) | 0.281 |
| GenF | rnaernie | lp_ft | rnaernie | 0.346 (835) | 0.235 (962) | 0.287 |
| GenF | rnaernie | lp_ft | rnaernie_r16 | 0.435 (255) | 0.262 (1542) | 0.287 |
| GenF | rnaernie | lp_ft | rnaernie_r17 | 0.437 (252) | 0.262 (1545) | 0.287 |
| GenF | rnaernie | lp_ft | rnaernie_r18 | 0.437 (252) | 0.262 (1545) | 0.287 |
| GenF | rnaernie | lp_ft | rnaernie_r21 | 0.347 (836) | 0.235 (961) | 0.287 |

Corpus basis: `rnaernie` inferred RNAcentral release (not stated by the authors); `rnaernie_r16` inferred RNAcentral release (not stated by the authors); `rnaernie_r17` inferred RNAcentral release (not stated by the authors); `rnaernie_r18` inferred RNAcentral release (not stated by the authors); `rnaernie_r21` inferred RNAcentral release (not stated by the authors); `rnafm` inferred RNAcentral release (not stated by the authors); `rnafm_r16` inferred RNAcentral release (not stated by the authors); `rnafm_r17` inferred RNAcentral release (not stated by the authors); `rnafm_r18` inferred RNAcentral release (not stated by the authors); `rnafm_r21` inferred RNAcentral release (not stated by the authors); `structrfm` exact corpus (the authors' published pretraining file).
