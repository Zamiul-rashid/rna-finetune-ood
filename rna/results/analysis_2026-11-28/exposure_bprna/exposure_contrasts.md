# E5 stratified analysis (bprna)

Secondary, descriptive analysis (pre-registered 2026-11-21, README section 9; no Holm). Exposed = exact/contained or >= 95% identity over >= 80% of the test sequence, against the model's own corpus (models without pretraining: both corpora, as controls). F1 = seed mean at the val-selected LR (diverged-run rule applied). Interval: 95% bootstrap (sequences).

## Contrasts with `full` within each stratum

| split | model | arm | corpus | n exp / unexp | arm - full, exposed | arm - full, unexposed | interaction (exp - unexp) | role |
|---|---|---|---|---|---|---|---|---|
| TS0 | ernierna | frozen_last | ernierna | 1166 / 139 | -0.078 [-0.086, -0.070] | -0.149 [-0.186, -0.113] | +0.071 [+0.034, +0.109] | secondary |
| TS0 | ernierna | frozen_mix | ernierna | 1166 / 139 | -0.065 [-0.072, -0.058] | -0.133 [-0.166, -0.099] | +0.067 [+0.033, +0.102] | exploratory |
| TS0 | ernierna | lora | ernierna | 1166 / 139 | -0.017 [-0.022, -0.012] | -0.053 [-0.078, -0.029] | +0.036 [+0.011, +0.062] | exploratory |
| TS0 | ernierna | random_init | ernierna | 1166 / 139 | -0.143 [-0.153, -0.134] | -0.115 [-0.142, -0.086] | -0.028 [-0.059, +0.001] | exploratory |
| TS0 | ernierna | lp_ft | ernierna | 1166 / 139 | +0.006 [+0.002, +0.009] | +0.007 [-0.007, +0.022] | -0.002 [-0.018, +0.013] | secondary |
| TS0 | rinalmo-mega | frozen_last | rinalmo | 1297 / 8 | -0.107 [-0.116, -0.098] | -0.112 [-0.291, +0.037] | +0.005 [-0.144, +0.184] | secondary |
| TS0 | rinalmo-mega | frozen_mix | rinalmo | 1297 / 8 | -0.101 [-0.110, -0.092] | -0.109 [-0.256, +0.013] | +0.008 [-0.113, +0.156] | exploratory |
| TS0 | rinalmo-mega | lora | rinalmo | 1297 / 8 | -0.023 [-0.029, -0.018] | -0.003 [-0.096, +0.078] | -0.020 [-0.102, +0.073] | exploratory |
| TS0 | rinalmo-mega | random_init | rinalmo | 1297 / 8 | -0.098 [-0.106, -0.090] | -0.159 [-0.269, -0.062] | +0.061 [-0.036, +0.170] | exploratory |
| TS0 | rinalmo-mega | lp_ft | rinalmo | 1297 / 8 | +0.006 [+0.002, +0.010] | +0.010 [-0.065, +0.087] | -0.004 [-0.082, +0.071] | secondary |
| TS0 | rinalmo-mega | lora_r4 | rinalmo | 1297 / 8 | -0.043 [-0.050, -0.037] | -0.049 [-0.181, +0.063] | +0.005 [-0.107, +0.137] | exploratory |
| TS0 | rinalmo-mega | lora_r64 | rinalmo | 1297 / 8 | -0.024 [-0.030, -0.018] | -0.033 [-0.199, +0.094] | +0.009 [-0.118, +0.174] | exploratory |
| TS0 | rinalmo-micro | frozen_last | rinalmo | 1297 / 8 | -0.117 [-0.127, -0.108] | -0.225 [-0.421, -0.070] | +0.108 [-0.048, +0.303] | secondary |
| TS0 | rinalmo-micro | frozen_mix | rinalmo | 1297 / 8 | -0.102 [-0.111, -0.093] | -0.223 [-0.418, -0.072] | +0.121 [-0.030, +0.316] | exploratory |
| TS0 | rinalmo-micro | lora | rinalmo | 1297 / 8 | -0.031 [-0.037, -0.025] | -0.055 [-0.139, +0.015] | +0.024 [-0.046, +0.108] | exploratory |
| TS0 | rinalmo-micro | random_init | rinalmo | 1297 / 8 | -0.049 [-0.057, -0.042] | -0.148 [-0.273, -0.058] | +0.099 [+0.008, +0.223] | exploratory |
| TS0 | rinalmo-micro | lp_ft | rinalmo | 1297 / 8 | +0.009 [+0.004, +0.013] | +0.017 [-0.003, +0.037] | -0.008 [-0.029, +0.012] | secondary |
| TS0 | rnafm | frozen_last | rnafm | 1168 / 137 | -0.079 [-0.088, -0.070] | -0.164 [-0.197, -0.131] | +0.085 [+0.052, +0.119] | secondary |
| TS0 | rnafm | frozen_last | rnafm_r17 | 1168 / 137 | -0.079 [-0.088, -0.070] | -0.164 [-0.197, -0.131] | +0.085 [+0.052, +0.119] | sensitivity |
| TS0 | rnafm | frozen_last | rnafm_r18 | 1168 / 137 | -0.079 [-0.088, -0.070] | -0.164 [-0.197, -0.131] | +0.085 [+0.052, +0.119] | sensitivity |
| TS0 | rnafm | frozen_last | rnafm_r16 | 1168 / 137 | -0.079 [-0.088, -0.070] | -0.164 [-0.197, -0.131] | +0.085 [+0.052, +0.119] | sensitivity |
| TS0 | rnafm | frozen_last | rnafm_r21 | 1170 / 135 | -0.079 [-0.088, -0.071] | -0.159 [-0.191, -0.128] | +0.080 [+0.047, +0.113] | sensitivity |
| TS0 | rnafm | frozen_mix | rnafm | 1168 / 137 | -0.075 [-0.084, -0.067] | -0.169 [-0.200, -0.138] | +0.094 [+0.061, +0.126] | exploratory |
| TS0 | rnafm | frozen_mix | rnafm_r17 | 1168 / 137 | -0.075 [-0.084, -0.067] | -0.169 [-0.200, -0.138] | +0.094 [+0.061, +0.126] | sensitivity |
| TS0 | rnafm | frozen_mix | rnafm_r18 | 1168 / 137 | -0.075 [-0.084, -0.067] | -0.169 [-0.200, -0.138] | +0.094 [+0.061, +0.126] | sensitivity |
| TS0 | rnafm | frozen_mix | rnafm_r16 | 1168 / 137 | -0.075 [-0.084, -0.067] | -0.169 [-0.200, -0.138] | +0.094 [+0.061, +0.126] | sensitivity |
| TS0 | rnafm | frozen_mix | rnafm_r21 | 1170 / 135 | -0.076 [-0.084, -0.067] | -0.165 [-0.196, -0.135] | +0.090 [+0.058, +0.121] | sensitivity |
| TS0 | rnafm | lora | rnafm | 1168 / 137 | -0.021 [-0.026, -0.015] | -0.029 [-0.048, -0.011] | +0.009 [-0.010, +0.028] | exploratory |
| TS0 | rnafm | lora | rnafm_r17 | 1168 / 137 | -0.021 [-0.026, -0.015] | -0.029 [-0.048, -0.011] | +0.009 [-0.010, +0.028] | sensitivity |
| TS0 | rnafm | lora | rnafm_r18 | 1168 / 137 | -0.021 [-0.026, -0.015] | -0.029 [-0.048, -0.011] | +0.009 [-0.010, +0.028] | sensitivity |
| TS0 | rnafm | lora | rnafm_r16 | 1168 / 137 | -0.021 [-0.026, -0.015] | -0.029 [-0.048, -0.011] | +0.009 [-0.010, +0.028] | sensitivity |
| TS0 | rnafm | lora | rnafm_r21 | 1170 / 135 | -0.021 [-0.026, -0.016] | -0.028 [-0.047, -0.009] | +0.007 [-0.012, +0.027] | sensitivity |
| TS0 | rnafm | random_init | rnafm | 1168 / 137 | -0.133 [-0.144, -0.124] | -0.124 [-0.150, -0.098] | -0.010 [-0.037, +0.018] | exploratory |
| TS0 | rnafm | random_init | rnafm_r17 | 1168 / 137 | -0.133 [-0.144, -0.124] | -0.124 [-0.150, -0.098] | -0.010 [-0.037, +0.018] | sensitivity |
| TS0 | rnafm | random_init | rnafm_r18 | 1168 / 137 | -0.133 [-0.144, -0.124] | -0.124 [-0.150, -0.098] | -0.010 [-0.037, +0.018] | sensitivity |
| TS0 | rnafm | random_init | rnafm_r16 | 1168 / 137 | -0.133 [-0.144, -0.124] | -0.124 [-0.150, -0.098] | -0.010 [-0.037, +0.018] | sensitivity |
| TS0 | rnafm | random_init | rnafm_r21 | 1170 / 135 | -0.134 [-0.144, -0.124] | -0.121 [-0.147, -0.096] | -0.012 [-0.040, +0.015] | sensitivity |
| TS0 | rnafm | lp_ft | rnafm | 1168 / 137 | +0.013 [+0.008, +0.017] | +0.010 [-0.006, +0.026] | +0.003 [-0.014, +0.019] | secondary |
| TS0 | rnafm | lp_ft | rnafm_r17 | 1168 / 137 | +0.013 [+0.008, +0.017] | +0.010 [-0.006, +0.026] | +0.003 [-0.014, +0.019] | sensitivity |
| TS0 | rnafm | lp_ft | rnafm_r18 | 1168 / 137 | +0.013 [+0.008, +0.017] | +0.010 [-0.006, +0.026] | +0.003 [-0.014, +0.019] | sensitivity |
| TS0 | rnafm | lp_ft | rnafm_r16 | 1168 / 137 | +0.013 [+0.008, +0.017] | +0.010 [-0.006, +0.026] | +0.003 [-0.014, +0.019] | sensitivity |
| TS0 | rnafm | lp_ft | rnafm_r21 | 1170 / 135 | +0.013 [+0.008, +0.017] | +0.010 [-0.006, +0.027] | +0.002 [-0.015, +0.019] | sensitivity |
| TS0 | structrfm | frozen_last | structrfm | 1184 / 121 | -0.078 [-0.087, -0.069] | -0.145 [-0.186, -0.105] | +0.067 [+0.026, +0.109] | secondary |
| TS0 | structrfm | frozen_mix | structrfm | 1184 / 121 | -0.075 [-0.083, -0.066] | -0.117 [-0.158, -0.077] | +0.043 [+0.001, +0.083] | exploratory |
| TS0 | structrfm | lora | structrfm | 1184 / 121 | -0.021 [-0.027, -0.016] | -0.023 [-0.045, +0.002] | +0.001 [-0.023, +0.025] | exploratory |
| TS0 | structrfm | random_init | structrfm | 1184 / 121 | -0.116 [-0.125, -0.106] | -0.066 [-0.100, -0.031] | -0.049 [-0.086, -0.014] | exploratory |
| TS0 | structrfm | lp_ft | structrfm | 1184 / 121 | +0.006 [+0.002, +0.011] | +0.000 [-0.020, +0.021] | +0.006 [-0.015, +0.027] | secondary |
| TS0 | rnaernie | frozen_last | rnaernie | 1157 / 148 | -0.123 [-0.133, -0.113] | -0.159 [-0.190, -0.129] | +0.036 [+0.004, +0.067] | secondary |
| TS0 | rnaernie | frozen_last | rnaernie_r16 | 1163 / 142 | -0.123 [-0.132, -0.113] | -0.164 [-0.196, -0.133] | +0.042 [+0.009, +0.074] | sensitivity |
| TS0 | rnaernie | frozen_last | rnaernie_r17 | 1163 / 142 | -0.123 [-0.132, -0.113] | -0.164 [-0.196, -0.133] | +0.042 [+0.009, +0.074] | sensitivity |
| TS0 | rnaernie | frozen_last | rnaernie_r18 | 1163 / 142 | -0.123 [-0.132, -0.113] | -0.164 [-0.196, -0.133] | +0.042 [+0.009, +0.074] | sensitivity |
| TS0 | rnaernie | frozen_last | rnaernie_r21 | 1166 / 139 | -0.123 [-0.133, -0.113] | -0.163 [-0.195, -0.132] | +0.040 [+0.007, +0.073] | sensitivity |
| TS0 | rnaernie | frozen_mix | rnaernie | 1157 / 148 | -0.096 [-0.104, -0.087] | -0.110 [-0.138, -0.082] | +0.015 [-0.015, +0.043] | exploratory |
| TS0 | rnaernie | frozen_mix | rnaernie_r16 | 1163 / 142 | -0.095 [-0.104, -0.086] | -0.115 [-0.144, -0.086] | +0.020 [-0.011, +0.050] | sensitivity |
| TS0 | rnaernie | frozen_mix | rnaernie_r17 | 1163 / 142 | -0.095 [-0.104, -0.086] | -0.115 [-0.144, -0.086] | +0.020 [-0.011, +0.050] | sensitivity |
| TS0 | rnaernie | frozen_mix | rnaernie_r18 | 1163 / 142 | -0.095 [-0.104, -0.086] | -0.115 [-0.144, -0.086] | +0.020 [-0.011, +0.050] | sensitivity |
| TS0 | rnaernie | frozen_mix | rnaernie_r21 | 1166 / 139 | -0.095 [-0.104, -0.086] | -0.114 [-0.143, -0.085] | +0.019 [-0.012, +0.049] | sensitivity |
| TS0 | rnaernie | lora | rnaernie | 1157 / 148 | -0.024 [-0.029, -0.018] | -0.031 [-0.050, -0.013] | +0.008 [-0.012, +0.028] | exploratory |
| TS0 | rnaernie | lora | rnaernie_r16 | 1163 / 142 | -0.023 [-0.029, -0.018] | -0.033 [-0.053, -0.014] | +0.010 [-0.011, +0.031] | sensitivity |
| TS0 | rnaernie | lora | rnaernie_r17 | 1163 / 142 | -0.023 [-0.029, -0.018] | -0.033 [-0.053, -0.014] | +0.010 [-0.011, +0.031] | sensitivity |
| TS0 | rnaernie | lora | rnaernie_r18 | 1163 / 142 | -0.023 [-0.029, -0.018] | -0.033 [-0.053, -0.014] | +0.010 [-0.011, +0.031] | sensitivity |
| TS0 | rnaernie | lora | rnaernie_r21 | 1166 / 139 | -0.023 [-0.029, -0.018] | -0.035 [-0.055, -0.016] | +0.012 [-0.009, +0.033] | sensitivity |
| TS0 | rnaernie | random_init | rnaernie | 1157 / 148 | -0.094 [-0.103, -0.085] | -0.092 [-0.116, -0.069] | -0.002 [-0.027, +0.024] | exploratory |
| TS0 | rnaernie | random_init | rnaernie_r16 | 1163 / 142 | -0.094 [-0.103, -0.085] | -0.097 [-0.122, -0.071] | +0.003 [-0.024, +0.029] | sensitivity |
| TS0 | rnaernie | random_init | rnaernie_r17 | 1163 / 142 | -0.094 [-0.103, -0.085] | -0.097 [-0.122, -0.071] | +0.003 [-0.024, +0.029] | sensitivity |
| TS0 | rnaernie | random_init | rnaernie_r18 | 1163 / 142 | -0.094 [-0.103, -0.085] | -0.097 [-0.122, -0.071] | +0.003 [-0.024, +0.029] | sensitivity |
| TS0 | rnaernie | random_init | rnaernie_r21 | 1166 / 139 | -0.094 [-0.103, -0.085] | -0.095 [-0.120, -0.070] | +0.001 [-0.026, +0.027] | sensitivity |
| TS0 | rnaernie | lp_ft | rnaernie | 1157 / 148 | +0.004 [-0.002, +0.009] | -0.002 [-0.018, +0.014] | +0.005 [-0.011, +0.022] | secondary |
| TS0 | rnaernie | lp_ft | rnaernie_r16 | 1163 / 142 | +0.004 [-0.001, +0.009] | -0.003 [-0.019, +0.014] | +0.006 [-0.011, +0.024] | sensitivity |
| TS0 | rnaernie | lp_ft | rnaernie_r17 | 1163 / 142 | +0.004 [-0.001, +0.009] | -0.003 [-0.019, +0.014] | +0.006 [-0.011, +0.024] | sensitivity |
| TS0 | rnaernie | lp_ft | rnaernie_r18 | 1163 / 142 | +0.004 [-0.001, +0.009] | -0.003 [-0.019, +0.014] | +0.006 [-0.011, +0.024] | sensitivity |
| TS0 | rnaernie | lp_ft | rnaernie_r21 | 1166 / 139 | +0.004 [-0.001, +0.009] | -0.003 [-0.020, +0.013] | +0.007 [-0.011, +0.024] | sensitivity |
| bpRNA-new | ernierna | frozen_last | ernierna | 5323 / 78 | +0.121 [+0.116, +0.127] | -0.020 [-0.047, +0.007] | +0.141 [+0.114, +0.169] | secondary |
| bpRNA-new | ernierna | frozen_mix | ernierna | 5323 / 78 | +0.100 [+0.095, +0.105] | -0.014 [-0.037, +0.008] | +0.114 [+0.092, +0.137] | exploratory |
| bpRNA-new | ernierna | lora | ernierna | 5323 / 78 | +0.107 [+0.102, +0.112] | +0.023 [+0.005, +0.040] | +0.084 [+0.066, +0.102] | exploratory |
| bpRNA-new | ernierna | random_init | ernierna | 5323 / 78 | -0.126 [-0.132, -0.121] | -0.005 [-0.033, +0.023] | -0.121 [-0.149, -0.092] | exploratory |
| bpRNA-new | ernierna | lp_ft | ernierna | 5323 / 78 | +0.032 [+0.029, +0.036] | +0.019 [+0.001, +0.037] | +0.014 [-0.004, +0.032] | secondary |
| bpRNA-new | rinalmo-mega | frozen_last | rinalmo | 5400 / 1 | +0.060 [+0.055, +0.064] | +0.187 [+0.187, +0.187] | -0.127 [-0.132, -0.122] | secondary |
| bpRNA-new | rinalmo-mega | frozen_mix | rinalmo | 5400 / 1 | +0.070 [+0.065, +0.074] | +0.140 [+0.140, +0.140] | -0.071 [-0.075, -0.066] | exploratory |
| bpRNA-new | rinalmo-mega | lora | rinalmo | 5400 / 1 | +0.033 [+0.029, +0.037] | +0.205 [+0.205, +0.205] | -0.172 [-0.176, -0.168] | exploratory |
| bpRNA-new | rinalmo-mega | random_init | rinalmo | 5400 / 1 | -0.008 [-0.013, -0.004] | -0.021 [-0.021, -0.021] | +0.013 [+0.008, +0.017] | exploratory |
| bpRNA-new | rinalmo-mega | lp_ft | rinalmo | 5400 / 1 | +0.034 [+0.030, +0.038] | +0.159 [+0.159, +0.159] | -0.126 [-0.129, -0.122] | secondary |
| bpRNA-new | rinalmo-mega | lora_r4 | rinalmo | 5400 / 1 | +0.052 [+0.048, +0.056] | +0.205 [+0.205, +0.205] | -0.153 [-0.157, -0.149] | exploratory |
| bpRNA-new | rinalmo-mega | lora_r64 | rinalmo | 5400 / 1 | +0.022 [+0.018, +0.026] | +0.209 [+0.209, +0.209] | -0.187 [-0.191, -0.183] | exploratory |
| bpRNA-new | rinalmo-micro | frozen_last | rinalmo | 5400 / 1 | +0.057 [+0.053, +0.062] | +0.048 [+0.048, +0.048] | +0.010 [+0.005, +0.014] | secondary |
| bpRNA-new | rinalmo-micro | frozen_mix | rinalmo | 5400 / 1 | +0.068 [+0.064, +0.073] | +0.088 [+0.088, +0.088] | -0.019 [-0.024, -0.015] | exploratory |
| bpRNA-new | rinalmo-micro | lora | rinalmo | 5400 / 1 | +0.042 [+0.038, +0.045] | +0.093 [+0.093, +0.093] | -0.051 [-0.055, -0.047] | exploratory |
| bpRNA-new | rinalmo-micro | random_init | rinalmo | 5400 / 1 | -0.037 [-0.042, -0.033] | -0.071 [-0.071, -0.071] | +0.034 [+0.030, +0.039] | exploratory |
| bpRNA-new | rinalmo-micro | lp_ft | rinalmo | 5400 / 1 | +0.034 [+0.030, +0.037] | -0.000 [-0.000, -0.000] | +0.034 [+0.030, +0.037] | secondary |
| bpRNA-new | rnafm | frozen_last | rnafm | 5323 / 78 | +0.059 [+0.054, +0.064] | +0.049 [+0.025, +0.073] | +0.010 [-0.014, +0.035] | secondary |
| bpRNA-new | rnafm | frozen_last | rnafm_r17 | 5323 / 78 | +0.059 [+0.054, +0.064] | +0.049 [+0.025, +0.073] | +0.010 [-0.014, +0.035] | sensitivity |
| bpRNA-new | rnafm | frozen_last | rnafm_r18 | 5323 / 78 | +0.059 [+0.054, +0.064] | +0.049 [+0.025, +0.073] | +0.010 [-0.014, +0.035] | sensitivity |
| bpRNA-new | rnafm | frozen_last | rnafm_r16 | 5324 / 77 | +0.059 [+0.054, +0.064] | +0.049 [+0.024, +0.073] | +0.010 [-0.014, +0.035] | sensitivity |
| bpRNA-new | rnafm | frozen_last | rnafm_r21 | 5323 / 78 | +0.059 [+0.054, +0.064] | +0.049 [+0.025, +0.073] | +0.010 [-0.014, +0.035] | sensitivity |
| bpRNA-new | rnafm | frozen_mix | rnafm | 5323 / 78 | +0.045 [+0.041, +0.050] | +0.001 [-0.024, +0.026] | +0.044 [+0.019, +0.069] | exploratory |
| bpRNA-new | rnafm | frozen_mix | rnafm_r17 | 5323 / 78 | +0.045 [+0.041, +0.050] | +0.001 [-0.024, +0.026] | +0.044 [+0.019, +0.069] | sensitivity |
| bpRNA-new | rnafm | frozen_mix | rnafm_r18 | 5323 / 78 | +0.045 [+0.041, +0.050] | +0.001 [-0.024, +0.026] | +0.044 [+0.019, +0.069] | sensitivity |
| bpRNA-new | rnafm | frozen_mix | rnafm_r16 | 5324 / 77 | +0.045 [+0.041, +0.050] | +0.000 [-0.025, +0.025] | +0.045 [+0.020, +0.070] | sensitivity |
| bpRNA-new | rnafm | frozen_mix | rnafm_r21 | 5323 / 78 | +0.045 [+0.041, +0.050] | +0.001 [-0.024, +0.026] | +0.044 [+0.019, +0.069] | sensitivity |
| bpRNA-new | rnafm | lora | rnafm | 5323 / 78 | +0.029 [+0.025, +0.032] | +0.025 [+0.009, +0.040] | +0.004 [-0.011, +0.020] | exploratory |
| bpRNA-new | rnafm | lora | rnafm_r17 | 5323 / 78 | +0.029 [+0.025, +0.032] | +0.025 [+0.009, +0.040] | +0.004 [-0.011, +0.020] | sensitivity |
| bpRNA-new | rnafm | lora | rnafm_r18 | 5323 / 78 | +0.029 [+0.025, +0.032] | +0.025 [+0.009, +0.040] | +0.004 [-0.011, +0.020] | sensitivity |
| bpRNA-new | rnafm | lora | rnafm_r16 | 5324 / 77 | +0.029 [+0.025, +0.032] | +0.025 [+0.010, +0.041] | +0.003 [-0.012, +0.019] | sensitivity |
| bpRNA-new | rnafm | lora | rnafm_r21 | 5323 / 78 | +0.029 [+0.025, +0.032] | +0.025 [+0.009, +0.040] | +0.004 [-0.011, +0.020] | sensitivity |
| bpRNA-new | rnafm | random_init | rnafm | 5323 / 78 | +0.004 [-0.001, +0.008] | +0.016 [-0.011, +0.044] | -0.013 [-0.041, +0.015] | exploratory |
| bpRNA-new | rnafm | random_init | rnafm_r17 | 5323 / 78 | +0.004 [-0.001, +0.008] | +0.016 [-0.011, +0.044] | -0.013 [-0.041, +0.015] | sensitivity |
| bpRNA-new | rnafm | random_init | rnafm_r18 | 5323 / 78 | +0.004 [-0.001, +0.008] | +0.016 [-0.011, +0.044] | -0.013 [-0.041, +0.015] | sensitivity |
| bpRNA-new | rnafm | random_init | rnafm_r16 | 5324 / 77 | +0.004 [-0.001, +0.008] | +0.019 [-0.008, +0.046] | -0.015 [-0.043, +0.012] | sensitivity |
| bpRNA-new | rnafm | random_init | rnafm_r21 | 5323 / 78 | +0.004 [-0.001, +0.008] | +0.016 [-0.011, +0.044] | -0.013 [-0.041, +0.015] | sensitivity |
| bpRNA-new | rnafm | lp_ft | rnafm | 5323 / 78 | +0.034 [+0.030, +0.037] | +0.039 [+0.022, +0.055] | -0.005 [-0.022, +0.012] | secondary |
| bpRNA-new | rnafm | lp_ft | rnafm_r17 | 5323 / 78 | +0.034 [+0.030, +0.037] | +0.039 [+0.022, +0.055] | -0.005 [-0.022, +0.012] | sensitivity |
| bpRNA-new | rnafm | lp_ft | rnafm_r18 | 5323 / 78 | +0.034 [+0.030, +0.037] | +0.039 [+0.022, +0.055] | -0.005 [-0.022, +0.012] | sensitivity |
| bpRNA-new | rnafm | lp_ft | rnafm_r16 | 5324 / 77 | +0.034 [+0.030, +0.037] | +0.039 [+0.022, +0.056] | -0.005 [-0.022, +0.012] | sensitivity |
| bpRNA-new | rnafm | lp_ft | rnafm_r21 | 5323 / 78 | +0.034 [+0.030, +0.037] | +0.039 [+0.022, +0.055] | -0.005 [-0.022, +0.012] | sensitivity |
| bpRNA-new | structrfm | frozen_last | structrfm | 5322 / 79 | +0.042 [+0.037, +0.047] | +0.043 [+0.022, +0.064] | -0.001 [-0.022, +0.021] | secondary |
| bpRNA-new | structrfm | frozen_mix | structrfm | 5322 / 79 | +0.011 [+0.006, +0.015] | -0.002 [-0.024, +0.021] | +0.012 [-0.011, +0.035] | exploratory |
| bpRNA-new | structrfm | lora | structrfm | 5322 / 79 | +0.030 [+0.027, +0.034] | +0.023 [+0.004, +0.041] | +0.007 [-0.011, +0.026] | exploratory |
| bpRNA-new | structrfm | random_init | structrfm | 5322 / 79 | -0.001 [-0.005, +0.004] | +0.006 [-0.021, +0.034] | -0.007 [-0.035, +0.021] | exploratory |
| bpRNA-new | structrfm | lp_ft | structrfm | 5322 / 79 | +0.020 [+0.017, +0.024] | +0.004 [-0.013, +0.020] | +0.016 [+0.000, +0.033] | secondary |
| bpRNA-new | rnaernie | frozen_last | rnaernie | 5316 / 85 | +0.048 [+0.043, +0.052] | +0.009 [-0.017, +0.036] | +0.038 [+0.011, +0.065] | secondary |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r16 | 5323 / 78 | +0.047 [+0.043, +0.052] | +0.019 [-0.006, +0.044] | +0.029 [+0.003, +0.054] | sensitivity |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r17 | 5322 / 79 | +0.047 [+0.043, +0.052] | +0.016 [-0.008, +0.042] | +0.031 [+0.005, +0.056] | sensitivity |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r18 | 5322 / 79 | +0.047 [+0.043, +0.052] | +0.016 [-0.008, +0.042] | +0.031 [+0.005, +0.056] | sensitivity |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r21 | 5322 / 79 | +0.047 [+0.043, +0.052] | +0.016 [-0.008, +0.042] | +0.031 [+0.005, +0.056] | sensitivity |
| bpRNA-new | rnaernie | frozen_mix | rnaernie | 5316 / 85 | +0.036 [+0.032, +0.041] | +0.019 [-0.004, +0.044] | +0.017 [-0.008, +0.041] | exploratory |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r16 | 5323 / 78 | +0.036 [+0.032, +0.041] | +0.020 [-0.003, +0.044] | +0.016 [-0.009, +0.039] | sensitivity |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r17 | 5322 / 79 | +0.036 [+0.032, +0.041] | +0.018 [-0.004, +0.042] | +0.018 [-0.007, +0.041] | sensitivity |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r18 | 5322 / 79 | +0.036 [+0.032, +0.041] | +0.018 [-0.004, +0.042] | +0.018 [-0.007, +0.041] | sensitivity |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r21 | 5322 / 79 | +0.036 [+0.032, +0.041] | +0.018 [-0.004, +0.042] | +0.018 [-0.007, +0.041] | sensitivity |
| bpRNA-new | rnaernie | lora | rnaernie | 5316 / 85 | +0.023 [+0.020, +0.027] | +0.043 [+0.022, +0.065] | -0.020 [-0.042, +0.002] | exploratory |
| bpRNA-new | rnaernie | lora | rnaernie_r16 | 5323 / 78 | +0.023 [+0.020, +0.027] | +0.044 [+0.023, +0.065] | -0.021 [-0.043, +0.000] | sensitivity |
| bpRNA-new | rnaernie | lora | rnaernie_r17 | 5322 / 79 | +0.023 [+0.020, +0.027] | +0.043 [+0.023, +0.064] | -0.020 [-0.042, +0.001] | sensitivity |
| bpRNA-new | rnaernie | lora | rnaernie_r18 | 5322 / 79 | +0.023 [+0.020, +0.027] | +0.043 [+0.023, +0.064] | -0.020 [-0.042, +0.001] | sensitivity |
| bpRNA-new | rnaernie | lora | rnaernie_r21 | 5322 / 79 | +0.023 [+0.020, +0.027] | +0.043 [+0.023, +0.064] | -0.020 [-0.042, +0.001] | sensitivity |
| bpRNA-new | rnaernie | random_init | rnaernie | 5316 / 85 | +0.039 [+0.034, +0.043] | +0.030 [+0.004, +0.056] | +0.009 [-0.018, +0.035] | exploratory |
| bpRNA-new | rnaernie | random_init | rnaernie_r16 | 5323 / 78 | +0.038 [+0.034, +0.043] | +0.034 [+0.007, +0.062] | +0.005 [-0.024, +0.032] | sensitivity |
| bpRNA-new | rnaernie | random_init | rnaernie_r17 | 5322 / 79 | +0.039 [+0.034, +0.043] | +0.032 [+0.004, +0.059] | +0.007 [-0.021, +0.035] | sensitivity |
| bpRNA-new | rnaernie | random_init | rnaernie_r18 | 5322 / 79 | +0.039 [+0.034, +0.043] | +0.032 [+0.004, +0.059] | +0.007 [-0.021, +0.035] | sensitivity |
| bpRNA-new | rnaernie | random_init | rnaernie_r21 | 5322 / 79 | +0.039 [+0.034, +0.043] | +0.032 [+0.004, +0.059] | +0.007 [-0.021, +0.035] | sensitivity |
| bpRNA-new | rnaernie | lp_ft | rnaernie | 5316 / 85 | +0.037 [+0.034, +0.041] | +0.017 [-0.001, +0.036] | +0.020 [+0.001, +0.039] | secondary |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r16 | 5323 / 78 | +0.037 [+0.034, +0.041] | +0.015 [-0.003, +0.032] | +0.023 [+0.005, +0.041] | sensitivity |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r17 | 5322 / 79 | +0.037 [+0.034, +0.041] | +0.013 [-0.005, +0.031] | +0.024 [+0.006, +0.042] | sensitivity |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r18 | 5322 / 79 | +0.037 [+0.034, +0.041] | +0.013 [-0.005, +0.031] | +0.024 [+0.006, +0.042] | sensitivity |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r21 | 5322 / 79 | +0.037 [+0.034, +0.041] | +0.013 [-0.005, +0.031] | +0.024 [+0.006, +0.042] | sensitivity |

## Seed-mean F1 by stratum

| split | model | arm | corpus | exposed (n) | unexposed (n) | all |
|---|---|---|---|---|---|---|
| TS0 | none | vienna | ernierna | 0.499 (1166) | 0.433 (139) | 0.491 |
| TS0 | none | vienna | rinalmo | 0.493 (1297) | 0.298 (8) | 0.491 |
| TS0 | none | vienna | rnafm | 0.499 (1168) | 0.429 (137) | 0.491 |
| TS0 | none | vienna | structrfm | 0.497 (1184) | 0.435 (121) | 0.491 |
| TS0 | none | vienna | rnaernie | 0.498 (1157) | 0.443 (148) | 0.491 |
| TS0 | none | onehot | ernierna | 0.526 (1166) | 0.438 (139) | 0.517 |
| TS0 | none | onehot | rinalmo | 0.518 (1297) | 0.349 (8) | 0.517 |
| TS0 | none | onehot | rnafm | 0.527 (1168) | 0.435 (137) | 0.517 |
| TS0 | none | onehot | structrfm | 0.526 (1184) | 0.432 (121) | 0.517 |
| TS0 | none | onehot | rnaernie | 0.527 (1157) | 0.442 (148) | 0.517 |
| TS0 | ernierna | frozen_last | ernierna | 0.680 (1166) | 0.527 (139) | 0.664 |
| TS0 | ernierna | frozen_mix | ernierna | 0.693 (1166) | 0.543 (139) | 0.677 |
| TS0 | ernierna | lora | ernierna | 0.741 (1166) | 0.623 (139) | 0.728 |
| TS0 | ernierna | full | ernierna | 0.758 (1166) | 0.676 (139) | 0.749 |
| TS0 | ernierna | random_init | ernierna | 0.615 (1166) | 0.561 (139) | 0.609 |
| TS0 | ernierna | lp_ft | ernierna | 0.764 (1166) | 0.683 (139) | 0.755 |
| TS0 | rinalmo-mega | frozen_last | rinalmo | 0.598 (1297) | 0.518 (8) | 0.598 |
| TS0 | rinalmo-mega | frozen_mix | rinalmo | 0.605 (1297) | 0.522 (8) | 0.604 |
| TS0 | rinalmo-mega | lora | rinalmo | 0.682 (1297) | 0.628 (8) | 0.682 |
| TS0 | rinalmo-mega | full | rinalmo | 0.705 (1297) | 0.631 (8) | 0.705 |
| TS0 | rinalmo-mega | random_init | rinalmo | 0.607 (1297) | 0.472 (8) | 0.606 |
| TS0 | rinalmo-mega | lp_ft | rinalmo | 0.711 (1297) | 0.641 (8) | 0.711 |
| TS0 | rinalmo-mega | lora_r4 | rinalmo | 0.662 (1297) | 0.582 (8) | 0.661 |
| TS0 | rinalmo-mega | lora_r64 | rinalmo | 0.681 (1297) | 0.598 (8) | 0.681 |
| TS0 | rinalmo-micro | frozen_last | rinalmo | 0.568 (1297) | 0.413 (8) | 0.567 |
| TS0 | rinalmo-micro | frozen_mix | rinalmo | 0.584 (1297) | 0.416 (8) | 0.583 |
| TS0 | rinalmo-micro | lora | rinalmo | 0.655 (1297) | 0.584 (8) | 0.654 |
| TS0 | rinalmo-micro | full | rinalmo | 0.686 (1297) | 0.639 (8) | 0.685 |
| TS0 | rinalmo-micro | random_init | rinalmo | 0.636 (1297) | 0.491 (8) | 0.635 |
| TS0 | rinalmo-micro | lp_ft | rinalmo | 0.694 (1297) | 0.656 (8) | 0.694 |
| TS0 | rnafm | frozen_last | rnafm | 0.617 (1168) | 0.464 (137) | 0.601 |
| TS0 | rnafm | frozen_last | rnafm_r17 | 0.617 (1168) | 0.464 (137) | 0.601 |
| TS0 | rnafm | frozen_last | rnafm_r18 | 0.617 (1168) | 0.464 (137) | 0.601 |
| TS0 | rnafm | frozen_last | rnafm_r16 | 0.617 (1168) | 0.464 (137) | 0.601 |
| TS0 | rnafm | frozen_last | rnafm_r21 | 0.617 (1170) | 0.466 (135) | 0.601 |
| TS0 | rnafm | frozen_mix | rnafm | 0.621 (1168) | 0.460 (137) | 0.604 |
| TS0 | rnafm | frozen_mix | rnafm_r17 | 0.621 (1168) | 0.460 (137) | 0.604 |
| TS0 | rnafm | frozen_mix | rnafm_r18 | 0.621 (1168) | 0.460 (137) | 0.604 |
| TS0 | rnafm | frozen_mix | rnafm_r16 | 0.621 (1168) | 0.460 (137) | 0.604 |
| TS0 | rnafm | frozen_mix | rnafm_r21 | 0.621 (1170) | 0.460 (135) | 0.604 |
| TS0 | rnafm | lora | rnafm | 0.675 (1168) | 0.599 (137) | 0.667 |
| TS0 | rnafm | lora | rnafm_r17 | 0.675 (1168) | 0.599 (137) | 0.667 |
| TS0 | rnafm | lora | rnafm_r18 | 0.675 (1168) | 0.599 (137) | 0.667 |
| TS0 | rnafm | lora | rnafm_r16 | 0.675 (1168) | 0.599 (137) | 0.667 |
| TS0 | rnafm | lora | rnafm_r21 | 0.676 (1170) | 0.598 (135) | 0.667 |
| TS0 | rnafm | full | rnafm | 0.696 (1168) | 0.628 (137) | 0.689 |
| TS0 | rnafm | full | rnafm_r17 | 0.696 (1168) | 0.628 (137) | 0.689 |
| TS0 | rnafm | full | rnafm_r18 | 0.696 (1168) | 0.628 (137) | 0.689 |
| TS0 | rnafm | full | rnafm_r16 | 0.696 (1168) | 0.628 (137) | 0.689 |
| TS0 | rnafm | full | rnafm_r21 | 0.696 (1170) | 0.626 (135) | 0.689 |
| TS0 | rnafm | random_init | rnafm | 0.563 (1168) | 0.505 (137) | 0.556 |
| TS0 | rnafm | random_init | rnafm_r17 | 0.563 (1168) | 0.505 (137) | 0.556 |
| TS0 | rnafm | random_init | rnafm_r18 | 0.563 (1168) | 0.505 (137) | 0.556 |
| TS0 | rnafm | random_init | rnafm_r16 | 0.563 (1168) | 0.505 (137) | 0.556 |
| TS0 | rnafm | random_init | rnafm_r21 | 0.562 (1170) | 0.504 (135) | 0.556 |
| TS0 | rnafm | lp_ft | rnafm | 0.709 (1168) | 0.639 (137) | 0.701 |
| TS0 | rnafm | lp_ft | rnafm_r17 | 0.709 (1168) | 0.639 (137) | 0.701 |
| TS0 | rnafm | lp_ft | rnafm_r18 | 0.709 (1168) | 0.639 (137) | 0.701 |
| TS0 | rnafm | lp_ft | rnafm_r16 | 0.709 (1168) | 0.639 (137) | 0.701 |
| TS0 | rnafm | lp_ft | rnafm_r21 | 0.709 (1170) | 0.636 (135) | 0.701 |
| TS0 | structrfm | frozen_last | structrfm | 0.616 (1184) | 0.446 (121) | 0.600 |
| TS0 | structrfm | frozen_mix | structrfm | 0.620 (1184) | 0.473 (121) | 0.606 |
| TS0 | structrfm | lora | structrfm | 0.673 (1184) | 0.568 (121) | 0.663 |
| TS0 | structrfm | full | structrfm | 0.694 (1184) | 0.591 (121) | 0.685 |
| TS0 | structrfm | random_init | structrfm | 0.578 (1184) | 0.525 (121) | 0.573 |
| TS0 | structrfm | lp_ft | structrfm | 0.701 (1184) | 0.591 (121) | 0.690 |
| TS0 | rnaernie | frozen_last | rnaernie | 0.537 (1157) | 0.434 (148) | 0.525 |
| TS0 | rnaernie | frozen_last | rnaernie_r16 | 0.537 (1163) | 0.431 (142) | 0.525 |
| TS0 | rnaernie | frozen_last | rnaernie_r17 | 0.537 (1163) | 0.431 (142) | 0.525 |
| TS0 | rnaernie | frozen_last | rnaernie_r18 | 0.537 (1163) | 0.431 (142) | 0.525 |
| TS0 | rnaernie | frozen_last | rnaernie_r21 | 0.537 (1166) | 0.431 (139) | 0.525 |
| TS0 | rnaernie | frozen_mix | rnaernie | 0.565 (1157) | 0.483 (148) | 0.556 |
| TS0 | rnaernie | frozen_mix | rnaernie_r16 | 0.565 (1163) | 0.480 (142) | 0.556 |
| TS0 | rnaernie | frozen_mix | rnaernie_r17 | 0.565 (1163) | 0.480 (142) | 0.556 |
| TS0 | rnaernie | frozen_mix | rnaernie_r18 | 0.565 (1163) | 0.480 (142) | 0.556 |
| TS0 | rnaernie | frozen_mix | rnaernie_r21 | 0.565 (1166) | 0.480 (139) | 0.556 |
| TS0 | rnaernie | lora | rnaernie | 0.637 (1157) | 0.562 (148) | 0.628 |
| TS0 | rnaernie | lora | rnaernie_r16 | 0.636 (1163) | 0.562 (142) | 0.628 |
| TS0 | rnaernie | lora | rnaernie_r17 | 0.636 (1163) | 0.562 (142) | 0.628 |
| TS0 | rnaernie | lora | rnaernie_r18 | 0.636 (1163) | 0.562 (142) | 0.628 |
| TS0 | rnaernie | lora | rnaernie_r21 | 0.637 (1166) | 0.559 (139) | 0.628 |
| TS0 | rnaernie | full | rnaernie | 0.660 (1157) | 0.593 (148) | 0.653 |
| TS0 | rnaernie | full | rnaernie_r16 | 0.660 (1163) | 0.595 (142) | 0.653 |
| TS0 | rnaernie | full | rnaernie_r17 | 0.660 (1163) | 0.595 (142) | 0.653 |
| TS0 | rnaernie | full | rnaernie_r18 | 0.660 (1163) | 0.595 (142) | 0.653 |
| TS0 | rnaernie | full | rnaernie_r21 | 0.660 (1166) | 0.594 (139) | 0.653 |
| TS0 | rnaernie | random_init | rnaernie | 0.566 (1157) | 0.501 (148) | 0.559 |
| TS0 | rnaernie | random_init | rnaernie_r16 | 0.566 (1163) | 0.499 (142) | 0.559 |
| TS0 | rnaernie | random_init | rnaernie_r17 | 0.566 (1163) | 0.499 (142) | 0.559 |
| TS0 | rnaernie | random_init | rnaernie_r18 | 0.566 (1163) | 0.499 (142) | 0.559 |
| TS0 | rnaernie | random_init | rnaernie_r21 | 0.566 (1166) | 0.499 (139) | 0.559 |
| TS0 | rnaernie | lp_ft | rnaernie | 0.664 (1157) | 0.591 (148) | 0.656 |
| TS0 | rnaernie | lp_ft | rnaernie_r16 | 0.663 (1163) | 0.593 (142) | 0.656 |
| TS0 | rnaernie | lp_ft | rnaernie_r17 | 0.663 (1163) | 0.593 (142) | 0.656 |
| TS0 | rnaernie | lp_ft | rnaernie_r18 | 0.663 (1163) | 0.593 (142) | 0.656 |
| TS0 | rnaernie | lp_ft | rnaernie_r21 | 0.663 (1166) | 0.591 (139) | 0.656 |
| bpRNA-new | none | vienna | ernierna | 0.619 (5323) | 0.488 (78) | 0.617 |
| bpRNA-new | none | vienna | rinalmo | 0.617 (5400) | 0.897 (1) | 0.617 |
| bpRNA-new | none | vienna | rnafm | 0.619 (5323) | 0.488 (78) | 0.617 |
| bpRNA-new | none | vienna | structrfm | 0.618 (5322) | 0.491 (79) | 0.617 |
| bpRNA-new | none | vienna | rnaernie | 0.619 (5316) | 0.495 (85) | 0.617 |
| bpRNA-new | none | onehot | ernierna | 0.531 (5323) | 0.322 (78) | 0.528 |
| bpRNA-new | none | onehot | rinalmo | 0.528 (5400) | 0.692 (1) | 0.528 |
| bpRNA-new | none | onehot | rnafm | 0.531 (5323) | 0.322 (78) | 0.528 |
| bpRNA-new | none | onehot | structrfm | 0.531 (5322) | 0.317 (79) | 0.528 |
| bpRNA-new | none | onehot | rnaernie | 0.531 (5316) | 0.329 (85) | 0.528 |
| bpRNA-new | ernierna | frozen_last | ernierna | 0.653 (5323) | 0.278 (78) | 0.647 |
| bpRNA-new | ernierna | frozen_mix | ernierna | 0.631 (5323) | 0.284 (78) | 0.626 |
| bpRNA-new | ernierna | lora | ernierna | 0.638 (5323) | 0.321 (78) | 0.634 |
| bpRNA-new | ernierna | full | ernierna | 0.531 (5323) | 0.298 (78) | 0.528 |
| bpRNA-new | ernierna | random_init | ernierna | 0.405 (5323) | 0.293 (78) | 0.404 |
| bpRNA-new | ernierna | lp_ft | ernierna | 0.564 (5323) | 0.317 (78) | 0.560 |
| bpRNA-new | rinalmo-mega | frozen_last | rinalmo | 0.484 (5400) | 0.800 (1) | 0.484 |
| bpRNA-new | rinalmo-mega | frozen_mix | rinalmo | 0.494 (5400) | 0.754 (1) | 0.494 |
| bpRNA-new | rinalmo-mega | lora | rinalmo | 0.458 (5400) | 0.818 (1) | 0.458 |
| bpRNA-new | rinalmo-mega | full | rinalmo | 0.424 (5400) | 0.613 (1) | 0.424 |
| bpRNA-new | rinalmo-mega | random_init | rinalmo | 0.416 (5400) | 0.592 (1) | 0.416 |
| bpRNA-new | rinalmo-mega | lp_ft | rinalmo | 0.458 (5400) | 0.772 (1) | 0.458 |
| bpRNA-new | rinalmo-mega | lora_r4 | rinalmo | 0.476 (5400) | 0.818 (1) | 0.476 |
| bpRNA-new | rinalmo-mega | lora_r64 | rinalmo | 0.446 (5400) | 0.822 (1) | 0.446 |
| bpRNA-new | rinalmo-micro | frozen_last | rinalmo | 0.483 (5400) | 0.833 (1) | 0.484 |
| bpRNA-new | rinalmo-micro | frozen_mix | rinalmo | 0.494 (5400) | 0.873 (1) | 0.494 |
| bpRNA-new | rinalmo-micro | lora | rinalmo | 0.468 (5400) | 0.878 (1) | 0.468 |
| bpRNA-new | rinalmo-micro | full | rinalmo | 0.426 (5400) | 0.786 (1) | 0.426 |
| bpRNA-new | rinalmo-micro | random_init | rinalmo | 0.389 (5400) | 0.715 (1) | 0.389 |
| bpRNA-new | rinalmo-micro | lp_ft | rinalmo | 0.460 (5400) | 0.786 (1) | 0.460 |
| bpRNA-new | rnafm | frozen_last | rnafm | 0.489 (5323) | 0.314 (78) | 0.486 |
| bpRNA-new | rnafm | frozen_last | rnafm_r17 | 0.489 (5323) | 0.314 (78) | 0.486 |
| bpRNA-new | rnafm | frozen_last | rnafm_r18 | 0.489 (5323) | 0.314 (78) | 0.486 |
| bpRNA-new | rnafm | frozen_last | rnafm_r16 | 0.489 (5324) | 0.307 (77) | 0.486 |
| bpRNA-new | rnafm | frozen_last | rnafm_r21 | 0.489 (5323) | 0.314 (78) | 0.486 |
| bpRNA-new | rnafm | frozen_mix | rnafm | 0.475 (5323) | 0.266 (78) | 0.472 |
| bpRNA-new | rnafm | frozen_mix | rnafm_r17 | 0.475 (5323) | 0.266 (78) | 0.472 |
| bpRNA-new | rnafm | frozen_mix | rnafm_r18 | 0.475 (5323) | 0.266 (78) | 0.472 |
| bpRNA-new | rnafm | frozen_mix | rnafm_r16 | 0.475 (5324) | 0.259 (77) | 0.472 |
| bpRNA-new | rnafm | frozen_mix | rnafm_r21 | 0.475 (5323) | 0.266 (78) | 0.472 |
| bpRNA-new | rnafm | lora | rnafm | 0.459 (5323) | 0.290 (78) | 0.456 |
| bpRNA-new | rnafm | lora | rnafm_r17 | 0.459 (5323) | 0.290 (78) | 0.456 |
| bpRNA-new | rnafm | lora | rnafm_r18 | 0.459 (5323) | 0.290 (78) | 0.456 |
| bpRNA-new | rnafm | lora | rnafm_r16 | 0.459 (5324) | 0.283 (77) | 0.456 |
| bpRNA-new | rnafm | lora | rnafm_r21 | 0.459 (5323) | 0.290 (78) | 0.456 |
| bpRNA-new | rnafm | full | rnafm | 0.430 (5323) | 0.265 (78) | 0.427 |
| bpRNA-new | rnafm | full | rnafm_r17 | 0.430 (5323) | 0.265 (78) | 0.427 |
| bpRNA-new | rnafm | full | rnafm_r18 | 0.430 (5323) | 0.265 (78) | 0.427 |
| bpRNA-new | rnafm | full | rnafm_r16 | 0.430 (5324) | 0.258 (77) | 0.427 |
| bpRNA-new | rnafm | full | rnafm_r21 | 0.430 (5323) | 0.265 (78) | 0.427 |
| bpRNA-new | rnafm | random_init | rnafm | 0.433 (5323) | 0.282 (78) | 0.431 |
| bpRNA-new | rnafm | random_init | rnafm_r17 | 0.433 (5323) | 0.282 (78) | 0.431 |
| bpRNA-new | rnafm | random_init | rnafm_r18 | 0.433 (5323) | 0.282 (78) | 0.431 |
| bpRNA-new | rnafm | random_init | rnafm_r16 | 0.434 (5324) | 0.277 (77) | 0.431 |
| bpRNA-new | rnafm | random_init | rnafm_r21 | 0.433 (5323) | 0.282 (78) | 0.431 |
| bpRNA-new | rnafm | lp_ft | rnafm | 0.464 (5323) | 0.304 (78) | 0.461 |
| bpRNA-new | rnafm | lp_ft | rnafm_r17 | 0.464 (5323) | 0.304 (78) | 0.461 |
| bpRNA-new | rnafm | lp_ft | rnafm_r18 | 0.464 (5323) | 0.304 (78) | 0.461 |
| bpRNA-new | rnafm | lp_ft | rnafm_r16 | 0.464 (5324) | 0.297 (77) | 0.461 |
| bpRNA-new | rnafm | lp_ft | rnafm_r21 | 0.464 (5323) | 0.304 (78) | 0.461 |
| bpRNA-new | structrfm | frozen_last | structrfm | 0.491 (5322) | 0.327 (79) | 0.488 |
| bpRNA-new | structrfm | frozen_mix | structrfm | 0.459 (5322) | 0.282 (79) | 0.456 |
| bpRNA-new | structrfm | lora | structrfm | 0.479 (5322) | 0.306 (79) | 0.476 |
| bpRNA-new | structrfm | full | structrfm | 0.448 (5322) | 0.283 (79) | 0.446 |
| bpRNA-new | structrfm | random_init | structrfm | 0.448 (5322) | 0.290 (79) | 0.445 |
| bpRNA-new | structrfm | lp_ft | structrfm | 0.469 (5322) | 0.287 (79) | 0.466 |
| bpRNA-new | rnaernie | frozen_last | rnaernie | 0.469 (5316) | 0.279 (85) | 0.466 |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r16 | 0.469 (5323) | 0.269 (78) | 0.466 |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r17 | 0.469 (5322) | 0.274 (79) | 0.466 |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r18 | 0.469 (5322) | 0.274 (79) | 0.466 |
| bpRNA-new | rnaernie | frozen_last | rnaernie_r21 | 0.469 (5322) | 0.274 (79) | 0.466 |
| bpRNA-new | rnaernie | frozen_mix | rnaernie | 0.458 (5316) | 0.289 (85) | 0.455 |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r16 | 0.458 (5323) | 0.271 (78) | 0.455 |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r17 | 0.458 (5322) | 0.276 (79) | 0.455 |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r18 | 0.458 (5322) | 0.276 (79) | 0.455 |
| bpRNA-new | rnaernie | frozen_mix | rnaernie_r21 | 0.458 (5322) | 0.276 (79) | 0.455 |
| bpRNA-new | rnaernie | lora | rnaernie | 0.445 (5316) | 0.313 (85) | 0.443 |
| bpRNA-new | rnaernie | lora | rnaernie_r16 | 0.445 (5323) | 0.295 (78) | 0.443 |
| bpRNA-new | rnaernie | lora | rnaernie_r17 | 0.445 (5322) | 0.301 (79) | 0.443 |
| bpRNA-new | rnaernie | lora | rnaernie_r18 | 0.445 (5322) | 0.301 (79) | 0.443 |
| bpRNA-new | rnaernie | lora | rnaernie_r21 | 0.445 (5322) | 0.301 (79) | 0.443 |
| bpRNA-new | rnaernie | full | rnaernie | 0.422 (5316) | 0.270 (85) | 0.419 |
| bpRNA-new | rnaernie | full | rnaernie_r16 | 0.422 (5323) | 0.250 (78) | 0.419 |
| bpRNA-new | rnaernie | full | rnaernie_r17 | 0.422 (5322) | 0.258 (79) | 0.419 |
| bpRNA-new | rnaernie | full | rnaernie_r18 | 0.422 (5322) | 0.258 (79) | 0.419 |
| bpRNA-new | rnaernie | full | rnaernie_r21 | 0.422 (5322) | 0.258 (79) | 0.419 |
| bpRNA-new | rnaernie | random_init | rnaernie | 0.460 (5316) | 0.299 (85) | 0.458 |
| bpRNA-new | rnaernie | random_init | rnaernie_r16 | 0.460 (5323) | 0.284 (78) | 0.458 |
| bpRNA-new | rnaernie | random_init | rnaernie_r17 | 0.460 (5322) | 0.289 (79) | 0.458 |
| bpRNA-new | rnaernie | random_init | rnaernie_r18 | 0.460 (5322) | 0.289 (79) | 0.458 |
| bpRNA-new | rnaernie | random_init | rnaernie_r21 | 0.460 (5322) | 0.289 (79) | 0.458 |
| bpRNA-new | rnaernie | lp_ft | rnaernie | 0.459 (5316) | 0.287 (85) | 0.456 |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r16 | 0.459 (5323) | 0.265 (78) | 0.456 |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r17 | 0.459 (5322) | 0.271 (79) | 0.456 |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r18 | 0.459 (5322) | 0.271 (79) | 0.456 |
| bpRNA-new | rnaernie | lp_ft | rnaernie_r21 | 0.459 (5322) | 0.271 (79) | 0.456 |

Corpus basis: `rnaernie` inferred RNAcentral release (not stated by the authors); `rnaernie_r16` inferred RNAcentral release (not stated by the authors); `rnaernie_r17` inferred RNAcentral release (not stated by the authors); `rnaernie_r18` inferred RNAcentral release (not stated by the authors); `rnaernie_r21` inferred RNAcentral release (not stated by the authors); `rnafm` inferred RNAcentral release (not stated by the authors); `rnafm_r16` inferred RNAcentral release (not stated by the authors); `rnafm_r17` inferred RNAcentral release (not stated by the authors); `rnafm_r18` inferred RNAcentral release (not stated by the authors); `rnafm_r21` inferred RNAcentral release (not stated by the authors); `structrfm` exact corpus (the authors' published pretraining file).
