# E5 for RNA-FM: pretraining exposure of the test sets

Fractions of each test split per exposure tier against RNA-FM's corpus, whose RNAcentral release is inferred (README section 9): `rnafm` = release 17.0 or 18.0 (best guess), `rnafm_r16` and `rnafm_r21` the registered bounds. `exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence (the primary definition, as for ERNIE-RNA and RiNALMo).

| split | corpus | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed |
|---|---|---|---|---|---|---|---|---|
| TS0 | rnafm | 1305 | 0.845 | 0.855 | 0.040 | 0.032 | 0.073 | **0.895** |
| TS0 | rnafm_r16 | 1305 | 0.844 | 0.854 | 0.041 | 0.031 | 0.074 | **0.895** |
| TS0 | rnafm_r17 | 1305 | 0.845 | 0.855 | 0.040 | 0.032 | 0.073 | **0.895** |
| TS0 | rnafm_r18 | 1305 | 0.845 | 0.855 | 0.040 | 0.032 | 0.073 | **0.895** |
| TS0 | rnafm_r21 | 1305 | 0.846 | 0.856 | 0.041 | 0.034 | 0.070 | **0.897** |
| bpRNA-new | rnafm | 5401 | 0.984 | 0.984 | 0.001 | 0.001 | 0.014 | **0.986** |
| bpRNA-new | rnafm_r16 | 5401 | 0.984 | 0.985 | 0.001 | 0.000 | 0.014 | **0.986** |
| bpRNA-new | rnafm_r17 | 5401 | 0.984 | 0.984 | 0.001 | 0.001 | 0.014 | **0.986** |
| bpRNA-new | rnafm_r18 | 5401 | 0.984 | 0.984 | 0.001 | 0.001 | 0.014 | **0.986** |
| bpRNA-new | rnafm_r21 | 5401 | 0.984 | 0.984 | 0.001 | 0.001 | 0.014 | **0.986** |
| CHANRG Test | rnafm | 13213 | 0.283 | 0.332 | 0.139 | 0.333 | 0.196 | **0.471** |
| CHANRG Test | rnafm_r16 | 13213 | 0.276 | 0.324 | 0.132 | 0.325 | 0.219 | **0.456** |
| CHANRG Test | rnafm_r17 | 13213 | 0.281 | 0.330 | 0.140 | 0.334 | 0.197 | **0.469** |
| CHANRG Test | rnafm_r18 | 13213 | 0.283 | 0.332 | 0.139 | 0.333 | 0.196 | **0.471** |
| CHANRG Test | rnafm_r21 | 13213 | 0.306 | 0.342 | 0.142 | 0.332 | 0.185 | **0.483** |
| GenA | rnafm | 12326 | 0.305 | 0.319 | 0.059 | 0.251 | 0.371 | **0.378** |
| GenA | rnafm_r16 | 12326 | 0.300 | 0.314 | 0.058 | 0.253 | 0.375 | **0.372** |
| GenA | rnafm_r17 | 12326 | 0.304 | 0.318 | 0.059 | 0.252 | 0.371 | **0.377** |
| GenA | rnafm_r18 | 12326 | 0.305 | 0.319 | 0.059 | 0.251 | 0.371 | **0.378** |
| GenA | rnafm_r21 | 12326 | 0.307 | 0.332 | 0.060 | 0.254 | 0.355 | **0.392** |
| GenC | rnafm | 4424 | 0.074 | 0.089 | 0.078 | 0.448 | 0.384 | **0.167** |
| GenC | rnafm_r16 | 4424 | 0.070 | 0.085 | 0.078 | 0.448 | 0.389 | **0.163** |
| GenC | rnafm_r17 | 4424 | 0.073 | 0.089 | 0.078 | 0.447 | 0.387 | **0.167** |
| GenC | rnafm_r18 | 4424 | 0.074 | 0.089 | 0.078 | 0.448 | 0.384 | **0.167** |
| GenC | rnafm_r21 | 4424 | 0.170 | 0.185 | 0.149 | 0.358 | 0.308 | **0.333** |
| GenF | rnafm | 1797 | 0.024 | 0.088 | 0.085 | 0.647 | 0.180 | **0.173** |
| GenF | rnafm_r16 | 1797 | 0.024 | 0.089 | 0.086 | 0.646 | 0.180 | **0.175** |
| GenF | rnafm_r17 | 1797 | 0.024 | 0.088 | 0.085 | 0.647 | 0.180 | **0.173** |
| GenF | rnafm_r18 | 1797 | 0.024 | 0.088 | 0.085 | 0.647 | 0.180 | **0.173** |
| GenF | rnafm_r21 | 1797 | 0.303 | 0.334 | 0.140 | 0.478 | 0.048 | **0.474** |
| pdb | rnafm | 1094 | 0.235 | 0.323 | 0.245 | 0.088 | 0.345 | **0.568** |
| pdb | rnafm_r16 | 1094 | 0.226 | 0.314 | 0.249 | 0.080 | 0.357 | **0.562** |
| pdb | rnafm_r17 | 1094 | 0.227 | 0.314 | 0.250 | 0.080 | 0.356 | **0.564** |
| pdb | rnafm_r18 | 1094 | 0.235 | 0.323 | 0.245 | 0.088 | 0.345 | **0.568** |
| pdb | rnafm_r21 | 1094 | 0.251 | 0.338 | 0.250 | 0.082 | 0.330 | **0.588** |
| designed_strong | rnafm | 6560 | 0.000 | 0.000 | 0.002 | 0.010 | 0.988 | **0.002** |
| designed_strong | rnafm_r16 | 6560 | 0.000 | 0.000 | 0.002 | 0.009 | 0.989 | **0.002** |
| designed_strong | rnafm_r17 | 6560 | 0.000 | 0.000 | 0.002 | 0.009 | 0.989 | **0.002** |
| designed_strong | rnafm_r18 | 6560 | 0.000 | 0.000 | 0.002 | 0.010 | 0.988 | **0.002** |
| designed_strong | rnafm_r21 | 6560 | 0.000 | 0.000 | 0.002 | 0.011 | 0.987 | **0.002** |
| designed_secondary | rnafm | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.998 | **0.001** |
| designed_secondary | rnafm_r16 | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.998 | **0.001** |
| designed_secondary | rnafm_r17 | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.998 | **0.001** |
| designed_secondary | rnafm_r18 | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.998 | **0.001** |
| designed_secondary | rnafm_r21 | 7455 | 0.000 | 0.000 | 0.001 | 0.004 | 0.996 | **0.001** |

Corpora: `rnafm` = RNAcentral 17.0 or 18.0 active (union; best guess: the 47-database releases), no length filter; `rnafm_r16` = RNAcentral 16.0 active, no length filter (registered lower bound); `rnafm_r17` = RNAcentral 17.0 active, no length filter; `rnafm_r18` = RNAcentral 18.0 active, no length filter; `rnafm_r21` = RNAcentral 21.0 active, no length filter (registered upper bound).
