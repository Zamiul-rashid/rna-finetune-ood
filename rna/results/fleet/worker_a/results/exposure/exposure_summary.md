# E5: pretraining exposure of the test sets

Fractions of each test split per exposure tier (README section 9; tiers fixed before any model score was stratified). `exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence (the primary definition). Family columns: fraction of the split's Rfam families with >= 1 / >= 10 corpus sequences annotated to the family (CHANRG only; bpRNA has no family labels).

| split | corpus | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed | fam >= 1 | fam >= 10 | families |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TS0 | ernierna | 1305 | 0.846 | 0.855 | 0.038 | 0.032 | 0.074 | **0.893** | - | - | - |
| TS0 | rinalmo | 1305 | 0.967 | 0.971 | 0.023 | 0.002 | 0.005 | **0.994** | - | - | - |
| bpRNA-new | ernierna | 5401 | 0.984 | 0.984 | 0.001 | 0.001 | 0.014 | **0.986** | - | - | - |
| bpRNA-new | rinalmo | 5401 | 0.999 | 0.999 | 0.001 | 0.000 | 0.000 | **1.000** | - | - | - |
| CHANRG Test | ernierna | 13213 | 0.306 | 0.339 | 0.137 | 0.331 | 0.193 | **0.476** | 0.98 | 0.94 | 768 |
| CHANRG Test | rinalmo | 13213 | 0.355 | 0.389 | 0.142 | 0.309 | 0.161 | **0.530** | 0.99 | 0.98 | 768 |
| GenA | ernierna | 12326 | 0.307 | 0.331 | 0.060 | 0.253 | 0.356 | **0.391** | 0.94 | 0.68 | 250 |
| GenA | rinalmo | 12326 | 0.402 | 0.425 | 0.064 | 0.268 | 0.244 | **0.489** | 1.00 | 0.76 | 250 |
| GenC | ernierna | 4424 | 0.170 | 0.183 | 0.147 | 0.355 | 0.315 | **0.330** | 0.64 | 0.61 | 44 |
| GenC | rinalmo | 4424 | 0.379 | 0.399 | 0.146 | 0.309 | 0.145 | **0.546** | 0.75 | 0.73 | 44 |
| GenF | ernierna | 1797 | 0.303 | 0.331 | 0.134 | 0.480 | 0.055 | **0.465** | 0.90 | 0.90 | 10 |
| GenF | rinalmo | 1797 | 0.422 | 0.432 | 0.122 | 0.403 | 0.043 | **0.554** | 1.00 | 1.00 | 10 |

Corpora: `ernierna` = RNAcentral 21.0 active, length <= 1024; `rinalmo` = RNAcentral 22.0 active + Rfam 14.9 Rfam.fa, length 16-8192 (nt, Ensembl not searched: lower bound).
