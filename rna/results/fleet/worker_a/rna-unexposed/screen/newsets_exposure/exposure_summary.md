# E5: pretraining exposure of the test sets

Fractions of each test split per exposure tier (README section 9; tiers fixed before any model score was stratified). `exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence (the primary definition). Family columns: fraction of the split's Rfam families with >= 1 / >= 10 corpus sequences annotated to the family (CHANRG only; bpRNA has no family labels).

| split | corpus | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed | fam >= 1 | fam >= 10 | families |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pdb | ernierna | 1094 | 0.251 | 0.332 | 0.248 | 0.072 | 0.348 | **0.580** | - | - | - |
| pdb | rinalmo | 1094 | 0.307 | 0.395 | 0.250 | 0.071 | 0.283 | **0.645** | - | - | - |
| designed_strong | ernierna | 6560 | 0.000 | 0.000 | 0.002 | 0.011 | 0.987 | **0.002** | - | - | - |
| designed_strong | rinalmo | 6560 | 0.000 | 0.000 | 0.002 | 0.014 | 0.983 | **0.002** | - | - | - |
| designed_secondary | ernierna | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.999 | **0.001** | - | - | - |
| designed_secondary | rinalmo | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.997 | **0.001** | - | - | - |

Corpora: `ernierna` = RNAcentral 21.0 active, length <= 1024; `rinalmo` = RNAcentral 22.0 active + Rfam 14.9 Rfam.fa, length 16-8192 (nt, Ensembl not searched: lower bound).
