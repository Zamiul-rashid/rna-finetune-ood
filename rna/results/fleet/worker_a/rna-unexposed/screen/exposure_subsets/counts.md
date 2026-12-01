# E5 set 2: unexposed subsets of the test splits

From `exposure_sequences.csv, sha256 35f326c93b8c5d25` (`python -m rnaft.exposure subset`). Tiers as fixed in `rnaft/exposure.py` before any model score was stratified. `none_ernierna` = tier none against the ERNIE-RNA corpus; `none_rinalmo` = tier none against the RiNALMo corpus; `none_both` = tier none against both corpora; `unexposed_primary_both` = not exposed by the primary definition (exact/contained or >=95%/80%) in either corpus. Families: Rfam families covered (CHANRG and labelled extra sets; bpRNA has no labels).

| split | subset | n | of split | fraction | families | of families |
|---|---|---|---|---|---|---|
| TS0 | none_ernierna | 97 | 1305 | 0.074 | - | - |
| TS0 | none_rinalmo | 6 | 1305 | 0.005 | - | - |
| TS0 | none_both | 6 | 1305 | 0.005 | - | - |
| TS0 | unexposed_primary_both | 8 | 1305 | 0.006 | - | - |
| bpRNA-new | none_ernierna | 75 | 5401 | 0.014 | - | - |
| bpRNA-new | none_rinalmo | 0 | 5401 | 0.000 | - | - |
| bpRNA-new | none_both | 0 | 5401 | 0.000 | - | - |
| bpRNA-new | unexposed_primary_both | 1 | 5401 | 0.000 | - | - |
| CHANRG Test | none_ernierna | 2548 | 13213 | 0.193 | 395 | 768 |
| CHANRG Test | none_rinalmo | 2126 | 13213 | 0.161 | 364 | 768 |
| CHANRG Test | none_both | 2126 | 13213 | 0.161 | 364 | 768 |
| CHANRG Test | unexposed_primary_both | 6206 | 13213 | 0.470 | 556 | 768 |
| GenA | none_ernierna | 4391 | 12326 | 0.356 | 155 | 250 |
| GenA | none_rinalmo | 3005 | 12326 | 0.244 | 133 | 250 |
| GenA | none_both | 3005 | 12326 | 0.244 | 133 | 250 |
| GenA | unexposed_primary_both | 6304 | 12326 | 0.511 | 154 | 250 |
| GenC | none_ernierna | 1392 | 4424 | 0.315 | 33 | 44 |
| GenC | none_rinalmo | 642 | 4424 | 0.145 | 28 | 44 |
| GenC | none_both | 642 | 4424 | 0.145 | 28 | 44 |
| GenC | unexposed_primary_both | 2009 | 4424 | 0.454 | 35 | 44 |
| GenF | none_ernierna | 98 | 1797 | 0.055 | 8 | 10 |
| GenF | none_rinalmo | 77 | 1797 | 0.043 | 7 | 10 |
| GenF | none_both | 77 | 1797 | 0.043 | 7 | 10 |
| GenF | unexposed_primary_both | 802 | 1797 | 0.446 | 8 | 10 |
