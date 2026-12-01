# E5 for structRFM: pretraining exposure of the test sets

Fractions of each test split per exposure tier against structRFM's published pretraining corpus (`exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence, the primary definition, as for the other models).

| split | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed |
|---|---|---|---|---|---|---|---|
| TS0 | 1305 | 0.854 | 0.862 | 0.045 | 0.033 | 0.060 | **0.907** |
| bpRNA-new | 5401 | 0.984 | 0.984 | 0.001 | 0.001 | 0.014 | **0.985** |
| CHANRG Test | 13213 | 0.324 | 0.354 | 0.132 | 0.328 | 0.186 | **0.486** |
| GenA | 12326 | 0.387 | 0.395 | 0.071 | 0.266 | 0.267 | **0.467** |
| GenC | 4424 | 0.178 | 0.188 | 0.162 | 0.359 | 0.291 | **0.351** |
| GenF | 1797 | 0.434 | 0.436 | 0.115 | 0.406 | 0.043 | **0.551** |
| pdb | 1094 | 0.406 | 0.467 | 0.199 | 0.051 | 0.282 | **0.666** |
| designed_strong | 6560 | 0.000 | 0.000 | 0.002 | 0.013 | 0.985 | **0.002** |
| designed_secondary | 7455 | 0.000 | 0.000 | 0.001 | 0.001 | 0.999 | **0.001** |

Corpus: structRFM's published pretraining corpus (Zenodo 10.5281/zenodo.16754363, RNAcentral_512_SS_connects.csv: RNAcentral, <= 512 nt), every row incl. the authors' 5% validation split.
