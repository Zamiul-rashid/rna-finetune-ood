# Overlap of the test sequences with the fine-tuning data

Same tiers as E5 (`rnaft/exposure.py`), with each training / validation set as the corpus. `overlap` = exact/contained or >= 95% identity over >= 80% of the test sequence. Identical sequences were already removed from each dataset's own eval splits by `rnaft.data` (cleaning step 4); containment and near matches were not.

| split | reference | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | overlap |
|---|---|---|---|---|---|---|---|---|
| TS0 | bprna_train | 1305 | 0.000 | 0.000 | 0.000 | 0.090 | 0.910 | **0.000** |
| TS0 | bprna_val | 1305 | 0.000 | 0.000 | 0.000 | 0.013 | 0.987 | **0.000** |
| TS0 | chanrg_train | 1305 | 0.087 | 0.090 | 0.052 | 0.172 | 0.686 | **0.142** |
| TS0 | chanrg_train30000 | 1305 | 0.036 | 0.038 | 0.023 | 0.120 | 0.820 | **0.061** |
| TS0 | chanrg_val | 1305 | 0.006 | 0.006 | 0.006 | 0.059 | 0.929 | **0.012** |
| bpRNA-new | bprna_train | 5401 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| bpRNA-new | bprna_val | 5401 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| bpRNA-new | chanrg_train | 5401 | 0.031 | 0.033 | 0.028 | 0.085 | 0.854 | **0.061** |
| bpRNA-new | chanrg_train30000 | 5401 | 0.014 | 0.016 | 0.012 | 0.042 | 0.930 | **0.028** |
| bpRNA-new | chanrg_val | 5401 | 0.002 | 0.002 | 0.002 | 0.011 | 0.986 | **0.003** |
| CHANRG Test | bprna_train | 13213 | 0.006 | 0.007 | 0.005 | 0.114 | 0.874 | **0.012** |
| CHANRG Test | bprna_val | 13213 | 0.001 | 0.001 | 0.000 | 0.011 | 0.988 | **0.001** |
| CHANRG Test | chanrg_train | 13213 | 0.000 | 0.000 | 0.105 | 0.548 | 0.347 | **0.105** |
| CHANRG Test | chanrg_train30000 | 13213 | 0.000 | 0.000 | 0.047 | 0.439 | 0.514 | **0.047** |
| CHANRG Test | chanrg_val | 13213 | 0.000 | 0.000 | 0.045 | 0.404 | 0.550 | **0.045** |
| GenA | bprna_train | 12326 | 0.012 | 0.012 | 0.007 | 0.056 | 0.925 | **0.019** |
| GenA | bprna_val | 12326 | 0.002 | 0.002 | 0.001 | 0.007 | 0.990 | **0.003** |
| GenA | chanrg_train | 12326 | 0.000 | 0.000 | 0.000 | 0.001 | 0.999 | **0.000** |
| GenA | chanrg_train30000 | 12326 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenA | chanrg_val | 12326 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenC | bprna_train | 4424 | 0.028 | 0.028 | 0.007 | 0.071 | 0.894 | **0.035** |
| GenC | bprna_val | 4424 | 0.005 | 0.005 | 0.000 | 0.015 | 0.980 | **0.005** |
| GenC | chanrg_train | 4424 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenC | chanrg_train30000 | 4424 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenC | chanrg_val | 4424 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenF | bprna_train | 1797 | 0.000 | 0.001 | 0.000 | 0.077 | 0.922 | **0.001** |
| GenF | bprna_val | 1797 | 0.000 | 0.000 | 0.000 | 0.001 | 0.999 | **0.000** |
| GenF | chanrg_train | 1797 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenF | chanrg_train30000 | 1797 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |
| GenF | chanrg_val | 1797 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** |

References: `bprna_train` = bpRNA-spot TR0 (bpRNA training split); `bprna_val` = bpRNA-spot VL0 (bpRNA validation split); `chanrg_train` = CHANRG Train, full; `chanrg_val` = CHANRG Validation; `chanrg_train<N>` = the family-stratified N-sequence subsample of CHANRG Train the runs train on.
