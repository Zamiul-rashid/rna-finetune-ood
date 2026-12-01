# E5 for RNAErnie: pretraining exposure of the test sets

Fraction of each test split exposed (exact/contained or >= 95% identity over >= 80% of the test sequence, the primary definition, as for the other models) per corpus column. RNAErnie's RNAcentral release is not stated by its authors: the `rnaernie_r*` columns are a length-filtered release bracket (inferred), `rnaernie_authors_file` is the file the authors publish.

| split | n | rnaernie_r16 | rnaernie_r17 | rnaernie_r18 | rnaernie_r21 | rnaernie_authors_file |
|---|---|---|---|---|---|---|
| TS0 | 1305 | 0.891 | 0.891 | 0.891 | 0.893 | 0.887 |
| bpRNA-new | 5401 | 0.986 | 0.985 | 0.985 | 0.985 | 0.984 |
| CHANRG Test | 13213 | 0.443 | 0.455 | 0.457 | 0.469 | 0.463 |
| GenA | 12326 | 0.371 | 0.376 | 0.377 | 0.390 | 0.389 |
| GenC | 4424 | 0.126 | 0.130 | 0.137 | 0.329 | 0.328 |
| GenF | 1797 | 0.142 | 0.140 | 0.140 | 0.465 | 0.465 |
| pdb | 1094 | 0.537 | 0.540 | 0.542 | 0.562 | 0.553 |
| designed_strong | 6560 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| designed_secondary | 7455 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |

Corpora: `rnaernie_r16` = RNAcentral 16 active, length < 512 (release bracket; sensitivity); `rnaernie_r17` = RNAcentral 17 active, length < 512 (release bracket; sensitivity); `rnaernie_r18` = RNAcentral 18 active, length < 512 (release bracket; sensitivity); `rnaernie_r21` = RNAcentral 21 active, length < 512 (release bracket; sensitivity); `rnaernie_authors_file` = authors' published pretraining FASTA pre_random_all.fasta, length < 512 (not verified to be the exact pretraining file).

Active sequences per release (all; length < 512): 16: 30,427,614; 20,489,003; 17: 26,129,714; 17,233,007; 18: 26,711,206; 17,645,949; 21: 29,757,033; 19,410,244. Closest to the authors' about 23 million: release 16.

Authors' file: 25,904,123 records, 17,992,815 shorter than 512 nt (0 empty).
