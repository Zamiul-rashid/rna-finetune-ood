# Case studies: selection and decoded structures

The paper's case-study figures `fig_cases` (appendix, `fig:7`) and `fig_sup_cases_a` / `fig_sup_cases_b`
(supplement) use the cases selected here. The selection rule was approved by the owner on 2026-11-28, after the
results had been seen.

```bash
/workers/worker_a/rna/.venv/bin/python rna/paper-tmlr/scripts/make_cases.py        # writes cases.csv, cases.json (CPU)
rna/paper-tmlr/.venv-fig/bin/python rna/paper-tmlr/scripts/make_figures.py fig_cases fig_sup_cases   # draws them
```

`make_cases.py` needs the training venv, because it uses the ViennaRNA Python module 2.8.0, the version of the
stored run. The figure script needs only `cases.json`.

## Rule (verbatim, owner 2026-11-28)

Candidates are the CHANRG OOD test sequences (GenA, GenC and GenF pooled) of 60 to 150 nt. For one encoder, d =
seed-averaged per-sequence F1 of the last layer probe minus that of full fine-tuning, both at their selected learning
rate with the kept seeds (the same per-sequence values fig_sup_perseq uses). Three cases per encoder: the candidate
whose d is nearest to the median of d, then nearest to the 95th percentile, then nearest to the 5th percentile
(percentiles over the candidate set of that encoder; nearest by absolute distance; ties broken by sequence id in
sorted order). At most one case per family: pick in the order median, 95th, 5th and skip a candidate whose family is
already used. bpRNA-new is left out because it has no family labels.

**Secondary tie rule, added on 2026-11-28.** The first selection found 674 to 723 candidates tied at a median of
exactly zero for RiNALMo-micro, RNAErnie and structRFM, and the sequence-id tie-break gave all three the same
sequence. The owner then added this rule, which applies to all three roles and all encoders. Among the candidates
tied for nearest to the target percentile of d (the same |d - q| within 1e-9), take the one whose mean F1 over the
two arms (probe and full fine-tuning, seed-averaged) is nearest to the median of that mean over the candidate set.
Remaining ties go by sequence id.
- The rule changes only the three median cases that had ties, those of RiNALMo-micro, RNAErnie and structRFM.
  Every other pick, all three ERNIE-RNA cases included, was unique (`n_tied` = 1) and stays as it was.

**Choices stated by the owner.**
- Percentiles use numpy's default (linear interpolation).
- The family label is the Rfam accession (`meta.family` of the prepared CHANRG splits).
- The one-family limit applies within each encoder.
- Lengths are inclusive (60 and 150 nt are candidates).
- Sequence ids are unique across GenA, GenC and GenF.
- There are 8,135 candidates.

## Drawn structures

Each arm is drawn from its seed-0 run at the selected learning rate: last layer probe, LoRA, LP-FT and full
fine-tuning, decoded from the run's `.cand.npz` sidecar at the run's own threshold (logic of
`rna/paper-tmlr/scripts/make_precision_recall.py`). ViennaRNA is regenerated with `RNA.fold` and the default
parameters, as in `rnaft.baselines`. For every drawn structure, ViennaRNA included, the recomputed per-sequence F1
equals the stored `per_seq_f1` within 1e-6 (asserted; the largest difference is 0).

**Float16 resolution (owner, 2026-11-28, option a).** The sidecar stores logits as float16. When a decoded F1 misses
the stored one, only pairs whose logit lies within one float16 step of the cut are moved to the other side. The
script takes the fewest moves that reproduce the stored F1 and asserts that this choice is unique. One pair was
moved:

| run | sequence | pair (0-based i, j) | logit (float16) | cut | side taken |
|---|---|---|---|---|---|
| rinalmo-micro__full__lr0.0001__s0__tr30000 | CP000482.1_935247-935365 (GenA) | (40, 62) | 5.08594 | 5.08474 | not predicted |

The float16 step at this cut is 0.0039. The column `resolved_pairs` of `cases.csv` records the same move.

## Files

- `cases.csv`: one row per case. The columns are encoder, role (median, p95, p05), split, family, seq_id, length,
  d, target (the percentile value aimed at), n_tied (candidates tied at the nearest distance), mean_f1_probe_full,
  n_ref_pairs, then F1, precision, recall and the number of predicted pairs for ViennaRNA and each arm (seed 0), and
  resolved_pairs.
- `cases.json`: the same cases with the sequence, the reference pairs and the predicted pairs of every column.
