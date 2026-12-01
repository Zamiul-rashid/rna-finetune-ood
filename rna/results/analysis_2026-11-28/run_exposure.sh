#!/usr/bin/env bash
# E5 stratified analysis (registered module rnaft.exposure analyze), six encoders. RNAErnie's table: the derived copy
# of scripts/rnaernie_exposure_table.py (rnaernie := rnaernie_authors_file); then corpus_basis of its rows corrected.
cd rna/results/analysis_2026-11-28
export PYTHONPATH=rna
PY=/workers/worker_a/rna/.venv/bin/python
F=rna/results/fleet
T="--table $F/worker_a/results/exposure/exposure_sequences.csv --extra-table $F/worker_c/e5_rnafm/exposure_sequences.csv --extra-table $F/worker_c/e5_structrfm/exposure_sequences.csv --extra-table exposure_inputs/rnaernie_exposure_sequences_authors_as_primary.csv"
(nice -n 10 $PY -m rnaft.exposure analyze --runs-dir runs_bprna $T --out exposure_bprna > exposure_bprna.log 2>&1; echo "exit $?" >> exposure_bprna.log; $PY scripts/rnaernie_exposure_table.py fix exposure_bprna >> exposure_bprna.log 2>&1) &
(nice -n 10 $PY -m rnaft.exposure analyze --runs-dir runs_chanrg --train-subsample 30000 --data-root /workers/worker_a/rna/data/chanrg $T --out exposure_chanrg > exposure_chanrg.log 2>&1; echo "exit $?" >> exposure_chanrg.log; $PY scripts/rnaernie_exposure_table.py fix exposure_chanrg >> exposure_chanrg.log 2>&1) &
wait
