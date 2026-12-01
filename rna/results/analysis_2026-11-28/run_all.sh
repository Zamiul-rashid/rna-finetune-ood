#!/usr/bin/env bash
# Registered analysis (rnaft.report --analysis, rnaft.diagnostics) on the six-encoder run sets of 2026-11-28 (worker_a, CPU).
# Same commands as analysis_2026-11-25/run_all.sh, with local paths; the four jobs run in parallel.
# bpRNA gets --data-root /workers/worker_a/rna/data (sha256-identical to worker_f's rna/data; locally there is no rna/data).
cd rna
export PYTHONPATH=rna
PY=/workers/worker_a/rna/.venv/bin/python
A=results/analysis_2026-11-28
D=/workers/worker_a/rna/data
set -x
(nice -n 10 $PY -m rnaft.report --runs-dir $A/bprna/runs --out-dir $A/bprna/report --data-root $D --analysis > $A/bprna_report.log 2>&1; echo "bprna report exit $?") &
(nice -n 10 $PY -m rnaft.report --dataset chanrg --train-subsample 30000 --runs-dir $A/chanrg/runs --out-dir $A/chanrg/report --data-root $D/chanrg --analysis > $A/chanrg_report.log 2>&1; echo "chanrg report exit $?") &
(nice -n 10 $PY -m rnaft.diagnostics --runs-dir $A/bprna/runs --data-root $D --out-dir $A/bprna/diagnostics > $A/bprna_diag.log 2>&1; echo "bprna diagnostics exit $?") &
(nice -n 10 $PY -m rnaft.diagnostics --dataset chanrg --train-subsample 30000 --runs-dir $A/chanrg/runs --data-root $D/chanrg --out-dir $A/chanrg/diagnostics > $A/chanrg_diag.log 2>&1; echo "chanrg diagnostics exit $?") &
wait
