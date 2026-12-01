#!/usr/bin/env bash
# 2026-11-28 post hoc: rerun rnaft.report --analysis (unchanged, same commands as run_all.sh) after scripts/link_auprc.py,
# into report_auprc/ (scratch), so threshold_free*.csv now merge the full-map AUPRC; then scripts compare and copy.
cd rna
export PYTHONPATH=rna
PY=/workers/worker_a/rna/.venv/bin/python
A=results/analysis_2026-11-28
D=/workers/worker_a/rna/data
(nice -n 10 $PY -m rnaft.report --runs-dir $A/bprna/runs --out-dir $A/bprna/report_auprc --data-root $D --analysis > $A/bprna_report_auprc.log 2>&1; echo "bprna report exit $?") &
(nice -n 10 $PY -m rnaft.report --dataset chanrg --train-subsample 30000 --runs-dir $A/chanrg/runs --out-dir $A/chanrg/report_auprc --data-root $D/chanrg --analysis > $A/chanrg_report_auprc.log 2>&1; echo "chanrg report exit $?") &
wait
