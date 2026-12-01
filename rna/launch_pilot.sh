#!/usr/bin/env bash
# Launch one worker's share of the pilot grid, detached, from worker_f. Every worker is reached through worker_a.
#
#   rna/launch_pilot.sh worker_a|worker_e|worker_c|worker_d [--dry-run]
#       0. refuse if rna/ has uncommitted or untracked changes (gitignored paths do not count): every result
#          file must name a commit that holds exactly the code it ran;
#       1. sync the code unless the worker's rna/.git_commit already equals HEAD: rsync worker_f -> a staging
#          copy on worker_a (cache/code_sync, so launching another worker never rewrites the code worker_a runs),
#          write HEAD into its .git_commit, then rsync staging -> the worker. A worker whose launch is still
#          running on another commit is refused instead of re-synced under the running grid;
#       2. on the worker: refuse if this launch is still running (pidfile) or data/venv are missing, print
#          other GPU processes, then start `python -m rnaft.grid --cells <its cells> --phase all` with
#          `setsid -f ... </dev/null`: screen for all its cells, then seeds for all its cells.
#          pidfile results/pilot/launch.pid (its process group; stop with kill -TERM -- -PID),
#          log results/pilot/launch.log (appended).
#       --dry-run syncs and prints the planned runs (rnaft.grid --dry-run) without starting anything.
#   rna/launch_pilot.sh status    commit, pidfile state, run-file count and last log lines on every worker
#   rna/launch_pilot.sh fetch     copy worker_c / worker_e / worker_d run files (JSON + .cand.npz sidecars) and logs into
#                                 worker_a's results/pilot/ (no --delete); then `python -m rnaft.report` on worker_a
#
# Cell assignment (rna/docs/smoke.md, "Proposed assignment"): whole cells, so each cell's seeds phase reads
# its own screen files on the same worker. Found by exhaustive search over all 4^10 assignments of the
# trained cells (vienna, CPU-only, stays on worker_a); it minimises the longest worker's GPU-hours at the epoch
# caps (30, random_init 60), from the measured 4090 epoch times and each worker's measured speed factor for
# light (onehot, frozen_*) and heavy (lora, full, random_init) cells. Every arm fits 12 GB (peak 8.5 GiB
# reserved at L = 512), so memory does not constrain the split.
# Result (4090-hours at the cap 39.0, expected 29.0): every worker about 12.2-12.6 h at the cap and
# 9.1-9.4 h at the expected epoch counts (factors light/heavy: worker_c 0.71/0.75, worker_d 0.70/0.76, worker_e 0.63/0.53).
# worker_e's measured per-cell factors for its frozen cells (0.57-0.63) make it the longest: ~13.0 h cap / 9.6 h expected.
set -euo pipefail

RNA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH=(ssh -o BatchMode=yes)
WORKER_A_ROOT=/workers/worker_a/rna
STAGE="$WORKER_A_ROOT/cache/code_sync"   # staging copy of the code on worker_a, rsynced to the workers
WORKERS="worker_a worker_c worker_e worker_d"
declare -A HOST=([worker_a]="" [worker_e]="user_e@worker_e" [worker_c]="user_c@worker_c" [worker_d]="worker_d")
declare -A ROOT=([worker_a]="$WORKER_A_ROOT" [worker_e]=/workers/worker_e/rna [worker_c]=/workers/worker_c/rna [worker_d]=/workers/worker_d/rna)
declare -A CELLS=(
  [worker_a]="rinalmo-mega:lora,rinalmo-mega:full,ernierna:lora,vienna"
  [worker_c]="rinalmo-mega:random_init"
  [worker_e]="rinalmo-mega:frozen_mix,rinalmo-mega:frozen_last,ernierna:frozen_mix,ernierna:frozen_last"
  [worker_d]="ernierna:random_init,ernierna:full,onehot"
)
EXCLUDES=(--exclude /data --exclude /cache --exclude /results --exclude /.venv --exclude /bin
          --exclude __pycache__ --exclude .pytest_cache --exclude /env_worker.log)

usage() { sed -n '2,24p' "$0" >&2; exit 2; }

# Run a bash script (read from stdin) on a worker; non-worker_a workers are reached through worker_a.
on_worker() {
  local worker="$1"
  if [ "$worker" = worker_a ]; then
    "${SSH[@]}" worker_a bash -s
  else
    "${SSH[@]}" worker_a "ssh -o BatchMode=yes ${HOST[$worker]} bash -s"
  fi
}

# Refuse to launch from a tree whose rna/ differs from HEAD (untracked files included, ignored paths not).
require_clean_tree() {
  local changes
  changes="$(git -C "$RNA_DIR" status --porcelain --untracked-files=all -- .)"
  if [ -n "$changes" ]; then
    echo "rna/ has uncommitted or untracked changes; commit them (or gitignore them) before launching:" >&2
    echo "$changes" >&2
    exit 1
  fi
}

# Prints "<commit in ROOT/.git_commit, or none> <running|stopped>" for a worker.
worker_state() {
  on_worker "$1" <<EOF
commit=\$(cat ${ROOT[$1]}/.git_commit 2>/dev/null || echo none)
pidfile=${ROOT[$1]}/results/pilot/launch.pid
if [ -f "\$pidfile" ] && kill -0 "\$(cat "\$pidfile")" 2>/dev/null; then echo "\$commit running"; else echo "\$commit stopped"; fi
EOF
}

sync_code() {
  local worker="$1" commit state
  commit="$(git -C "$RNA_DIR" rev-parse HEAD)"
  state="$(worker_state "$worker")"
  if [ "${state% *}" = "$commit" ]; then
    echo "$worker:${ROOT[$worker]} already has $commit; not re-synced"
    return
  fi
  if [ "${state#* }" = running ]; then
    echo "$worker is running a launch on ${state% *}; not syncing $commit under it (stop it or wait)" >&2
    exit 1
  fi
  "${SSH[@]}" worker_a "mkdir -p $STAGE"
  # Stage exactly the tracked files of HEAD (the tree is clean), so ignored local files never reach a worker.
  git -C "$RNA_DIR" ls-files -z | rsync -a --delete --from0 --files-from=- "$RNA_DIR/" "worker_a:$STAGE/"
  "${SSH[@]}" worker_a "echo $commit > $STAGE/.git_commit"
  if [ "$worker" = worker_a ]; then
    "${SSH[@]}" worker_a "rsync -a ${EXCLUDES[*]} $STAGE/ ${ROOT[$worker]}/"
  else
    "${SSH[@]}" worker_a "rsync -a ${EXCLUDES[*]} $STAGE/ ${HOST[$worker]}:${ROOT[$worker]}/"
  fi
  echo "synced code ($commit) to $worker:${ROOT[$worker]}"
}

launch() {
  local worker="$1" mode="$2"
  on_worker "$worker" <<EOF
set -euo pipefail
cd ${ROOT[$worker]}
for f in data/train.jsonl data/val.jsonl data/test_id.jsonl data/test_ood.jsonl .venv/bin/python; do
  [ -e "\$f" ] || { echo "missing \$f on $worker; run env_worker.sh and copy data/ first" >&2; exit 1; }
done
mkdir -p results/pilot cache/tmp
export HF_HOME=\$PWD/cache/hf HF_HUB_OFFLINE=1 TMPDIR=\$PWD/cache/tmp
GRID=".venv/bin/python -m rnaft.grid --cells ${CELLS[$worker]} --phase all"
if [ "$mode" = dry-run ]; then \$GRID --dry-run || true; exit 0; fi  # blocked seeds are expected here
if [ -f results/pilot/launch.pid ] && kill -0 "\$(cat results/pilot/launch.pid)" 2>/dev/null; then
  echo "$worker: already running (pid \$(cat results/pilot/launch.pid)); not launching" >&2; exit 1
fi
echo "GPU processes on $worker now:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
setsid -f bash -c "echo \\\$\\\$ > results/pilot/launch.pid; exec \$GRID" >> results/pilot/launch.log 2>&1 < /dev/null
sleep 2
echo "$worker: launched pid \$(cat results/pilot/launch.pid), log ${ROOT[$worker]}/results/pilot/launch.log"
EOF
}

status() {
  local worker
  for worker in $WORKERS; do
    echo "== $worker (${ROOT[$worker]})"
    on_worker "$worker" <<EOF || true
cd ${ROOT[$worker]}
echo "code: \$(cat .git_commit 2>/dev/null || echo 'no .git_commit')"
pid=\$(cat results/pilot/launch.pid 2>/dev/null || echo none)
if [ "\$pid" != none ] && kill -0 "\$pid" 2>/dev/null; then echo "running pid \$pid"; else echo "not running (pidfile: \$pid)"; fi
echo "run files: \$(ls results/pilot/runs/*.json 2>/dev/null | wc -l), candidate sidecars: \$(ls results/pilot/runs/*.cand.npz 2>/dev/null | wc -l)"
tail -n 3 results/pilot/launch.log 2>/dev/null || true
EOF
  done
}

fetch() {
  local worker
  for worker in $WORKERS; do
    [ "$worker" = worker_a ] && continue
    "${SSH[@]}" worker_a "mkdir -p $WORKER_A_ROOT/results/pilot/runs $WORKER_A_ROOT/results/pilot/logs && \
      rsync -a --exclude '.*' ${HOST[$worker]}:${ROOT[$worker]}/results/pilot/runs/ $WORKER_A_ROOT/results/pilot/runs/ && \
      rsync -a ${HOST[$worker]}:${ROOT[$worker]}/results/pilot/launch.log $WORKER_A_ROOT/results/pilot/logs/$worker.log"
    echo "fetched $worker run files into worker_a:$WORKER_A_ROOT/results/pilot/runs"
  done
}

main() {
  [ $# -ge 1 ] || usage
  case "$1" in
    status) status ;;
    fetch) fetch ;;
    worker_a|worker_e|worker_c|worker_d)
      local mode=run
      [ "${2:-}" = --dry-run ] && mode=dry-run
      require_clean_tree
      sync_code "$1"
      launch "$1" "$mode" ;;
    *) usage ;;
  esac
}

main "$@"
