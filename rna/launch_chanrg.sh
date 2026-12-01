#!/usr/bin/env bash
# Launch the CHANRG full run and the bpRNA extras, detached, from worker_f. Every worker is reached through worker_a.
# Plan, costs and schedule: rna/docs/chanrg_runplan.md. Run only after the bpRNA pilot has finished and its run
# files have been gathered on worker_a (rna/launch_pilot.sh fetch): the transfer cells read the pilot's LR screen.
#
#   rna/launch_chanrg.sh worker_c|worker_d|worker_e [--dry-run]     the worker's static cells (CELLS), then its tails
#       (worker_g, worker_g2..6: leftover cells only, see WORKER_G below)
#       0. refuse if rna/ has uncommitted or untracked changes (gitignored paths do not count);
#       1. data: data/chanrg/*.jsonl on the worker must exist and match worker_a's prepared copy
#          (worker_a:/workers/worker_a/rna-dev/data/chanrg, md5); otherwise print the rsync command that copies the prepared
#          files (never the HF dataset cache or token) and stop (a dry-run only warns);
#       2. refuse a busy worker, whatever commit it has (a pilot, CHANRG or reproduction pidfile alive, or any
#          `python -m rnaft` process running in its root); then sync the code as launch_pilot.sh does (tracked
#          files of HEAD -> a staging copy on worker_a -> the worker, .git_commit = HEAD), unless it already has HEAD;
#       3. copy the gathered pilot screen files (seed-0 JSONs of worker_a:/workers/worker_a/rna/results/pilot/runs) into the
#          worker's results/chanrg/pilot_screen, the --lr-from of the transfer commands;
#       4. on the worker: check venv, data and model cache, plan every transfer from the pilot screen with
#          --dry-run and refuse if a screen is incomplete, then start, with `setsid -f ... </dev/null`, one process
#          group that runs each cell's commands (cell_commands) in CELLS order, bpRNA cells first, then the
#          tails (TAILS: WiSE-FT and representation drift of every run with a checkpoint, rnaft.wiseft and
#          rnaft.drift; they skip finished outputs). pidfile results/chanrg/launch.pid (stop with
#          kill -TERM -- -PID), log results/chanrg/launch.log.
#       --dry-run does steps 0-3 and prints the planned runs without starting anything.
#   rna/launch_chanrg.sh leftover <worker> [--dry-run]   hand the first free GPU one cell of the leftover queue
#       The worker must be idle. First the gate files (the RNA-FM seed-0 screen runs, GATE_SYNC_WORKERS) are copied to
#       worker_a. Then, under an flock on worker_a, the first LEFTOVER cell not yet in the claim ledger
#       (worker_a:/workers/worker_a/rna/results/chanrg/leftover_claims.tsv) that the worker may run and whose gate is open is appended
#       to the ledger and launched there exactly as a static cell (steps 0-4). A worker skips the cells of its SKIP
#       entry (worker_e: SLOW_SKIP, RNAFM_WORKER_E_SKIP, STRUCTRFM_WORKER_E_SKIP, RNAERNIE_WORKER_E_SKIP; the worker_g roots: SLOW_SKIP). A cell is never handed out twice;
#       `release <cell>` deletes its claim after a worker died, so it can be handed out again. When cells remain that
#       the worker may run but all wait on a gate, it says "nothing claimable ... now" (not "nothing left"), so
#       ~/ops/roll_leftover.sh retries it on its next tick instead of retiring the worker.
#   rna/launch_chanrg.sh repro [--trial] [--dry-run]     the CHANRG reproduction on worker_a (E4), detached:
#       python -m rnaft.chanrg_repro $REPRO_ARGS (default below; --trial adds --trial-steps 20, the memory trial),
#       pidfile results/chanrg_repro/launch.pid, log results/chanrg_repro/launch.log. worker_a runs nothing else until
#       it ends; then `leftover worker_a`.
#   rna/launch_chanrg.sh vienna [--dry-run]   E6 on worker_a from the committed code: ViennaRNA RNAfold on the CHANRG
#       eval splits (CPU, ~2 min, foreground, nice), written to worker_a:/workers/worker_a/rna/results/chanrg/runs (skipped if the
#       file exists). Syncs HEAD to worker_a first unless worker_a already has it (refused if worker_a is busy at another commit).
#   rna/launch_chanrg.sh status    commit, launch and reproduction state, run, checkpoint, WiSE-FT and drift
#                                  counts, last log lines on every worker, and the leftover ledger (an unreachable
#                                  OPTIONAL_WORKERS root, i.e. worker_g, only warns)
#   rna/launch_chanrg.sh fetch [--checkpoints]   copy worker_c / worker_e / worker_d results (CHANRG runs, bpRNA extras,
#                                  wiseft/ and drift/ outputs, logs) into worker_a's results/ (no --delete). Checkpoints
#                                  (*.safetensors) stay on the workers unless --checkpoints is given. Then on worker_a:
#                                  `python -m rnaft.report --dataset chanrg --train-subsample 30000`, `python -m
#                                  rnaft.report`, and the drift analyses (docs/chanrg_runplan.md, section 4).
#                                  Warns if worker_a has no CHANRG vienna run (then: `vienna`); an unreachable
#                                  worker_g only warns
#
# WORKER_G (worker_g, a shared RTX PRO 6000 96 GB that also serves an llama-server; available 2026-11-21 17:15 to the hard
# stop Sun Nov 22 09:30 (fleet clock); rna/docs/worker_g_2026-11-21.md): leftover cells only, never SLOW_SKIP (~16 h cells
# that would not finish in the window). Several cells run at once, one worker root each, because the launcher allows
# one launch per root: worker_g is /workers/worker_g/rna, worker_gN is /workers/worker_g/rna/wk/worker_gN, whose .venv, cache and
# data are symlinks to worker_g's (set up by hand once; the code and results are per root). A root's busy check
# ignores processes in the roots nested under it. WORKER_G_HOST overrides the address (default: the tailnet one).
#
# Cell kinds (cell_commands): a CHANRG transfer cell (frozen_last, frozen_mix, lora, random_init of a pilot model,
# or onehot: seeds 0-2 at the pilot's val-best LR); a CHANRG screen cell, `full` and `lp_ft` of every model (own
# 3-LR seed-0 screen on CHANRG, LR chosen on CHANRG val, then seeds 1-2 at it: the two arms of the key contrast are
# selected alike); a RiNALMo-micro chain (bpRNA screen of its arm, then its CHANRG cell (transfer from that screen;
# `full` screens on CHANRG), then the bpRNA seeds 1-2); `bprna/M:lp_ft` (bpRNA LP-FT screen and seeds);
# `bprna/M:full` (3 bpRNA seeds at the pilot's val-best LR, then seed 0 at full's two other LRs, into
# results/pilot/runs_ckpt: E8's LR-driven variation) and `bprna/M:lora` (3 seeds at the pilot's LR);
# `bprna/M:lora_r4` and `bprna/M:lora_r64` (LoRA rank sensitivity: each rank's own 3-LR screen on bpRNA val, then
# seeds 1-2, into results/pilot/runs as lp_ft). bpRNA extras always save checkpoints (--checkpoint-arms all); CHANRG
# runs save them by default; the micro chain's bpRNA runs do not.
# E10 (README section 6, TMLR review gaps; bpRNA, no checkpoints, at the end of the leftover queue):
# `e10a/M:full` (seeds 1-2 at full's two LRs validation did not select, 1e-5 and 3e-5) and `e10b/M:full` (full at
# 3e-6, seeds 0-2), both by the grid's `list` phase into results/pilot/e10/runs, so they never enter a screen's LR
# choice; `e10c/M:arm` (the primary-contrast arms frozen_last, lp_ft, full at the pilot's val-best LR, seeds 0-2,
# into results/pilot/e10_gpu/runs) only on an RTX 4080 SUPER: every worker outside E10_GPU_WORKERS skips them, the
# grid re-checks the card (--require-gpu), and a cell is claimable only once worker_a's results/pilot/runs holds its 3 seed-0 screen
# runs (lp_ft's bpRNA screens arrive there with `fetch`).
# Replacement seed (2026-11-24; README section 9, addendum): `repl/M:arm` trains seed 3 of a bpRNA cell at its selected
# LR by the grid's `list` phase into results/pilot/replace/runs, a directory no registered table or screen reads; only
# on an RTX 4080 SUPER, the card of the cell's original seeds (same skip and --require-gpu as e10c).
#
# RNA-FM (2026-11-23; README section 6, docs/chanrg_runplan.md section 10): the fourth model with the primary models'
# full treatment, run as separately claimable pieces of the leftover queue (rnafm_commands, RNAFM_* below), into the
# standard run directories: `rnafm/bprna-lr<LR>:<arm>` (one bpRNA screen run, seed 0; full, lora and lp_ft with
# checkpoints, as the E2 cells), `rnafm/bprna-seeds:<arm>` (bpRNA seeds 1-2 at the val-best LR of that screen, read from
# worker_a's copy in results/chanrg/pilot_screen), `rnafm/chanrg-lr<LR>:<full|lp_ft>` (one CHANRG screen run),
# `rnafm/chanrg-s<k>:<arm>` (one CHANRG seed: for full and lp_ft at the CHANRG screen's val-best LR, read from worker_a's
# copy of that screen in RNAFM_CHANRG_SCREEN; for the other arms a transfer from the bpRNA screen). A seeds or
# transfer piece is claimable only when worker_a holds every run of the screen it reads (gate_files); the gate files reach
# worker_a through `leftover` itself (sync_gate_files). Each launch runs TAILS, which skip finished outputs, so WiSE-FT and
# drift follow every checkpoint wherever it was written.
# structRFM (2026-11-25; docs/chanrg_runplan.md section 11, docs/structrfm_note.md): the fifth model, the same 48 pieces as RNA-FM under the prefix `structrfm/`
# (same arms, LR grids, checkpointing, gates and tails; late_commands and gate_files serve both models), appended at
# the very end of the leftover queue. Its CHANRG screen copy is results/chanrg/structrfm_chanrg_screen.
# RNAErnie (2026-11-25; docs/chanrg_runplan.md section 12, docs/rnaernie_note.md): the sixth model, the same 48 pieces
# under the prefix `rnaernie/`, appended after structRFM's. Its CHANRG screen copy is results/chanrg/rnaernie_chanrg_screen.
#
# Assignment (docs/chanrg_runplan.md, section 3): worker_a runs only the reproduction, then the leftover queue. The core
# cells (ERNIE-RNA and RiNALMo-mega x 6 arms, onehot, the bpRNA LP-FT and full re-runs) are split over worker_c, worker_d and
# worker_e by an exhaustive branch-and-bound that minimises the longest worker at the epoch caps: worker_c / worker_d / worker_e
# 75.7 / 74.6 / 75.9 h at the cap, 68.6 / 67.7 / 68.8 h expected. RiNALMo-micro, the bpRNA lora re-runs and, last,
# the two LoRA rank cells form the leftover queue (79.9 4090-hours), drained by whichever GPU frees first. Every arm
# fits 12 GB (peak 8.5 GiB reserved at L = 512).
set -euo pipefail

RNA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH=(ssh -o BatchMode=yes)
WORKER_A_ROOT=/workers/worker_a/rna
DEV_DATA=/workers/worker_a/rna-dev/data/chanrg    # the prepared CHANRG split files (jsonl), copied to workers
PILOT_RUNS="$WORKER_A_ROOT/results/pilot/runs"      # the gathered bpRNA pilot runs (launch_pilot.sh fetch)
STAGE="$WORKER_A_ROOT/cache/code_sync_chanrg"       # staging copy of the code on worker_a (not the pilot launcher's)
WORKERS="worker_a worker_c worker_e worker_d"
declare -A HOST=([worker_a]="" [worker_e]="user_e@worker_e" [worker_c]="user_c@worker_c" [worker_d]="worker_d")
declare -A ROOT=([worker_a]="$WORKER_A_ROOT" [worker_e]=/workers/worker_e/rna [worker_c]=/workers/worker_c/rna [worker_d]=/workers/worker_d/rna)
SLOW_SKIP="rinalmo-micro:lp_ft rinalmo-micro:random_init"   # never on worker_e (29-30 h on the 3080 Ti) nor worker_g
# RiNALMo-micro LP-FT on bpRNA (2026-11-26, owner): the one cell missing from the design grid, added after results
# were seen (a deviation, written as one in the paper); only worker_b (the 4090) claims it, see the SKIP loop below.
WORKER_B_ONLY="bprna/rinalmo-micro:lp_ft"
# RNA-FM (README section 6). Arms, the bpRNA pieces that save checkpoints, and each arm's LR grid exactly as
# rnaft.grid.LR_GRID formats it (f"{lr:g}"; tests/test_launch_chanrg.py checks they agree).
RNAFM_ARMS="lp_ft full frozen_last lora frozen_mix random_init"
RNAFM_CKPT_BPRNA="lp_ft full lora"
RNAFM_SCREENED="full lp_ft"   # screened on CHANRG; the other arms transfer the LR of their bpRNA screen
declare -A RNAFM_LRS=([frozen_last]="0.0003 0.001 0.003" [frozen_mix]="0.0003 0.001 0.003" [lora]="0.0001 0.0003 0.001"
                      [full]="1e-05 3e-05 0.0001" [lp_ft]="1e-05 3e-05 0.0001"
                      [random_init]="1e-05 3e-05 0.0001 0.0003 0.001")
RNAFM_CHANRG_SCREEN=results/chanrg/rnafm_chanrg_screen   # on a worker: worker_a's copy of RNA-FM's CHANRG seed-0 screens
RNAFM_CACHE=cache/hf/hub/models--multimolecule--rnafm   # checked only for a launch with an RNA-FM piece
# worker_e (3080 Ti, heavy factor 0.53) never takes an RNA-FM CHANRG random_init run (~8 h there; the schedule simulation
# in docs/chanrg_runplan.md section 10 finds no other skip needed: the long pieces come first in LEFTOVER)
RNAFM_WORKER_E_SKIP="rnafm/chanrg-s0:random_init rnafm/chanrg-s1:random_init rnafm/chanrg-s2:random_init"
# structRFM (2026-11-25): the RNA-FM pieces under the prefix structrfm/, with RNA-FM's arms, LR grids (RNAFM_LRS),
# checkpoint arms and CHANRG-screened arms. Its own weights cache and CHANRG screen copy; worker_e skips its CHANRG
# random_init runs for the same reason as RNA-FM's (~3.9 4090-h each, ~7.4 h on the 3080 Ti).
STRUCTRFM_CACHE=cache/hf/hub/models--heqin-zhu--structRFM   # checked only for a launch with a structRFM piece
STRUCTRFM_WORKER_E_SKIP="structrfm/chanrg-s0:random_init structrfm/chanrg-s1:random_init structrfm/chanrg-s2:random_init"
# RNAErnie (2026-11-25): likewise under the prefix rnaernie/; worker_e skips its CHANRG random_init runs (costed as
# structRFM's, ~3.9 4090-h each).
RNAERNIE_CACHE=cache/hf/hub/models--multimolecule--rnaernie   # checked only for a launch with an RNAErnie piece
RNAERNIE_WORKER_E_SKIP="rnaernie/chanrg-s0:random_init rnaernie/chanrg-s1:random_init rnaernie/chanrg-s2:random_init"
LATE_PREFIXES="rnafm structrfm rnaernie"   # the late models' piece prefixes (late_commands, gate_files, the syncs)
declare -A LATE_NAME=([rnafm]="RNA-FM" [structrfm]="structRFM" [rnaernie]="RNAErnie")   # prefix -> name in messages
GATE_SYNC_WORKERS="worker_c worker_d worker_e worker_b"   # workers whose RNA-FM seed-0 screen runs `leftover` copies to worker_a (worker_a: local)
declare -A SKIP=([worker_e]="$SLOW_SKIP $RNAFM_WORKER_E_SKIP $STRUCTRFM_WORKER_E_SKIP $RNAERNIE_WORKER_E_SKIP")   # per worker: leftover cells it never claims
E10_DIR=results/pilot/e10/runs
E10_GPU_DIR=results/pilot/e10_gpu/runs
E10_GPU=RTX_4080_SUPER   # rnaft.grid --require-gpu: the GPU name with "_" for spaces
E10_GPU_WORKERS="worker_c worker_d"
E10_MODELS="ernierna rinalmo-mega rinalmo-micro"
E10C_CELLS=""
for _m in ernierna rinalmo-mega; do for _a in frozen_last lp_ft full; do E10C_CELLS+="${E10C_CELLS:+ }e10c/$_m:$_a"; done; done
E10_QUEUE="${E10C_CELLS// /,}"
for _m in $E10_MODELS; do E10_QUEUE+=",e10a/$_m:full"; done
for _m in $E10_MODELS; do E10_QUEUE+=",e10b/$_m:full"; done
unset _m _a
REPL_DIR=results/pilot/replace/runs
REPL_SEED=3
REPL_CELLS="repl/rinalmo-mega:lp_ft"   # cells with a diverged run at the selected LR; each needs its LR in REPL_LR
declare -A REPL_LR=([repl/rinalmo-mega:lp_ft]=1e-4)
# E10c replacement seeds (2026-11-26, owner): RiNALMo-mega diverged on the RTX 4080 SUPER in full 1e-4 seeds 0, 1
# and lp_ft 1e-4 seed 2 (rnaft.divergence C2). The registered replacement rule, applied to part c: new seeds at
# the same LR on the same GPU model (the same seed is bit-identical there, so it would diverge again), into
# E10_GPU_DIR, where e10_summary.py pools every unflagged run. One try each; a new divergence is reported as is.
E10R_CELLS="e10r/rinalmo-mega:full e10r/rinalmo-mega:lp_ft"
declare -A E10R_SEEDS=([e10r/rinalmo-mega:full]=3,4 [e10r/rinalmo-mega:lp_ft]=3)
E10R_LR=1e-4
WORKER_G_HOST="${WORKER_G_HOST:-user_g@worker_g}"
WORKER_G_ROOT=/workers/worker_g/rna
WORKER_G_WORKERS="worker_g worker_g2 worker_g3 worker_g4 worker_g5 worker_g6"
for _w in $WORKER_G_WORKERS; do
  HOST[$_w]="$WORKER_G_HOST"
  if [ "$_w" = worker_g ]; then ROOT[$_w]="$WORKER_G_ROOT"; else ROOT[$_w]="$WORKER_G_ROOT/wk/$_w"; fi
  SKIP[$_w]="$SLOW_SKIP"
done
unset _w
WORKERS="$WORKERS $WORKER_G_WORKERS"
# worker_b (2026-11-23, owner): a second concurrent leftover job on worker_a's 4090 (24 GB; a job peaks at ~9 GB), like the
# worker_gN roots: its root is nested under worker_a's, .venv, cache and data are symlinks to worker_a's (set up by hand once),
# code and results are its own. No host: like worker_a it is local to worker_a (local_worker); `fetch` merges its results into
# worker_a's, and `leftover` copies its RNA-FM screen runs to worker_a (GATE_SYNC_WORKERS).
HOST[worker_b]=""
ROOT[worker_b]="$WORKER_A_ROOT/wk/worker_b"
WORKERS="$WORKERS worker_b"
for _w in $WORKERS; do   # E10c and the replacement seed run only on an RTX 4080 SUPER
  [[ " $E10_GPU_WORKERS " == *" $_w "* ]] || SKIP[$_w]="${SKIP[$_w]:-}${SKIP[$_w]:+ }$E10C_CELLS $REPL_CELLS $E10R_CELLS"
done
unset _w
for _w in $WORKERS; do   # WORKER_B_ONLY cells: every worker but worker_b skips them
  [ "$_w" = worker_b ] || SKIP[$_w]="${SKIP[$_w]:-}${SKIP[$_w]:+ }$WORKER_B_ONLY"
done
unset _w
OPTIONAL_WORKERS="$WORKER_G_WORKERS"   # status and fetch warn and go on when these are unreachable
declare -A CELLS=(
  [worker_a]=""
  [worker_c]="bprna/rinalmo-mega:lp_ft,rinalmo-mega:lp_ft,rinalmo-mega:random_init,ernierna:lora"
  [worker_d]="bprna/rinalmo-mega:full,bprna/ernierna:full,rinalmo-mega:full,ernierna:full,ernierna:random_init,rinalmo-mega:lora"
  [worker_e]="bprna/ernierna:lp_ft,ernierna:lp_ft,rinalmo-mega:frozen_mix,rinalmo-mega:frozen_last,ernierna:frozen_mix,ernierna:frozen_last,onehot"
)
# Leftover queue. History: at launch longest first (micro lp_ft, random_init, full, lora, frozen_mix, frozen_last, the
# bpRNA lora re-runs), then E9's LoRA rank cells (2026-11-21), then E10 (2026-11-22; E10_QUEUE: e10c, e10a, e10b).
# 2026-11-23 (RNA-FM, balanced schedule, docs/chanrg_runplan.md section 10): the five cells claimed by then stay first
# (a claimed cell is never handed out again, wherever it sits); every unclaimed cell is re-ordered, which the claim rule
# allows (claims key on names, and no name or command changed): first the RNA-FM gate pieces (its CHANRG screens, then
# its bpRNA screens, transfer arms first), so no seeds piece waits long on a gate; then everything else longest first
# (4090-hours at the cap in the comments), so the smallest pieces fill the end and the GPUs finish close together.
LEFTOVER="rinalmo-micro:lp_ft,rinalmo-micro:random_init,rinalmo-micro:full,rinalmo-micro:lora,rinalmo-micro:frozen_mix"
for _a in lp_ft full; do for _lr in ${RNAFM_LRS[$_a]}; do LEFTOVER+=",rnafm/chanrg-lr$_lr:$_a"; done; done
for _a in random_init lora frozen_mix frozen_last lp_ft full; do
  for _lr in ${RNAFM_LRS[$_a]}; do LEFTOVER+=",rnafm/bprna-lr$_lr:$_a"; done
done
unset _a _lr
LEFTOVER+=",${REPL_CELLS// /,}"   # 1.3; first after the gates (2026-11-24) so that it finishes before the analysis
LEFTOVER+=",bprna/rinalmo-mega:lora_r64,bprna/rinalmo-mega:lora_r4,rinalmo-micro:frozen_last"         # 6.3 5.7 5.3
LEFTOVER+=",rnafm/chanrg-s0:random_init,rnafm/chanrg-s1:random_init,rnafm/chanrg-s2:random_init"     # 4.3 each
LEFTOVER+=",rnafm/chanrg-s1:lp_ft,rnafm/chanrg-s2:lp_ft,e10c/rinalmo-mega:lp_ft,e10a/rinalmo-mega:full" # 3.9 3.9 3.9 3.7
LEFTOVER+=",bprna/rinalmo-mega:lora,e10c/rinalmo-mega:full,e10b/rinalmo-mega:full"                    # 3.4 2.8 2.8
LEFTOVER+=",rnafm/chanrg-s1:full,rnafm/chanrg-s2:full,rnafm/bprna-seeds:random_init,e10c/ernierna:lp_ft" # 2.7 2.7 2.5 2.4
LEFTOVER+=",e10a/ernierna:full,rnafm/bprna-seeds:lp_ft"                                                # 2.3 2.2
LEFTOVER+=",rnafm/chanrg-s0:lora,rnafm/chanrg-s1:lora,rnafm/chanrg-s2:lora"                          # 2.1 each
LEFTOVER+=",e10a/rinalmo-micro:full,e10c/ernierna:full,e10b/ernierna:full,bprna/ernierna:lora"       # 1.8 1.7 1.7 1.7
LEFTOVER+=",rnafm/bprna-seeds:full,e10b/rinalmo-micro:full"                                           # 1.5 1.4
LEFTOVER+=",rnafm/chanrg-s0:frozen_mix,rnafm/chanrg-s1:frozen_mix,rnafm/chanrg-s2:frozen_mix"        # 1.3 each
LEFTOVER+=",rnafm/bprna-seeds:lora,e10c/rinalmo-mega:frozen_last"                                     # 1.3 1.3
LEFTOVER+=",rnafm/chanrg-s0:frozen_last,rnafm/chanrg-s1:frozen_last,rnafm/chanrg-s2:frozen_last"     # 1.3 each
LEFTOVER+=",e10c/ernierna:frozen_last,rnafm/bprna-seeds:frozen_mix,rnafm/bprna-seeds:frozen_last"     # 1.1 0.7 0.7
# structRFM (2026-11-25, docs/chanrg_runplan.md section 11), appended after every existing cell (no existing cell moves),
# in RNA-FM's order: its gate pieces first (CHANRG screens, then bpRNA screens, transfer arms first), then the gated
# pieces longest first. Costs: 4090-hours at the cap with tails, at ERNIE-RNA's measured s/epoch (structRFM has its
# 12 x 768 shape and 4x FFN without its pairwise attention bias: conservative). A screen piece's figure leaves out the
# WiSE-FT tail that only the selected LR's run pays (CHANRG 0.41 h, bpRNA lp_ft / full 0.08 h).
for _a in lp_ft full; do   # CHANRG screen runs: lp_ft 3.3, full 2.0 each
  for _lr in ${RNAFM_LRS[$_a]}; do LEFTOVER+=",structrfm/chanrg-lr$_lr:$_a"; done
done
for _a in random_init lora frozen_mix frozen_last lp_ft full; do   # bpRNA screen runs: 1.1 0.6 0.35 0.35 1.0 0.6 each
  for _lr in ${RNAFM_LRS[$_a]}; do LEFTOVER+=",structrfm/bprna-lr$_lr:$_a"; done
done
unset _a _lr
LEFTOVER+=",structrfm/chanrg-s0:random_init,structrfm/chanrg-s1:random_init,structrfm/chanrg-s2:random_init" # 3.9 each
LEFTOVER+=",structrfm/chanrg-s1:lp_ft,structrfm/chanrg-s2:lp_ft"                                     # 3.7 3.7
LEFTOVER+=",structrfm/chanrg-s1:full,structrfm/chanrg-s2:full,structrfm/bprna-seeds:random_init"     # 2.4 2.4 2.3
LEFTOVER+=",structrfm/bprna-seeds:lp_ft"                                                             # 2.1
LEFTOVER+=",structrfm/chanrg-s0:lora,structrfm/chanrg-s1:lora,structrfm/chanrg-s2:lora"              # 1.9 each
LEFTOVER+=",structrfm/bprna-seeds:full"                                                              # 1.4
LEFTOVER+=",structrfm/chanrg-s0:frozen_mix,structrfm/chanrg-s1:frozen_mix,structrfm/chanrg-s2:frozen_mix" # 1.3 each
LEFTOVER+=",structrfm/chanrg-s0:frozen_last,structrfm/chanrg-s1:frozen_last,structrfm/chanrg-s2:frozen_last" # 1.3 each
LEFTOVER+=",structrfm/bprna-seeds:lora,structrfm/bprna-seeds:frozen_mix,structrfm/bprna-seeds:frozen_last" # 1.2 0.7 0.7
# bprna/rinalmo-micro:lp_ft (WORKER_B_ONLY): bpRNA LP-FT screen + seeds 1-2 like the other models' bprna/M:lp_ft,
# ~1 h per run on the 4090 (micro's CHANRG LP-FT s/step x 743 steps/epoch); ahead of RNAErnie's pieces.
LEFTOVER+=",$WORKER_B_ONLY"
LEFTOVER+=",${E10R_CELLS// /,}"   # E10c replacement seeds: full ~1 h x 2, lp_ft ~1.6 h on a 4080 SUPER
# RNAErnie (2026-11-25, docs/chanrg_runplan.md section 12), appended after every existing cell (after structRFM's), in
# the same order. Costs: structRFM's per-piece estimates, reused (RNAErnie has ERNIE-RNA's and structRFM's 12 x 768
# shape and 4x FFN, without ERNIE-RNA's pairwise attention bias; not timed). Screen pieces leave out the WiSE-FT tail
# as above.
for _a in lp_ft full; do   # CHANRG screen runs: lp_ft 3.3, full 2.0 each
  for _lr in ${RNAFM_LRS[$_a]}; do LEFTOVER+=",rnaernie/chanrg-lr$_lr:$_a"; done
done
for _a in random_init lora frozen_mix frozen_last lp_ft full; do   # bpRNA screen runs: 1.1 0.6 0.35 0.35 1.0 0.6 each
  for _lr in ${RNAFM_LRS[$_a]}; do LEFTOVER+=",rnaernie/bprna-lr$_lr:$_a"; done
done
unset _a _lr
LEFTOVER+=",rnaernie/chanrg-s0:random_init,rnaernie/chanrg-s1:random_init,rnaernie/chanrg-s2:random_init" # 3.9 each
LEFTOVER+=",rnaernie/chanrg-s1:lp_ft,rnaernie/chanrg-s2:lp_ft"                                      # 3.7 3.7
LEFTOVER+=",rnaernie/chanrg-s1:full,rnaernie/chanrg-s2:full,rnaernie/bprna-seeds:random_init"      # 2.4 2.4 2.3
LEFTOVER+=",rnaernie/bprna-seeds:lp_ft"                                                              # 2.1
LEFTOVER+=",rnaernie/chanrg-s0:lora,rnaernie/chanrg-s1:lora,rnaernie/chanrg-s2:lora"               # 1.9 each
LEFTOVER+=",rnaernie/bprna-seeds:full"                                                               # 1.4
LEFTOVER+=",rnaernie/chanrg-s0:frozen_mix,rnaernie/chanrg-s1:frozen_mix,rnaernie/chanrg-s2:frozen_mix" # 1.3 each
LEFTOVER+=",rnaernie/chanrg-s0:frozen_last,rnaernie/chanrg-s1:frozen_last,rnaernie/chanrg-s2:frozen_last" # 1.3 each
LEFTOVER+=",rnaernie/bprna-seeds:lora,rnaernie/bprna-seeds:frozen_mix,rnaernie/bprna-seeds:frozen_last" # 1.2 0.7 0.7
PILOT_MODELS="ernierna rinalmo-mega"   # models with a bpRNA pilot screen; rinalmo-micro screens in its chain
CHANRG_SCREEN_ARMS="full lp_ft"        # screened on CHANRG for every model: the key contrast is selected alike
BPRNA_SCREEN_ARMS="lp_ft lora_r4 lora_r64"   # bpRNA extras with their own bpRNA screen + seeds in results/pilot/runs
RES=results/chanrg
LR_FROM="$RES/pilot_screen"
LEDGER="$WORKER_A_ROOT/$RES/leftover_claims.tsv"
REPRO_RES=results/chanrg_repro
REPRO_ARGS="${REPRO_ARGS:---model rinalmo-mega --gradient-checkpoint --max-area 1000000}"
PY=".venv/bin/python -m"
GRID_CHANRG="rnaft.grid --dataset chanrg --train-subsample 30000"
TAILS="$PY rnaft.wiseft --runs-dir results/pilot/runs; $PY rnaft.wiseft --runs-dir results/pilot/runs_ckpt; \
$PY rnaft.drift --runs-dir results/pilot/runs; $PY rnaft.drift --runs-dir results/pilot/runs_ckpt; \
$PY rnaft.wiseft --runs-dir $RES/runs; $PY rnaft.drift --runs-dir $RES/runs"
DATA_FILES="train.jsonl val.jsonl test_id.jsonl test_genA.jsonl test_genC.jsonl test_genF.jsonl"
BPRNA_FILES="data/train.jsonl data/val.jsonl data/test_id.jsonl data/test_ood.jsonl"
MODEL_CACHE="cache/hf/hub/models--multimolecule--ernierna cache/hf/hub/models--multimolecule--rinalmo-mega cache/hf/hub/models--multimolecule--rinalmo-micro"
EXCLUDES=(--exclude /data --exclude /cache --exclude /results --exclude /.venv --exclude /bin
          --exclude __pycache__ --exclude .pytest_cache --exclude /env_worker.log)
PIDFILES="results/pilot/launch.pid $RES/launch.pid $REPRO_RES/launch.pid"

usage() { sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d' >&2; exit 2; }

# True for a worker that runs on worker_a itself (no HOST: worker_a and worker_b).
local_worker() { [ -z "${HOST[$1]:-}" ]; }

# Run a bash script (read from stdin) on a worker; non-worker_a workers are reached through worker_a.
on_worker() {
  local worker="$1"
  if local_worker "$worker"; then
    "${SSH[@]}" worker_a bash -s
  else
    "${SSH[@]}" worker_a "ssh -o BatchMode=yes ${HOST[$worker]} bash -s"
  fi
}

# True if an OPTIONAL_WORKERS root answers ssh from worker_a (always true for the others); warns otherwise.
reachable() {
  local worker="$1"
  [[ " $OPTIONAL_WORKERS " == *" $worker "* ]] || return 0
  if "${SSH[@]}" worker_a "ssh -o BatchMode=yes -o ConnectTimeout=15 ${HOST[$worker]} true" 2>/dev/null; then return 0; fi
  echo "WARNING: $worker (${HOST[$worker]}) is unreachable from worker_a; skipped" >&2
  return 1
}

# Destination prefix for an rsync run on worker_a: a local path for worker_a, host:path otherwise.
dest() { if local_worker "$1"; then echo "${ROOT[$1]}"; else echo "${HOST[$1]}:${ROOT[$1]}"; fi; }

# The shell commands (joined by "; ") that run one cell on a worker, from its root. See the header for the kinds.
cell_commands() {
  local cell="$1" model arm
  case "$cell" in
    e10a/*) echo "$PY rnaft.grid --cells ${cell#e10a/} --phase list --lrs 1e-5,3e-5 --seeds 1,2 --runs-dir $E10_DIR"; return ;;
    e10b/*) echo "$PY rnaft.grid --cells ${cell#e10b/} --phase list --lrs 3e-6 --seeds 0,1,2 --runs-dir $E10_DIR"; return ;;
    e10c/*) echo "$PY rnaft.grid --cells ${cell#e10c/} --phase transfer --lr-from $LR_FROM --runs-dir $E10_GPU_DIR --require-gpu $E10_GPU"; return ;;
    e10r/*) echo "$PY rnaft.grid --cells ${cell#e10r/} --phase list --lrs $E10R_LR --seeds ${E10R_SEEDS[$cell]} --runs-dir $E10_GPU_DIR --require-gpu $E10_GPU"; return ;;
    repl/*) echo "$PY rnaft.grid --cells ${cell#repl/} --phase list --lrs ${REPL_LR[$cell]} --seeds $REPL_SEED --runs-dir $REPL_DIR --require-gpu $E10_GPU"; return ;;
    rnafm/*|structrfm/*|rnaernie/*) late_commands "$cell"; return ;;
  esac
  if [[ "$cell" == bprna/* ]]; then
    cell="${cell#bprna/}"
    arm="${cell##*:}"
    if [[ " $BPRNA_SCREEN_ARMS " == *" $arm "* ]]; then   # lp_ft and the LoRA rank arms: screen, then seeds
      echo "$PY rnaft.grid --cells $cell --phase all --checkpoint-arms all"
    elif [ "$arm" = full ]; then
      # 3 seeds at the pilot's LR first (E7/E8's runs), then seed 0 at full's two other LRs (E8's LR-driven variation)
      echo "$PY rnaft.grid --cells $cell --phase transfer --lr-from $LR_FROM --runs-dir results/pilot/runs_ckpt --checkpoint-arms all; $PY rnaft.grid --cells $cell --phase screen --runs-dir results/pilot/runs_ckpt --checkpoint-arms all"
    else
      echo "$PY rnaft.grid --cells $cell --phase transfer --lr-from $LR_FROM --runs-dir results/pilot/runs_ckpt --checkpoint-arms all"
    fi
    return
  fi
  arm="${cell##*:}"
  model="${cell%:*}"
  [ "$model" = "$cell" ] && model=none
  local chanrg
  if [[ " $CHANRG_SCREEN_ARMS " == *" $arm "* ]]; then
    chanrg="$PY $GRID_CHANRG --cells $cell --phase all"   # screen on CHANRG, LR chosen on CHANRG val, seeds 1-2
  elif [ "$model" = none ] || [[ " $PILOT_MODELS " == *" $model "* ]]; then
    chanrg="$PY $GRID_CHANRG --cells $cell --phase transfer --lr-from $LR_FROM"
  else
    chanrg="$PY $GRID_CHANRG --cells $cell --phase transfer --lr-from results/pilot/runs"
  fi
  if [ "$model" = none ] || [ "$arm" = lp_ft ] || [[ " $PILOT_MODELS " == *" $model "* ]]; then
    echo "$chanrg"
  else  # RiNALMo-micro chain: its bpRNA screen, its CHANRG cell, its bpRNA seeds
    echo "$PY rnaft.grid --cells $cell --phase screen; $chanrg; $PY rnaft.grid --cells $cell --phase seeds"
  fi
}

# The command of one RNA-FM, structRFM or RNAErnie piece (header; the model is the piece's prefix, LATE_PREFIXES).
# A screen run is the grid's `list` phase at one LR and seed 0: the same training command, file name and directory as
# the `screen` phase would use for that LR.
late_commands() {
  local m="${1%%/*}" piece="${1#*/}" kind arm ckpt=""
  kind="${piece%%:*}"
  arm="${piece##*:}"
  [[ " $RNAFM_CKPT_BPRNA " == *" $arm "* ]] && ckpt=" --checkpoint-arms all"
  case "$kind" in
    bprna-lr*) echo "$PY rnaft.grid --cells $m:$arm --phase list --lrs ${kind#bprna-lr} --seeds 0$ckpt" ;;
    bprna-seeds) echo "$PY rnaft.grid --cells $m:$arm --phase seeds --screen-from $LR_FROM$ckpt" ;;
    chanrg-lr*) echo "$PY $GRID_CHANRG --cells $m:$arm --phase list --lrs ${kind#chanrg-lr} --seeds 0" ;;
    chanrg-s*)
      if [[ " $RNAFM_SCREENED " == *" $arm "* ]]; then
        echo "$PY $GRID_CHANRG --cells $m:$arm --phase seeds --screen-from $(chanrg_screen_dir "$m") --seeds ${kind#chanrg-s}"
      else
        echo "$PY $GRID_CHANRG --cells $m:$arm --phase transfer --lr-from $LR_FROM --seeds ${kind#chanrg-s}"
      fi ;;
    *) echo "unknown ${LATE_NAME[$m]} piece $1" >&2; return 1 ;;
  esac
}

# On a worker: worker_a's copy of a late model's CHANRG seed-0 screens (rnafm: RNAFM_CHANRG_SCREEN).
chanrg_screen_dir() { echo "results/chanrg/$1_chanrg_screen"; }

# The files (relative to worker_a's root) that must exist before an RNA-FM piece may be claimed: the seed-0 screen its LR
# comes from (bpRNA screen for bprna-seeds and the transfer arms, CHANRG screen for full / lp_ft seeds); none else.
gate_files() {
  local m="${1%%/*}" piece="${1#*/}" kind arm lr
  [[ " $LATE_PREFIXES " == *" $m "* ]] || return 0
  kind="${piece%%:*}"
  arm="${piece##*:}"
  case "$kind" in
    bprna-seeds) ;;
    chanrg-s*) if [[ " $RNAFM_SCREENED " == *" $arm "* ]]; then
                 for lr in ${RNAFM_LRS[$arm]}; do echo "$RES/runs/${m}__${arm}__lr${lr}__s0__tr30000.json"; done
                 return 0
               fi ;;
    *) return 0 ;;
  esac
  for lr in ${RNAFM_LRS[$arm]}; do echo "results/pilot/runs/${m}__${arm}__lr${lr}__s0.json"; done
}

# All commands of a comma-separated cell list, bpRNA cells first, then a bpRNA tail, then the rest and all tails.
plan_commands() {
  local list="$1" cell bprna="" rest=""
  local -a all
  IFS=, read -ra all <<< "$list"
  for cell in "${all[@]}"; do
    if [[ "$cell" == bprna/* ]]; then bprna+="${bprna:+; }$(cell_commands "$cell")"
    else rest+="${rest:+; }$(cell_commands "$cell")"; fi
  done
  local out="$bprna"
  # bpRNA tails right after the bpRNA cells: WiSE-FT and drift on real checkpoints within hours of the launch
  [ -z "$bprna" ] || out+="; $PY rnaft.wiseft --runs-dir results/pilot/runs; $PY rnaft.wiseft --runs-dir results/pilot/runs_ckpt; $PY rnaft.drift --runs-dir results/pilot/runs; $PY rnaft.drift --runs-dir results/pilot/runs_ckpt"
  [ -z "$rest" ] || out+="${out:+; }$rest"
  echo "$out${out:+; }$TAILS"
}

require_clean_tree() {
  local changes
  changes="$(git -C "$RNA_DIR" status --porcelain --untracked-files=all -- .)"
  if [ -n "$changes" ]; then
    echo "rna/ has uncommitted or untracked changes; commit them (or gitignore them) before launching:" >&2
    echo "$changes" >&2
    exit 1
  fi
}

# Prints "<commit in ROOT/.git_commit, or none> <busy|idle>". Busy: a pilot, CHANRG or reproduction pidfile is
# alive, or a `python -m rnaft` process runs with its working directory in the worker's root.
worker_state() {
  local other nested=""
  for other in "${!ROOT[@]}"; do   # roots nested under this one (worker_gN under worker_g) are other workers
    [[ "${ROOT[$other]}" == "${ROOT[$1]}"/* ]] && nested+=" ${ROOT[$other]}"
  done
  on_worker "$1" <<EOF
# worker_state
root=${ROOT[$1]}
commit=\$(cat \$root/.git_commit 2>/dev/null || echo none)
state=idle
for pidfile in $PIDFILES; do
  if [ -f "\$root/\$pidfile" ] && kill -0 "\$(cat "\$root/\$pidfile")" 2>/dev/null; then state=busy; fi
done
for pid in \$(pgrep -f 'python.* -m rnaft' 2>/dev/null); do
  cwd="\$(readlink /proc/\$pid/cwd 2>/dev/null)"
  mine=0
  case "\$cwd" in "\$root"|"\$root"/*) mine=1 ;; esac
  for n in$nested; do case "\$cwd" in "\$n"|"\$n"/*) mine=0 ;; esac; done
  [ \$mine = 0 ] || state=busy
done
echo "\$commit \$state"
EOF
}

# Data check: the worker's data/chanrg/*.jsonl must equal worker_a's prepared copy. Returns 1 (after printing the
# copy command) if not. Only the prepared split files travel; the HF dataset cache and token stay on worker_a.
check_data() {
  local worker="$1" want got
  want="$("${SSH[@]}" worker_a "cd $DEV_DATA && md5sum $DATA_FILES")"
  got="$(on_worker "$worker" <<EOF
# data_md5
cd ${ROOT[$worker]}/data/chanrg 2>/dev/null && md5sum $DATA_FILES 2>/dev/null || true
EOF
)"
  if [ "$want" = "$got" ]; then
    echo "$worker: data/chanrg matches worker_a's prepared copy"
    return 0
  fi
  local mkdir_cmd="mkdir -p ${ROOT[$worker]}/data/chanrg"
  local_worker "$worker" || mkdir_cmd="ssh -o BatchMode=yes ${HOST[$worker]} $mkdir_cmd"
  echo "$worker: data/chanrg is missing or differs from worker_a:$DEV_DATA. Copy the prepared files with:" >&2
  echo "  ssh worker_a '$mkdir_cmd && rsync -a --include \"*.jsonl\" --include prepare_stats.json --exclude \"*\" $DEV_DATA/ $(dest "$worker")/data/chanrg/'" >&2
  return 1
}

# Sync the code unless the worker already has HEAD; never under a busy worker. (A launch on a worker that has HEAD
# is still refused while any of PIDFILES is alive, by the launch script itself.)
sync_code() {
  local worker="$1" commit state
  commit="$(git -C "$RNA_DIR" rev-parse HEAD)"
  state="$(worker_state "$worker")"
  if [ "${state% *}" = "$commit" ]; then
    echo "$worker:${ROOT[$worker]} already has $commit; not re-synced"
    return
  fi
  if [ "${state#* }" = busy ]; then
    echo "$worker is busy (a pilot, CHANRG or reproduction launch, or an rnaft process, runs in ${ROOT[$worker]}" \
         "on ${state% *}); not syncing $commit under it (wait for it to finish)" >&2
    exit 1
  fi
  "${SSH[@]}" worker_a "mkdir -p $STAGE"
  git -C "$RNA_DIR" ls-files -z | rsync -a --delete --from0 --files-from=- "$RNA_DIR/" "worker_a:$STAGE/"
  "${SSH[@]}" worker_a "echo $commit > $STAGE/.git_commit"
  "${SSH[@]}" worker_a "rsync -a ${EXCLUDES[*]} $STAGE/ $(dest "$worker")/"
  echo "synced code ($commit) to $worker:${ROOT[$worker]}"
}

# Seed-0 pilot run files (the bpRNA LR screen) -> the worker's results/chanrg/pilot_screen.
sync_pilot_screen() {
  local worker="$1"
  if ! local_worker "$worker"; then
    "${SSH[@]}" worker_a "ssh -o BatchMode=yes ${HOST[$worker]} mkdir -p ${ROOT[$worker]}/$LR_FROM"
  else
    "${SSH[@]}" worker_a "mkdir -p ${ROOT[$worker]}/$LR_FROM"
  fi
  "${SSH[@]}" worker_a "rsync -a --include '*__s0.json' --exclude '*' $PILOT_RUNS/ $(dest "$worker")/$LR_FROM/"
  echo "copied the pilot's seed-0 screen files to $worker:${ROOT[$worker]}/$LR_FROM"
}

# A late model's (RNA-FM's, structRFM's, RNAErnie's) CHANRG seed-0 screen runs (full, lp_ft) on worker_a -> the worker's
# chanrg_screen_dir, the --screen-from of its CHANRG seeds pieces. Only for a list with such a piece (every other
# launch is unchanged).
sync_rnafm_chanrg_screen() {
  local worker="$1" list="$2" m dir mk
  for m in $LATE_PREFIXES; do
    [[ ",$list" == *",$m/chanrg-s"* ]] || continue
    dir="$(chanrg_screen_dir "$m")"
    mk="mkdir -p ${ROOT[$worker]}/$dir"
    local_worker "$worker" || mk="ssh -o BatchMode=yes ${HOST[$worker]} $mk"
    "${SSH[@]}" worker_a "$mk && rsync -a --include '${m}__full__*__s0__tr30000.json' --include '${m}__lp_ft__*__s0__tr30000.json' --exclude '*' $WORKER_A_ROOT/$RES/runs/ $(dest "$worker")/$dir/"
    echo "copied ${LATE_NAME[$m]}'s CHANRG screen runs to $worker:${ROOT[$worker]}/$dir"
  done
}

# Gate files to worker_a: every GATE_SYNC_WORKERS root's RNA-FM seed-0 screen runs (bpRNA: results/pilot/runs; CHANRG: full
# and lp_ft in results/chanrg/runs), copied into worker_a's same directories as `fetch` would (never deletes; a worker that
# does not answer only warns). A dry-run copies nothing.
sync_gate_files() {
  local mode="$1" worker flags="-a"
  [ "$mode" = dry-run ] && flags="-a --dry-run"
  for worker in $GATE_SYNC_WORKERS; do
    "${SSH[@]}" worker_a bash -s <<EOF || echo "WARNING: could not copy RNA-FM screen runs from $worker to worker_a" >&2
# sync_gate_files $worker
rsync $flags --include 'rnafm__*__s0.json' --exclude '*' $(dest "$worker")/results/pilot/runs/ $WORKER_A_ROOT/results/pilot/runs/
rsync $flags --include 'rnafm__full__*__s0__tr30000.json' --include 'rnafm__lp_ft__*__s0__tr30000.json' --exclude '*' $(dest "$worker")/$RES/runs/ $WORKER_A_ROOT/$RES/runs/
rsync $flags --include 'structrfm__*__s0.json' --exclude '*' $(dest "$worker")/results/pilot/runs/ $WORKER_A_ROOT/results/pilot/runs/
rsync $flags --include 'structrfm__full__*__s0__tr30000.json' --include 'structrfm__lp_ft__*__s0__tr30000.json' --exclude '*' $(dest "$worker")/$RES/runs/ $WORKER_A_ROOT/$RES/runs/
rsync $flags --include 'rnaernie__*__s0.json' --exclude '*' $(dest "$worker")/results/pilot/runs/ $WORKER_A_ROOT/results/pilot/runs/
rsync $flags --include 'rnaernie__full__*__s0__tr30000.json' --include 'rnaernie__lp_ft__*__s0__tr30000.json' --exclude '*' $(dest "$worker")/$RES/runs/ $WORKER_A_ROOT/$RES/runs/
EOF
  done
}

# Start the commands of a cell list on a worker (mode run), or print their plan (mode dry-run).
launch() {
  local worker="$1" mode="$2" list="$3" run_cmds cache="$MODEL_CACHE"
  run_cmds="$(plan_commands "$list")"
  [[ ",$list" == *",rnafm/"* ]] && cache+=" $RNAFM_CACHE"   # only a launch with an RNA-FM piece needs its weights
  [[ ",$list" == *",structrfm/"* ]] && cache+=" $STRUCTRFM_CACHE"   # likewise structRFM's
  [[ ",$list" == *",rnaernie/"* ]] && cache+=" $RNAERNIE_CACHE"   # and RNAErnie's
  {
    cat <<EOF
# launch $worker ($mode): $list
set -euo pipefail
cd ${ROOT[$worker]}
for f in .venv/bin/python $cache $BPRNA_FILES; do
  [ -e "\$f" ] || { echo "missing \$f on $worker; run env_worker.sh / copy the model cache or data first" >&2; exit 1; }
done
mkdir -p $RES/runs results/pilot/runs results/pilot/runs_ckpt cache/tmp
export HF_HOME=\$PWD/cache/hf HF_HUB_OFFLINE=1 TMPDIR=\$PWD/cache/tmp
RUN_CMDS="$run_cmds"
IFS=';' read -ra cmds <<< "\$RUN_CMDS"
for cmd in "\${cmds[@]}"; do
  case "\$cmd" in
    *"rnaft.grid"*"--lr-from $LR_FROM"*)
      if ! \$cmd --dry-run; then
        echo "$worker: the plan has problems (an incomplete pilot screen in $LR_FROM?): \$cmd" >&2
        [ "$mode" = dry-run ] || exit 1
      fi ;;
    *"rnaft.grid"*) \$cmd --dry-run || true ;;   # a screen not run yet blocks its seeds/transfer in a dry-run
  esac
done
EOF
    if [ "$mode" = run ]; then
      cat <<EOF
for pidfile in $PIDFILES; do
  if [ -f "\$pidfile" ] && kill -0 "\$(cat "\$pidfile")" 2>/dev/null; then
    echo "$worker: \$pidfile is alive (pid \$(cat "\$pidfile")); not launching" >&2; exit 1
  fi
done
echo "GPU processes on $worker now:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
setsid -f bash -c "echo \\\$\\\$ > $RES/launch.pid; \$RUN_CMDS" >> $RES/launch.log 2>&1 < /dev/null
sleep 2
echo "$worker: launched pid \$(cat $RES/launch.pid), log ${ROOT[$worker]}/$RES/launch.log"
EOF
    fi
  } | on_worker "$worker"
}

# Refuse a busy worker whatever commit it has (a live pidfile, or a stray `python -m rnaft` process in its root).
require_idle() {
  local worker="$1" state
  state="$(worker_state "$worker")"
  if [ "${state#* }" = busy ]; then
    echo "$worker is busy (a pilot, CHANRG or reproduction launch, or an rnaft process, runs in ${ROOT[$worker]}" \
         "on ${state% *}); not launching (wait for it to finish)" >&2
    exit 1
  fi
}

# Steps 0-4 for one worker and a cell list.
start() {
  local worker="$1" mode="$2" list="$3"
  require_clean_tree
  if ! check_data "$worker"; then
    [ "$mode" = dry-run ] || exit 1
    echo "(dry-run: continuing without data)" >&2
  fi
  require_idle "$worker"
  sync_code "$worker"
  sync_pilot_screen "$worker"
  sync_rnafm_chanrg_screen "$worker" "$list"
  launch "$worker" "$mode" "$list"
}

# Claim (mode run) or peek at (dry-run) the next leftover cell for a worker; prints the cell or NONE.
claim_leftover() {
  local worker="$1" mode="$2" commit skip="${SKIP[$1]:-}" cell gates="" files
  local -a cells
  commit="$(git -C "$RNA_DIR" rev-parse HEAD)"
  IFS=, read -ra cells <<< "$LEFTOVER"
  for cell in "${cells[@]}"; do   # gated RNA-FM pieces: [cell]="files that must exist on worker_a"
    files="$(gate_files "$cell" | tr '\n' ' ')"
    [ -z "$files" ] || gates+=" [$cell]=\"$files\""
  done
  "${SSH[@]}" worker_a bash -s <<EOF
# claim_leftover $worker $mode
mkdir -p $(dirname "$LEDGER")
exec 9>$LEDGER.lock
flock 9
touch $LEDGER
declare -A gate=($gates)
gated=0
IFS=, read -ra queue <<< "$LEFTOVER"
for cell in "\${queue[@]}"; do
  if [[ " $skip " == *" \$cell "* ]]; then continue; fi
  if cut -f1 $LEDGER | grep -qxF "\$cell"; then continue; fi
  case "\$cell" in   # E10c: claimable only once worker_a holds the cell's 3 seed-0 bpRNA screen runs (fetch brings lp_ft's)
    e10c/*) c="\${cell#e10c/}"
            [ "\$(ls $PILOT_RUNS/\${c%:*}__\${c##*:}__lr*__s0.json 2>/dev/null | wc -l)" -ge 3 ] || { gated=\$((gated + 1)); continue; } ;;
  esac
  open=1   # RNA-FM: every file of the screen the piece reads must be on worker_a
  for f in \${gate[\$cell]:-}; do [ -e "$WORKER_A_ROOT/\$f" ] || open=0; done
  [ \$open = 1 ] || { gated=\$((gated + 1)); continue; }
  [ "$mode" = dry-run ] || printf '%s\t%s\t%s\t%s\n' "\$cell" "$worker" "\$(date -Is)" "$commit" >> $LEDGER
  echo "\$cell"; exit 0
done
if [ \$gated -gt 0 ]; then echo "GATED \$gated"; else echo NONE; fi
EOF
}

# Hand one leftover cell to an idle worker: every check first, then the claim, then the launch (a launch that fails
# after its claim leaves the claim in the ledger; `release <cell>` frees it).
leftover() {
  local worker="$1" mode="$2" cell
  require_clean_tree
  if ! check_data "$worker"; then
    [ "$mode" = dry-run ] || exit 1
    echo "(dry-run: continuing without data)" >&2
  fi
  require_idle "$worker"   # a leftover cell goes only to an idle GPU
  sync_gate_files "$mode"  # RNA-FM screen runs finished on any worker -> worker_a, so their gates can open
  cell="$(claim_leftover "$worker" "$mode")"
  if [ "$cell" = NONE ]; then
    echo "leftover queue: nothing left for $worker"
    return 0
  fi
  if [[ "$cell" == GATED* ]]; then   # deliberately not "nothing left": roll_leftover.sh retries on its next tick
    echo "leftover queue: nothing claimable for $worker now; ${cell#GATED } cell(s) wait on a gate (screen runs not on worker_a yet)"
    return 0
  fi
  echo "leftover: $cell -> $worker ($mode)"
  sync_code "$worker"
  sync_pilot_screen "$worker"
  sync_rnafm_chanrg_screen "$worker" "$cell"
  launch "$worker" "$mode" "$cell" || { echo "launch failed; free the claim with: $0 release $cell" >&2; exit 1; }
}

release() {
  local cell="$1"
  "${SSH[@]}" worker_a bash -s <<EOF
# release $cell
exec 9>$LEDGER.lock
flock 9
touch $LEDGER
awk -F'\t' -v c="$cell" '\$1 != c' $LEDGER > $LEDGER.tmp
mv $LEDGER.tmp $LEDGER
echo "released $cell; ledger now:"; cat $LEDGER
EOF
}

repro() {
  local mode="$1" args="$REPRO_ARGS"
  [ "${2:-}" = trial ] && args="$args --trial-steps 20"
  require_clean_tree
  sync_code worker_a
  {
    cat <<EOF
# repro ($mode)
set -euo pipefail
cd $WORKER_A_ROOT
[ -e .venv/bin/python ] && [ -d cache/hf/hub/datasets--multimolecule--chanrg ] || { echo "worker_a: venv or CHANRG cache missing" >&2; exit 1; }
mkdir -p $REPRO_RES cache/tmp
export HF_HOME=\$PWD/cache/hf HF_HUB_OFFLINE=1 TMPDIR=\$PWD/cache/tmp
echo "worker_a: planned: $PY rnaft.chanrg_repro $args"
EOF
    if [ "$mode" = run ]; then
      cat <<EOF
for pidfile in $PIDFILES; do
  if [ -f "\$pidfile" ] && kill -0 "\$(cat "\$pidfile")" 2>/dev/null; then echo "worker_a: \$pidfile alive; not launching" >&2; exit 1; fi
done
setsid -f bash -c "echo \\\$\\\$ > $REPRO_RES/launch.pid; $PY rnaft.chanrg_repro $args" >> $REPRO_RES/launch.log 2>&1 < /dev/null
sleep 2
echo "worker_a: reproduction launched pid \$(cat $REPRO_RES/launch.pid), log $WORKER_A_ROOT/$REPRO_RES/launch.log"
EOF
    fi
  } | on_worker worker_a
}

# E6 on worker_a from the committed code: ViennaRNA on the CHANRG eval splits into the live results/chanrg/runs.
vienna() {
  local mode="$1"
  require_clean_tree
  sync_code worker_a
  {
    cat <<EOF
# vienna ($mode)
set -euo pipefail
cd $WORKER_A_ROOT
[ -e .venv/bin/python ] || { echo "worker_a: venv missing" >&2; exit 1; }
for f in $DATA_FILES; do [ -e data/chanrg/\$f ] || { echo "worker_a: data/chanrg/\$f missing; copy the prepared files: rsync -a --include '*.jsonl' --include prepare_stats.json --exclude '*' $DEV_DATA/ $WORKER_A_ROOT/data/chanrg/" >&2; exit 1; }; done
mkdir -p $RES/runs cache/tmp
export HF_HOME=\$PWD/cache/hf HF_HUB_OFFLINE=1 TMPDIR=\$PWD/cache/tmp OMP_NUM_THREADS=4
EOF
    if [ "$mode" = run ]; then
      echo "nice -n 10 $PY rnaft.grid --dataset chanrg --cells vienna --phase screen"
    else
      echo "$PY rnaft.grid --dataset chanrg --cells vienna --phase screen --dry-run"
    fi
  } | on_worker worker_a
}

status() {
  local worker
  for worker in $WORKERS; do
    echo "== $worker (${ROOT[$worker]})"
    reachable "$worker" || continue
    on_worker "$worker" <<EOF || true
# status
cd ${ROOT[$worker]}
echo "code: \$(cat .git_commit 2>/dev/null || echo 'no .git_commit')"
for pidfile in $RES/launch.pid $REPRO_RES/launch.pid; do
  pid=\$(cat \$pidfile 2>/dev/null || echo none)
  if [ "\$pid" != none ] && kill -0 "\$pid" 2>/dev/null; then echo "\$pidfile: running pid \$pid"; else echo "\$pidfile: not running (\$pid)"; fi
done
echo "data/chanrg: \$(ls data/chanrg/*.jsonl 2>/dev/null | wc -l) of 6 split files"
echo "chanrg runs: \$(ls $RES/runs/*.json 2>/dev/null | wc -l), checkpoints: \$(ls $RES/runs/*.safetensors 2>/dev/null | wc -l), wiseft: \$(ls $RES/wiseft/*.json 2>/dev/null | wc -l), drift: \$(ls $RES/drift/*.json 2>/dev/null | wc -l)"
echo "bpRNA extras: lp_ft/micro/lora-rank runs \$(ls results/pilot/runs/*lp_ft*.json results/pilot/runs/rinalmo-micro*.json results/pilot/runs/*__lora_r*.json 2>/dev/null | wc -l), re-runs \$(ls results/pilot/runs_ckpt/*.json 2>/dev/null | wc -l), wiseft \$(ls results/pilot/wiseft/*.json 2>/dev/null | wc -l), drift \$(ls results/pilot/drift/*.json 2>/dev/null | wc -l)"
echo "E10: runs \$(ls $E10_DIR/*.json 2>/dev/null | wc -l) of 21, one-GPU repeats \$(ls $E10_GPU_DIR/*.json 2>/dev/null | wc -l) of 21 (18 + 3 replacement seeds)"
echo "RNA-FM: bpRNA runs \$(ls results/pilot/runs/rnafm__*.json 2>/dev/null | wc -l) of 32, CHANRG runs \$(ls $RES/runs/rnafm__*.json 2>/dev/null | wc -l) of 22 (both incl. screen copies), cache \$([ -d $RNAFM_CACHE ] && echo yes || echo no)"
echo "structRFM: bpRNA runs \$(ls results/pilot/runs/structrfm__*.json 2>/dev/null | wc -l) of 32, CHANRG runs \$(ls $RES/runs/structrfm__*.json 2>/dev/null | wc -l) of 22 (both incl. screen copies), cache \$([ -d $STRUCTRFM_CACHE ] && echo yes || echo no)"
echo "RNAErnie: bpRNA runs \$(ls results/pilot/runs/rnaernie__*.json 2>/dev/null | wc -l) of 32, CHANRG runs \$(ls $RES/runs/rnaernie__*.json 2>/dev/null | wc -l) of 22 (both incl. screen copies), cache \$([ -d $RNAERNIE_CACHE ] && echo yes || echo no)"
tail -n 3 $RES/launch.log 2>/dev/null || true
EOF
  done
  echo "== leftover ledger (worker_a:$LEDGER)"
  "${SSH[@]}" worker_a "cat $LEDGER 2>/dev/null || echo '(no claims yet)'" || true
}

fetch() {
  local worker test_d filter="--exclude '*.safetensors'"
  [ "${1:-}" = --checkpoints ] && filter=""
  for worker in $WORKERS; do
    [ "$worker" = worker_a ] && continue
    reachable "$worker" || continue
    test_d="ssh -o BatchMode=yes ${HOST[$worker]} test -d"
    local_worker "$worker" && test_d="test -d"
    "${SSH[@]}" worker_a bash -s <<EOF
# fetch $worker
set -e
for dir in $RES/runs $RES/wiseft $RES/drift results/pilot/runs results/pilot/runs_ckpt results/pilot/wiseft results/pilot/drift $E10_DIR $E10_GPU_DIR $REPL_DIR; do
  mkdir -p $WORKER_A_ROOT/\$dir
  if $test_d ${ROOT[$worker]}/\$dir; then
    rsync -a --exclude '.*' $filter $(dest "$worker")/\$dir/ $WORKER_A_ROOT/\$dir/
  fi
done
mkdir -p $WORKER_A_ROOT/$RES/logs
rsync -a $(dest "$worker")/$RES/launch.log $WORKER_A_ROOT/$RES/logs/$worker.log 2>/dev/null || true
EOF
    echo "fetched $worker results into worker_a:$WORKER_A_ROOT/results${filter:+ (checkpoints left on $worker)}"
  done
  # E6 (ViennaRNA) is no worker's cell: the CHANRG report has no vienna row unless it was run on worker_a
  if ! "${SSH[@]}" worker_a "test -e $WORKER_A_ROOT/$RES/runs/none__vienna__lr0__s0.json"; then
    echo "WARNING: worker_a:$WORKER_A_ROOT/$RES/runs has no none__vienna__lr0__s0.json (E6, ViennaRNA); run: $0 vienna" >&2
  fi
}

main() {
  [ $# -ge 1 ] || usage
  case "$1" in
    status) status ;;
    fetch) fetch "${2:-}" ;;
    leftover)
      [ $# -ge 2 ] && [ -n "${ROOT[$2]:-}" ] || usage
      leftover "$2" "$([ "${3:-}" = --dry-run ] && echo dry-run || echo run)" ;;
    release) [ $# -ge 2 ] || usage; release "$2" ;;
    vienna) vienna "$([ "${2:-}" = --dry-run ] && echo dry-run || echo run)" ;;
    repro)
      local mode=run trial=""
      for arg in "${@:2}"; do
        case "$arg" in --dry-run) mode=dry-run ;; --trial) trial=trial ;; *) usage ;; esac
      done
      repro "$mode" "$trial" ;;
    worker_a)
      echo "worker_a runs only the CHANRG reproduction (rna/launch_chanrg.sh repro), then the leftover queue" \
           "(rna/launch_chanrg.sh leftover worker_a)" >&2
      exit 2 ;;
    worker_e|worker_c|worker_d)
      start "$1" "$([ "${2:-}" = --dry-run ] && echo dry-run || echo run)" "${CELLS[$1]}" ;;
    *) usage ;;
  esac
}

# Run main unless sourced (the tests source this file to call cell_commands and plan_commands directly).
if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
