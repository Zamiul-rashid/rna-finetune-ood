"""Tests for rna/launch_chanrg.sh: the cell tables, the commands per cell kind, the leftover queue and offline runs
with fake ssh/rsync.

The launcher runs from a throw-away git repository holding a copy of the script (it refuses a dirty tree), with
`ssh` and `rsync` on PATH replaced by a recorder that never connects anywhere and answers the few queries the
launcher makes (worker state, data checksums, a leftover claim). The leftover claim and release scripts the launcher
would send to worker_a are also executed locally against a temporary ledger.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

from rnaft import grid
from rnaft.grid import Cell, grid_cells, parse_cells

SCRIPT = grid.RNA_ROOT / "launch_chanrg.sh"
STATIC_WORKERS = {"worker_a", "worker_e", "worker_c", "worker_d"}
# worker_g (2026-11-21 window): leftover cells only, one root per concurrent cell, nested under worker_g's root
WORKER_G = ["worker_g"] + [f"worker_g{k}" for k in range(2, 7)]
# worker_b (2026-11-23): a second concurrent leftover job on worker_a's 4090, root nested under worker_a's, local like worker_a
WORKERS = STATIC_WORKERS | set(WORKER_G) | {"worker_b"}
HOSTS = {"worker_e": "user_e@worker_e", "worker_c": "user_c@worker_c", "worker_d": "worker_d",
         **{w: "user_g@worker_g" for w in WORKER_G}, "worker_b": ""}
ROOTS = {"worker_a": "/workers/worker_a/rna", "worker_e": "/workers/worker_e/rna", "worker_c": "/workers/worker_c/rna", "worker_d": "/workers/worker_d/rna",
         "worker_g": "/workers/worker_g/rna", **{w: f"/workers/worker_g/rna/wk/{w}" for w in WORKER_G[1:]},
         "worker_b": "/workers/worker_a/rna/wk/worker_b"}
SLOW = ["rinalmo-micro:lp_ft", "rinalmo-micro:random_init"]
LEDGER = "/workers/worker_a/rna/results/chanrg/leftover_claims.tsv"
BPRNA_EXTRAS = {"bprna/ernierna:lp_ft", "bprna/rinalmo-mega:lp_ft", "bprna/ernierna:full", "bprna/rinalmo-mega:full",
                "bprna/ernierna:lora", "bprna/rinalmo-mega:lora"}
LORA_RANK_CELLS = ["bprna/rinalmo-mega:lora_r4", "bprna/rinalmo-mega:lora_r64"]  # rank sensitivity, queue's end
# The leftover queue as launched (2026-11-20, no claims yet when the rank cells were added): must not move.
QUEUE_AT_LAUNCH = ["rinalmo-micro:lp_ft", "rinalmo-micro:random_init", "rinalmo-micro:full", "rinalmo-micro:lora",
                   "rinalmo-micro:frozen_mix", "rinalmo-micro:frozen_last", "bprna/rinalmo-mega:lora",
                   "bprna/ernierna:lora"]
# E10 (README section 6, TMLR review gaps, 2026-11-22): appended after the rank cells; e10c only on an RTX 4080 SUPER
E10C_CELLS = [f"e10c/{m}:{a}" for m in ("ernierna", "rinalmo-mega") for a in ("frozen_last", "lp_ft", "full")]
E10_MODELS = ("ernierna", "rinalmo-mega", "rinalmo-micro")  # E10 predates RNA-FM and does not cover it
E10_CELLS = E10C_CELLS + [f"e10{k}/{m}:full" for k in "ab" for m in E10_MODELS]
E10_GPU_WORKERS = {"worker_c", "worker_d"}
# Replacement seed (README section 9 addendum, 2026-11-24): seed 3 of a cell whose selected-LR run diverged; same card
REPL_CELLS = ["repl/rinalmo-mega:lp_ft"]
PILOT_RUNS = "/workers/worker_a/rna/results/pilot/runs"
# Claimed by 2026-11-23, when RNA-FM was added and the unclaimed cells re-ordered: these stay first, in their old order.
CLAIMED_BY_RNAFM = QUEUE_AT_LAUNCH[:5]
# RNA-FM pieces (README section 6): bpRNA screen runs (one LR each), bpRNA seeds, CHANRG screen runs (full, lp_ft),
# CHANRG seeds (screened arms: seeds 1-2; transfer arms: seeds 0-2)
RNAFM_LRS = {arm: [f"{lr:g}" for lr in grid.LR_GRID[arm]]
             for arm in ("lp_ft", "full", "frozen_last", "lora", "frozen_mix", "random_init")}
RNAFM_PIECES = (
    [f"rnafm/bprna-lr{lr}:{arm}" for arm, lrs in RNAFM_LRS.items() for lr in lrs]
    + [f"rnafm/bprna-seeds:{arm}" for arm in RNAFM_LRS]
    + [f"rnafm/chanrg-lr{lr}:{arm}" for arm in ("full", "lp_ft") for lr in RNAFM_LRS[arm]]
    + [f"rnafm/chanrg-s{k}:{arm}" for arm in ("full", "lp_ft") for k in (1, 2)]
    + [f"rnafm/chanrg-s{k}:{arm}" for arm in ("frozen_last", "frozen_mix", "lora", "random_init") for k in (0, 1, 2)])
RNAFM_WORKER_E_SKIP = [f"rnafm/chanrg-s{k}:random_init" for k in (0, 1, 2)]
# structRFM (2026-11-25): RNA-FM's 48 pieces under the prefix structrfm/, appended at the very end of the queue
STRUCTRFM_PIECES = [c.replace("rnafm/", "structrfm/", 1) for c in RNAFM_PIECES]
STRUCTRFM_WORKER_E_SKIP = [f"structrfm/chanrg-s{k}:random_init" for k in (0, 1, 2)]
# RNAErnie (2026-11-25): the same 48 pieces under the prefix rnaernie/, appended after structRFM's
RNAERNIE_PIECES = [c.replace("rnafm/", "rnaernie/", 1) for c in RNAFM_PIECES]
RNAERNIE_WORKER_E_SKIP = [f"rnaernie/chanrg-s{k}:random_init" for k in (0, 1, 2)]
# 2026-11-26 (owner): micro's bpRNA LP-FT (worker_b only) and the E10c replacement seeds (RTX 4080 SUPER only),
# queued between structRFM's and RNAErnie's pieces
WORKER_B_ONLY = ["bprna/rinalmo-micro:lp_ft"]
E10R_CELLS = ["e10r/rinalmo-mega:full", "e10r/rinalmo-mega:lp_ft"]
LATE_FILL = WORKER_B_ONLY + E10R_CELLS

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None,
                                reason="needs git and bash")

FAKE = textwrap.dedent(f"""\
    #!{sys.executable}
    import json, os, sys
    name = os.path.basename(sys.argv[0])
    args = sys.argv[1:]
    text = " ".join(args)
    reads_stdin = (name == "ssh" and text.endswith("bash -s")) or "--files-from=-" in args
    stdin = sys.stdin.read() if reads_stdin else ""
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(json.dumps({{"cmd": name, "args": args, "stdin": stdin}}) + "\\n")
    md5 = "".join(f"{{k:032x}}  {{f}}\\n" for k, f in enumerate(
        ["train.jsonl", "val.jsonl", "test_id.jsonl", "test_genA.jsonl", "test_genC.jsonl", "test_genF.jsonl"]))
    if name == "ssh":
        if "md5sum" in text and not reads_stdin:
            sys.stdout.write(md5)
        elif stdin.startswith("# worker_state"):
            print(os.environ.get("FAKE_STATE", "none idle"))
        elif stdin.startswith("# data_md5") and not os.environ.get("FAKE_NO_DATA"):
            sys.stdout.write(md5)
        elif stdin.startswith("# claim_leftover"):
            print(os.environ.get("FAKE_CLAIM", "rinalmo-micro:full"))
        elif stdin.startswith("# launch"):
            print("planned runs")
        elif "worker_a test -e" in text and os.environ.get("FAKE_NO_VIENNA"):
            sys.exit(1)
        elif text.endswith(" true") and "ConnectTimeout" in text and os.environ.get("FAKE_DOWN", "@@none@@") in text:
            sys.exit(255)  # the reachability probe of an unreachable host
    """)


@pytest.fixture
def launcher(tmp_path):
    """Run the launcher from a clean throw-away repo with fake ssh/rsync; returns (run, rna_dir)."""
    rna = tmp_path / "repo" / "rna"
    rna.mkdir(parents=True)
    shutil.copy(SCRIPT, rna / "launch_chanrg.sh")
    git = ["git", "-C", str(rna.parent), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in ("ssh", "rsync"):
        (fake_bin / name).write_text(FAKE)
        (fake_bin / name).chmod(0o755)
    log = tmp_path / "calls.jsonl"

    def run(*args, **env):
        log.write_text("")
        full_env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "FAKE_LOG": str(log), **env}
        proc = subprocess.run(["bash", str(rna / "launch_chanrg.sh"), *args], env=full_env, capture_output=True,
                              text=True, stdin=subprocess.DEVNULL, timeout=60)
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        return proc, calls

    return run, rna


def shell(function_call: str) -> str:
    """Source the launcher (main does not run when sourced) and print the output of one of its functions."""
    proc = subprocess.run(["bash", "-c", f'source "{SCRIPT}"; {function_call}'], capture_output=True, text=True,
                          timeout=30, check=True)
    return proc.stdout.strip()


def table(name: str) -> dict[str, list[str]]:
    """worker -> cell names, parsed from a `declare -A NAME=(...)` table of the launcher."""
    text = SCRIPT.read_text()
    block = text[text.index(f"declare -A {name}=("):]
    lists = re.findall(r'\[(\w+)\]="([^"]*)"', block[:block.index("\n)")])
    assert len({worker for worker, _ in lists}) == len(lists)  # no worker listed twice
    return {worker: [c for c in cells.split(",") if c] for worker, cells in lists}


def leftover_queue() -> list[str]:
    return shell('echo "$LEFTOVER"').split(",")


def strip_kind(cell: str) -> str:
    """The grid cell of a launcher cell name (drops bprna/, e10a/, e10b/, e10c/)."""
    return re.sub(r"^(bprna|e10[abcr]|repl)/", "", cell)


def test_every_cell_assigned_exactly_once():
    """Every CHANRG cell (3 models x 6 trained arms + onehot; vienna is done), every bpRNA extra and the two LoRA
    rank cells are either a static cell of exactly one worker or in the leftover queue, never both; worker_a has no
    static cell; the rank arms appear nowhere else (no CHANRG rank cell)."""
    static = table("CELLS")
    assert set(static) == STATIC_WORKERS and static["worker_a"] == []
    assigned = [c for cells in static.values() for c in cells] + leftover_queue()
    assert len(assigned) == len(set(assigned))
    assert sorted(c for c in assigned if c.startswith("rnafm/")) == sorted(RNAFM_PIECES) and len(RNAFM_PIECES) == 48
    assigned = [c for c in assigned if not c.startswith("rnafm/")]
    assert sorted(c for c in assigned if c.startswith("structrfm/")) == sorted(STRUCTRFM_PIECES)
    assigned = [c for c in assigned if not c.startswith("structrfm/")]
    assert sorted(c for c in assigned if c.startswith("rnaernie/")) == sorted(RNAERNIE_PIECES)
    assigned = [c for c in assigned if not c.startswith("rnaernie/")]
    assert sorted(c for c in assigned if c.startswith("e10")) == sorted(E10_CELLS + E10R_CELLS)
    for cell in E10_CELLS + E10R_CELLS:
        parse_cells(strip_kind(cell))
    assigned = [c for c in assigned if not c.startswith("e10")]
    assert [c for c in assigned if c.startswith("repl/")] == REPL_CELLS
    for cell in REPL_CELLS:
        parse_cells(strip_kind(cell))
    assigned = [c for c in assigned if not c.startswith("repl/")]
    chanrg = {str(c) for c in grid_cells([m for m in grid.MODELS if m not in ("rnafm", "structrfm", "rnaernie")],
                                         list(grid.MAIN_ARMS))
              if c.arm != "vienna"}
    chanrg = {c.replace("none:", "") for c in chanrg}
    assert set(assigned) == chanrg | BPRNA_EXTRAS | set(LORA_RANK_CELLS) | set(WORKER_B_ONLY)
    assert len(assigned) == 19 + 6 + 2 + 1
    assert sorted(c for c in assigned if c.split(":")[-1] in grid.LORA_RANK_ARMS) == LORA_RANK_CELLS
    for cell in assigned:
        parse_cells(cell.removeprefix("bprna/"))  # every name is a valid grid cell


def test_core_static_and_micro_leftover():
    """Static cells are the core (ERNIE-RNA, RiNALMo-mega, onehot, bpRNA LP-FT and full re-runs); the queue holds
    RiNALMo-micro and the bpRNA lora re-runs, and worker_e skips its two longest cells."""
    static = [c for cells in table("CELLS").values() for c in cells]
    assert not any("rinalmo-micro" in c for c in static)
    assert all(c.startswith("rinalmo-micro") or c in {"bprna/ernierna:lora", "bprna/rinalmo-mega:lora"}
               or c in LORA_RANK_CELLS or c in E10_CELLS or c in RNAFM_PIECES or c in REPL_CELLS
               or c in STRUCTRFM_PIECES or c in RNAERNIE_PIECES or c in LATE_FILL
               for c in leftover_queue())
    skip = re.search(r'^SLOW_SKIP="([^"]+)"', SCRIPT.read_text(), re.M).group(1).split()
    assert skip == SLOW == leftover_queue()[:2]


def test_per_worker_skip_lists():
    """worker_e and every worker_g root skip the two longest queue cells, worker_e also RNA-FM's CHANRG random_init runs;
    every worker but worker_c and worker_d (the RTX 4080 SUPERs) skips the E10c one-GPU repeats."""
    out = shell('for w in $WORKERS; do echo "$w|${SKIP[$w]:-}"; done')
    skips = dict(line.split("|") for line in out.splitlines())
    assert set(skips) == WORKERS
    for worker, skip in skips.items():
        want = (SLOW if worker == "worker_e" or worker in WORKER_G else []) + \
            (RNAFM_WORKER_E_SKIP + STRUCTRFM_WORKER_E_SKIP + RNAERNIE_WORKER_E_SKIP if worker == "worker_e" else []) + \
            ([] if worker in E10_GPU_WORKERS else E10C_CELLS + REPL_CELLS + E10R_CELLS) + \
            ([] if worker == "worker_b" else WORKER_B_ONLY)
        assert skip.split() == want, worker


def test_worker_g_roots():
    """worker_g's root is /workers/worker_g/rna; the others are nested under it, all on one host; an address override."""
    out = shell('for w in $WORKERS; do echo "$w|${HOST[$w]}|${ROOT[$w]}"; done')
    rows = {w: (h, r) for w, h, r in (line.split("|") for line in out.splitlines())}
    for worker in WORKER_G:
        assert rows[worker] == (HOSTS[worker], ROOTS[worker])
    assert shell('echo "$OPTIONAL_WORKERS"').split() == WORKER_G
    proc = subprocess.run(["bash", "-c", f'source "{SCRIPT}"; echo "${{HOST[worker_g3]}}"'], capture_output=True,
                          text=True, check=True, env={**os.environ, "WORKER_G_HOST": "user_g@worker_g_lan"})
    assert proc.stdout.strip() == "user_g@worker_g_lan"


def test_queue_reordered_for_balance_without_losing_a_cell():
    """2026-11-23: the cells claimed by then stay first in their old order; every cell queued before is still there
    (names unchanged, so the ledger still matches), the RNA-FM pieces are added, its gate pieces (screens) come before
    every piece that waits on them, and the rest is longest first (no seeds piece precedes its gates)."""
    queue = leftover_queue()
    assert queue[:5] == CLAIMED_BY_RNAFM
    assert sorted(queue) == sorted(QUEUE_AT_LAUNCH + LORA_RANK_CELLS + E10_CELLS + RNAFM_PIECES + REPL_CELLS
                                   + STRUCTRFM_PIECES + RNAERNIE_PIECES + LATE_FILL)
    gates = [c for c in queue if re.match(r"rnafm/(bprna|chanrg)-lr", c)]
    assert queue[5:5 + len(gates)] == gates and len(gates) == 26
    assert queue[5 + len(gates):5 + len(gates) + len(REPL_CELLS)] == REPL_CELLS  # next after the (claimed) gates
    assert gates[:6] == [f"rnafm/chanrg-lr{lr}:{a}" for a in ("lp_ft", "full") for lr in RNAFM_LRS[a]]
    for cell in queue:
        for f in shell(f"gate_files {cell}").split():
            arm, m = cell.split(":")[-1], cell.split("/")[0]
            source = ([f"{m}/chanrg-lr{lr}:{arm}" for lr in RNAFM_LRS[arm]] if f"/runs/{m}__" in f and "__tr" in f
                      else [f"{m}/bprna-lr{lr}:{arm}" for lr in RNAFM_LRS[arm]])
            assert all(queue.index(g) < queue.index(cell) for g in source), cell


def test_e10_cell_commands():
    """E10a/b: the grid's list phase into results/pilot/e10/runs, no checkpoints, no screen read; E10c: seeds 0-2 at
    the pilot's val-best LR into results/pilot/e10_gpu/runs, refused by the grid on any card but an RTX 4080 SUPER."""
    bp = ".venv/bin/python -m rnaft.grid"
    for model in grid.MODELS:
        assert shell(f"cell_commands e10a/{model}:full") == \
            f"{bp} --cells {model}:full --phase list --lrs 1e-5,3e-5 --seeds 1,2 --runs-dir results/pilot/e10/runs"
        assert shell(f"cell_commands e10b/{model}:full") == \
            f"{bp} --cells {model}:full --phase list --lrs 3e-6 --seeds 0,1,2 --runs-dir results/pilot/e10/runs"
    for cell in E10C_CELLS:
        assert shell(f"cell_commands {cell}") == (
            f"{bp} --cells {strip_kind(cell)} --phase transfer --lr-from results/chanrg/pilot_screen "
            "--runs-dir results/pilot/e10_gpu/runs --require-gpu RTX_4080_SUPER")
    for cell in E10_CELLS:
        assert ";" not in shell(f"cell_commands {cell}")  # launch() splits the plan on ";"
        assert "--checkpoint-arms" not in shell(f"cell_commands {cell}")
    assert "results/pilot/drift $E10_DIR $E10_GPU_DIR $REPL_DIR; do" in SCRIPT.read_text()  # fetched
    assert shell("echo $E10_DIR $E10_GPU_DIR") == "results/pilot/e10/runs results/pilot/e10_gpu/runs"


def test_replacement_seed_cell_command():
    """The replacement seed: seed 3 at the cell's selected LR, list phase (no screen read, no LR choice), its own runs
    directory (fetched like E10's), no checkpoints, and only on the card of the original seeds."""
    command = shell("cell_commands repl/rinalmo-mega:lp_ft")
    assert command == (
        ".venv/bin/python -m rnaft.grid --cells rinalmo-mega:lp_ft --phase list --lrs 1e-4 --seeds 3 "
        "--runs-dir results/pilot/replace/runs --require-gpu RTX_4080_SUPER")
    assert ";" not in command and "--checkpoint-arms" not in command


def test_lora_rank_cell_commands():
    """Each rank: its own 3-LR seed-0 screen on bpRNA val, then seeds 1-2, with checkpoints, in results/pilot/runs
    (the grid's bpRNA default), like the bpRNA LP-FT cells; no pilot screen is read."""
    bp = ".venv/bin/python -m rnaft.grid"
    for arm in grid.LORA_RANK_ARMS:
        assert shell(f"cell_commands bprna/rinalmo-mega:{arm}") == \
            f"{bp} --cells rinalmo-mega:{arm} --phase all --checkpoint-arms all"
    plan = shell('plan_commands "bprna/rinalmo-mega:lora_r4"').split("; ")
    assert plan[0] == f"{bp} --cells rinalmo-mega:lora_r4 --phase all --checkpoint-arms all"
    assert ".venv/bin/python -m rnaft.drift --runs-dir results/pilot/runs" in plan  # its drift tail


def test_cell_commands_per_kind():
    chanrg = ".venv/bin/python -m rnaft.grid --dataset chanrg --train-subsample 30000"
    # full and lp_ft are screened on CHANRG for every model (LR chosen on CHANRG val, then seeds 1-2 at it)
    assert shell("cell_commands ernierna:full") == f"{chanrg} --cells ernierna:full --phase all"
    assert shell("cell_commands rinalmo-mega:full") == f"{chanrg} --cells rinalmo-mega:full --phase all"
    assert shell("cell_commands ernierna:lora") == \
        f"{chanrg} --cells ernierna:lora --phase transfer --lr-from results/chanrg/pilot_screen"
    assert shell("cell_commands onehot") == f"{chanrg} --cells onehot --phase transfer --lr-from results/chanrg/pilot_screen"
    assert shell("cell_commands rinalmo-micro:lp_ft") == f"{chanrg} --cells rinalmo-micro:lp_ft --phase all"
    assert shell("cell_commands rinalmo-mega:lp_ft") == f"{chanrg} --cells rinalmo-mega:lp_ft --phase all"
    bp = ".venv/bin/python -m rnaft.grid"
    assert shell("cell_commands rinalmo-micro:full").split("; ") == [
        f"{bp} --cells rinalmo-micro:full --phase screen",
        f"{chanrg} --cells rinalmo-micro:full --phase all",
        f"{bp} --cells rinalmo-micro:full --phase seeds"]
    assert shell("cell_commands rinalmo-micro:lora").split("; ") == [
        f"{bp} --cells rinalmo-micro:lora --phase screen",
        f"{chanrg} --cells rinalmo-micro:lora --phase transfer --lr-from results/pilot/runs",
        f"{bp} --cells rinalmo-micro:lora --phase seeds"]
    assert shell("cell_commands bprna/rinalmo-mega:lp_ft") == \
        f"{bp} --cells rinalmo-mega:lp_ft --phase all --checkpoint-arms all"
    # bpRNA full re-runs: 3 seeds at the pilot's LR, then seed 0 at the two other LRs (E8's LR-driven variation)
    assert shell("cell_commands bprna/ernierna:full").split("; ") == [
        f"{bp} --cells ernierna:full --phase transfer --lr-from results/chanrg/pilot_screen "
        "--runs-dir results/pilot/runs_ckpt --checkpoint-arms all",
        f"{bp} --cells ernierna:full --phase screen --runs-dir results/pilot/runs_ckpt --checkpoint-arms all"]
    assert shell("cell_commands bprna/rinalmo-mega:lora") == (
        f"{bp} --cells rinalmo-mega:lora --phase transfer --lr-from results/chanrg/pilot_screen "
        "--runs-dir results/pilot/runs_ckpt --checkpoint-arms all")


def test_full_and_lp_ft_are_screened_on_chanrg_for_every_model():
    """The key contrast (lp_ft vs full) has both arms selected on CHANRG val, for every model."""
    for model in grid.MODELS:
        for arm in ("full", "lp_ft"):
            commands = shell(f"cell_commands {model}:{arm}").split("; ")
            chanrg = [c for c in commands if "--dataset chanrg" in c]
            assert chanrg == [f".venv/bin/python -m rnaft.grid --dataset chanrg --train-subsample 30000 "
                              f"--cells {model}:{arm} --phase all"], (model, arm)


def test_only_pilot_screened_cells_transfer_from_the_pilot_screen():
    """A cell that reads the pilot's screen must be a pilot arm of a pilot model (or onehot)."""
    for cell in [c for cells in table("CELLS").values() for c in cells] + leftover_queue():
        if cell.startswith(("rnafm/", "structrfm/", "rnaernie/")):  # they read their own bpRNA screens
            continue
        if "--lr-from results/chanrg/pilot_screen" in shell(f"cell_commands {cell}"):
            parsed = parse_cells(strip_kind(cell))[0]
            assert parsed.model in grid.PILOT_MODELS + ("none",), cell
            # E10c lp_ft reads its own bpRNA screen, which sync_pilot_screen copies with the pilot's seed-0 files
            assert parsed.arm in grid.PILOT_ARMS or (cell.startswith("e10c/") and parsed.arm == "lp_ft"), cell


def test_plan_runs_bprna_first_then_tails():
    plan = shell('plan_commands "onehot,bprna/ernierna:lp_ft,ernierna:lp_ft"').split("; ")
    grid_cmds = [c for c in plan if "rnaft.grid" in c]
    assert "--cells ernierna:lp_ft --phase all --checkpoint-arms all" in grid_cmds[0]  # bpRNA first
    first_chanrg = next(i for i, c in enumerate(plan) if "--dataset chanrg" in c)
    assert any("rnaft.wiseft --runs-dir results/pilot/runs" in c for c in plan[:first_chanrg])  # early bpRNA tail
    assert plan[-2:] == [".venv/bin/python -m rnaft.wiseft --runs-dir results/chanrg/runs",
                         ".venv/bin/python -m rnaft.drift --runs-dir results/chanrg/runs"]
    assert not any("rnaft.wiseft" in c for c in shell('plan_commands "onehot"').split("; ")[:1])


def test_worker_b_is_local_and_nested_under_worker_a():
    """worker_b has no host (commands and rsyncs run on worker_a itself), its root sits under worker_a's, and its RNA-FM screen
    runs are copied to worker_a like the remote workers'."""
    out = shell('echo "${HOST[worker_b]}|${ROOT[worker_b]}"; local_worker worker_b && echo local; local_worker worker_a && echo local; '
                'local_worker worker_c || echo remote; dest worker_b; echo "$GATE_SYNC_WORKERS"')
    lines = out.splitlines()
    assert lines[0] == "|" + ROOTS["worker_b"]
    assert lines[1:4] == ["local", "local", "remote"]
    assert lines[4] == ROOTS["worker_b"] and ROOTS["worker_b"].startswith(ROOTS["worker_a"] + "/")
    assert "worker_b" in lines[5].split()


def test_launcher_knows_every_worker():
    text = SCRIPT.read_text()
    for name in ("HOST", "ROOT"):
        line = next(line for line in text.splitlines() if line.startswith(f"declare -A {name}="))
        assert set(re.findall(r"\[(\w+)\]=", line)) == STATIC_WORKERS, name
    for worker, host in HOSTS.items():
        assert f'[{worker}]="{host}"' in text or worker in WORKER_G
    for worker, root in ROOTS.items():
        assert f"[{worker}]={root}" in text or f'[{worker}]="{root}"' in text or worker in WORKER_G + ["worker_a", "worker_b"]
    assert "for worker in $WORKERS" in text and 'WORKERS="worker_a worker_c worker_e worker_d"' in text
    assert shell("echo $WORKERS").split() == ["worker_a", "worker_c", "worker_e", "worker_d"] + WORKER_G + ["worker_b"]
    assert "models--multimolecule--rinalmo-micro" in text


def launch_scripts(calls):
    return [c["stdin"] for c in calls if c["cmd"] == "ssh" and c["stdin"].startswith("# launch")]


def test_dry_run_offline(launcher):
    run, _ = launcher
    proc, calls = run("worker_e", "--dry-run")
    assert proc.returncode == 0, proc.stderr
    assert "worker_e: data/chanrg matches" in proc.stdout and "synced code" in proc.stdout
    [script] = launch_scripts(calls)
    assert "setsid" not in script and "launch.pid)" not in script.split("for pidfile")[0]
    assert "--cells onehot --phase transfer --lr-from results/chanrg/pilot_screen" in script
    assert "--dataset chanrg --train-subsample 30000 --cells ernierna:lp_ft --phase all" in script
    assert "--cells ernierna:lp_ft --phase all --checkpoint-arms all" in script  # the bpRNA LP-FT cell
    assert "--dry-run" in script and "cd /workers/worker_e/rna" in script and "HF_HUB_OFFLINE=1" in script
    assert "models--multimolecule--rinalmo-micro" in script and "data/test_ood.jsonl" in script
    launch_call = next(c for c in calls if c["stdin"].startswith("# launch"))
    assert launch_call["args"][-1] == "ssh -o BatchMode=yes user_e@worker_e bash -s"  # through worker_a
    staged = next(c for c in calls if c["cmd"] == "rsync")
    assert staged["args"][-1] == "worker_a:/workers/worker_a/rna/cache/code_sync_chanrg/"
    remote = [" ".join(c["args"]) for c in calls if c["cmd"] == "ssh"]
    assert any("code_sync_chanrg/ user_e@worker_e:/workers/worker_e/rna/" in r for r in remote)
    assert any("--include '*__s0.json' --exclude '*' /workers/worker_a/rna/results/pilot/runs/ "
               "user_e@worker_e:/workers/worker_e/rna/results/chanrg/pilot_screen/" in r for r in remote)
    assert "token" not in json.dumps(calls).lower()
    assert not any("cache/hf" in r for r in remote if "rsync" in r)  # the HF cache never travels


def test_worker_a_runs_only_the_reproduction(launcher):
    run, _ = launcher
    proc, calls = run("worker_a", "--dry-run")
    assert proc.returncode == 2 and "repro" in proc.stderr and calls == []
    proc, calls = run("repro", "--dry-run")
    assert proc.returncode == 0, proc.stderr
    [script] = [c["stdin"] for c in calls if c["stdin"].startswith("# repro")]
    assert "rnaft.chanrg_repro --model rinalmo-mega --gradient-checkpoint --max-area 1000000" in script
    assert "setsid" not in script and "--trial-steps" not in script
    proc, calls = run("repro", "--trial")
    [script] = [c["stdin"] for c in calls if c["stdin"].startswith("# repro")]
    line = next(line for line in script.splitlines() if line.startswith("setsid -f bash -c"))
    assert "results/chanrg_repro/launch.pid" in line and "--max-area 1000000 --trial-steps 20" in line
    assert line.endswith(">> results/chanrg_repro/launch.log 2>&1 < /dev/null")


def test_run_mode_launches_detached(launcher):
    run, _ = launcher
    proc, calls = run("worker_c")
    assert proc.returncode == 0, proc.stderr
    [script] = launch_scripts(calls)
    line = next(line for line in script.splitlines() if line.startswith("setsid -f bash -c"))
    assert "results/chanrg/launch.pid" in line and line.endswith(">> results/chanrg/launch.log 2>&1 < /dev/null")
    run_cmds = next(line for line in script.splitlines() if line.startswith("RUN_CMDS="))
    assert run_cmds.index("rinalmo-mega:lp_ft --phase all --checkpoint-arms all") < run_cmds.index("--dataset chanrg")
    assert run_cmds.rstrip('"').endswith("rnaft.drift --runs-dir results/chanrg/runs")
    assert "exit 1" in script.split("setsid")[0]  # an incomplete pilot screen refuses the launch
    assert "results/chanrg_repro/launch.pid" in script  # any live pidfile refuses


def test_missing_data_prints_copy_command(launcher):
    run, _ = launcher
    proc, calls = run("worker_d", "--dry-run", FAKE_NO_DATA="1")
    assert proc.returncode == 0  # a dry-run only warns
    assert ("rsync -a --include \"*.jsonl\" --include prepare_stats.json --exclude \"*\" "
            "/workers/worker_a/rna-dev/data/chanrg/ worker_d:/workers/worker_d/rna/data/chanrg/") in proc.stderr
    proc, calls = run("worker_d", FAKE_NO_DATA="1")
    assert proc.returncode == 1 and not launch_scripts(calls)
    assert not any(c["cmd"] == "rsync" for c in calls)  # refused before any code sync


def test_busy_worker_is_not_synced(launcher):
    run, rna = launcher
    proc, calls = run("worker_e", FAKE_STATE="abc123 busy")
    assert proc.returncode == 1 and "busy" in proc.stderr
    assert not any(c["cmd"] == "rsync" for c in calls) and not launch_scripts(calls)
    # a busy worker that already has HEAD (e.g. a stray rnaft process without a pidfile) is refused too
    head = subprocess.run(["git", "-C", str(rna), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    for args in (("worker_e",), ("worker_c", "--dry-run")):
        proc, calls = run(*args, FAKE_STATE=f"{head} busy")
        assert proc.returncode == 1 and "busy" in proc.stderr, args
        assert not launch_scripts(calls) and not any(c["cmd"] == "rsync" for c in calls)


def test_dirty_tree_is_refused(launcher):
    run, rna = launcher
    (rna / "untracked.py").write_text("x = 1\n")
    proc, calls = run("worker_e", "--dry-run")
    assert proc.returncode == 1 and "untracked.py" in proc.stderr and calls == []


def test_leftover_launches_the_claimed_cell(launcher):
    run, _ = launcher
    proc, calls = run("leftover", "worker_d", FAKE_CLAIM="rinalmo-micro:lora")
    assert proc.returncode == 0, proc.stderr
    assert "leftover: rinalmo-micro:lora -> worker_d (run)" in proc.stdout
    [script] = launch_scripts(calls)
    assert script.startswith("# launch worker_d (run): rinalmo-micro:lora")
    assert "--cells rinalmo-micro:lora --phase screen" in script and "setsid" in script
    claim = next(c["stdin"] for c in calls if c["stdin"].startswith("# claim_leftover"))
    assert "flock 9" in claim and LEDGER in claim
    proc, calls = run("leftover", "worker_d", FAKE_STATE="abc busy")  # busy: refused before any claim
    assert proc.returncode == 1 and not any(c["stdin"].startswith("# claim_leftover") for c in calls)
    proc, calls = run("leftover", "worker_e", FAKE_CLAIM="NONE")
    assert proc.returncode == 0 and "nothing left" in proc.stdout and not launch_scripts(calls)


def claim_script(launcher, worker, mode, tmp_path):
    """The claim script the launcher sends to worker_a, rewritten to use a local ledger and a local copy of worker_a's root
    (tmp_path/root: results/pilot/runs for the e10c and RNA-FM bpRNA gates, results/chanrg/runs for its CHANRG ones)."""
    run, _ = launcher
    args = ("leftover", worker) + (("--dry-run",) if mode == "dry-run" else ())
    _, calls = run(*args, FAKE_CLAIM="NONE")
    script = next(c["stdin"] for c in calls if c["stdin"].startswith("# claim_leftover"))
    return script.replace(LEDGER, str(tmp_path / "ledger.tsv")).replace(
        "mkdir -p /workers/worker_a/rna/results/chanrg", f"mkdir -p {tmp_path}").replace(
        "/workers/worker_a/rna/", f"{tmp_path}/root/")


def test_late_fill_cell_commands():
    """2026-11-26: micro's bpRNA LP-FT is the other models' bprna/M:lp_ft (screen + seeds, checkpoints); the E10c
    replacement seeds are new seeds at 1e-4 into results/pilot/e10_gpu/runs, only on an RTX 4080 SUPER."""
    bp = ".venv/bin/python -m rnaft.grid"
    assert shell("cell_commands bprna/rinalmo-micro:lp_ft") == \
        f"{bp} --cells rinalmo-micro:lp_ft --phase all --checkpoint-arms all"
    for cell, seeds in zip(E10R_CELLS, ("3,4", "3")):
        assert shell(f"cell_commands {cell}") == (
            f"{bp} --cells {strip_kind(cell)} --phase list --lrs 1e-4 --seeds {seeds} "
            "--runs-dir results/pilot/e10_gpu/runs --require-gpu RTX_4080_SUPER")


def expected_claim(queue, ledger, worker, root):
    """Reference model of the claim rule: the first unclaimed queue cell the worker may run whose gate is open;
    GATED n if some are only gated, else NONE."""
    skip = set(SLOW) if worker in ("worker_e", "worker_g2") else set()
    skip |= set(RNAFM_WORKER_E_SKIP + STRUCTRFM_WORKER_E_SKIP + RNAERNIE_WORKER_E_SKIP) if worker == "worker_e" else set()
    skip |= set() if worker in E10_GPU_WORKERS else set(E10C_CELLS + REPL_CELLS + E10R_CELLS)
    skip |= set() if worker == "worker_b" else set(WORKER_B_ONLY)
    gated = 0
    for cell in queue:
        if cell in skip or cell in ledger:
            continue
        if cell.startswith("e10c/"):
            model, arm = strip_kind(cell).split(":")
            files = list((root / "results/pilot/runs").glob(f"{model}__{arm}__lr*__s0.json"))
            if len(files) < 3:
                gated += 1
                continue
        files = shell(f"gate_files {cell}").split()
        if not all((root / f).exists() for f in files):
            gated += 1
            continue
        return cell
    return f"GATED {gated}" if gated else "NONE"


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock")
def test_leftover_claims_never_repeat(launcher, tmp_path):
    """Executing the real claim scripts against a local ledger and root: each cell is handed out once, in queue order,
    as the reference rule says; worker_e skips the two longest micro cells and RNA-FM's CHANRG random_init runs; a gated
    piece waits until worker_a holds its whole screen (the answer is then GATED, not NONE); e10c only on an RTX 4080 SUPER
    once worker_a holds its seed-0 screen; a dry-run only peeks; release frees a claim."""
    root = tmp_path / "root"
    (root / "results/pilot/runs").mkdir(parents=True)
    (root / "results/chanrg/runs").mkdir(parents=True)
    workers = ("worker_e", "worker_d", "worker_a", "worker_g2", "worker_c", "worker_b")
    scripts = {(w, m): claim_script(launcher, w, m, tmp_path) for w in workers for m in ("run", "dry-run")}
    queue = leftover_queue()
    ledger: list[str] = []

    def claim(worker, mode="run"):
        got = subprocess.run(["bash", "-c", scripts[(worker, mode)]], capture_output=True, text=True,
                             check=True).stdout.strip()
        assert got == expected_claim(queue, ledger, worker, root), (worker, got)
        if mode == "run" and not got.startswith(("GATED", "NONE")):
            ledger.append(got)
        return got

    assert claim("worker_g2", "dry-run") == queue[2]  # worker_g skips the two longest cells too
    assert claim("worker_e", "dry-run") == queue[2] and claim("worker_e", "dry-run") == queue[2]  # peeking claims nothing
    assert claim("worker_e") == queue[2] and claim("worker_d") == queue[0] and claim("worker_a") == queue[1]
    for k in range(29):  # the rest of the claimed five, the 26 RNA-FM screens, then the cells that need no gate
        claim(workers[k % 4])
    assert ledger[5:31] == [c for c in queue if re.match(r"rnafm/(bprna|chanrg)-lr", c)]
    # write the screens as they finish: a gate opens only with every run of its screen on worker_a
    for f in shell("gate_files rnafm/chanrg-s0:lora").split()[:2]:
        (root / f).write_text("{}")
    while not claim("worker_d").startswith(("GATED", "NONE")):
        pass
    assert "rnafm/chanrg-s0:lora" not in ledger and claim("worker_a").startswith("GATED")  # 2 of 3 lora screen runs
    for f in shell("gate_files rnafm/chanrg-s0:lora").split():
        (root / f).write_text("{}")
    assert claim("worker_e") == "rnafm/chanrg-s0:lora"
    for f in shell("gate_files rnafm/chanrg-s0:random_init").split():
        (root / f).write_text("{}")
    assert claim("worker_e") == "rnafm/bprna-seeds:random_init"  # worker_e never takes a CHANRG random_init run
    assert claim("worker_a") == "rnafm/chanrg-s0:random_init"
    for f in shell("gate_files rnafm/chanrg-s1:full").split():  # the CHANRG screen of full
        (root / f).write_text("{}")
    assert claim("worker_g2") == "rnafm/chanrg-s1:random_init"
    assert claim("worker_d") == "rnafm/chanrg-s2:random_init" and claim("worker_d") == "rnafm/chanrg-s1:full"
    for model, arm in (("ernierna", "lp_ft"),):  # e10c: worker_a holds the 3 seed-0 bpRNA screen runs
        for lr in RNAFM_LRS["lp_ft"]:
            (root / f"results/pilot/runs/{model}__{arm}__lr{lr}__s0.json").write_text("{}")
    while not claim("worker_e").startswith(("GATED", "NONE")):
        pass
    assert "e10c/ernierna:lp_ft" not in ledger  # only an RTX 4080 SUPER may take it
    assert claim("worker_c") == "e10c/ernierna:lp_ft" and claim("worker_c").startswith("GATED")
    # everything gated open: the queue drains completely, each cell once
    for arm, lrs in RNAFM_LRS.items():
        for lr in lrs:
            for m in ("rnafm", "structrfm", "rnaernie"):
                (root / f"results/pilot/runs/{m}__{arm}__lr{lr}__s0.json").write_text("{}")
                if arm in ("full", "lp_ft"):
                    (root / f"results/chanrg/runs/{m}__{arm}__lr{lr}__s0__tr30000.json").write_text("{}")
    for model in ("ernierna", "rinalmo-mega"):
        for arm in ("frozen_last", "lp_ft", "full"):
            for lr in ("a", "b", "c"):
                (root / f"results/pilot/runs/{model}__{arm}__lr{lr}__s0.json").write_text("{}")
    while not claim("worker_d").startswith("NONE"):
        pass
    assert claim("worker_b") == "bprna/rinalmo-micro:lp_ft" and claim("worker_b") == "NONE"  # the one cell only worker_b takes
    file_ledger = [line.split("\t")[0] for line in (tmp_path / "ledger.tsv").read_text().splitlines()]
    assert file_ledger == ledger and sorted(ledger) == sorted(queue) and len(set(ledger)) == len(ledger)
    assert claim("worker_e") == claim("worker_a") == "NONE"
    run, _ = launcher
    _, calls = run("release", queue[0])
    release = next(c["stdin"] for c in calls if c["stdin"].startswith("# release"))
    subprocess.run(["bash", "-c", release.replace(LEDGER, str(tmp_path / "ledger.tsv"))], check=True,
                   capture_output=True)
    ledger.remove(queue[0])
    assert claim("worker_d") == queue[0] and claim("worker_a") == "NONE"


def test_rnafm_piece_commands():
    """Each piece is one grid command (launch() splits plans on ";"): a screen run is the list phase at one LR and
    seed 0 into the standard directory (the screen's own file); bpRNA seeds read the screen from worker_a's copy in
    pilot_screen; CHANRG seeds of full / lp_ft read the CHANRG screen from RNAFM_CHANRG_SCREEN; the transfer arms
    read the bpRNA screen; full, lora and lp_ft save checkpoints on bpRNA (CHANRG saves them by default)."""
    bp = ".venv/bin/python -m rnaft.grid"
    ch = f"{bp} --dataset chanrg --train-subsample 30000"
    assert shell("echo $RNAFM_ARMS").split() == list(RNAFM_LRS)
    for arm, lrs in RNAFM_LRS.items():
        assert shell(f'echo "${{RNAFM_LRS[{arm}]}}"').split() == lrs  # rnaft.grid.LR_GRID, formatted as the grid does
    assert shell("cell_commands rnafm/bprna-lr1e-05:full") == \
        f"{bp} --cells rnafm:full --phase list --lrs 1e-05 --seeds 0 --checkpoint-arms all"
    assert shell("cell_commands rnafm/bprna-lr0.003:frozen_last") == \
        f"{bp} --cells rnafm:frozen_last --phase list --lrs 0.003 --seeds 0"
    assert shell("cell_commands rnafm/bprna-seeds:lora") == \
        f"{bp} --cells rnafm:lora --phase seeds --screen-from results/chanrg/pilot_screen --checkpoint-arms all"
    assert shell("cell_commands rnafm/chanrg-lr3e-05:lp_ft") == f"{ch} --cells rnafm:lp_ft --phase list --lrs 3e-05 --seeds 0"
    assert shell("cell_commands rnafm/chanrg-s2:full") == \
        f"{ch} --cells rnafm:full --phase seeds --screen-from results/chanrg/rnafm_chanrg_screen --seeds 2"
    assert shell("cell_commands rnafm/chanrg-s0:frozen_mix") == \
        f"{ch} --cells rnafm:frozen_mix --phase transfer --lr-from results/chanrg/pilot_screen --seeds 0"
    for cell in RNAFM_PIECES:
        command = shell(f"cell_commands {cell}")
        assert ";" not in command and "--runs-dir" not in command, cell
        assert ("--checkpoint-arms all" in command) == (cell.startswith("rnafm/bprna")
                                                        and cell.split(":")[-1] in ("full", "lora", "lp_ft")), cell
    assert shell("gate_files rnafm/bprna-lr1e-05:full") == shell("gate_files rnafm/chanrg-lr1e-05:full") == ""
    assert shell("gate_files rnafm/chanrg-s1:lp_ft").split() == [
        f"results/chanrg/runs/rnafm__lp_ft__lr{lr}__s0__tr30000.json" for lr in RNAFM_LRS["lp_ft"]]
    assert shell("gate_files rnafm/chanrg-s0:random_init").split() == shell(
        "gate_files rnafm/bprna-seeds:random_init").split() == [
        f"results/pilot/runs/rnafm__random_init__lr{lr}__s0.json" for lr in RNAFM_LRS["random_init"]]
    assert shell("gate_files ernierna:full") == shell("gate_files e10c/ernierna:lp_ft") == ""


def test_rnafm_launch_and_gate_sync(launcher):
    """A leftover call copies the RNA-FM screen runs of worker_c, worker_d and worker_e to worker_a first (a dry-run copies nothing);
    a launch of an RNA-FM piece also checks its model cache, and a CHANRG seeds piece gets worker_a's CHANRG screen; a
    launch without RNA-FM is unchanged; GATED is reported without "nothing left", so the roller retries."""
    run, _ = launcher
    proc, calls = run("leftover", "worker_d", FAKE_CLAIM="rnafm/chanrg-s1:full")
    assert proc.returncode == 0, proc.stderr
    syncs = [c["stdin"] for c in calls if c["stdin"].startswith("# sync_gate_files")]
    assert [s.splitlines()[0] for s in syncs] == [f"# sync_gate_files {w}" for w in ("worker_c", "worker_d", "worker_e", "worker_b")]
    assert "--exclude '*' /workers/worker_a/rna/wk/worker_b/results/pilot/runs/ /workers/worker_a/rna/results/pilot/runs/" in syncs[3]
    assert "--include 'rnafm__*__s0.json' --exclude '*' user_c@worker_c:/workers/worker_c/rna/results/pilot/runs/ " \
           "/workers/worker_a/rna/results/pilot/runs/" in syncs[0] and "--dry-run" not in syncs[0]
    [script] = launch_scripts(calls)
    assert "models--multimolecule--rnafm" in script and "--screen-from results/chanrg/rnafm_chanrg_screen --seeds 1" in script
    remote = [" ".join(c["args"]) for c in calls if c["cmd"] == "ssh"]
    assert any("rnafm__full__*__s0__tr30000.json" in r and "worker_d:/workers/worker_d/rna/results/chanrg/rnafm_chanrg_screen/" in r
               for r in remote)
    proc, calls = run("leftover", "worker_d", "--dry-run", FAKE_CLAIM="rnafm/bprna-lr1e-05:full")
    assert all("--dry-run" in c["stdin"] for c in calls if c["stdin"].startswith("# sync_gate_files"))
    assert not any("rnafm_chanrg_screen" in " ".join(c["args"]) for c in calls)
    proc, calls = run("leftover", "worker_d", FAKE_CLAIM="rinalmo-micro:lora")
    [script] = launch_scripts(calls)
    assert "models--multimolecule--rnafm" not in script
    proc, calls = run("leftover", "worker_c", FAKE_CLAIM="GATED 4")
    assert proc.returncode == 0 and "nothing left" not in proc.stdout and "4 cell(s) wait on a gate" in proc.stdout
    assert not launch_scripts(calls)


def test_vienna_runs_on_worker_a_from_committed_code(launcher):
    run, _ = launcher
    proc, calls = run("vienna", "--dry-run")
    assert proc.returncode == 0, proc.stderr
    [script] = [c["stdin"] for c in calls if c["stdin"].startswith("# vienna")]
    assert "cd /workers/worker_a/rna" in script and "rnaft.grid --dataset chanrg --cells vienna --phase screen --dry-run" in script
    assert any(c["cmd"] == "rsync" for c in calls)  # HEAD synced to worker_a first (fake state: no commit there)
    proc, calls = run("vienna")
    [script] = [c["stdin"] for c in calls if c["stdin"].startswith("# vienna")]
    assert "nice -n 10 .venv/bin/python -m rnaft.grid --dataset chanrg --cells vienna --phase screen" in script
    assert "--dry-run" not in script


def test_fetch_warns_without_the_vienna_run(launcher):
    run, _ = launcher
    proc, _ = run("fetch")
    assert proc.returncode == 0 and "vienna" not in proc.stderr
    proc, _ = run("fetch", FAKE_NO_VIENNA="1")
    assert proc.returncode == 0 and "none__vienna__lr0__s0.json" in proc.stderr and "vienna" in proc.stderr


def test_status_and_fetch_cover_the_workers(launcher):
    run, _ = launcher
    proc, calls = run("status")
    assert proc.returncode == 0 and all(f"== {w} " in proc.stdout for w in WORKERS) and "leftover ledger" in proc.stdout
    proc, calls = run("fetch")
    assert proc.returncode == 0
    scripts = [c["stdin"] for c in calls if c["stdin"].startswith("# fetch")]
    assert len(scripts) == 3 + len(WORKER_G) + 1
    for worker, script in zip(["worker_c", "worker_e", "worker_d"] + WORKER_G + ["worker_b"], scripts):
        src = ROOTS[worker] if worker == "worker_b" else f"{HOSTS[worker]}:{ROOTS[worker]}"  # worker_b is local to worker_a
        assert f"# fetch {worker}" in script and f" {src}/$dir/" in script
        for d in ("results/chanrg/runs", "results/chanrg/wiseft", "results/chanrg/drift", "results/pilot/runs",
                  "results/pilot/runs_ckpt", "results/pilot/wiseft", "results/pilot/drift"):
            assert d in script
        assert "--exclude '*.safetensors'" in script  # checkpoints stay on the workers by default
    _, calls = run("fetch", "--checkpoints")
    assert not any("safetensors" in c["stdin"] for c in calls if c["stdin"].startswith("# fetch"))


def test_unreachable_worker_g_only_warns(launcher):
    """status and fetch skip an unreachable worker_g with a warning and still cover the other workers."""
    run, _ = launcher
    proc, calls = run("status", FAKE_DOWN="user_g@")
    assert proc.returncode == 0 and all(f"== {w} " in proc.stdout for w in WORKERS)
    assert proc.stderr.count("is unreachable from worker_a; skipped") == len(WORKER_G)
    assert not any(c["stdin"].startswith("# status") and "/workers/worker_g" in c["stdin"] for c in calls)
    assert sum(c["stdin"].startswith("# status") for c in calls) == len(STATIC_WORKERS) + 1  # + worker_b
    proc, calls = run("fetch", FAKE_DOWN="user_g@")
    assert proc.returncode == 0 and "worker_g6 (user_g@worker_g) is unreachable" in proc.stderr
    assert [c["stdin"].split("\n")[0] for c in calls if c["stdin"].startswith("# fetch")] == \
        ["# fetch worker_c", "# fetch worker_e", "# fetch worker_d", "# fetch worker_b"]
    # a static worker is never probed: its own failures show as before
    assert not any("ConnectTimeout" in " ".join(c["args"]) and "worker_d true" in " ".join(c["args"]) for c in calls)


def test_worker_g_leftover_launch(launcher):
    """A worker_g root takes a leftover cell in its own root (nested roots have their own pidfile and log)."""
    run, _ = launcher
    proc, calls = run("leftover", "worker_g3", "--dry-run", FAKE_CLAIM="rinalmo-micro:frozen_mix")
    assert proc.returncode == 0, proc.stderr
    [script] = launch_scripts(calls)
    assert script.startswith("# launch worker_g3 (dry-run): rinalmo-micro:frozen_mix")
    assert "cd /workers/worker_g/rna/wk/worker_g3" in script and "setsid" not in script
    launch_call = next(c for c in calls if c["stdin"].startswith("# launch"))
    assert launch_call["args"][-1] == "ssh -o BatchMode=yes user_g@worker_g bash -s"  # through worker_a
    remote = [" ".join(c["args"]) for c in calls if c["cmd"] == "ssh"]
    assert any("code_sync_chanrg/ user_g@worker_g:/workers/worker_g/rna/wk/worker_g3/" in r for r in remote)
    assert not any("cache/hf" in r for r in remote if "rsync" in r)


def worker_state_script(launcher, worker):
    run, _ = launcher
    _, calls = run("leftover", worker, "--dry-run", FAKE_CLAIM="NONE")
    return next(c["stdin"] for c in calls if c["stdin"].startswith("# worker_state"))


@pytest.mark.skipif(shutil.which("pgrep") is None or not os.path.exists("/proc/self/cwd"), reason="needs procfs")
def test_busy_check_ignores_nested_roots(launcher, tmp_path):
    """Executing the real worker_state script: an rnaft process in worker_g2's root makes worker_g2 busy but not
    worker_g, whose root contains it; one in worker_g's own root makes worker_g busy."""
    base = tmp_path / "mp600" / "rna"
    nested = base / "wk" / "worker_g2"
    nested.mkdir(parents=True)
    scripts = {w: worker_state_script(launcher, w).replace("/workers/worker_g/rna", str(base)) for w in WORKER_G[:3]}
    assert str(nested) in scripts["worker_g"] and str(base / "wk" / "worker_g3") in scripts["worker_g"]

    def state(worker):
        return subprocess.run(["bash", "-c", scripts[worker]], capture_output=True, text=True,
                              check=True).stdout.split()[1]

    assert [state(w) for w in WORKER_G[:3]] == ["idle"] * 3
    for cwd, busy in ((nested, ["idle", "busy", "idle"]), (base, ["busy", "idle", "idle"])):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "rnaft.fake"], cwd=cwd)
        try:
            assert [state(w) for w in WORKER_G[:3]] == busy, cwd
        finally:
            proc.kill()
            proc.wait()


def test_structrfm_pieces_appended_last_with_rnafms_commands():
    """structRFM (2026-11-25): the 48 RNA-FM pieces under structrfm/, after every older cell (whose order is
    unchanged), gate pieces first; every command and gate is RNA-FM's with the model renamed, its CHANRG screen copy
    in results/chanrg/structrfm_chanrg_screen."""
    queue = leftover_queue()[:-48]  # RNAErnie's 48 pieces follow (test_rnaernie_pieces_appended_last_...)
    assert queue[-len(LATE_FILL):] == LATE_FILL  # then the 2026-11-26 cells, between structRFM and RNAErnie
    queue = queue[:-len(LATE_FILL)]
    assert sorted(queue[-48:]) == sorted(STRUCTRFM_PIECES) and not any("structrfm" in c for c in queue[:-48])
    gates = [c for c in queue[-48:] if re.match(r"structrfm/(bprna|chanrg)-lr", c)]
    assert queue[-48:-48 + len(gates)] == gates and len(gates) == 26
    for rnafm, structrfm in zip(RNAFM_PIECES, STRUCTRFM_PIECES):
        expected = shell(f"cell_commands {rnafm}").replace("--cells rnafm:", "--cells structrfm:").replace(
            "rnafm_chanrg_screen", "structrfm_chanrg_screen")
        assert shell(f"cell_commands {structrfm}") == expected, structrfm
        assert shell(f"gate_files {structrfm}") == shell(f"gate_files {rnafm}").replace("rnafm__", "structrfm__")


def test_structrfm_launch_checks_its_cache_and_syncs_its_screen(launcher):
    run, _ = launcher
    proc, calls = run("leftover", "worker_d", FAKE_CLAIM="structrfm/chanrg-s1:lp_ft")
    assert proc.returncode == 0, proc.stderr
    syncs = [c["stdin"] for c in calls if c["stdin"].startswith("# sync_gate_files")]
    assert all("--include 'structrfm__*__s0.json'" in s and "--include 'rnafm__*__s0.json'" in s for s in syncs)
    [script] = launch_scripts(calls)
    assert "models--heqin-zhu--structRFM" in script and "models--multimolecule--rnafm" not in script
    assert "--screen-from results/chanrg/structrfm_chanrg_screen --seeds 1" in script
    remote = [" ".join(c["args"]) for c in calls if c["cmd"] == "ssh"]
    assert any("structrfm__lp_ft__*__s0__tr30000.json" in r
               and "worker_d:/workers/worker_d/rna/results/chanrg/structrfm_chanrg_screen/" in r for r in remote)
    assert not any("rnafm_chanrg_screen" in r for r in remote)


def test_rnaernie_pieces_appended_last_with_rnafms_commands():
    """RNAErnie (2026-11-25): the 48 RNA-FM pieces under rnaernie/, after every older cell (structRFM's included,
    whose order is unchanged) in structRFM's order; every command and gate is RNA-FM's with the model renamed, its
    CHANRG screen copy in results/chanrg/rnaernie_chanrg_screen."""
    queue = leftover_queue()
    assert sorted(queue[-48:]) == sorted(RNAERNIE_PIECES) and not any("rnaernie" in c for c in queue[:-48])
    n = len(LATE_FILL)
    assert [c.replace("rnaernie/", "structrfm/", 1) for c in queue[-48:]] == queue[-96 - n:-48 - n]
    for rnafm, rnaernie in zip(RNAFM_PIECES, RNAERNIE_PIECES):
        expected = shell(f"cell_commands {rnafm}").replace("--cells rnafm:", "--cells rnaernie:").replace(
            "rnafm_chanrg_screen", "rnaernie_chanrg_screen")
        assert shell(f"cell_commands {rnaernie}") == expected, rnaernie
        assert shell(f"gate_files {rnaernie}") == shell(f"gate_files {rnafm}").replace("rnafm__", "rnaernie__")


def test_rnaernie_launch_checks_its_cache_and_syncs_its_screen(launcher):
    run, _ = launcher
    proc, calls = run("leftover", "worker_c", FAKE_CLAIM="rnaernie/chanrg-s2:full")
    assert proc.returncode == 0, proc.stderr
    syncs = [c["stdin"] for c in calls if c["stdin"].startswith("# sync_gate_files")]
    assert syncs and all("--include 'rnaernie__*__s0.json'" in s and "--include 'structrfm__*__s0.json'" in s
                         for s in syncs)
    [script] = launch_scripts(calls)
    assert "models--multimolecule--rnaernie" in script
    assert "models--multimolecule--rnafm" not in script and "models--heqin-zhu--structRFM" not in script
    assert "--screen-from results/chanrg/rnaernie_chanrg_screen --seeds 2" in script
    remote = [" ".join(c["args"]) for c in calls if c["cmd"] == "ssh"]
    assert any("rnaernie__full__*__s0__tr30000.json" in r
               and "/workers/worker_c/rna/results/chanrg/rnaernie_chanrg_screen/" in r for r in remote)
    assert not any("rnafm_chanrg_screen" in r or "structrfm_chanrg_screen" in r for r in remote)
