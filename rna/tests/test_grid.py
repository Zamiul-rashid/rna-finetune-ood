"""Tests for rnaft.grid: cell parsing, LR selection from screen files, commands, and phase orchestration."""

import json
import subprocess

import numpy as np
import pytest

from rnaft import grid, models
from rnaft.data import Example, write_split
from rnaft.grid import Cell, Job, Options, grid_cells, make_cell, parse_cells, run_grid, seed_jobs, select_lr


def write_run(runs_dir, job, val_f1):
    """Minimal result file with the keys grid reads."""
    path = job.path(runs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": {"model": job.cell.model, "arm": job.cell.arm, "lr": job.lr,
                                           "seed": job.seed},
                                "results": {"val": {"f1": val_f1}}}))
    return path


def test_constants_match_models_module():
    assert grid.MODELS == tuple(models.MODEL_REPOS)
    assert grid.ARMS == ("vienna",) + models.ARMS
    assert set(grid.LR_GRID) == set(grid.ARMS)
    assert all(list(lrs) == sorted(lrs) for lrs in grid.LR_GRID.values())


def test_grid_cells_dedupes_backbone_free_arms():
    cells = grid_cells(["ernierna", "rinalmo-mega"], ["vienna", "onehot", "lora"])
    assert cells == [Cell("none", "vienna"), Cell("none", "onehot"), Cell("ernierna", "lora"),
                     Cell("rinalmo-mega", "lora")]
    assert len(grid_cells(list(grid.MODELS), list(grid.MAIN_ARMS))) == 2 + 6 * 6
    assert len(grid_cells(list(grid.MODELS), list(grid.ARMS))) == 2 + 6 * 8  # + the two LoRA rank arms
    assert len(grid_cells(list(grid.PILOT_MODELS), list(grid.PILOT_ARMS))) == 2 + 2 * 5


def test_parse_cells():
    cells = parse_cells("ernierna:full, rinalmo-mega:lora,onehot,none:vienna,ernierna:full,ernierna:onehot")
    assert cells == [Cell("ernierna", "full"), Cell("rinalmo-mega", "lora"), Cell("none", "onehot"),
                     Cell("none", "vienna")]
    with pytest.raises(ValueError):
        parse_cells("ernierna:bogus")
    with pytest.raises(ValueError):
        make_cell("none", "full")


def test_job_path_matches_train_naming():
    from rnaft.train import result_name

    for model, arm, lr, seed in [("ernierna", "lora", 3e-4, 1), ("rinalmo-mega", "full", 1e-5, 0),
                                 ("ernierna", "onehot", 1e-3, 2)]:
        job = Job(make_cell(model, arm), lr, seed)
        assert job.path(grid.PILOT_RUNS_DIR).name == result_name(model, arm, lr, seed)
    assert Job(Cell("none", "vienna"), 0.0, 0).path(grid.PILOT_RUNS_DIR).name == "none__vienna__lr0__s0.json"


def test_select_lr_prefers_best_then_smaller():
    assert select_lr({1e-4: 0.5, 3e-4: 0.7, 1e-3: 0.6}) == 3e-4
    assert select_lr({1e-4: 0.7, 3e-4: 0.7, 1e-3: 0.6}) == 1e-4


def test_seed_jobs_read_screen_files(tmp_path):
    cell = Cell("ernierna", "full")
    assert seed_jobs(cell, tmp_path) is None
    for lr, f1 in zip(grid.LR_GRID["full"], [0.50, 0.62, 0.55]):
        write_run(tmp_path, Job(cell, lr, 0), f1)
    assert seed_jobs(cell, tmp_path) == [Job(cell, 3e-5, 1), Job(cell, 3e-5, 2)]
    assert seed_jobs(Cell("none", "vienna"), tmp_path) == []


def test_job_command_smoke_flags(tmp_path):
    options = Options(runs_dir=tmp_path, max_epochs=1, subset=300, eval_subset=200)
    cmd = grid.job_command(Job(Cell("rinalmo-mega", "lora"), 1e-4, 2), options)
    text = " ".join(cmd)
    assert "-m rnaft.train" in text and "--model rinalmo-mega --arm lora --lr 0.0001 --seed 2" in text
    assert "--max-epochs 1 --subset 300 --eval-subset 200" in text and f"--out-dir {tmp_path}" in text
    vienna = " ".join(grid.job_command(Job(Cell("none", "vienna"), 0.0, 0), options))
    assert "-m rnaft.baselines" in vienna and "--subset 200" in vienna
    assert "--max-epochs" not in " ".join(grid.job_command(Job(Cell("none", "onehot"), 1e-3, 0), Options()))


def test_run_grid_screen_then_seeds(tmp_path, monkeypatch):
    """Fake child processes: screen runs every LR, seeds follow the val-best LR, existing files are skipped."""
    calls = []
    scores = {3e-4: 0.4, 1e-3: 0.6, 3e-3: 0.5}

    def fake_run(cmd, cwd, env):
        args = dict(zip(cmd[::2], cmd[1::2]))  # flag -> value pairs (good enough for these commands)
        lr, seed = float(cmd[cmd.index("--lr") + 1]), int(cmd[cmd.index("--seed") + 1])
        calls.append((lr, seed))
        write_run(tmp_path, Job(Cell("none", "onehot"), lr, seed), scores[lr])
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    write_run(tmp_path, Job(Cell("none", "onehot"), 3e-3, 0), 0.5)  # already done: skipped
    assert run_grid([Cell("none", "onehot")], "all", Options(runs_dir=tmp_path)) == []
    assert calls == [(3e-4, 0), (1e-3, 0), (1e-3, 1), (1e-3, 2)]


def test_run_grid_reports_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(grid.subprocess, "run", lambda cmd, cwd, env: subprocess.CompletedProcess(cmd, 1))
    problems = run_grid([Cell("ernierna", "lora")], "all", Options(runs_dir=tmp_path))
    assert len(problems) == 4 and problems[-1] == "ernierna:lora seeds (screen incomplete)"


def tiny_data(root, n=6):
    rng = np.random.default_rng(0)
    root.mkdir()
    for split in ("train", "val", "test_id", "test_ood"):
        examples = []
        for k in range(n):
            seq = "".join(rng.choice(list("ACGU"), 24))
            examples.append(Example(f"{split}{k}", seq, np.array([[0, 23], [1, 22]], dtype=np.int32)))
        write_split(examples, root / f"{split}.jsonl")


def test_real_child_processes(tmp_path):
    """One real vienna run and one real one-epoch onehot run through the CLI commands grid builds."""
    tiny_data(tmp_path / "data")
    options = Options(runs_dir=tmp_path / "runs", data_root=tmp_path / "data", max_epochs=1, subset=4,
                      eval_subset=3)
    assert grid.run_job(Job(Cell("none", "vienna"), 0.0, 0), options)
    assert grid.run_job(Job(Cell("none", "onehot"), 1e-3, 0), options)
    vienna = json.loads((tmp_path / "runs" / "none__vienna__lr0__s0.json").read_text())
    onehot = json.loads((tmp_path / "runs" / "none__onehot__lr0.001__s0.json").read_text())
    assert vienna["results"]["test_ood"]["n"] == onehot["results"]["test_ood"]["n"] == 3
    assert onehot["n_train"] == 4 and onehot["epochs_run"] == 1


WORKERS = {"worker_a", "worker_e", "worker_c", "worker_d"}


def launch_assignment() -> dict[str, list[Cell]]:
    """worker -> cells, parsed from the CELLS table of launch_pilot.sh."""
    import re

    text = (grid.RNA_ROOT / "launch_pilot.sh").read_text()
    block = text[text.index("declare -A CELLS=("):]
    lists = re.findall(r'\[(\w+)\]="([^"]+)"', block[:block.index("\n)")])
    assert len({worker for worker, _ in lists}) == len(lists)  # no worker listed twice
    return {worker: parse_cells(cells) for worker, cells in lists}


def test_launch_assignment_covers_every_cell_once():
    """launch_pilot.sh splits the full grid across the four workers with no cell missing or duplicated."""
    assignment = launch_assignment()
    assert set(assignment) == WORKERS and all(assignment.values())
    assigned = [cell for cells in assignment.values() for cell in cells]
    assert sorted(map(str, assigned)) == sorted(map(str, grid_cells(list(grid.PILOT_MODELS), list(grid.PILOT_ARMS))))
    assert Cell("none", "vienna") in assignment["worker_a"]  # CPU baseline, already run on worker_a


def test_launch_script_knows_every_worker():
    """HOST, ROOT, status and fetch cover all four workers."""
    import re

    text = (grid.RNA_ROOT / "launch_pilot.sh").read_text()
    for table in ("HOST", "ROOT"):
        line = next(line for line in text.splitlines() if line.startswith(f"declare -A {table}="))
        assert set(re.findall(r"\[(\w+)\]=", line)) == WORKERS, table
    assert "for worker in $WORKERS" in text and 'WORKERS="worker_a worker_c worker_e worker_d"' in text
    assert "worker_a|worker_e|worker_c|worker_d)" in text


# ---- CHANRG: dataset and train subsample through the grid -------------------------------------------------

def test_default_runs_dirs():
    assert grid.runs_dir_for() == grid.PILOT_RUNS_DIR
    assert grid.runs_dir_for(smoke=True) == grid.SMOKE_RUNS_DIR
    assert grid.runs_dir_for("chanrg") == grid.RNA_ROOT / "results" / "chanrg" / "runs"
    assert grid.runs_dir_for("chanrg", smoke=True) == grid.RNA_ROOT / "results" / "chanrg" / "smoke" / "runs"


def test_job_path_with_train_subsample():
    from rnaft.train import result_name

    job = Job(Cell("rinalmo-mega", "full"), 3e-5, 1, 30000)
    assert job.path(grid.PILOT_RUNS_DIR).name == result_name("rinalmo-mega", "full", 3e-5, 1, 30000)
    assert job.path(grid.PILOT_RUNS_DIR).name == "rinalmo-mega__full__lr3e-05__s1__tr30000.json"
    assert Job(Cell("none", "vienna"), 0.0, 0, 30000).path(grid.PILOT_RUNS_DIR).name == "none__vienna__lr0__s0.json"


def test_job_command_dataset_flags(tmp_path):
    bprna = grid.job_command(Job(Cell("ernierna", "lora"), 1e-4, 0), Options(runs_dir=tmp_path))
    assert "--dataset" not in bprna and "--train-subsample" not in bprna  # the pilot's commands are unchanged
    chanrg = Options(runs_dir=tmp_path, dataset="chanrg", train_subsample=30000)
    text = " ".join(grid.job_command(Job(Cell("ernierna", "lora"), 1e-4, 0, 30000), chanrg))
    assert text.endswith("--dataset chanrg --train-subsample 30000")
    budget = grid.job_command(Job(Cell("ernierna", "lora"), 1e-4, 0), Options(runs_dir=tmp_path, token_budget=1024))
    assert budget[-2:] == ["--token-budget", "1024"]
    vienna = " ".join(grid.job_command(Job(Cell("none", "vienna"), 0.0, 0), Options(runs_dir=tmp_path)))
    assert "--split val,test_id,test_ood " in vienna


def test_seed_jobs_with_train_subsample(tmp_path):
    cell = Cell("ernierna", "frozen_last")
    for lr, f1 in zip(grid.LR_GRID["frozen_last"], [0.5, 0.4, 0.7]):
        write_run(tmp_path, Job(cell, lr, 0), f1 - 0.3)  # full-train screen: must not be read
        write_run(tmp_path, Job(cell, lr, 0, 30000), f1)
    assert seed_jobs(cell, tmp_path, 30000) == [Job(cell, 3e-3, 1, 30000), Job(cell, 3e-3, 2, 30000)]
    assert seed_jobs(Cell("ernierna", "lora"), tmp_path, 30000) is None


def test_run_grid_chanrg_runs_vienna_and_passes_flags(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, cwd, env):
        calls.append(cmd)
        if "rnaft.baselines" in cmd:
            (tmp_path / "none__vienna__lr0__s0.json").write_text(json.dumps(
                {"config": {"arm": "vienna"}, "results": {s: {} for s in grid.eval_splits("chanrg")}}))
            return subprocess.CompletedProcess(cmd, 0)
        lr, seed = float(cmd[cmd.index("--lr") + 1]), int(cmd[cmd.index("--seed") + 1])
        write_run(tmp_path, Job(Cell("none", "onehot"), lr, seed, 300), {3e-4: 0.4, 1e-3: 0.6, 3e-3: 0.5}[lr])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    options = Options(runs_dir=tmp_path, dataset="chanrg", train_subsample=300)
    problems = run_grid([Cell("none", "vienna"), Cell("none", "onehot")], "all", options)
    assert problems == []
    vienna, trained = calls[0], calls[1:]
    assert "rnaft.baselines" in vienna and vienna[-2:] == ["--dataset", "chanrg"]
    assert "--split val,test_id,test_genA,test_genC,test_genF " in " ".join(vienna)
    assert len(trained) == 5
    assert all(cmd[-4:] == ["--dataset", "chanrg", "--train-subsample", "300"] for cmd in trained)
    assert sorted(p.name for p in tmp_path.iterdir())[-2] == "none__onehot__lr0.003__s0__tr300.json"
    # a rerun skips everything; a bpRNA grid pointed at this directory reports the CHANRG vienna file
    assert run_grid([Cell("none", "vienna")], "screen", options) == [] and len(calls) == 6
    assert run_grid([Cell("none", "vienna")], "screen", Options(runs_dir=tmp_path)) == ["none__vienna__lr0__s0.json"]
    assert len(calls) == 6


def test_real_child_process_chanrg(tmp_path):
    """One real one-epoch onehot run on CHANRG-layout data through the command grid builds."""
    root = tmp_path / "data"
    root.mkdir()
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test_id", "test_genA", "test_genC", "test_genF"):
        examples = []
        for k in range(6):
            seq = "".join(rng.choice(list("ACGU"), 24))
            examples.append(Example(f"{split}{k}", seq, np.array([[0, 23], [1, 22]], dtype=np.int32),
                                    {"family": f"RF{k % 2}", "clan": None, "architecture": None,
                                     "super_family": None}))
        write_split(examples, root / f"{split}.jsonl")
    options = Options(runs_dir=tmp_path / "runs", data_root=root, max_epochs=1, eval_subset=3,
                      dataset="chanrg", train_subsample=4)
    assert grid.run_job(Job(Cell("none", "onehot"), 1e-3, 0, 4), options)
    run = json.loads((tmp_path / "runs" / "none__onehot__lr0.001__s0__tr4.json").read_text())
    assert run["n_train"] == 4 and run["config"]["dataset"] == "chanrg"
    assert {split: res["n"] for split, res in run["results"].items()} == {
        "val": 3, "test_id": 3, "test_genA": 3, "test_genC": 3, "test_genF": 3}


def test_transfer_phase_uses_the_pilot_screen(tmp_path, monkeypatch):
    """Seeds 0-2 on CHANRG at the LR the bpRNA screen chose; an incomplete screen there blocks the cell."""
    pilot, chanrg = tmp_path / "pilot", tmp_path / "chanrg"
    cell = Cell("ernierna", "full")
    for lr, f1 in zip(grid.LR_GRID["full"], [0.50, 0.62, 0.55]):
        write_run(pilot, Job(cell, lr, 0), f1)
    assert grid.transfer_jobs(cell, pilot, 30000) == [Job(cell, 3e-5, s, 30000) for s in (0, 1, 2)]
    assert grid.transfer_jobs(Cell("ernierna", "lora"), pilot) is None
    calls = []

    def fake_run(cmd, cwd, env):
        calls.append((cmd[cmd.index("--lr") + 1], cmd[cmd.index("--seed") + 1]))
        lr, seed = float(calls[-1][0]), int(calls[-1][1])
        write_run(chanrg, Job(cell, lr, seed, 30000), 0.4)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    options = Options(runs_dir=chanrg, dataset="chanrg", train_subsample=30000, lr_from=pilot)
    problems = run_grid([cell, Cell("ernierna", "lora")], "transfer", options)
    assert calls == [("3e-05", "0"), ("3e-05", "1"), ("3e-05", "2")]
    assert problems == [f"ernierna:lora transfer (screen in {pilot} incomplete)"]
    with pytest.raises(ValueError, match="lr_from"):
        run_grid([cell], "transfer", Options(runs_dir=chanrg, dataset="chanrg"))


# ---- LP-FT ------------------------------------------------------------------------------------------------

def test_lp_ft_arm_and_pilot_defaults():
    """lp_ft screens full's backbone grid; the pilot's arm list (and the CLI default) is unchanged."""
    assert grid.PILOT_ARMS == ("vienna", "onehot", "frozen_last", "frozen_mix", "lora", "full", "random_init")
    assert grid.MAIN_ARMS == grid.PILOT_ARMS + ("lp_ft",)
    assert grid.ARMS == grid.MAIN_ARMS + grid.LORA_RANK_ARMS
    assert grid.LR_GRID["lp_ft"] == grid.LR_GRID["full"] == (1e-5, 3e-5, 1e-4)
    job = Job(make_cell("rinalmo-mega", "lp_ft"), 3e-5, 0, 30000)
    assert job.path(grid.PILOT_RUNS_DIR).name == "rinalmo-mega__lp_ft__lr3e-05__s0__tr30000.json"
    assert "--arm lp_ft --lr 3e-05" in " ".join(grid.job_command(job, Options()))
    assert grid.transfer_jobs(make_cell("ernierna", "lp_ft"), grid.PILOT_RUNS_DIR.parent / "no_such_dir") is None


def test_default_arms_are_the_pilots(tmp_path, monkeypatch, capsys):
    """A bare `python -m rnaft.grid --dry-run` plans exactly the pilot's cells (no lp_ft, no rinalmo-micro) with
    the pilot's options (no checkpoint flag)."""
    planned = []

    def fake_run_grid(cells, phase, options, dry_run):
        planned.extend(cells)
        assert options.checkpoint_arms is None
        return []

    monkeypatch.setattr(grid, "run_grid", fake_run_grid)
    grid.main(["--dry-run", "--runs-dir", str(tmp_path)])
    assert grid.PILOT_MODELS == ("ernierna", "rinalmo-mega")
    assert planned == grid_cells(list(grid.PILOT_MODELS), list(grid.PILOT_ARMS))
    assert len(planned) == 12 and all(cell.model != "rinalmo-micro" for cell in planned)


def test_rinalmo_micro_cells_and_checkpoint_flag(tmp_path):
    """rinalmo-micro is a model of the grid by name; --checkpoint-arms reaches the training command only when set."""
    # rnafm appended last (2026-11-23), then structrfm and rnaernie (2026-11-25)
    assert grid.MODELS == ("ernierna", "rinalmo-mega", "rinalmo-micro", "rnafm", "structrfm", "rnaernie")
    assert grid.LATE_MODELS == ("rnafm", "structrfm", "rnaernie") and grid.STRUCTURE_SUPERVISED_MODELS == ("structrfm",)
    assert parse_cells("rinalmo-micro:lp_ft") == [Cell("rinalmo-micro", "lp_ft")]
    job = Job(Cell("rinalmo-micro", "full"), 3e-5, 0)
    plain = grid.job_command(job, Options(runs_dir=tmp_path))
    assert "--checkpoint-arms" not in plain
    flagged = grid.job_command(job, Options(runs_dir=tmp_path, checkpoint_arms="all"))
    assert flagged == plain + ["--checkpoint-arms", "all"]
    vienna = grid.job_command(Job(Cell("none", "vienna"), 0.0, 0), Options(runs_dir=tmp_path, checkpoint_arms="all"))
    assert "--checkpoint-arms" not in vienna


def test_lp_ft_screen_then_seeds_on_chanrg(tmp_path, monkeypatch):
    """lp_ft gets its own screen (3 LRs, seed 0) and then seeds 1, 2 at the val-best LR, all with __tr{N}."""
    cell = Cell("ernierna", "lp_ft")
    calls = []

    def fake_run(cmd, cwd, env):
        lr, seed = float(cmd[cmd.index("--lr") + 1]), int(cmd[cmd.index("--seed") + 1])
        calls.append((lr, seed))
        write_run(tmp_path, Job(cell, lr, seed, 300), {1e-5: 0.5, 3e-5: 0.4, 1e-4: 0.45}[lr])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    options = Options(runs_dir=tmp_path, dataset="chanrg", train_subsample=300)
    assert run_grid([cell], "all", options) == []
    assert calls == [(1e-5, 0), (3e-5, 0), (1e-4, 0), (1e-5, 1), (1e-5, 2)]


# ---- LoRA rank arms ---------------------------------------------------------------------------------------------

def test_lora_rank_arms_in_the_grid(tmp_path):
    """lora_r4 / lora_r64 have lora's LR grid, their own run names and commands, and are in no default list."""
    assert grid.LORA_RANK_ARMS == tuple(models.LORA_RANK_ARMS) == ("lora_r4", "lora_r64")
    assert not set(grid.LORA_RANK_ARMS) & set(grid.PILOT_ARMS + grid.MAIN_ARMS)
    for arm in grid.LORA_RANK_ARMS:
        assert grid.LR_GRID[arm] == grid.LR_GRID["lora"] == (1e-4, 3e-4, 1e-3)
        assert parse_cells(f"rinalmo-mega:{arm}") == [Cell("rinalmo-mega", arm)]
        job = Job(make_cell("rinalmo-mega", arm), 3e-4, 0)
        assert job.path(tmp_path).name == f"rinalmo-mega__{arm}__lr0.0003__s0.json"
        cmd = " ".join(grid.job_command(job, Options(runs_dir=tmp_path, checkpoint_arms="all")))
        assert f"--model rinalmo-mega --arm {arm} --lr 0.0003 --seed 0" in cmd and cmd.endswith("--checkpoint-arms all")
    lora = grid.job_command(Job(Cell("rinalmo-mega", "lora"), 3e-4, 0), Options(runs_dir=tmp_path))
    assert "--arm lora --lr 0.0003" in " ".join(lora)  # the existing arm's command is untouched


def test_lora_rank_screen_then_seeds_on_bprna(tmp_path, monkeypatch):
    """Each rank screens lora's 3 LRs on seed 0 (bpRNA val), then seeds 1-2 at its own val-best LR."""
    calls = []
    val = {"lora_r4": {1e-4: 0.5, 3e-4: 0.6, 1e-3: 0.4}, "lora_r64": {1e-4: 0.7, 3e-4: 0.6, 1e-3: 0.4}}

    def fake_run(cmd, cwd, env):
        arm, lr, seed = cmd[cmd.index("--arm") + 1], float(cmd[cmd.index("--lr") + 1]), int(cmd[cmd.index("--seed") + 1])
        calls.append((arm, lr, seed))
        write_run(tmp_path, Job(Cell("rinalmo-mega", arm), lr, seed), val[arm][lr])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    cells = parse_cells("rinalmo-mega:lora_r4,rinalmo-mega:lora_r64")
    assert run_grid(cells, "all", Options(runs_dir=tmp_path, checkpoint_arms="all")) == []
    assert calls == [("lora_r4", 1e-4, 0), ("lora_r4", 3e-4, 0), ("lora_r4", 1e-3, 0),
                     ("lora_r64", 1e-4, 0), ("lora_r64", 3e-4, 0), ("lora_r64", 1e-3, 0),
                     ("lora_r4", 3e-4, 1), ("lora_r4", 3e-4, 2), ("lora_r64", 1e-4, 1), ("lora_r64", 1e-4, 2)]


def test_list_phase_runs_exactly_lrs_by_seeds(tmp_path, monkeypatch):
    """README E10: the list phase runs lrs x seeds with no selection, skips existing files, and its runs (an LR
    outside the grid, seeds at non-selected LRs) never change the screen's LR choice."""
    calls = []

    def fake_run(cmd, cwd, env):
        lr, seed = float(cmd[cmd.index("--lr") + 1]), int(cmd[cmd.index("--seed") + 1])
        calls.append((lr, seed))
        write_run(tmp_path, Job(Cell("ernierna", "full"), lr, seed), 0.9)  # high val F1: must not be selected
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    for lr, f1 in ((1e-5, 0.5), (3e-5, 0.6), (1e-4, 0.7)):
        write_run(tmp_path, Job(Cell("ernierna", "full"), lr, 0), f1)
    write_run(tmp_path, Job(Cell("ernierna", "full"), 1e-5, 1), 0.5)  # already done: skipped
    options = Options(runs_dir=tmp_path, lrs=(1e-5, 3e-5), seeds=(1, 2))
    assert run_grid([Cell("ernierna", "full")], "list", options) == []
    assert calls == [(1e-5, 2), (3e-5, 1), (3e-5, 2)]
    options = Options(runs_dir=tmp_path, lrs=(3e-6,), seeds=(0, 1, 2))
    assert run_grid([Cell("ernierna", "full")], "list", options) == []
    assert calls[3:] == [(3e-6, 0), (3e-6, 1), (3e-6, 2)]
    assert Job(Cell("ernierna", "full"), 3e-6, 0).path(tmp_path).name == "ernierna__full__lr3e-06__s0.json"
    assert grid.best_lr(Cell("ernierna", "full"), tmp_path) == 1e-4


def test_list_phase_cli_checks(tmp_path):
    with pytest.raises(SystemExit):
        grid.main(["--cells", "ernierna:full", "--phase", "list", "--lrs", "1e-5", "--runs-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        grid.main(["--cells", "ernierna:full", "--phase", "screen", "--seeds", "1", "--runs-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        grid.main(["--cells", "vienna", "--phase", "list", "--lrs", "0", "--seeds", "0", "--runs-dir", str(tmp_path)])
    with pytest.raises(ValueError):
        run_grid([Cell("ernierna", "full")], "list", Options(runs_dir=tmp_path))


def test_list_phase_dry_run_commands(tmp_path, capsys):
    grid.main(["--cells", "rinalmo-micro:full", "--phase", "list", "--lrs", "1e-5,3e-5", "--seeds", "1,2",
               "--runs-dir", str(tmp_path), "--dry-run"])
    out = [line for line in capsys.readouterr().out.splitlines() if "dry-run" in line]
    assert len(out) == 4
    assert "--model rinalmo-micro --arm full --lr 1e-05 --seed 1" in out[0]
    assert "--lr 3e-05 --seed 2" in out[3]
    assert "--checkpoint-arms" not in out[0]


def test_require_gpu(tmp_path, monkeypatch):
    """README E10c: the one-GPU repeats refuse any card but the named one; a dry-run does not check."""
    assert grid.gpu_matches("RTX_4080_SUPER", ["NVIDIA GeForce RTX 4080 SUPER"])
    assert not grid.gpu_matches("RTX_4080_SUPER", ["NVIDIA GeForce RTX 4080"])
    assert not grid.gpu_matches("RTX_4080_SUPER", ["NVIDIA GeForce RTX 3080 Ti"])
    assert not grid.gpu_matches("RTX_4080_SUPER", [])
    argv = ["--cells", "ernierna:frozen_last", "--phase", "list", "--lrs", "1e-3", "--seeds", "0",
            "--runs-dir", str(tmp_path), "--require-gpu", "RTX_4080_SUPER"]
    monkeypatch.setattr(grid, "gpu_names", lambda: ["NVIDIA GeForce RTX 4090"])
    monkeypatch.setattr(grid.subprocess, "run", lambda *a, **k: pytest.fail("must not start a run"))
    with pytest.raises(SystemExit):
        grid.main(argv)
    grid.main(argv + ["--dry-run"])  # no check, no run


def test_pieces_seed_filter_and_screen_from(tmp_path, monkeypatch):
    """launch_chanrg.sh's RNA-FM pieces: `--seeds` keeps only those seeds of the seeds / transfer phase, and
    `--screen-from` reads the seed-0 screen from another directory (with the train-subsample naming); without them
    the phases plan exactly what they did."""
    screen, runs, pilot = tmp_path / "screen", tmp_path / "runs", tmp_path / "pilot"
    cell = Cell("rnafm", "full")
    for lr, f1 in ((1e-5, 0.5), (3e-5, 0.7), (1e-4, 0.6)):
        write_run(screen, Job(cell, lr, 0, 30000), f1)
        write_run(pilot, Job(cell, lr, 0), f1 - (0.3 if lr == 3e-5 else 0))  # bpRNA screen: 1e-4 wins there
    calls = []

    def fake_run(cmd, cwd, env):
        calls.append((cmd[cmd.index("--lr") + 1], int(cmd[cmd.index("--seed") + 1])))
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(grid.subprocess, "run", fake_run)
    assert grid.seed_jobs(cell, runs, 30000) is None  # its own runs dir has no screen
    options = Options(runs_dir=runs, train_subsample=30000, screen_from=screen, seeds=(2,), dataset="chanrg")
    run_grid([cell], "seeds", options)
    assert calls == [("3e-05", 2)]
    options = Options(runs_dir=runs, train_subsample=30000, lr_from=pilot, seeds=(0,), dataset="chanrg")
    run_grid([cell], "transfer", options)
    assert calls[1:] == [("0.0001", 0)]
    calls.clear()
    run_grid([cell], "transfer", Options(runs_dir=runs, train_subsample=30000, lr_from=pilot, dataset="chanrg"))
    assert calls == [("0.0001", 0), ("0.0001", 1), ("0.0001", 2)]


def test_pieces_cli_checks(tmp_path):
    base = ["--cells", "rnafm:full", "--runs-dir", str(tmp_path), "--dry-run"]
    for bad in (["--phase", "seeds", "--seeds", "0"], ["--phase", "transfer", "--lr-from", str(tmp_path),
                                                       "--seeds", "3"],
                ["--phase", "screen", "--screen-from", str(tmp_path)], ["--phase", "all", "--seeds", "1"]):
        with pytest.raises(SystemExit):
            grid.main(base + bad)
