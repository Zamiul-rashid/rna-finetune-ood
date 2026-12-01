"""Run the pilot grid: the LR screen on seed 0, then seeds 1 and 2 at each cell's val-best LR.

A cell is one (model, arm). `onehot` and `vienna` have no backbone, so their model is `none` and they form
one cell each whatever `--models` says. Phases (SPEC_pilot.md, "Outputs"):
    screen  seed 0 at every LR of the arm's grid (vienna: its single deterministic run)
    seeds   seeds 1 and 2 at the LR whose seed-0 run has the highest val F1 (`results.val.f1`); a cell whose
            screen is incomplete is skipped with a message, so the phase can be re-run later
    all     screen for every cell, then seeds for every cell
    transfer  seeds 0, 1 and 2 at the cell's val-best LR from the screen in another runs directory
            (`--lr-from`, e.g. the bpRNA pilot's results/pilot/runs); no screen on this dataset. A cell whose
            screen there is incomplete is skipped with a message
    list    exactly the runs `--lrs` x `--seeds` for every cell, no selection (README E10: extra seeds at the LRs
            validation did not select, and an LR outside the arm's grid). These runs never enter a screen's LR
            choice: `best_lr` reads only the arm's LR_GRID at seed 0, so give them their own `--runs-dir`
Pieces (launch_chanrg.sh, RNA-FM): `--seeds` with `seeds` or `transfer` runs only those of the phase's seeds (e.g.
`--phase transfer --seeds 1`), and `--screen-from DIR` makes `seeds` read the seed-0 screen from DIR (a screen that ran
on another worker, copied there). Without them both phases are unchanged.
Every run is a child process (`python -m rnaft.train` or `python -m rnaft.baselines`), so a crash or an
out-of-memory error in one run cannot take down the rest and GPU memory is fully released between runs.
Existing result files are skipped. The exit status is 1 if any run failed.

Arms: the pilot's seven (PILOT_ARMS, the default of `--arms`, so a bare `python -m rnaft.grid` plans exactly
the pilot's runs) plus `lp_ft` (LP-FT, rnaft.train.run_lp_ft), whose LR grid is full's backbone grid
{1e-5, 3e-5, 1e-4}. The bpRNA pilot never screened lp_ft, so on CHANRG it gets its own screen (`--phase all`)
rather than `transfer`; `full` gets the same CHANRG screen (launch_chanrg.sh), so both arms of the lp_ft vs full
contrast are chosen on CHANRG val (docs/chanrg_runplan.md).

Examples:
    python -m rnaft.grid --models ernierna,rinalmo-mega --arms frozen_last,lora --phase screen
    python -m rnaft.grid --cells ernierna:full,rinalmo-mega:lora,onehot,vienna --phase all
    python -m rnaft.grid --smoke --phase all           # every cell, 1 epoch, subsets, results/smoke/runs
    python -m rnaft.grid --timing                      # seconds per full-train epoch for every cell
    python -m rnaft.grid --dataset chanrg --train-subsample 30000 --cells rinalmo-mega:lora --phase all
    python -m rnaft.grid --dataset chanrg --smoke --cells ernierna:frozen_last   # results/chanrg/smoke/runs

LoRA rank arms `lora_r4` and `lora_r64` (rnaft.models.LORA_RANK_ARMS; README change 7): `lora` at ranks 4 and 64
with lora's LR grid. They run only when named (`--cells rinalmo-mega:lora_r4`, launch_chanrg.sh's
`bprna/rinalmo-mega:lora_r4` and `:lora_r64`: screen on bpRNA val, then seeds 1-2, with checkpoints); they are in
neither PILOT_ARMS nor MAIN_ARMS (the CHANRG main grid).

Models: `--models` defaults to the pilot's two (PILOT_MODELS); `rinalmo-micro`, `rnafm`, `structrfm` and `rnaernie`
are available by name (MODELS). They lack a pilot screen; they get it from their own bpRNA screens (launch_chanrg.sh).
`--checkpoint-arms` is passed to every training run only when given (rnaft.train defaults to `auto`: checkpoints
for every arm on CHANRG, none on bpRNA), so the pilot's commands are unchanged.

Datasets: `--dataset bprna` (default) is the pilot, unchanged: data in rna/data, runs in results/pilot/runs
(smoke: results/smoke/runs), child commands identical to the pilot's. `--dataset chanrg` reads rna/data/chanrg
and writes results/chanrg/runs (smoke: results/chanrg/smoke/runs); `--train-subsample N` trains every run on
the same family-stratified subsample and adds `__tr{N}` to the run names. The vienna cell runs on CHANRG too
(`rnaft.baselines --dataset chanrg`); it trains nothing, so its file has no `__tr{N}` and serves every subsample.
An existing result file of another dataset is reported as a problem, never skipped as done.

`--timing` measures, for each trained cell, the seconds per epoch on the full training set: it times
TIMING_STEPS optimizer steps (after TIMING_WARMUP untimed ones) taken from a shuffled epoch of real,
length-bucketed batches, extrapolates linearly to all batches of the epoch, and adds a measured full val
pass (prediction + the calibrated threshold sweep), which every epoch also pays.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from rnaft.baselines import run_path
from rnaft.data import (
    DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASET,
    RNA_ROOT,
    check_existing_result,
    default_data_root,
    eval_splits,
    results_base,
)

PILOT_MODELS = ("ernierna", "rinalmo-mega")  # the bpRNA pilot's models and the default of --models
MODELS = PILOT_MODELS + ("rinalmo-micro",)  # rinalmo-micro: the size trend (README section 3), no pilot screen
MODELS += ("rnafm",)  # RNA-FM (2026-11-23): fourth model, full treatment, no pilot screen (bpRNA screen in its pieces)
MODELS += ("structrfm",)  # structRFM (2026-11-25): fifth model, RNA-FM's treatment (README section 9, draft addendum)
MODELS += ("rnaernie",)  # RNAErnie (2026-11-25): sixth model, RNA-FM's treatment (docs/rnaernie_note.md)
# Models registered after the original pre-registration (README section 9, RNA-FM addendum): each is its own Holm
# family in rnaft.report, and rnaft.drift keeps it out of the pooled-across-models summaries of the registered models.
LATE_MODELS = ("rnafm", "structrfm", "rnaernie")  # rnaernie: sequence-only, so pooled in `all_with_late` like rnafm
# structRFM was pretrained on predicted secondary structures (docs/structrfm_note.md): a
# structure-supervised model, labelled as such and never pooled with the sequence-only models (rnaft.drift).
STRUCTURE_SUPERVISED_MODELS = ("structrfm",)
NO_BACKBONE_ARMS = ("vienna", "onehot")
PILOT_ARMS = ("vienna", "onehot", "frozen_last", "frozen_mix", "lora", "full", "random_init")
# LoRA rank sensitivity (rnaft.models.LORA_RANK_ARMS): `lora` at ranks 4 and 64, run only where a cell names them
# (launch_chanrg.sh: bprna/rinalmo-mega:lora_r4 and :lora_r64); never in PILOT_ARMS or a default cell list.
LORA_RANK_ARMS = ("lora_r4", "lora_r64")
ARMS = PILOT_ARMS + ("lp_ft",) + LORA_RANK_ARMS
MAIN_ARMS = PILOT_ARMS + ("lp_ft",)  # the arms of the CHANRG main grid (README E3)
LR_GRID = {
    "vienna": (0.0,),
    "onehot": (3e-4, 1e-3, 3e-3),
    "frozen_last": (3e-4, 1e-3, 3e-3),
    "frozen_mix": (3e-4, 1e-3, 3e-3),
    "lora": (1e-4, 3e-4, 1e-3),
    "full": (1e-5, 3e-5, 1e-4),
    "random_init": (1e-5, 3e-5, 1e-4, 3e-4, 1e-3),  # widened after the screen: 1e-4 and up diverge (SPEC Deviations)
    "lp_ft": (1e-5, 3e-5, 1e-4),  # stage-2 backbone LR, full's grid; stage 1 is fixed (train.LP_FT_HEAD_LR)
    "lora_r4": (1e-4, 3e-4, 1e-3),  # lora's grid: each rank gets its own screen on bpRNA val
    "lora_r64": (1e-4, 3e-4, 1e-3),
}
SCREEN_SEED = 0
EXTRA_SEEDS = (1, 2)
TRANSFER_SEEDS = (0, 1, 2)
EVAL_SPLITS = ("val", "test_id", "test_ood")  # bpRNA; rnaft.data.eval_splits(dataset) in general

PILOT_RUNS_DIR = RNA_ROOT / "results" / "pilot" / "runs"
SMOKE_RUNS_DIR = RNA_ROOT / "results" / "smoke" / "runs"
SMOKE_OPTIONS = {"max_epochs": 1, "subset": 300, "eval_subset": 200}

TIMING_WARMUP = 5
TIMING_STEPS = 100


def runs_dir_for(dataset: str = DEFAULT_DATASET, smoke: bool = False) -> Path:
    """Default runs directory: results/pilot/runs or results/smoke/runs for bpRNA (the pilot's), else
    results/{dataset}/runs or results/{dataset}/smoke/runs."""
    return results_base(dataset, smoke) / "runs"


@dataclass(frozen=True)
class Cell:
    """One (model, arm) of the grid; model is `none` for the arms without a backbone."""

    model: str
    arm: str

    def __str__(self) -> str:
        return f"{self.model}:{self.arm}"


@dataclass(frozen=True)
class Job:
    """One run: a cell at one learning rate and seed."""

    cell: Cell
    lr: float
    seed: int
    train_subsample: int | None = None

    def path(self, runs_dir: Path) -> Path:
        """Result file of this run (same naming as rnaft.train and rnaft.baselines; a train subsample adds
        `__tr{N}`, except for vienna, which trains nothing)."""
        path = run_path(runs_dir, self.cell.model, self.cell.arm, self.lr, self.seed)
        if self.train_subsample and self.cell.arm != "vienna":
            path = path.with_name(f"{path.stem}__tr{self.train_subsample}.json")
        return path


@dataclass
class Options:
    """Where runs go and the smoke-test shortcuts passed to every training run (None = the recipe's default)."""

    runs_dir: Path = PILOT_RUNS_DIR
    data_root: Path = DEFAULT_DATA_ROOT
    max_epochs: int | None = None
    subset: int | None = None
    eval_subset: int | None = None
    dataset: str = DEFAULT_DATASET
    train_subsample: int | None = None
    token_budget: int | None = None  # None: rnaft.train's default (2048); set only for checks on a shared GPU
    lr_from: Path | None = None  # transfer phase: runs directory whose seed-0 screen picks the LR
    checkpoint_arms: str | None = None  # None: rnaft.train's default (auto: CHANRG all arms, bpRNA none)
    lrs: tuple[float, ...] = ()  # list phase: the LRs to run
    seeds: tuple[int, ...] = ()  # list phase: the seeds to run at each of them; seeds / transfer: only these seeds
    screen_from: Path | None = None  # seeds phase: runs directory holding the seed-0 screen (default: runs_dir)


def make_cell(model: str, arm: str) -> Cell:
    """Validated cell; the model of a backbone-free arm is forced to `none`."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    if arm in NO_BACKBONE_ARMS:
        return Cell("none", arm)
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r} for arm {arm!r}; expected one of {MODELS}")
    return Cell(model, arm)


def grid_cells(models: list[str], arms: list[str]) -> list[Cell]:
    """Cells of models x arms in arm order, with each backbone-free arm appearing once."""
    cells: list[Cell] = []
    for arm in arms:
        for model in models:
            cell = make_cell(model, arm)
            if cell not in cells:
                cells.append(cell)
    return cells


def parse_cells(text: str) -> list[Cell]:
    """Cells from `model:arm,model:arm,...`; a bare `onehot` or `vienna` (or `none:onehot`) is accepted."""
    cells: list[Cell] = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        model, _, arm = item.rpartition(":")
        cell = make_cell(model or "none", arm)
        if cell not in cells:
            cells.append(cell)
    return cells


def screen_jobs(cell: Cell, train_subsample: int | None = None) -> list[Job]:
    """Seed-0 runs over the arm's LR grid."""
    return [Job(cell, lr, SCREEN_SEED, train_subsample) for lr in LR_GRID[cell.arm]]


def read_val_f1(path: Path) -> float:
    """Val F1 of the kept state, as stored in a result file."""
    return json.loads(path.read_text())["results"]["val"]["f1"]


def select_lr(val_f1_by_lr: dict[float, float]) -> float:
    """LR with the highest val F1; ties go to the smaller LR (the grid's order is ascending)."""
    return max(sorted(val_f1_by_lr), key=lambda lr: (val_f1_by_lr[lr], -lr))


def best_lr(cell: Cell, runs_dir: Path, train_subsample: int | None = None) -> float | None:
    """The cell's val-best screen LR, or None while any screen run of the cell is missing."""
    paths = {job.lr: job.path(runs_dir) for job in screen_jobs(cell, train_subsample)}
    if not all(path.exists() for path in paths.values()):
        return None
    return select_lr({lr: read_val_f1(path) for lr, path in paths.items()})


def seed_jobs(cell: Cell, runs_dir: Path, train_subsample: int | None = None,
              screen_dir: Path | None = None) -> list[Job] | None:
    """Seeds 1 and 2 at the val-best LR of the seed-0 screen in `screen_dir` (default `runs_dir`: the screen this
    phase ran); [] for vienna (deterministic), None while the screen is incomplete."""
    if cell.arm == "vienna":
        return []
    lr = best_lr(cell, screen_dir or runs_dir, train_subsample)
    if lr is None:
        return None
    return [Job(cell, lr, seed, train_subsample) for seed in EXTRA_SEEDS]


def transfer_jobs(cell: Cell, lr_from: Path, train_subsample: int | None = None) -> list[Job] | None:
    """Seeds 0, 1, 2 at the val-best LR of the cell's screen in `lr_from` (screen files named without a train
    subsample, as in the bpRNA pilot); vienna gets its single run; None while that screen is incomplete."""
    if cell.arm == "vienna":
        return [Job(cell, 0.0, SCREEN_SEED)]
    lr = best_lr(cell, lr_from)
    if lr is None:
        return None
    return [Job(cell, lr, seed, train_subsample) for seed in TRANSFER_SEEDS]


def list_jobs(cell: Cell, lrs: tuple[float, ...], seeds: tuple[int, ...],
              train_subsample: int | None = None) -> list[Job]:
    """The runs lrs x seeds of one cell, LR-major, no selection (phase `list`)."""
    if cell.arm == "vienna":
        raise ValueError("vienna has a single deterministic run; the list phase is for trained cells")
    return [Job(cell, lr, seed, train_subsample) for lr in lrs for seed in seeds]


def job_command(job: Job, options: Options) -> list[str]:
    """Child-process command line of one run."""
    python = [sys.executable, "-W", "ignore", "-m"]
    if job.cell.arm == "vienna":
        cmd = python + ["rnaft.baselines", "--split", ",".join(eval_splits(options.dataset)),
                        "--runs-dir", str(options.runs_dir),
                        "--data-root", str(options.data_root)]
        if options.eval_subset is not None:
            cmd += ["--subset", str(options.eval_subset)]
        if options.dataset != DEFAULT_DATASET:  # the pilot's vienna command stays unchanged
            cmd += ["--dataset", options.dataset]
        return cmd
    cmd = python + ["rnaft.train", "--model", job.cell.model, "--arm", job.cell.arm, "--lr", f"{job.lr:g}",
                    "--seed", str(job.seed), "--out-dir", str(options.runs_dir),
                    "--data-root", str(options.data_root)]
    for flag, value in (("--max-epochs", options.max_epochs), ("--subset", options.subset),
                        ("--eval-subset", options.eval_subset), ("--token-budget", options.token_budget)):
        if value is not None:
            cmd += [flag, str(value)]
    if options.dataset != DEFAULT_DATASET:  # bpRNA commands stay exactly the pilot's
        cmd += ["--dataset", options.dataset]
    if options.train_subsample:
        cmd += ["--train-subsample", str(options.train_subsample)]
    if options.checkpoint_arms is not None:  # only when set, so the pilot's commands stay unchanged
        cmd += ["--checkpoint-arms", options.checkpoint_arms]
    return cmd


def gpu_names() -> list[str]:
    """Names of the visible GPUs as nvidia-smi reports them ([] if it is missing or fails)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else []


def gpu_matches(required: str, names: list[str]) -> bool:
    """True if every visible GPU's name contains `required`, written with "_" for spaces (README E10:
    RTX_4080_SUPER), and there is at least one."""
    want = required.replace("_", " ")
    return bool(names) and all(want in name for name in names)


def log(message: str) -> None:
    """Timestamped line on stdout."""
    print(f"[grid {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def run_job(job: Job, options: Options, dry_run: bool = False) -> bool:
    """Run one job unless its result exists; True on success (or skip). An existing file of another dataset
    is a failure (logged), not a skip."""
    path = job.path(options.runs_dir)
    if path.exists():
        try:
            check_existing_result(path, options.dataset)
        except ValueError as err:
            log(f"FAILED {path.name}: {err}")
            return False
        log(f"skip {path.name}: exists")
        return True
    cmd = job_command(job, options)
    log(("dry-run " if dry_run else "start ") + " ".join(cmd[3:]))
    if dry_run:
        return True
    env = {**os.environ, "HF_HOME": os.environ.get("HF_HOME", str(RNA_ROOT / "cache" / "hf"))}
    start = time.time()
    code = subprocess.run(cmd, cwd=RNA_ROOT, env=env).returncode
    ok = code == 0 and path.exists()
    log(f"{'done' if ok else f'FAILED (exit {code})'} {path.name} in {time.time() - start:.0f}s")
    return ok


def run_phase(cells: list[Cell], phase: str, options: Options, dry_run: bool = False) -> list[str]:
    """Run one phase (`screen`, `seeds`, `transfer` or `list`) for the cells; returns the names of failed or blocked
    runs."""
    problems: list[str] = []
    for cell in cells:
        if phase == "list":
            if not options.lrs or not options.seeds:
                raise ValueError("the list phase needs Options.lrs and Options.seeds (--lrs, --seeds)")
            jobs = list_jobs(cell, options.lrs, options.seeds, options.train_subsample)
        elif phase == "screen":
            jobs = screen_jobs(cell, options.train_subsample)
        elif phase == "transfer":
            if options.lr_from is None:
                raise ValueError("the transfer phase needs Options.lr_from (--lr-from)")
            jobs = transfer_jobs(cell, options.lr_from, options.train_subsample)
        else:
            jobs = seed_jobs(cell, options.runs_dir, options.train_subsample, options.screen_from)
        if jobs is not None and phase in ("seeds", "transfer") and options.seeds:
            jobs = [job for job in jobs if job.seed in options.seeds]  # one piece of the cell (launch_chanrg.sh)
        if jobs is None:
            source = {"transfer": f"screen in {options.lr_from}",
                      "seeds": f"screen in {options.screen_from}" if options.screen_from else "screen"}.get(phase,
                                                                                                    "screen")
            log(f"{phase} {cell}: {source} incomplete, skipped")
            problems.append(f"{cell} {phase} ({source} incomplete)")
            continue
        if phase in ("seeds", "transfer") and jobs and cell.arm != "vienna":
            log(f"{phase} {cell}: val-best lr {jobs[0].lr:g}")
        for job in jobs:
            if not run_job(job, options, dry_run):
                problems.append(job.path(options.runs_dir).name)
    return problems


def run_grid(cells: list[Cell], phase: str, options: Options, dry_run: bool = False) -> list[str]:
    """Run `screen`, `seeds` or `all` (screen for every cell, then seeds) and return the problems."""
    phases = ("screen", "seeds") if phase == "all" else (phase,)
    problems: list[str] = []
    for name in phases:
        log(f"phase {name}: {len(cells)} cells -> {options.runs_dir}")
        problems += run_phase(cells, name, options, dry_run)
    return problems


def time_epoch(cell: Cell, data_root: Path = DEFAULT_DATA_ROOT, steps: int = TIMING_STEPS,
               warmup: int = TIMING_WARMUP, train_subsample: int | None = None,
               val_subset: int | None = None, token_budget: int | None = None) -> dict:
    """Seconds per full-train epoch of one trained cell on this GPU (see the module docstring).

    `train_subsample` times an epoch of the family-stratified subsample (CHANRG). `val_subset` times the val
    pass on the first N val sequences and scales it linearly to the full val split (`val_eval_s` is then an
    extrapolation; `val_eval_measured_s` is what was measured). `token_budget` defaults to rnaft.train's.
    """
    import numpy as np
    import torch

    from rnaft import train
    from rnaft.data import family_stratified_subsample, load_split
    from rnaft.models import build_extractor

    dev = torch.device("cuda")
    train.seed_everything(0)
    examples, val = load_split("train", data_root), load_split("val", data_root)
    if train_subsample:
        examples = family_stratified_subsample(examples, train_subsample)
    n_val = len(val)
    val = val[:val_subset]
    budget = token_budget or train.DEFAULT_TOKEN_BUDGET
    net = train.PairModel(build_extractor(cell.model, cell.arm)).to(dev)
    arm = cell.arm
    if arm == "lp_ft":  # times stage 2 (full fine-tuning); stage 1 costs what frozen_last does
        net.extractor.unfreeze()
        arm = train.LP_FT_STAGE2_ARM
    optimizer = train.make_optimizer(net, arm, LR_GRID[cell.arm][1])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    batches = train.make_batches([len(ex.seq) for ex in examples], budget, np.random.default_rng(0))
    train.train_epoch(net, examples, batches[:warmup], optimizer, scheduler, dev)
    torch.cuda.synchronize()
    start = time.time()
    train.train_epoch(net, examples, batches[warmup:warmup + steps], optimizer, scheduler, dev)
    torch.cuda.synchronize()
    step_s = (time.time() - start) / steps
    start = time.time()
    candidates = train.predict_candidates(net, val, budget, dev)
    train.f1_by_threshold(val, candidates)
    measured_val_s = time.time() - start
    val_s = measured_val_s * n_val / len(val)
    result = {
        "cell": str(cell),
        "gpu": torch.cuda.get_device_name(dev),
        "token_budget": budget,
        "n_train": len(examples),
        "train_tokens": int(sum(len(ex.seq) for ex in examples)),
        "steps_per_epoch": len(batches),
        "timed_steps": steps,
        "step_s": step_s,
        "train_epoch_s": step_s * len(batches),
        "n_val": n_val,
        "val_timed": len(val),
        "val_eval_measured_s": measured_val_s,
        "val_eval_s": val_s,
        "epoch_s": step_s * len(batches) + val_s,
        "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30,
        "peak_mem_reserved_gb": torch.cuda.max_memory_reserved(dev) / 2**30,
    }
    del net, optimizer
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(PILOT_MODELS),
                        help=f"comma-separated models (default: the pilot's; available: {', '.join(MODELS)})")
    parser.add_argument("--arms", default=",".join(PILOT_ARMS),
                        help="comma-separated arms (default: the pilot's; also available: lp_ft, lora_r4, "
                             "lora_r64)")
    parser.add_argument("--cells", help="explicit cells model:arm,... (overrides --models/--arms)")
    parser.add_argument("--phase", choices=("screen", "seeds", "all", "transfer", "list"), default="all")
    parser.add_argument("--lrs", help="list phase: comma-separated learning rates, e.g. 1e-5,3e-5")
    parser.add_argument("--seeds", help="list phase: comma-separated seeds, e.g. 1,2; seeds / transfer phase: run only "
                                        "these of the phase's seeds (one claimable piece of a cell)")
    parser.add_argument("--screen-from", type=Path,
                        help="seeds phase: read the seed-0 screen from this runs directory instead of --runs-dir "
                             "(a screen that ran on another worker)")
    parser.add_argument("--require-gpu",
                        help="refuse to start unless every visible GPU's name contains this ('_' for spaces, e.g. "
                             "RTX_4080_SUPER; README E10); not checked with --dry-run")
    parser.add_argument("--lr-from", type=Path,
                        help="transfer phase: runs directory whose seed-0 screen picks each cell's LR")
    parser.add_argument("--smoke", action="store_true",
                        help=f"smoke test: {SMOKE_OPTIONS}, results in {SMOKE_RUNS_DIR.relative_to(RNA_ROOT)}")
    parser.add_argument("--dataset", choices=DATASETS, default=DEFAULT_DATASET)
    parser.add_argument("--train-subsample", type=int,
                        help="train every run on a fixed family-stratified subsample of this size (CHANRG)")
    parser.add_argument("--runs-dir", type=Path,
                        help="default results/pilot/runs (results/smoke/runs with --smoke); "
                             "for chanrg results/chanrg/runs (results/chanrg/smoke/runs)")
    parser.add_argument("--data-root", type=Path, help="default rna/data (bprna) or rna/data/chanrg")
    parser.add_argument("--dry-run", action="store_true", help="print the runs instead of starting them")
    parser.add_argument("--timing", action="store_true", help="measure seconds per full-train epoch per cell")
    parser.add_argument("--timing-steps", type=int, default=TIMING_STEPS, help="optimizer steps timed per cell")
    parser.add_argument("--timing-val-subset", type=int,
                        help="time the val pass on the first N val sequences and scale to the full split")
    parser.add_argument("--timing-out", type=Path, help="also write the timing results as JSON here")
    parser.add_argument("--token-budget", type=int,
                        help="pass a token budget to every run and to --timing (default: rnaft.train's 2048)")
    parser.add_argument("--checkpoint-arms",
                        help="pass --checkpoint-arms to every training run (default: rnaft.train's auto, i.e. "
                             "every arm on CHANRG and none on bpRNA)")
    args = parser.parse_args(argv)
    data_root = args.data_root or default_data_root(args.dataset)

    if args.cells:
        cells = parse_cells(args.cells)
    else:
        cells = grid_cells(args.models.split(","), args.arms.split(","))
    if args.timing:
        timings = []
        for cell in cells:
            if cell.arm != "vienna":
                timings.append(time_epoch(cell, data_root, args.timing_steps, TIMING_WARMUP,
                                          args.train_subsample, args.timing_val_subset, args.token_budget))
                t = timings[-1]
                log(f"timing {t['cell']:26s} {t['steps_per_epoch']} steps x {t['step_s']:.3f}s "
                    f"= {t['train_epoch_s']:.0f}s train + {t['val_eval_s']:.1f}s val = {t['epoch_s']:.0f}s/epoch")
        if args.timing_out:
            args.timing_out.parent.mkdir(parents=True, exist_ok=True)
            args.timing_out.write_text(json.dumps(timings, indent=1) + "\n")
        return

    options = Options(runs_dir=args.runs_dir or runs_dir_for(args.dataset, args.smoke), data_root=data_root,
                      dataset=args.dataset, train_subsample=args.train_subsample, token_budget=args.token_budget,
                      lr_from=args.lr_from, checkpoint_arms=args.checkpoint_arms)
    if args.phase == "transfer" and args.lr_from is None:
        parser.error("--phase transfer needs --lr-from")
    if args.phase == "list":
        if not args.lrs or not args.seeds:
            parser.error("--phase list needs --lrs and --seeds")
        options.lrs = tuple(float(x) for x in args.lrs.split(","))
        options.seeds = tuple(int(x) for x in args.seeds.split(","))
        if any(cell.arm == "vienna" for cell in cells):
            parser.error("--phase list is for trained cells; vienna has a single deterministic run")
    elif args.lrs:
        parser.error("--lrs belongs to --phase list")
    elif args.seeds:
        if args.phase not in ("seeds", "transfer"):
            parser.error("--seeds belongs to --phase list, seeds or transfer")
        options.seeds = tuple(int(x) for x in args.seeds.split(","))
        allowed = EXTRA_SEEDS if args.phase == "seeds" else TRANSFER_SEEDS
        if not set(options.seeds) <= set(allowed):
            parser.error(f"--seeds for --phase {args.phase} must be among {allowed}")
    if args.screen_from is not None:
        if args.phase != "seeds":
            parser.error("--screen-from belongs to --phase seeds")
        options.screen_from = args.screen_from
    if args.smoke:
        options.max_epochs = SMOKE_OPTIONS["max_epochs"]
        options.subset = SMOKE_OPTIONS["subset"]
        options.eval_subset = SMOKE_OPTIONS["eval_subset"]
    if args.require_gpu and not args.dry_run and not gpu_matches(args.require_gpu, gpu_names()):
        log(f"refused: --require-gpu {args.require_gpu}, visible GPUs {gpu_names() or 'none'}")
        sys.exit(1)
    log(f"cells: {', '.join(map(str, cells))}")
    problems = run_grid(cells, args.phase, options, args.dry_run)
    if problems:
        log(f"finished with {len(problems)} problem(s): {', '.join(problems)}")
        sys.exit(1)
    log("finished, no problems")


if __name__ == "__main__":
    main()
