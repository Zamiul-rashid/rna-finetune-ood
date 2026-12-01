"""ViennaRNA RNAfold MFE baseline (arm `vienna`): CPU-only, nothing trained.

Folds every sequence of the requested eval splits with `RNA.fold` (default RNAfold model: Turner 2004
energies, 37 C, dangles 2, lonely pairs allowed), scores the MFE structures with `rnaft.metrics`, and
writes one run file in the spec's format:

    rna/results/pilot/runs/none__vienna__lr0__s0.json     (bpRNA, the pilot)
    rna/results/chanrg/runs/none__vienna__lr0__s0.json    (CHANRG, `--dataset chanrg`)

The file uses the same schema as the training runs (see rnaft.train): `config`, `results{split: {n, f1,
f1_shift, ids, per_seq_f1, per_seq_f1_shift}}` and the bookkeeping keys, with the training-only ones
(curves, best_epoch, threshold fields, GPU fields) empty, so rnaft.report reads every run file the same way.
The file is written atomically and the run is skipped if it already exists (ValueError if the existing file
holds another dataset's splits). The CHANRG file has exactly the bpRNA file's schema; only the split names in
`results` and `config.splits` differ (rnaft.report infers the dataset from them).
CLI: `python -m rnaft.baselines --split val,test_id,test_ood` (bpRNA, the default) or
`python -m rnaft.baselines --dataset chanrg` (every CHANRG eval split; data in rna/data/chanrg).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

from rnaft.data import (
    DATASET_SPLITS,
    DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASET,
    RNA_ROOT,
    check_existing_result,
    default_data_root,
    eval_splits,
    load_split,
    parse_dot_bracket,
    results_base,
)
from rnaft.metrics import score_split

DEFAULT_RUNS_DIR = RNA_ROOT / "results" / "pilot" / "runs"  # bpRNA; results_base(dataset) / "runs" in general
EVAL_SPLITS = ("val", "test_id", "test_ood")  # bpRNA; rnaft.data.eval_splits(dataset) in general
MAX_PROCESSES = 8


def vienna_fold(seq: str) -> str:
    """MFE dot-bracket structure of one sequence from RNAfold with default parameters."""
    import RNA

    structure, _energy = RNA.fold(seq)
    return structure


def vienna_predict(seqs: list[str], processes: int | None = None) -> list[np.ndarray]:
    """Predicted pairs for each sequence, folding in parallel on up to MAX_PROCESSES CPU cores."""
    if processes is None:
        processes = min(MAX_PROCESSES, os.cpu_count() or 1)
    processes = max(1, min(processes, MAX_PROCESSES, len(seqs) or 1))
    if processes == 1:
        structures = [vienna_fold(s) for s in seqs]
    else:
        with multiprocessing.Pool(processes) as pool:
            structures = pool.map(vienna_fold, seqs, chunksize=max(1, len(seqs) // (processes * 8)))
    return [parse_dot_bracket(s, f"vienna[{k}]") for k, s in enumerate(structures)]


def run_path(runs_dir: Path, model: str, arm: str, lr: float, seed: int) -> Path:
    """Run-file path in the spec's naming scheme {model}__{arm}__lr{lr:g}__s{seed}.json."""
    return Path(runs_dir) / f"{model}__{arm}__lr{lr:g}__s{seed}.json"


def git_commit() -> str | None:
    """Commit of the code being run: `git rev-parse HEAD`, else $RNAFT_GIT_COMMIT, else rna/.git_commit.

    Synced copies on the workers have no .git; launch_pilot.sh writes rna/.git_commit when it syncs.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=RNA_ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    if os.environ.get("RNAFT_GIT_COMMIT"):
        return os.environ["RNAFT_GIT_COMMIT"]
    commit_file = RNA_ROOT / ".git_commit"
    return commit_file.read_text().strip() if commit_file.exists() else None


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON via a temporary file and os.replace so a crash never leaves a partial run file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(tmp, path)


def run_vienna(
    splits: list[str],
    data_root: Path = DEFAULT_DATA_ROOT,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    processes: int | None = None,
    subset: int | None = None,
    dataset: str = DEFAULT_DATASET,
) -> Path | None:
    """Fold and score the given splits and write the vienna run file; return None if it already exists.

    `subset` keeps only the first `subset` sequences of every split (smoke tests). `dataset` is only used to
    check an existing file: one written for another dataset raises ValueError instead of being skipped.
    """
    import RNA

    out = run_path(runs_dir, "none", "vienna", 0, 0)
    if out.exists():
        check_existing_result(out, dataset)
        print(f"skip: {out} exists")
        return None
    if processes is None:
        processes = min(MAX_PROCESSES, os.cpu_count() or 1)
    commit = git_commit()  # read at the start, like rnaft.train
    start = time.time()
    results = {}
    for split in splits:
        examples = load_split(split, data_root)[:subset]
        preds = vienna_predict([ex.seq for ex in examples], processes)
        scores = score_split([ex.pairs for ex in examples], preds)
        results[split] = {
            "n": len(examples),
            "f1": scores["f1"],
            "f1_shift": scores["f1_shift"],
            "ids": [ex.id for ex in examples],
            "per_seq_f1": scores["per_seq_f1"].tolist(),
            "per_seq_f1_shift": scores["per_seq_f1_shift"].tolist(),
        }
        print(f"{split}: n={len(examples)} f1={scores['f1']:.4f} f1_shift={scores['f1_shift']:.4f}")
    payload = {
        "name": out.stem,
        "config": {
            "model": "none",
            "arm": "vienna",
            "lr": 0.0,
            "seed": 0,
            "subset": subset,
            "predictor": "ViennaRNA RNA.fold (MFE)",
            "vienna_version": RNA.__version__,
            "temperature_c": RNA.cvar.temperature,
            "dangles": RNA.cvar.dangles,
            "no_lonely_pairs": RNA.cvar.noLonelyPairs,
            "splits": list(splits),
            "data_root": str(data_root),
            "processes": processes,
        },
        "git_commit": commit,
        "host": socket.gethostname(),
        "gpu_name": None,
        "peak_mem_gb": None,
        "params": {"trainable": 0, "total": 0},
        "wall_time_s": time.time() - start,
        "curves": [],
        "best_epoch": None,
        "epochs_run": 0,
        "threshold": None,
        "threshold_raw": None,
        "threshold_at_edge": None,
        "results": results,
    }
    write_json_atomic(out, payload)
    print(f"wrote {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI: fold the dataset's eval splits (or `--split`) and write the vienna run file."""
    parser = argparse.ArgumentParser(description="ViennaRNA RNAfold MFE baseline")
    parser.add_argument("--dataset", choices=DATASETS, default=DEFAULT_DATASET,
                        help="bprna (rna/data -> results/pilot/runs) or chanrg "
                             "(rna/data/chanrg -> results/chanrg/runs)")
    parser.add_argument("--split", help="comma-separated splits (default: the dataset's eval splits)")
    parser.add_argument("--data-root", type=Path, help="default: the dataset's prepared data directory")
    parser.add_argument("--runs-dir", type=Path, help="default: the dataset's runs directory")
    parser.add_argument("--processes", type=int, default=None, help=f"default min({MAX_PROCESSES}, cores)")
    parser.add_argument("--subset", type=int, default=None, help="first N sequences of every split (smoke)")
    args = parser.parse_args(argv)
    allowed = DATASET_SPLITS[args.dataset]  # train included, as before
    splits = [s for s in args.split.split(",") if s] if args.split else list(eval_splits(args.dataset))
    unknown = [s for s in splits if s not in allowed]
    if unknown:
        parser.error(f"unknown split(s) {unknown} for dataset {args.dataset}; expected some of {allowed}")
    data_root = args.data_root or default_data_root(args.dataset)
    runs_dir = args.runs_dir or results_base(args.dataset) / "runs"
    run_vienna(splits, data_root, runs_dir, args.processes, args.subset, args.dataset)


if __name__ == "__main__":
    main()
