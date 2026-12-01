"""Threshold-free scores next to F1: average precision over base-pair scores (lit/scope.md section 4, threat 13).

F1 is taken at a threshold chosen on val, so it mixes how well a model *ranks* pairs with how well its scores are
*calibrated*; an arm could win on F1 through calibration alone. Average precision (AP, the area under the
precision-recall curve as a step sum) scores the ranking at every threshold at once. Two versions:

**(a) Candidate-set AP, a partial PR curve (CPU, every run, from the `.cand.npz` sidecars).** The sidecar stores,
per sequence, only the decoder's mutual row/column-max candidate pairs and their logits (rnaft.train), not the full
pair map. Ranking those candidates by logit traces exactly the precision-recall points the decoder reaches at every
threshold. Recall is counted against *all* reference pairs, so it is capped by the candidate set: a reference pair
that is not a candidate has no stored score and is never recovered. So this is a partial AP: it stops at the
candidate set's recall ceiling (reported next to it) and is not comparable with a full-map AUPRC. Columns
`{split}_cand_ap_partial` (all candidates of the split pooled, every reference pair of the split in the recall
denominator), `{split}_cand_ap_partial_seqmean` (per-sequence AP averaged over the sequences that have at least
one reference pair, as F1 is averaged per sequence) and `{split}_cand_recall_ceiling` (share of reference pairs
that are candidates).

**(b) Full-map AUPRC (GPU, runs with a checkpoint; `python -m rnaft.auprc`).** The run's model is rebuilt from its
checkpoint (rnaft.checkpoint.load_checkpoint) and every valid upper-triangle pair (i < j, j - i >= 4, inside the
sequence; the pairs the head scores) is ranked by its logit. Positives are the reference pairs; a reference pair
with j - i < 4 has no score and stays in the recall denominator (none are expected). Reported per split: the pooled
AUPRC over all pairs of the split (`auprc_fullmap`) and the mean per-sequence AUPRC over sequences with at least one
reference pair (`auprc_fullmap_seqmean`), plus every sequence's value. The same forward pass also decodes the run's
candidates and re-scores F1 at the run's threshold, which must reproduce the stored per-sequence F1 exactly
(`f1_check`): the evaluated model is the run's.

Exactness and ties: logits are rounded to float16 (the sidecars store float16 too; the model's own bf16 logits are
coarser than that) and counted in a histogram over the 65,536 float16 values, so the full map never has to be held
in memory. Pairs with equal scores form one threshold step, which is how sklearn's `average_precision_score` treats
ties; on distinct scores the result is that function's exactly (tests check both against hand-computed values).

Output of (b): one JSON per run, `{run_name}.auprc.json`, written atomically and skipped if it exists, in
`results/<dataset base>/auprc/` (a sibling of the runs directory, like wiseft/ and drift/). It is not written into
the runs directory itself: rnaft.report, rnaft.diagnostics, rnaft.checkpoint and the launcher's run counts read every
`*.json` there as a run file. rnaft.analysis merges these files into its threshold-free table when they exist.
    name, run, run_name, config{model, arm, lr, seed, dataset, train_subsample, token_budget}, checkpoint_sha256,
    scope, splits{split: {n, n_seqs_with_pairs, n_true_pairs, n_true_pairs_unscorable, n_scored_pairs,
    auprc_fullmap, auprc_fullmap_seqmean, ids, per_seq_auprc (null without reference pairs), f1_check{stored_f1,
    recomputed_f1, n_seq_changed, exact}}}, git_commit, host, gpu_name, wall_time_s.

GPU cost of (b): one forward pass over the run's eval splits, i.e. what the run's own final evaluation cost. The run
JSONs give it as the time after the last epoch: wall_time_s minus the epochs' seconds (model and data loading, the
final val and test passes, scoring and the sidecar write). `python -m rnaft.auprc --estimate RUNS_DIR` sums it for
the runs with checkpoints. Pilot (bpRNA, 54 runs): 11-36 s per run (4090: ERNIE-RNA lora 15.5 s, RiNALMo-mega full
25.3 s). CHANRG's val + test passes cost 8.8 times bpRNA's (docs/chanrg_data.md section 7: val pass 10.16 x, test
pass 3.19 x val), so about 2.3 min (ERNIE-RNA) to 3.7 min (RiNALMo-mega) per CHANRG-30k run on a 4090, about
3.5 4090-hours for the ~70 CHANRG runs with checkpoints, under 0.2 for the bpRNA extras.

CLI:
    python -m rnaft.auprc --run results/chanrg/runs/X.json [--device cuda]
    python -m rnaft.auprc --runs-dir results/chanrg/runs [--selected-only]   # batch: every run with a checkpoint
    python -m rnaft.auprc --estimate results/chanrg/runs                     # GPU cost from the run JSONs
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np

from rnaft.metrics import _pair_keys  # the F1 metric's pair identity (i < j, unique), so both count the same pairs

N_BINS = 1 << 16  # one bin per float16 bit pattern
MIN_SEPARATION = 4  # rnaft.head.MIN_SEPARATION: pairs closer than this are masked by the head and never scored
SCOPE_FULLMAP = ("full-map AUPRC: every valid upper-triangle pair (i < j, j - i >= 4) scored by the model's logit "
                 "(float16-rounded), positives = reference pairs; pooled over the split and mean per sequence")


# ---- average precision ----------------------------------------------------------------------------------------

def average_precision(scores, labels, n_positive: int | None = None) -> float:
    """AP of scored items: sum over thresholds (distinct scores, high to low) of the recall gained there times the
    precision there. Items with equal scores form one threshold step (as sklearn's average_precision_score).

    `n_positive` is the number of positives in the recall denominator; it may exceed the positives among the scored
    items (positives that were never scored, e.g. reference pairs outside the candidate set), which caps recall
    below 1 and makes this a partial AP. NaN when there is no positive.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    n_pos = int(labels.sum()) if n_positive is None else int(n_positive)
    if n_pos == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[s[1:] != s[:-1], True]  # last item of each tie group: one threshold step per distinct score
    tp, fp = tp[last], fp[last]
    gain = np.diff(np.r_[0, tp]) / n_pos
    return float(np.sum(gain * tp / (tp + fp)))


def ap_from_histogram(pos, neg, n_positive: int | None = None) -> float:
    """AP from per-bin positive and negative counts, bins in ascending score order (as score_keys numbers them).
    Equal to average_precision on the binned scores; `n_positive` as there."""
    pos = np.asarray(pos, dtype=np.float64)[::-1]
    neg = np.asarray(neg, dtype=np.float64)[::-1]
    n_pos = pos.sum() if n_positive is None else float(n_positive)
    if n_pos == 0:
        return float("nan")
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    used = pos > 0  # bins without a positive add no recall
    return float(np.sum(pos[used] / n_pos * tp[used] / (tp[used] + fp[used])))


# ---- (a) candidate-set AP from the sidecars (CPU) -------------------------------------------------------------

def candidate_ap(candidates: list[tuple[str, np.ndarray, np.ndarray]], true_pairs: dict[str, np.ndarray]) -> dict:
    """Candidate-set (partial) AP of one split from a sidecar's candidates [(id, pairs, logits)] and the reference
    pairs by id: pooled over the split, the per-sequence mean, and the recall ceiling (module docstring, (a))."""
    all_scores, all_labels, per_seq = [], [], []
    n_true_total = n_found = 0
    for seq_id, pairs, logits in candidates:
        true_keys = _pair_keys(true_pairs[seq_id])
        labels = np.isin(_pair_keys_ordered(pairs), true_keys)
        n_true = len(true_keys)
        n_true_total += n_true
        n_found += int(labels.sum())
        all_scores.append(np.asarray(logits, dtype=np.float64))
        all_labels.append(labels)
        if n_true:
            per_seq.append(average_precision(logits, labels, n_true))
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    labels = np.concatenate(all_labels) if all_labels else np.zeros(0, dtype=bool)
    return {"cand_ap_partial": average_precision(scores, labels, n_true_total),
            "cand_ap_partial_seqmean": float(np.mean(per_seq)) if per_seq else float("nan"),
            "cand_recall_ceiling": n_found / n_true_total if n_true_total else float("nan"),
            "n_seqs_with_pairs": len(per_seq), "n_true_pairs": n_true_total}


def _pair_keys_ordered(pairs: np.ndarray) -> np.ndarray:
    """Pair keys in the given order (one per pair, not deduplicated): candidates are already unique, i < j."""
    pairs = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
    return pairs[:, 0] * (1 << 20) + pairs[:, 1]


# ---- (b) full-map AUPRC (GPU) -----------------------------------------------------------------------------------

def score_keys(scores):
    """Monotone bin index 0 .. 65535 of each score rounded to float16 (torch tensor in, int64 tensor out)."""
    import torch

    bits = scores.to(torch.float16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return torch.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)


def sequence_pair_scores(logit, true_pairs: np.ndarray):
    """(bins, is_pos, n_true, n_unscorable) of one sequence's (n, n) logit map: the float16 score bin (score_keys)
    and the reference-pair label of every valid upper-triangle pair (i < j, j - i >= MIN_SEPARATION), as tensors on
    the logit's device; the number of reference pairs; and how many of them cannot be scored (j - i <
    MIN_SEPARATION or outside the sequence)."""
    import torch

    n = logit.shape[0]
    device = logit.device
    valid = torch.ones(n, n, dtype=torch.bool, device=device).triu(MIN_SEPARATION)
    keys = _pair_keys(true_pairs)
    i, j = keys // (1 << 20), keys % (1 << 20)
    scorable = (j - i >= MIN_SEPARATION) & (j < n)
    label = torch.zeros(n, n, dtype=torch.bool, device=device)
    if scorable.any():
        label[torch.as_tensor(i[scorable], device=device), torch.as_tensor(j[scorable], device=device)] = True
    return score_keys(logit[valid]), label[valid], len(keys), int((~scorable).sum())


def average_precision_torch(bins, is_pos, n_positive: int) -> float:
    """average_precision on a device: `bins` (int64 score bins, higher = higher score) and boolean labels; ties
    (equal bins) form one threshold step. NaN without positives."""
    import torch

    if n_positive == 0:
        return float("nan")
    if bins.numel() == 0:
        return 0.0
    order = torch.argsort(bins, descending=True, stable=True)
    s, y = bins[order], is_pos[order]
    tp, fp = torch.cumsum(y, 0), torch.cumsum(~y, 0)
    last = torch.ones_like(y)
    last[:-1] = s[1:] != s[:-1]
    tp, fp = tp[last].double(), fp[last].double()
    gain = torch.diff(tp, prepend=tp.new_zeros(1)) / n_positive
    return float((gain * tp / (tp + fp)).sum())


def fullmap_split(net, examples, token_budget: int, device) -> tuple[dict, list]:
    """Full-map AUPRC of one split, and the decoder's candidates [(pairs, logits)] from the same forward pass.

    Batches, autocast and candidate decoding are rnaft.train.predict_candidates', so the candidates (and the F1
    re-scored from them) are the run's own."""
    import torch

    from rnaft.head import candidate_pairs
    from rnaft.train import autocast, collate, make_batches

    net.eval()
    pooled_pos = torch.zeros(N_BINS, dtype=torch.int64, device=device)
    pooled_neg = torch.zeros(N_BINS, dtype=torch.int64, device=device)
    per_seq: list[float | None] = [None] * len(examples)
    candidates: list = [None] * len(examples)
    n_true = n_unscorable = n_scored = 0
    with torch.no_grad():
        for idx in make_batches([len(ex.seq) for ex in examples], token_budget):
            batch = collate([examples[i] for i in idx], device)
            with autocast(device):
                logits = net(batch["input_ids"], batch["attention_mask"], batch["lengths"])
            for b, i in enumerate(idx):
                n = len(examples[i].seq)
                logit = logits[b, :n, :n]
                pairs, scores = candidate_pairs(logit)
                candidates[i] = (pairs.cpu().numpy().astype(np.int32), scores.float().cpu().numpy())
                bins, is_pos, k_true, k_unscorable = sequence_pair_scores(logit.float(), examples[i].pairs)
                pooled_pos += torch.bincount(bins[is_pos], minlength=N_BINS)
                pooled_neg += torch.bincount(bins[~is_pos], minlength=N_BINS)
                n_true += k_true
                n_unscorable += k_unscorable
                n_scored += bins.numel()
                if k_true:
                    per_seq[i] = average_precision_torch(bins, is_pos, k_true)
    values = [v for v in per_seq if v is not None]
    stats = {"n": len(examples), "n_seqs_with_pairs": len(values), "n_true_pairs": n_true,
             "n_true_pairs_unscorable": n_unscorable, "n_scored_pairs": n_scored,
             "auprc_fullmap": ap_from_histogram(pooled_pos.cpu().numpy(), pooled_neg.cpu().numpy(), n_true),
             "auprc_fullmap_seqmean": float(np.mean(values)) if values else float("nan"),
             "ids": [ex.id for ex in examples], "per_seq_auprc": per_seq}
    return stats, candidates


def nan_to_none(obj):
    """The same structure with every float NaN replaced by None (null in JSON)."""
    if isinstance(obj, float) and obj != obj:
        return None
    if isinstance(obj, dict):
        return {k: nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [nan_to_none(v) for v in obj]
    return obj


def output_path(run_json: Path, out_dir: Path | None = None) -> Path:
    """`{run_name}.auprc.json` in `out_dir`, default the runs directory's sibling `auprc/`."""
    run_json = Path(run_json)
    out_dir = run_json.parent.parent / "auprc" if out_dir is None else Path(out_dir)
    return out_dir / f"{run_json.stem}.auprc.json"


def run_auprc(run_json: Path, out_dir: Path | None = None, data_root: Path | None = None, device: str = "cuda",
              splits: tuple[str, ...] | None = None, git_commit: str | None = None) -> Path:
    """Full-map AUPRC of one run with a checkpoint, every eval split (or `splits`); writes and returns the JSON."""
    import torch

    from rnaft.checkpoint import load_checkpoint, read_run, run_eval_examples, write_json_atomic
    from rnaft.data import result_dataset
    from rnaft.train import read_git_commit, score

    run_json = Path(run_json)
    out_path = output_path(run_json, out_dir)
    if out_path.exists():
        print(f"skip {out_path.name}: exists", flush=True)
        return out_path
    start = time.time()
    commit = read_git_commit(git_commit)
    payload = read_run(run_json)
    config = payload["config"]
    dev = torch.device(device)
    examples = run_eval_examples(payload, data_root)
    if splits:
        examples = {split: exs for split, exs in examples.items() if split in splits}
    net = load_checkpoint(run_json, dev)
    out_splits = {}
    for split, exs in examples.items():
        stats, candidates = fullmap_split(net, exs, config["token_budget"], dev)
        rescored = score(exs, candidates, payload["threshold"])
        stored = payload["results"][split]
        changed = sum(a != b for a, b in zip(rescored["per_seq_f1"], stored["per_seq_f1"]))
        stats["f1_check"] = {"stored_f1": stored["f1"], "recomputed_f1": rescored["f1"], "n_seq_changed": changed,
                             "exact": changed == 0}
        if changed:
            print(f"WARNING {run_json.stem} {split}: the reloaded model changes {changed} per-sequence F1 values",
                  flush=True)
        out_splits[split] = stats
        print(f"{run_json.stem} {split}: AUPRC {stats['auprc_fullmap']:.4f} (per-seq mean "
              f"{stats['auprc_fullmap_seqmean']:.4f}), F1 check {'exact' if not changed else 'CHANGED'}", flush=True)
    out = {
        "name": out_path.stem, "run": run_json.name, "run_name": payload["name"],
        "config": {"model": config["model"], "arm": config["arm"], "lr": config["lr"], "seed": config["seed"],
                   "dataset": result_dataset(payload), "train_subsample": config.get("train_subsample"),
                   "token_budget": config["token_budget"]},
        "checkpoint_sha256": payload["checkpoint"]["sha256"],
        "scope": SCOPE_FULLMAP,
        "splits": out_splits,
        "git_commit": commit, "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "wall_time_s": time.time() - start,
    }
    write_json_atomic(out_path, nan_to_none(out))
    print(f"wrote {out_path} in {out['wall_time_s']:.0f}s", flush=True)
    return out_path


def run_batch(runs_dir: Path, out_dir: Path | None = None, data_root: Path | None = None, device: str = "cuda",
              selected_only: bool = False) -> list[str]:
    """Full-map AUPRC for every run with a checkpoint in `runs_dir` (only each cell's selected LR with
    `selected_only`); existing outputs are skipped. Returns the names of runs that failed (the others still run)."""
    from rnaft import models
    from rnaft.checkpoint import selected_run_paths

    paths = selected_run_paths(runs_dir, tuple(models.ARMS), all_lrs=not selected_only)
    print(f"auprc: {len(paths)} run(s) in {runs_dir}", flush=True)
    failed = []
    for path in paths:
        try:
            run_auprc(path, out_dir, data_root, device)
        except Exception as err:  # one bad run must not stop the batch; reported at the end
            print(f"FAILED {path.name}: {type(err).__name__}: {err}", flush=True)
            failed.append(path.name)
    return failed


def eval_tail_seconds(run: dict) -> float:
    """Seconds a run spent outside its epochs (loading, final evaluation of every eval split, scoring, sidecar):
    the cost of one more evaluation pass such as run_auprc's."""
    return float(run["wall_time_s"] - sum(entry.get("seconds", 0.0) for entry in run.get("curves") or []))


def estimate(runs_dir: Path, with_checkpoint_only: bool = True) -> dict:
    """GPU-seconds a full-map AUPRC batch over `runs_dir` would take, from each run's eval tail, per GPU name."""
    by_gpu: dict[str, list[float]] = {}
    for path in sorted(Path(runs_dir).glob("*.json")):
        if path.name.startswith("."):
            continue
        run = json.loads(path.read_text())
        if run.get("config", {}).get("arm") in (None, "vienna") or "wall_time_s" not in run:
            continue
        if with_checkpoint_only and not run.get("checkpoint"):
            continue
        by_gpu.setdefault(run.get("gpu_name") or "unknown", []).append(eval_tail_seconds(run))
    return {gpu: {"runs": len(v), "total_hours": sum(v) / 3600, "median_s": float(np.median(v)),
                  "max_s": float(max(v))} for gpu, v in by_gpu.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", type=Path, help="one run JSON with a checkpoint")
    target.add_argument("--runs-dir", type=Path, help="batch: every run with a checkpoint in this directory")
    target.add_argument("--estimate", type=Path, help="print the GPU cost of a batch over this runs directory")
    parser.add_argument("--selected-only", action="store_true", help="batch: only each cell's selected LR")
    parser.add_argument("--all-runs", action="store_true", help="--estimate: also runs without a checkpoint")
    parser.add_argument("--out-dir", type=Path, help="default: the runs directory's sibling auprc/")
    parser.add_argument("--data-root", type=Path, help="default: the run's data_root, else the dataset's default")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.estimate:
        for gpu, row in estimate(args.estimate, not args.all_runs).items():
            print(f"{gpu}: {row['runs']} runs, {row['total_hours']:.2f} GPU-h (median {row['median_s']:.0f} s, "
                  f"max {row['max_s']:.0f} s per run)")
        return
    if args.run:
        run_auprc(args.run, args.out_dir, args.data_root, args.device)
        return
    failed = run_batch(args.runs_dir, args.out_dir, args.data_root, args.device, args.selected_only)
    if failed:
        print(f"auprc finished with {len(failed)} failure(s): {', '.join(failed)}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
