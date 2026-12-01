"""WiSE-FT weight interpolation of a fine-tuned run toward its pretrained backbone (README experiment E7).

Wortsman et al., "Robust fine-tuning of zero-shot models" (CVPR 2022): blending fine-tuned weights back toward
the pretrained ones can keep most of the in-distribution gain of fine-tuning while recovering out-of-distribution
accuracy, with no extra training. Here, for a run of arm `full` or `lp_ft` with a checkpoint (rnaft.checkpoint):

    theta(alpha) = (1 - alpha) * theta_pretrained + alpha * theta_finetuned      for every backbone tensor,

alpha in {0, 0.1, ..., 1.0}. alpha = 1 is the run as trained (it must reproduce the run's stored numbers exactly;
`alpha1_check` records it); alpha = 0 is the pretrained backbone. The endpoints are computed without arithmetic
(the tensors themselves), so alpha = 1 is bit-identical to the checkpoint.

The 2D head has no pretrained counterpart, so:
- variant `backbone` (both arms): the fine-tuned head at every alpha. Its alpha = 0 point is the pretrained backbone
  under a head trained on a different (fine-tuned) backbone: a legitimate point of the curve, not a probe;
- variant `backbone+head` (lp_ft only): the head is interpolated too, between stage 1's best head (fitted on the
  pretrained backbone) and the final head: head(alpha) = (1 - alpha) * head_stage1 + alpha * head_final. Its
  alpha = 0 point is exactly LP-FT's stage-1 model (the linear-probing state).

At every alpha the decoding threshold is chosen on val with the training rule (calibrated grid 0.05..0.95, best
val F1, ties to the smaller threshold; rnaft.train), then test_id and every OOD split are scored once at it.

**Pre-registered analysis (README E7; fixed 2026-11-20, before any CHANRG run).** The OOD splits are reported at
every alpha and are never used to pick alpha (an alpha picked on OOD F1 is test-set tuning). Each output file
states, per variant (`summary`):
- **primary: alpha = 0.5, fixed** (`PRIMARY_ALPHA`; Wortsman et al.'s no-tuning default), reported for every run;
  nothing is selected;
- **secondary: a val rule with a tolerance**: the smallest alpha whose val F1 is within `VAL_TOLERANCE` = 0.005 of
  alpha = 1's (`val_tolerance_selected`). A plain val argmax (`val_selected`, kept for reference) lands at or near
  alpha = 1 by construction, so it is descriptive only;
- **the full curve is descriptive.**
Primary analysis object: the lp_ft `backbone+head` variant, whose alpha = 0 end is a real model (LP-FT's stage-1
probe on the pretrained backbone). The `backbone` variant (of full and of lp_ft) is secondary: its alpha = 0 point
is the pretrained backbone under a head trained on the fine-tuned backbone, and must never be labelled
"pretrained performance" (`summary[variant].alpha0_meaning` says what it is).

Output: one JSON per run, `{run_name}.wiseft.json` in `results/<dataset base>/wiseft/` (a sibling of the runs
directory, never inside it, so rnaft.report does not read it), written atomically and skipped if it exists:
    name, run, run_name, config{model, arm, lr, seed, dataset, train_subsample, token_budget}, checkpoint_sha256,
    alphas, ids{split: [...]}, variants{variant: [per alpha: {alpha, threshold, threshold_at_edge,
    val_f1_by_threshold, results{split: {f1, f1_shift, per_seq_f1, per_seq_f1_shift}}, retention{ood split: f1 / id},
    ood_mean_f1, ood_mean_retention (CHANRG)}]}, alpha1_check{variant: {...}}, val_selected{variant: {...}},
    preregistration{primary_alpha, val_tolerance, primary_variant, curve}, summary{variant: {role, alpha0_meaning,
    primary_fixed_alpha{...}, secondary_val_tolerance{...}, curve_role}}, git_commit, host, gpu_name, wall_time_s.
    A summary point: {alpha, threshold, val_f1, test_id_f1, {split}_f1, ood_f1 (bpRNA: test_ood; CHANRG: the OOD
    mean), retention, ood_f1_minus_alpha1, test_id_f1_minus_alpha1}.

CLI:
    python -m rnaft.wiseft --run results/chanrg/runs/X.json [--alphas 0,0.5,1]
    python -m rnaft.wiseft --runs-dir results/chanrg/runs [--all-lrs]     # every full / lp_ft run with a checkpoint,
                                                                         # at each cell's val-best LR

GPU cost (evaluation only; 4090; per alpha one val pass plus one pass over the test splits, which cost 3.19 x val
on CHANRG and 3.86 x val on bpRNA; docs/chanrg_data.md section 7, docs/smoke.md section 2): per run and variant,
11 alphas take about 0.41 h (ERNIE-RNA), 0.50 h (RiNALMo-mega) and 0.39 h (RiNALMo-micro) on CHANRG-30k, and
about 3-4 minutes on bpRNA. lp_ft has two variants (21 distinct evaluations). The whole plan (CHANRG and bpRNA
full and lp_ft at the val-best LR, 3 seeds) is about 12 4090-hours (docs/chanrg_runplan.md section 7).
"""

from __future__ import annotations

import argparse
import socket
import time
from pathlib import Path

import torch

from rnaft import models
from rnaft.checkpoint import (
    load_checkpoint,
    read_checkpoint,
    run_eval_examples,
    selected_run_paths,
    split_stage1,
    write_json_atomic,
)
from rnaft.data import OOD_SPLITS, result_dataset
from rnaft.train import THRESHOLDS, f1_by_threshold, predict_candidates, read_git_commit, score, select_threshold

DEFAULT_ALPHAS = tuple(round(0.1 * k, 1) for k in range(11))
WISEFT_ARMS = ("full", "lp_ft")
PRIMARY_ALPHA = 0.5  # pre-registered: the fixed blend reported for every run
VAL_TOLERANCE = 0.005  # pre-registered secondary rule: smallest alpha with val F1 >= val F1(alpha = 1) - 0.005
PRIMARY_VARIANT = {"lp_ft": "backbone+head"}  # the primary analysis object; every other (arm, variant) is secondary
ALPHA0_MEANING = {
    "backbone+head": "LP-FT stage-1 probe: pretrained backbone with the stage-1 head (a trained model)",
    "backbone": ("pretrained backbone under the head trained on the fine-tuned backbone; NOT pretrained "
                 "performance (the frozen arms measure that)"),
}
BACKBONE_PREFIX = "extractor.backbone."


def interpolate(pretrained: dict[str, torch.Tensor], finetuned: dict[str, torch.Tensor],
                alpha: float) -> dict[str, torch.Tensor]:
    """(1 - alpha) * pretrained + alpha * finetuned for every floating tensor; integer tensors (buffers) are taken
    from `finetuned`. alpha = 0 and 1 return the endpoint tensors themselves (exact)."""
    if set(pretrained) != set(finetuned):
        raise ValueError(f"tensor names differ: {sorted(set(pretrained) ^ set(finetuned))[:5]}")
    out = {}
    for name, ft in finetuned.items():
        pre = pretrained[name]
        if pre.shape != ft.shape:
            raise ValueError(f"{name}: shape {tuple(pre.shape)} != {tuple(ft.shape)}")
        if not ft.is_floating_point() or alpha == 1:
            out[name] = ft
        elif alpha == 0:
            out[name] = pre.to(ft.dtype)
        else:
            out[name] = (1.0 - alpha) * pre.to(ft.dtype) + alpha * ft
    return out


def backbone_state(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """CPU copies of the backbone's state_dict tensors, named as in the bare backbone (prefix removed)."""
    return {name[len(BACKBONE_PREFIX):]: t.detach().to("cpu", copy=True)
            for name, t in net.state_dict().items() if name.startswith(BACKBONE_PREFIX)}


def evaluate(net: torch.nn.Module, examples: dict[str, list], token_budget: int, device: torch.device,
             ood_splits: tuple[str, ...]) -> dict:
    """Threshold chosen on val (training rule), then every split scored once at it; one curve point."""
    candidates = {split: predict_candidates(net, exs, token_budget, device) for split, exs in examples.items()}
    by_threshold = f1_by_threshold(examples["val"], candidates["val"])
    threshold = select_threshold(by_threshold)
    results = {}
    for split, exs in examples.items():
        scored = score(exs, candidates[split], threshold)
        results[split] = {k: scored[k] for k in ("f1", "f1_shift", "per_seq_f1", "per_seq_f1_shift")}
    id_f1 = results["test_id"]["f1"]
    point = {
        "threshold": threshold,
        "threshold_at_edge": threshold in (THRESHOLDS[0], THRESHOLDS[-1]),
        "val_f1_by_threshold": {f"{t:g}": f for t, f in by_threshold.items()},
        "results": results,
        "retention": {s: results[s]["f1"] / id_f1 if id_f1 > 0 else float("nan") for s in ood_splits},
    }
    if len(ood_splits) > 1:
        point["ood_mean_f1"] = sum(results[s]["f1"] for s in ood_splits) / len(ood_splits)
        point["ood_mean_retention"] = point["ood_mean_f1"] / id_f1 if id_f1 > 0 else float("nan")
    return point


def alpha1_check(point: dict, payload: dict) -> dict:
    """Does the alpha = 1 point reproduce the run's stored threshold and per-sequence F1 exactly?"""
    diffs = {}
    for split, stored in payload["results"].items():
        mine = point["results"][split]["per_seq_f1"]
        diffs[split] = max((abs(a - b) for a, b in zip(mine, stored["per_seq_f1"])), default=0.0)
    f1_equal = {split: point["results"][split]["f1"] == stored["f1"] for split, stored in payload["results"].items()}
    threshold_equal = point["threshold"] == payload["threshold"]
    return {"threshold_equal": threshold_equal, "f1_equal": f1_equal, "max_abs_diff_per_seq_f1": diffs,
            "exact": threshold_equal and all(f1_equal.values()) and not any(diffs.values())}


def val_selected(curve: list[dict], ood_splits: tuple[str, ...]) -> dict:
    """The alpha with the highest val F1 (ties to the larger alpha) and its test numbers. Val only: see the
    module docstring."""
    best = max(curve, key=lambda p: (p["results"]["val"]["f1"], p["alpha"]))
    out = {"alpha": best["alpha"], "threshold": best["threshold"],
           **{f"{split}_f1": best["results"][split]["f1"] for split in best["results"]}}
    if "ood_mean_f1" in best:
        out["ood_mean_f1"] = best["ood_mean_f1"]
    return out


def summary_point(point: dict, alpha1: dict | None, ood_splits: tuple[str, ...]) -> dict:
    """The numbers of one curve point that the pre-registered summary reports, with its change from alpha = 1."""
    res = point["results"]
    ood = point.get("ood_mean_f1", res[ood_splits[0]]["f1"] if len(ood_splits) == 1 else None)
    out = {"alpha": point["alpha"], "threshold": point["threshold"], "val_f1": res["val"]["f1"],
           "test_id_f1": res["test_id"]["f1"], **{f"{s}_f1": res[s]["f1"] for s in ood_splits}, "ood_f1": ood,
           "retention": ood / res["test_id"]["f1"] if res["test_id"]["f1"] > 0 else float("nan")}
    if alpha1 is not None:
        ood1 = alpha1.get("ood_mean_f1", alpha1["results"][ood_splits[0]]["f1"])
        out["ood_f1_minus_alpha1"] = ood - ood1
        out["test_id_f1_minus_alpha1"] = res["test_id"]["f1"] - alpha1["results"]["test_id"]["f1"]
    return out


def val_tolerance_selected(curve: list[dict], tolerance: float = VAL_TOLERANCE) -> dict | None:
    """Pre-registered secondary rule: the smallest alpha whose val F1 is at least val F1(alpha = 1) - tolerance.
    None if the curve has no alpha = 1 point."""
    alpha1 = next((p for p in curve if p["alpha"] == 1.0), None)
    if alpha1 is None:
        return None
    floor = alpha1["results"]["val"]["f1"] - tolerance
    return min((p for p in curve if p["results"]["val"]["f1"] >= floor), key=lambda p: p["alpha"])


def preregistered_summary(curve: list[dict], arm: str, variant: str, ood_splits: tuple[str, ...],
                          primary_alpha: float = PRIMARY_ALPHA, tolerance: float = VAL_TOLERANCE) -> dict:
    """The E7 summary of one variant's curve, as pre-registered (module docstring): role, what alpha = 0 is, the
    fixed alpha = 0.5 point (primary), the val-tolerance point (secondary); the curve itself is descriptive."""
    alpha1 = next((p for p in curve if p["alpha"] == 1.0), None)
    fixed = next((p for p in curve if abs(p["alpha"] - primary_alpha) < 1e-9), None)
    tol = val_tolerance_selected(curve, tolerance)
    return {
        "role": "primary" if PRIMARY_VARIANT.get(arm) == variant else "secondary",
        "alpha0_meaning": ALPHA0_MEANING[variant],
        "primary_fixed_alpha": None if fixed is None else summary_point(fixed, alpha1, ood_splits),
        "secondary_val_tolerance": None if tol is None else {
            "rule": f"smallest alpha with val F1 >= val F1(alpha = 1) - {tolerance:g}",
            **summary_point(tol, alpha1, ood_splits)},
        "curve_role": "descriptive",
    }


def output_path(run_json: Path, out_dir: Path | None = None) -> Path:
    """`{run_name}.wiseft.json` in `out_dir`, default the runs directory's sibling `wiseft/`."""
    run_json = Path(run_json)
    out_dir = run_json.parent.parent / "wiseft" if out_dir is None else Path(out_dir)
    return out_dir / f"{run_json.stem}.wiseft.json"


def run_wiseft(run_json: Path, alphas: tuple[float, ...] = DEFAULT_ALPHAS, out_dir: Path | None = None,
               data_root: Path | None = None, device: str = "cuda", git_commit: str | None = None) -> Path:
    """Interpolate one run's backbone (and, for lp_ft, also its head) over `alphas`; write and return the JSON."""
    run_json = Path(run_json)
    out_path = output_path(run_json, out_dir)
    if out_path.exists():
        print(f"skip {out_path.name}: exists", flush=True)
        return out_path
    start = time.time()
    commit = read_git_commit(git_commit)
    payload, tensors = read_checkpoint(run_json)
    config = payload["config"]
    if config["arm"] not in WISEFT_ARMS:
        raise ValueError(f"{run_json.name}: WiSE-FT applies to {WISEFT_ARMS}, not {config['arm']!r}")
    alphas = tuple(sorted(set(float(a) for a in alphas)))
    if not all(0.0 <= a <= 1.0 for a in alphas):
        raise ValueError(f"alphas must lie in [0, 1], got {alphas}")
    dataset = result_dataset(payload)
    ood_splits = OOD_SPLITS[dataset]
    dev = torch.device(device)
    examples = run_eval_examples(payload, data_root)
    budget = config["token_budget"]

    net = load_checkpoint(run_json, dev, verify=False)  # read_checkpoint above verified the file
    finetuned = backbone_state(net)
    pretrained = models.load_backbone(config["model"], pretrained=True).state_dict()
    head_final = {n: t.detach().to("cpu", copy=True) for n, t in net.head.state_dict().items()}
    variants = {"backbone": None}
    if config["arm"] == "lp_ft":
        _, stage1 = split_stage1(tensors)
        variants["backbone+head"] = {n[len("head."):]: t for n, t in stage1.items()}

    curves: dict[str, list[dict]] = {}
    for variant, head_stage1 in variants.items():
        curves[variant] = []
        for alpha in alphas:
            net.extractor.backbone.load_state_dict(interpolate(pretrained, finetuned, alpha), strict=True)
            head = head_final if head_stage1 is None else interpolate(head_stage1, head_final, alpha)
            net.head.load_state_dict(head, strict=True)
            point = {"alpha": alpha, **evaluate(net, examples, budget, dev, ood_splits)}
            curves[variant].append(point)
            ood = " ".join(f"{s} {point['results'][s]['f1']:.4f}" for s in ood_splits)
            print(f"{run_json.stem} {variant} alpha {alpha:.2f}: val {point['results']['val']['f1']:.4f} "
                  f"test_id {point['results']['test_id']['f1']:.4f} {ood} @ {point['threshold']:g}", flush=True)

    checks = {v: alpha1_check(next(p for p in c if p["alpha"] == 1.0), payload)
              for v, c in curves.items() if 1.0 in alphas}
    for variant, check in checks.items():
        if not check["exact"]:
            print(f"WARNING {run_json.stem} {variant}: alpha = 1 does not reproduce the run exactly: {check}",
                  flush=True)
    out = {
        "name": out_path.stem,
        "run": run_json.name,
        "run_name": payload["name"],
        "config": {"model": config["model"], "arm": config["arm"], "lr": config["lr"], "seed": config["seed"],
                   "dataset": dataset, "train_subsample": config.get("train_subsample"), "token_budget": budget},
        "checkpoint_sha256": payload["checkpoint"]["sha256"],
        "alphas": list(alphas),
        "selection": ("pre-registered: primary alpha = 0.5 fixed; secondary the smallest alpha with val F1 within "
                      "0.005 of alpha = 1's; the curve is descriptive; OOD splits never select alpha"),
        "preregistration": {"primary_alpha": PRIMARY_ALPHA, "val_tolerance": VAL_TOLERANCE,
                            "primary_variant": PRIMARY_VARIANT.get(config["arm"]), "curve": "descriptive",
                            "val_selected": "descriptive only (val argmax lands near alpha = 1 by construction)"},
        "ids": {split: [ex.id for ex in exs] for split, exs in examples.items()},
        "variants": curves,
        "alpha1_check": checks,
        "val_selected": {v: val_selected(c, ood_splits) for v, c in curves.items()},
        "summary": {v: preregistered_summary(c, config["arm"], v, ood_splits) for v, c in curves.items()},
        "git_commit": commit,
        "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "wall_time_s": time.time() - start,
    }
    write_json_atomic(out_path, out)
    print(f"wrote {out_path} in {out['wall_time_s']:.0f}s", flush=True)
    return out_path


def run_batch(runs_dir: Path, alphas: tuple[float, ...] = DEFAULT_ALPHAS, out_dir: Path | None = None,
              data_root: Path | None = None, device: str = "cuda", all_lrs: bool = False) -> list[str]:
    """WiSE-FT for every full / lp_ft run with a checkpoint in `runs_dir` (at each cell's val-best LR unless
    `all_lrs`); existing outputs are skipped. Returns the names of runs that failed (the others still run)."""
    failed = []
    paths = selected_run_paths(runs_dir, WISEFT_ARMS, all_lrs)
    print(f"wiseft: {len(paths)} run(s) in {runs_dir}", flush=True)
    for path in paths:
        try:
            run_wiseft(path, alphas, out_dir, data_root, device)
        except Exception as err:  # one bad run must not stop the batch; reported at the end
            print(f"FAILED {path.name}: {type(err).__name__}: {err}", flush=True)
            failed.append(path.name)
    return failed


def parse_alphas(text: str) -> tuple[float, ...]:
    """`0,0.5,1` -> (0.0, 0.5, 1.0)."""
    return tuple(float(a) for a in text.split(",") if a.strip())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", type=Path, help="one run JSON (arm full or lp_ft, with a checkpoint)")
    target.add_argument("--runs-dir", type=Path, help="batch: every full / lp_ft run with a checkpoint in this dir")
    parser.add_argument("--alphas", type=parse_alphas, default=DEFAULT_ALPHAS, help="comma-separated, in [0, 1]")
    parser.add_argument("--all-lrs", action="store_true", help="batch: every LR, not only each cell's val-best LR")
    parser.add_argument("--out-dir", type=Path, help="default: the runs directory's sibling wiseft/")
    parser.add_argument("--data-root", type=Path, help="default: the run's data_root, else the dataset's default")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.run:
        run_wiseft(args.run, args.alphas, args.out_dir, args.data_root, args.device)
        return
    failed = run_batch(args.runs_dir, args.alphas, args.out_dir, args.data_root, args.device, args.all_lrs)
    if failed:
        print(f"wiseft finished with {len(failed)} failure(s): {', '.join(failed)}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
