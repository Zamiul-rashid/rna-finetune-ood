"""Checkpoints of a run's kept (best-val) state, and rebuilding the adapted model from one.

WiSE-FT (rnaft.wiseft) and representation drift (rnaft.drift) need the adapted weights, which the run JSON and
its candidate sidecar do not hold. `rnaft.train.run_one` therefore writes, for the arms selected by
`--checkpoint-arms`, the tensors needed to rebuild the kept state exactly:

    arm          what is saved                                   why
    full         backbone + head (every state_dict tensor)       the backbone moved
    random_init  backbone + head                                 the backbone is not the pretrained one
    lp_ft        backbone + head of stage 2's kept state, plus   WiSE-FT also interpolates the head between
                 stage 1's best head under `lp_ft_stage1.`        the probed head and the final head
    lora         LoRA adapters + head (trainable tensors)        the base weights are the pretrained ones
                 (also lora_r4 and lora_r64, the rank arms)
    frozen_last  head                                            the backbone is the pretrained one
    frozen_mix   head + scalar-mix weights
    onehot       one-hot embedding + head

File `{run_name}.ckpt.safetensors` next to the run JSON, written atomically (temporary file, then rename) before
the JSON, so the run's skip rule is unchanged: a run is done when its JSON exists. The JSON records it under
`checkpoint`: {file, dtype, bytes, sha256, contents, n_tensors}. Tensor names are those of
`rnaft.train.PairModel.state_dict()` (`extractor.backbone.…`, `head.…`).

Precision: the head, adapters and scalar mix are always float32 (they are small). The backbone of the arms in
BACKBONE_ARMS is stored in `--checkpoint-dtype`, float32 by default. float16 would halve the files, but:
- WiSE-FT at alpha = 1 must reproduce the run's stored numbers exactly, which needs the exact weights;
- the round-trip check (`python -m rnaft.checkpoint --roundtrip`; worker_a CPU, RiNALMo-mega `full` after 1 epoch on
  300 bpRNA sequences, 300 sequences per split) reloaded float32 exactly, but float16 changed one val sequence's
  F1 and the val mean by 1.9e-4, so "test F1 unchanged to 4 decimals" did not hold on every split
  (docs/chanrg_runplan.md, section 7);
- the disk cost of float32 is affordable (docs/chanrg_runplan.md, section 7).
`load_checkpoint` reads either dtype (loading casts into the model's float32 parameters).

`--checkpoint-arms`: `auto` (the default) saves every arm on CHANRG and nothing on bpRNA, so the bpRNA pilot's run
files and commands are unchanged; `all`, `none`, or a comma-separated list of arms override it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from rnaft import models
from rnaft.data import DEFAULT_DATASET

CKPT_SUFFIX = ".ckpt.safetensors"
BACKBONE_ARMS = ("full", "lp_ft", "random_init")  # the backbone moved (or is not the pretrained one): save it
STAGE1_PREFIX = "lp_ft_stage1."  # stage 1's best head inside an lp_ft checkpoint
CHECKPOINT_DTYPES = {"float32": torch.float32, "float16": torch.float16}
DEFAULT_CHECKPOINT_DTYPE = "float32"
CONTENTS = {
    "full": "backbone+head",
    "random_init": "backbone+head",
    "lp_ft": "backbone+head+stage1_head",
    "lora": "adapters+head",
    "lora_r4": "adapters+head",  # LoRA rank arms (rank sensitivity): saved exactly as lora
    "lora_r64": "adapters+head",
    "frozen_last": "head",
    "frozen_mix": "head+mix",
    "onehot": "embedding+head",
}


def checkpoint_path(result_path: Path) -> Path:
    """`{run_name}.ckpt.safetensors` next to the run JSON."""
    result_path = Path(result_path)
    return result_path.with_name(f"{result_path.stem}{CKPT_SUFFIX}")


def resolve_checkpoint_arms(spec: str | None, dataset: str = DEFAULT_DATASET) -> tuple[str, ...]:
    """Arms whose runs save a checkpoint. `auto`/None: every arm on CHANRG, none on bpRNA (the pilot's files stay
    unchanged); `all`; `none`; or a comma-separated list of arms (validated)."""
    if spec in (None, "", "auto"):
        return models.ARMS if dataset != DEFAULT_DATASET else ()
    if spec == "all":
        return models.ARMS
    if spec == "none":
        return ()
    arms = tuple(a.strip() for a in spec.split(",") if a.strip())
    unknown = [a for a in arms if a not in models.ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown} in --checkpoint-arms; expected auto, all, none or {models.ARMS}")
    return arms


def kept_state_tensors(net: nn.Module, arm: str) -> dict[str, torch.Tensor]:
    """The tensors of the kept state that a checkpoint holds (see the module docstring), as CPU copies.

    Backbone arms: the whole state_dict (parameters and persistent buffers). Other arms: the trainable
    parameters only (head, adapters, scalar mix, one-hot embedding); everything else is the pretrained model.
    """
    if arm not in CONTENTS:
        raise ValueError(f"unknown arm {arm!r}")
    state = net.state_dict()
    if arm in BACKBONE_ARMS:
        names = list(state)
    else:
        names = [n for n, p in net.named_parameters() if p.requires_grad]
    return {n: state[n].detach().to("cpu").contiguous().clone() for n in names}


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    """Hex sha256 of a file, read in 16 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(path: Path, net: nn.Module, arm: str, dtype: str = DEFAULT_CHECKPOINT_DTYPE,
                    stage1_head: dict[str, torch.Tensor] | None = None, metadata: dict[str, str] | None = None) -> dict:
    """Write the checkpoint of `net`'s current (kept) state atomically and return its record for the run JSON.

    `dtype` applies to the backbone tensors of BACKBONE_ARMS only (floating tensors under `extractor.`); the head,
    adapters, mix weights and `stage1_head` (lp_ft: stage 1's best head, saved under STAGE1_PREFIX) stay float32.
    """
    if dtype not in CHECKPOINT_DTYPES:
        raise ValueError(f"checkpoint dtype must be one of {sorted(CHECKPOINT_DTYPES)}, got {dtype!r}")
    tensors = kept_state_tensors(net, arm)
    if arm in BACKBONE_ARMS:
        for name, tensor in tensors.items():
            if name.startswith("extractor.") and tensor.is_floating_point():
                tensors[name] = tensor.to(CHECKPOINT_DTYPES[dtype])
    if stage1_head:
        tensors.update({STAGE1_PREFIX + n: t.detach().to("cpu").contiguous().clone() for n, t in stage1_head.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    save_file(tensors, str(tmp), metadata={"arm": arm, "contents": CONTENTS[arm], "backbone_dtype": dtype,
                                           **(metadata or {})})
    os.replace(tmp, path)
    return {"file": path.name, "dtype": dtype if arm in BACKBONE_ARMS else "float32", "bytes": path.stat().st_size,
            "sha256": file_sha256(path), "contents": CONTENTS[arm], "n_tensors": len(tensors)}


def read_run(run_json: Path) -> dict:
    """The run JSON as a dict."""
    return json.loads(Path(run_json).read_text())


def read_checkpoint(run_json: Path, verify: bool = True) -> tuple[dict, dict[str, torch.Tensor]]:
    """(run payload, every tensor of its checkpoint). With `verify`, the file's size and sha256 must match the
    record in the run JSON (a stale or truncated checkpoint is an error, not a silent mismatch)."""
    run_json = Path(run_json)
    payload = read_run(run_json)
    record = payload.get("checkpoint")
    if not record:
        raise FileNotFoundError(f"{run_json.name} has no checkpoint (run without --checkpoint-arms for its arm)")
    path = run_json.with_name(record["file"])
    if verify:
        if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"{path} does not match the size/sha256 recorded in {run_json.name}")
    tensors = {}
    with safe_open(str(path), framework="pt") as handle:
        for name in handle.keys():
            tensors[name] = handle.get_tensor(name)
    return payload, tensors


def split_stage1(tensors: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(model tensors, lp_ft stage-1 head tensors with the prefix removed)."""
    model = {n: t for n, t in tensors.items() if not n.startswith(STAGE1_PREFIX)}
    stage1 = {n[len(STAGE1_PREFIX):]: t for n, t in tensors.items() if n.startswith(STAGE1_PREFIX)}
    return model, stage1


def build_model(model: str, arm: str) -> nn.Module:
    """The arm's PairModel built exactly as rnaft.train builds it, before any weights are loaded into it.

    lp_ft is built as in training (frozen_last) and then unfreezed, as at stage 2; at evaluation (eval mode,
    no_grad) this is the same computation as full. The backbone of full and lp_ft starts from the pretrained
    weights, which the checkpoint then overwrites; built this way the module (attention implementation, buffers)
    is the one that produced the run's numbers.
    """
    from rnaft.train import PairModel

    net = PairModel(models.build_extractor(model, arm))
    if arm == "lp_ft":
        net.extractor.unfreeze()
    return net


def load_into(net: nn.Module, tensors: dict[str, torch.Tensor], arm: str) -> None:
    """Load checkpoint tensors into a freshly built model. Backbone arms must match the state_dict exactly; other
    arms must name only existing tensors and must cover every trainable parameter."""
    if arm in BACKBONE_ARMS:
        net.load_state_dict(tensors, strict=True)
        return
    state = net.state_dict()
    unknown = sorted(set(tensors) - set(state))
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    missing = sorted(trainable - set(tensors))
    if unknown or missing:
        raise ValueError(f"checkpoint does not fit the {arm} model: unknown {unknown[:5]}, missing {missing[:5]}")
    for name, tensor in tensors.items():
        if state[name].shape != tensor.shape:
            raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)} != model {tuple(state[name].shape)}")
    net.load_state_dict(tensors, strict=False)


def load_checkpoint(run_json: Path, device: str | torch.device = "cpu", verify: bool = True) -> nn.Module:
    """Rebuild a run's adapted model at its kept state, in eval mode on `device`, ready for inference.

    Decode its logits with the run's `threshold` (calibrated) and rnaft.train.POS_WEIGHT, e.g.
    `rnaft.train.predict_candidates(model, examples, payload["config"]["token_budget"], device)` and
    `rnaft.train.score(examples, candidates, payload["threshold"])`.
    """
    payload, tensors = read_checkpoint(run_json, verify)
    config = payload["config"]
    arm = config["arm"]
    net = build_model(config["model"], arm)
    model_tensors, _ = split_stage1(tensors)
    load_into(net, model_tensors, arm)
    return net.to(device).eval()


# ---- helpers for post-hoc evaluation of saved runs (rnaft.wiseft, rnaft.drift) -----------------------------

def run_data_root(payload: dict, data_root: Path | None = None) -> Path:
    """Where a run's split files are: `data_root` if given, else the run's own `config.data_root` if it exists on
    this machine, else the dataset's default (rna/data or rna/data/chanrg)."""
    from rnaft.data import default_data_root, result_dataset

    if data_root is not None:
        return Path(data_root)
    own = Path(payload["config"].get("data_root", ""))
    return own if str(own) and own.exists() else default_data_root(result_dataset(payload))


def run_eval_examples(payload: dict, data_root: Path | None = None) -> dict[str, list]:
    """The run's eval splits exactly as it scored them (its smoke subset, if any), in its order: split -> examples.

    Raises ValueError if the sequence ids differ from the ids stored in the run file.
    """
    from rnaft.data import load_split

    config = payload["config"]
    root = run_data_root(payload, data_root)
    eval_subset = config["eval_subset"] if config.get("eval_subset") is not None else config.get("subset")
    out = {}
    for split, stored in payload["results"].items():
        examples = load_split(split, root)[:eval_subset]
        if [ex.id for ex in examples] != stored["ids"]:
            raise ValueError(f"{payload['name']}: {split} in {root} is not the split the run scored")
        out[split] = examples
    return out


def selected_lr(runs: list[dict]) -> float:
    """The LR of a cell whose runs are given: the LR at which the grid ran seeds other than 0 (the seeds phase or a
    transfer), so a cell whose seed-0 screen was re-run elsewhere (the bpRNA `full` re-runs, whose LR comes from the
    pilot's screen) keeps the LR its seeds were trained at; if no LR or several have such seeds, the val-best seed-0
    LR among them (rnaft.grid.select_lr, ties to the smaller LR), as the seeds phase chooses it."""
    from rnaft.grid import SCREEN_SEED, select_lr

    lrs = {p["config"]["lr"] for p in runs}
    seeded = {p["config"]["lr"] for p in runs if p["config"]["seed"] != SCREEN_SEED}
    if len(seeded) == 1:
        return seeded.pop()
    candidates = seeded or lrs
    screen = {p["config"]["lr"]: p["results"]["val"]["f1"] for p in runs
              if p["config"]["seed"] == SCREEN_SEED and p["config"]["lr"] in candidates}
    return select_lr(screen) if screen else min(candidates)


def selected_run_paths(runs_dir: Path, arms: tuple[str, ...], all_lrs: bool = False,
                       quiet: bool = False) -> list[Path]:
    """Run JSONs in `runs_dir` of the given arms that have a checkpoint.

    Unless `all_lrs`, only the runs at each cell's selected LR are kept (per (model, arm, train subsample),
    `selected_lr`), all seeds at that LR. A cell trained at one LR only keeps all its runs.

    A run whose JSON records a checkpoint but whose checkpoint file is not on this machine (e.g. a run JSON fetched
    to worker_a without its weights, which stay on the worker) is skipped with a one-line note, not failed: E7/E8 run where
    the checkpoint is. It still counts for the LR selection, which reads only the JSON.
    """
    groups: dict[tuple, list[tuple[Path, dict]]] = {}
    for path in sorted(Path(runs_dir).glob("*.json")):
        if path.name.startswith("."):
            continue
        payload = read_run(path)
        config = payload.get("config", {})
        if config.get("arm") in arms and payload.get("checkpoint"):
            key = (config["model"], config["arm"], config.get("train_subsample"))
            groups.setdefault(key, []).append((path, payload))
    selected: list[Path] = []
    for runs in groups.values():
        if all_lrs or len({p["config"]["lr"] for _, p in runs}) == 1:
            selected += [path for path, _ in runs]
        else:
            best = selected_lr([p for _, p in runs])
            selected += [path for path, p in runs if p["config"]["lr"] == best]
    present, absent = [], []
    for path in sorted(selected):
        record = read_run(path)["checkpoint"]
        (present if path.with_name(record["file"]).exists() else absent).append(path)
    if absent and not quiet:
        print(f"note: {len(absent)} run(s) in {runs_dir} record a checkpoint that is not on this machine; skipped "
              f"(their E7/E8 outputs come from the worker that holds the weights): "
              + ", ".join(p.name for p in absent), flush=True)
    return present


def write_json_atomic(path: Path, payload: dict) -> None:
    """JSON via a temporary file next to `path` and a rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def roundtrip(run_json: Path, device: str = "cpu", dtype: str = "float16", cpu_bf16: bool = False) -> dict:
    """Score a run's eval splits with its checkpoint as stored and with the backbone rounded to `dtype` and back.

    Returns, per split, the stored mean F1, the mean F1 of the reloaded model, that of the rounded model, and the
    number of sequences whose F1 changed under rounding: the test of whether `dtype` is safe for the backbone.
    `cpu_bf16` evaluates under CPU bf16 autocast, an approximation of the bf16 autocast every GPU evaluation uses
    (on CPU, rnaft.train evaluates in float32, which is more sensitive to weight rounding).
    """
    from contextlib import nullcontext
    from unittest import mock

    from rnaft import train

    payload = read_run(run_json)
    config = payload["config"]
    net = load_checkpoint(run_json, device)
    rounded = load_checkpoint(run_json, device)
    with torch.no_grad():
        for name, param in rounded.named_parameters():
            if name.startswith("extractor."):
                param.copy_(param.to(CHECKPOINT_DTYPES[dtype]).float())
    patch = (mock.patch.object(train, "autocast", lambda dev: torch.autocast("cpu", dtype=torch.bfloat16))
             if cpu_bf16 else nullcontext())
    out = {"run": payload["name"], "dtype": dtype, "device": str(device), "cpu_bf16_autocast": cpu_bf16, "splits": {}}
    with patch:
        for split, examples in run_eval_examples(payload).items():
            stored = payload["results"][split]
            dev = torch.device(device)
            exact = train.score(examples, train.predict_candidates(net, examples, config["token_budget"], dev),
                                payload["threshold"])
            approx = train.score(examples, train.predict_candidates(rounded, examples, config["token_budget"], dev),
                                 payload["threshold"])
            changed = sum(a != b for a, b in zip(exact["per_seq_f1"], approx["per_seq_f1"]))
            out["splits"][split] = {"n": len(examples), "stored_f1": stored["f1"], "reloaded_f1": exact["f1"],
                                    f"{dtype}_f1": approx["f1"], "n_seq_changed": changed,
                                    "max_abs_diff_mean_f1": abs(exact["f1"] - approx["f1"]),
                                    "same_4_decimals": round(exact["f1"], 4) == round(approx["f1"], 4)}
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI: `--roundtrip RUN_JSON`, the float16 round-trip check of one run with a backbone checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roundtrip", type=Path, required=True, help="run JSON with a float32 backbone checkpoint")
    parser.add_argument("--dtype", default="float16", choices=sorted(CHECKPOINT_DTYPES))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-bf16", action="store_true", help="evaluate under CPU bf16 autocast (GPU-like)")
    args = parser.parse_args(argv)
    print(json.dumps(roundtrip(args.roundtrip, args.device, args.dtype, args.cpu_bf16), indent=1))


if __name__ == "__main__":
    main()
