"""Evaluation of saved runs on the unexposed test sets (README section 9, pre-registered rule 3; fixed 2026-11-22).

Two steps, both evaluation only (no training, no threshold or LR chosen on these sets):

`manifest` (CPU, once): which sequence of which set counts for which pretraining corpus, from the set files
(`rnaft.newsets.pdb`, `rnaft.newsets.designed`), the exposure table (`rnaft.exposure build --extra`) and the
fine-tuning overlap table (`rnaft.exposure trainoverlap`). One row per (set, id, corpus) with `included` and the
first filter that failed (`reason`), so every exclusion is visible. The rules (rule 3):

- every set: unexposed to the corpus (rule 1: not exact / contained, no hit at >= 95% identity over >= 80% of
  the test sequence; `exposed == 0`) and no hit at >= 80% / 80% in any fine-tuning Train or Val (bpRNA TR0, VL0;
  CHANRG Train, its 30k subsample, Validation; a train-overlap tier other than `none`);
- `pdb`: released after the corpus cutoff (`post_ernie` / `post_rinalmo`; `rnafm`: `post_ernie`), quality `primary`
  (X-ray / cryo-EM <= 4.0 A or NMR), <= 512 nt (the training cap); cluster = the 80% identity cluster. structRFM
  and RNAErnie (EXPOSURE_ONLY_CORPORA, README section 9, 2026-11-25) have no date cutoff: the candidate chains are
  the same (every chain of the set, all released after 2022-10-20 by construction) and a chain counts for them when
  it is unexposed in their own table (`structrfm`; RNAErnie: the column named by `--rnaernie-column`, default
  `rnaernie`);
- `pdb_long`: the same chains at 513-1,022 nt (ERNIE-RNA's 1,024 positions minus the two special tokens),
  descriptive only;
- `designed_strong`: the strong tier (label rule in docs/newsets_designed.md); cluster = `target_group` (the
  design target); `synthetic` marks the family-unexposed subset (synthetic targets);
- `designed_secondary`: EternaBench-CM, descriptive only; cluster = `target_group`.

`score` (GPU): every saved checkpoint of a val-selected run (`rnaft.checkpoint.selected_run_paths`, every arm) is
scored on every row of every set (exposed ones too, so exposed vs unexposed can be shown; which rows count is the
manifest's job), with the run's own val-calibrated threshold, decoder and metric (`rnaft.train.predict_candidates`,
`score`). The designed sets are scored two ways:
- `construct` (primary, "flanks masked"): the model reads the whole measured construct; predicted pairs with
  both ends inside the design region (`design_start..design_end`, half-open) are kept, shifted to design
  coordinates and compared with the design-region target; everything touching a flank is masked;
- `region` (secondary): the model reads the design region alone.
Before scoring, the whole val split is re-scored and compared with the run's stored numbers (`check_val`), so a
wrongly loaded checkpoint fails loudly instead of producing numbers.

Output: `{run_name}.newsets.json` in `results/<dataset base>/newsets/` (a sibling of the runs directory, never
inside it), written atomically and skipped if it exists:
    name, run, config{model, arm, lr, seed, dataset, train_subsample, token_budget}, corpus, threshold,
    checkpoint_sha256, sets_sha256{file: sha256}, val_check{n, f1, stored_f1, exact, max / mean abs diff},
    results{set: {n, f1, f1_shift, ids, per_seq_f1, per_seq_f1_shift}}, git_commit, host, gpu_name, wall_time_s.
Result keys: `pdb` (every chain <= 1,022 nt), `designed_strong` and `designed_secondary` (construct, masked),
`designed_strong_region` and `designed_secondary_region`.

CLI:
    python -m rnaft.newsets.evaluate manifest --pdb DIR --designed DIR --exposure exposure_sequences.csv \
        [--exposure <rnaft.exposure_rnafm / _structrfm / _rnaernie table> ...] [--rnaernie-column rnaernie] \
        --train-overlap train_overlap.csv --out manifest.csv
    python -m rnaft.newsets.evaluate score --runs-dir results/chanrg/runs --pdb DIR --designed DIR [--run X.json]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

from rnaft.data import Example

CORPUS_OF_MODEL = {"ernierna": "ernierna", "rinalmo-mega": "rinalmo", "rinalmo-micro": "rinalmo",
                   "rnafm": "rnafm",  # rnafm: its own corpus, built by rnaft.exposure_rnafm (LATE_CORPORA)
                   "structrfm": "structrfm",  # its published corpus (rnaft.exposure_structrfm)
                   "rnaernie": "rnaernie"}  # RNAcentral subset, release not stated (rnaft.exposure_rnaernie)


def corpus_of_model(model: str) -> str | None:
    """The pretraining corpus recorded with a model's scores: None for `none` (no pretraining); an unmapped model is
    an error, never a silent None."""
    if model == "none":
        return None
    if model not in CORPUS_OF_MODEL:
        raise ValueError(f"no pretraining corpus mapped for model {model!r} (rnaft.newsets.evaluate.CORPUS_OF_MODEL)")
    return CORPUS_OF_MODEL[model]
# rnafm (README section 9, addendum 2026-11-24): its inferred corpus (RNAcentral 17.0 or 18.0) predates ERNIE-RNA's
# release 21.0, so ERNIE-RNA's post-cutoff flag is the (stricter) cutoff for set 1.
CUTOFF_FLAG = {"ernierna": "post_ernie", "rinalmo": "post_rinalmo", "rnafm": "post_ernie"}
CORPORA = ("ernierna", "rinalmo")
LATE_CORPORA = ("rnafm",)  # added to the manifest when the exposure rows include them (rnaft.exposure_rnafm)
# README section 9 (2026-11-25): no release cutoff for these corpora; set 1 is the same candidate chains, filtered by
# exposure in the model's own table alone. Added to the manifest when the exposure rows include them.
EXPOSURE_ONLY_CORPORA = ("structrfm", "rnaernie")
RNAERNIE_COLUMN = "rnaernie"  # rnaft.exposure_rnaernie's primary column (--primary); `--rnaernie-column` picks another
MIN_CLUSTERS = 20  # rule 3: a set with fewer clusters after filtering is descriptive only, without intervals
DESCRIPTIVE_SETS = ("pdb_long", "designed_secondary")  # descriptive only by rule 3, whatever their cluster count
TRAIN_CAP = 512  # rnaft.data.MAX_LEN, the training cap
LONG_CAP = 1022  # ERNIE-RNA: 1,024 positions minus [CLS] and [EOS]
CHECK_TOL = 1e-3  # largest val mean-F1 difference allowed in the re-check (another GPU type, bf16 kernels)
MANIFEST_COLUMNS = ["set", "id", "corpus", "included", "reason", "cluster", "length", "synthetic", "exposure_tier"]
DESIGNED_TIERS = {"designed_strong": "strong", "designed_secondary": "secondary"}


# ---- reading the set files --------------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[Example]:
    """A JSONL as rnaft.data.write_split writes it ({"id", "seq", "pairs"}, optional "meta")."""
    out = []
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)
            out.append(Example(row["id"], row["seq"], np.asarray(row["pairs"], dtype=np.int32).reshape(-1, 2),
                               row.get("meta")))
    return out


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def truthy(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


# ---- manifest ---------------------------------------------------------------------------------------------

def exposure_index(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    """(dataset, id, corpus) -> exposure row."""
    return {(r["dataset"], r["id"], r["corpus"]): r for r in rows}


def train_overlap_ids(rows: list[dict]) -> set[tuple[str, str]]:
    """(dataset, id) with a hit at >= 80% / 80% (any tier but `none`) in any fine-tuning reference set."""
    return {(r["dataset"], r["id"]) for r in rows if r["tier"] != "none"}


def manifest_rows(pdb_meta: list[dict], designed_meta: list[dict], exposure: list[dict],
                  overlap: list[dict]) -> list[dict]:
    """One row per (set, id, corpus); `reason` is the first failed filter, '' when included."""
    exp = exposure_index(exposure)
    ft = train_overlap_ids(overlap)
    out = []

    def common(dataset: str, rid: str, corpus: str) -> tuple[str, str]:
        e = exp.get((dataset, rid, corpus))
        if e is None:
            return "not_screened", ""
        if int(e["exposed"]):
            return "exposed", e["tier"]
        if (dataset, rid) in ft:
            return "finetune_overlap", e["tier"]
        return "", e["tier"]

    present = {r["corpus"] for r in exposure}
    for corpus in CORPORA + tuple(c for c in LATE_CORPORA + EXPOSURE_ONLY_CORPORA if c in present):
        for m in pdb_meta:
            length = int(m["length"])
            name = "pdb" if length <= TRAIN_CAP else "pdb_long"
            reason, tier = common("pdb", m["id"], corpus)
            if corpus in CUTOFF_FLAG and not truthy(m[CUTOFF_FLAG[corpus]]):
                reason = "before_cutoff"
            elif m["quality"] != "primary":
                reason = "quality"
            elif length > LONG_CAP:
                reason = "too_long"
            out.append({"set": name, "id": m["id"], "corpus": corpus, "included": int(reason == ""),
                        "reason": reason, "cluster": m["cluster_id"], "length": length, "synthetic": "",
                        "exposure_tier": tier})
        for name, tier_name in DESIGNED_TIERS.items():
            for m in designed_meta:
                if m["tier"] != tier_name:
                    continue
                reason, tier = common(name, m["id"], corpus)
                out.append({"set": name, "id": m["id"], "corpus": corpus, "included": int(reason == ""),
                            "reason": reason, "cluster": m["target_group"], "length": int(m["design_len"]),
                            "synthetic": int(m["target_origin"] == "synthetic"), "exposure_tier": tier})
    return out


def manifest_counts(rows: list[dict]) -> list[dict]:
    """Included rows and clusters per (set, corpus), and the synthetic subset of the designed sets; `role`
    `descriptive` for a set with fewer than MIN_CLUSTERS clusters or one of DESCRIPTIVE_SETS, else `intervals`."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["included"]:
            groups.setdefault((r["set"], r["corpus"], "all"), []).append(r)
            if r["synthetic"] == 1:
                groups.setdefault((r["set"], r["corpus"], "synthetic"), []).append(r)
    out = []
    for (s, c, sub), v in sorted(groups.items()):
        clusters = len({r["cluster"] for r in v})
        role = "descriptive" if s in DESCRIPTIVE_SETS or clusters < MIN_CLUSTERS else "intervals"
        out.append({"set": s, "corpus": c, "subset": sub, "n": len(v), "clusters": clusters, "role": role})
    return out


def select_rnaernie(rows: list[dict], column: str = RNAERNIE_COLUMN) -> list[dict]:
    """The exposure rows with RNAErnie's chosen column relabelled `rnaernie` (and any other `rnaernie` rows dropped).
    Without RNAErnie rows the rows are returned as they are; with them, a missing column is an error."""
    corpora = {r["corpus"] for r in rows}
    if not any(c.startswith("rnaernie") for c in corpora):
        return rows
    if column not in corpora:
        have = sorted(c for c in corpora if c.startswith("rnaernie"))
        raise SystemExit(f"the RNAErnie exposure table has no column {column!r} (it has {have}); build it with "
                         "--primary (column `rnaernie`) or pass --rnaernie-column with one of those")
    return [{**r, "corpus": "rnaernie"} if r["corpus"] == column else r for r in rows
            if r["corpus"] != "rnaernie" or column == "rnaernie"]


def write_manifest(out: Path, pdb_dir: Path, designed_dir: Path, exposure_csv: Path | list[Path],
                   overlap_csv: Path, rnaernie_column: str = RNAERNIE_COLUMN) -> list[dict]:
    """`exposure_csv`: one table or several (the main build's and rnaft.exposure_rnafm's, _structrfm's,
    _rnaernie's); `rnaernie_column`: the column of RNAErnie's table that counts as its corpus."""
    exposure_csvs = [Path(p) for p in exposure_csv] if isinstance(exposure_csv, (list, tuple)) else [Path(exposure_csv)]
    exposure = select_rnaernie([r for p in exposure_csvs for r in read_csv(p)], rnaernie_column)
    rows = manifest_rows(read_csv(pdb_dir / "meta.csv"), read_csv(designed_dir / "meta.csv"),
                         exposure, read_csv(overlap_csv))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        w = csv.DictWriter(handle, MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    counts = manifest_counts(rows)
    inputs = {str(p): sha256(p) for p in (pdb_dir / "meta.csv", pdb_dir / "test.jsonl", designed_dir / "meta.csv",
                                          designed_dir / "strong.jsonl", designed_dir / "secondary.jsonl",
                                          designed_dir / "strong_construct.jsonl",
                                          designed_dir / "secondary_construct.jsonl", *exposure_csvs, overlap_csv)}
    info = {"manifest": str(out), "manifest_sha256": sha256(out), "inputs_sha256": inputs, "counts": counts,
            "rules": {"train_cap": TRAIN_CAP, "long_cap": LONG_CAP, "cutoff_flag": CUTOFF_FLAG,
                      "exposure_only_corpora": list(EXPOSURE_ONLY_CORPORA), "rnaernie_column": rnaernie_column,
                      "min_clusters": MIN_CLUSTERS}}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    return counts


# ---- scoring ----------------------------------------------------------------------------------------------

def mask_to_region(candidates: list[tuple[np.ndarray, np.ndarray]], regions: list[tuple[int, int]]
                   ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Keep candidate pairs with both ends in [start, end), shifted so that `start` becomes 0."""
    out = []
    for (pairs, scores), (start, end) in zip(candidates, regions):
        keep = (pairs[:, 0] >= start) & (pairs[:, 1] < end) if len(pairs) else np.zeros(0, bool)
        out.append(((pairs[keep] - start).astype(np.int32), scores[keep]))
    return out


def load_sets(pdb_dir: Path, designed_dir: Path) -> dict:
    """Everything the scorer reads: {name: (examples, regions or None, truth examples)}."""
    pdb = [ex for ex in load_jsonl(pdb_dir / "test.jsonl") if len(ex.seq) <= LONG_CAP]
    meta = {m["id"]: m for m in read_csv(designed_dir / "meta.csv")}
    sets = {"pdb": (pdb, None, pdb)}
    for name, tier in DESIGNED_TIERS.items():
        region = load_jsonl(designed_dir / f"{tier}.jsonl")
        construct = {ex.id: ex for ex in load_jsonl(designed_dir / f"{tier}_construct.jsonl")}
        cons = [construct[ex.id] for ex in region]
        bounds = [(int(meta[ex.id]["design_start"]), int(meta[ex.id]["design_end"])) for ex in region]
        for ex, c, (s, e) in zip(region, cons, bounds):
            if c.seq[s:e] != ex.seq:
                raise ValueError(f"{ex.id}: construct[{s}:{e}] is not the design region")
        sets[name] = (cons, bounds, region)
        sets[f"{name}_region"] = (region, None, region)
    return sets


def check_val(net, payload: dict, token_budget: int, device, data_root: Path | None = None) -> dict:
    """Re-score the whole val split at the run's threshold, batched as in training (rnaft.train.make_batches is
    deterministic), and compare with the run's stored numbers. On the GPU type that trained the run this is exact
    (as rnaft.wiseft's alpha = 1 check); elsewhere bf16 kernels may move a few near-threshold pairs, so the run
    fails only if the val mean F1 moves by more than CHECK_TOL."""
    from rnaft.checkpoint import run_eval_examples
    from rnaft.train import predict_candidates, score

    stored = payload["results"]["val"]
    examples = run_eval_examples({**payload, "results": {"val": stored}}, data_root)["val"]
    got = score(examples, predict_candidates(net, examples, token_budget, device), payload["threshold"])
    diff = np.abs(np.array(got["per_seq_f1"]) - np.array(stored["per_seq_f1"]))
    out = {"n": len(examples), "f1": got["f1"], "stored_f1": stored["f1"], "exact": bool(not diff.any()),
           "max_abs_diff_per_seq": float(diff.max()), "mean_abs_diff_per_seq": float(diff.mean())}
    if abs(got["f1"] - stored["f1"]) > CHECK_TOL:
        raise RuntimeError(f"{payload['name']}: val re-check failed {out}; the checkpoint does not reproduce the run")
    return out


def output_path(run_json: Path, out_dir: Path | None = None) -> Path:
    run_json = Path(run_json)
    base = out_dir if out_dir is not None else run_json.parent.parent / "newsets"
    return Path(base) / f"{run_json.stem}.newsets.json"


def score_run(run_json: Path, sets: dict, sets_sha: dict, out_dir: Path | None = None, device: str | None = None,
              data_root: Path | None = None) -> Path | None:
    import torch

    from rnaft.checkpoint import load_checkpoint, read_run, write_json_atomic
    from rnaft.train import predict_candidates, read_git_commit, score

    out = output_path(run_json, out_dir)
    if out.exists():
        print(f"skip {out.name} (exists)", flush=True)
        return None
    start = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = read_run(run_json)
    config = payload["config"]
    corpus = corpus_of_model(config["model"])  # before any GPU work: an unmapped model fails here
    budget = config["token_budget"]
    net = load_checkpoint(run_json, dev)
    threshold = payload["threshold"]
    with torch.no_grad():
        val_check = check_val(net, payload, budget, dev, data_root=data_root)
        results = {}
        for name, (inputs, regions, truth) in sets.items():
            cand = predict_candidates(net, inputs, budget, dev)
            if regions is not None:
                cand = mask_to_region(cand, regions)
            scored = score(truth, cand, threshold)
            results[name] = {k: scored[k] for k in ("n", "f1", "f1_shift", "ids", "per_seq_f1", "per_seq_f1_shift")}
    record = {
        "name": f"{payload['name']}.newsets",
        "run": str(run_json),
        "config": {k: config.get(k) for k in ("model", "arm", "lr", "seed", "dataset", "train_subsample",
                                              "token_budget")},
        "corpus": corpus,
        "threshold": threshold,
        "checkpoint_sha256": payload["checkpoint"].get("sha256"),
        "sets_sha256": sets_sha,
        "val_check": val_check,
        "results": results,
        "git_commit": read_git_commit(None),
        "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "wall_time_s": round(time.time() - start, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, record)
    summary = " ".join(f"{k} {v['f1']:.4f}" for k, v in results.items())
    print(f"wrote {out.name}: {summary} (val re-check exact {val_check['exact']}, "
          f"{record['wall_time_s']:.0f}s)", flush=True)
    return out


def sets_digest(pdb_dir: Path, designed_dir: Path) -> dict:
    files = [pdb_dir / "test.jsonl", designed_dir / "meta.csv"] + [
        designed_dir / f"{t}{s}.jsonl" for t in DESIGNED_TIERS.values() for s in ("", "_construct")]
    return {f.name: sha256(f) for f in files}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rnaft.newsets.evaluate", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--pdb", type=Path, required=True)
    m.add_argument("--designed", type=Path, required=True)
    m.add_argument("--exposure", type=Path, required=True, action="append",
                   help="exposure_sequences.csv; repeat to add RNA-FM's, structRFM's, RNAErnie's tables")
    m.add_argument("--rnaernie-column", default=RNAERNIE_COLUMN,
                   help="column of RNAErnie's table that counts as its corpus (e.g. rnaernie_authors_file)")
    m.add_argument("--train-overlap", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--pdb", type=Path, required=True)
    s.add_argument("--designed", type=Path, required=True)
    group = s.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs-dir", type=Path)
    group.add_argument("--run", type=Path, action="append")
    s.add_argument("--out-dir", type=Path)
    s.add_argument("--data-root", type=Path)
    s.add_argument("--device")
    args = ap.parse_args(argv)
    if args.cmd == "manifest":
        for c in write_manifest(args.out, args.pdb, args.designed, args.exposure, args.train_overlap,
                                args.rnaernie_column):
            print(f"{c['set']:22s} {c['corpus']:9s} {c['subset']:9s} n {c['n']:5d} clusters {c['clusters']} "
                  f"({c['role']})")
        return
    from rnaft.checkpoint import selected_run_paths
    from rnaft.models import ARMS

    runs = args.run or selected_run_paths(args.runs_dir, ARMS)
    sets = load_sets(args.pdb, args.designed)
    digest = sets_digest(args.pdb, args.designed)
    print(f"{len(runs)} run(s); sets: " + ", ".join(f"{k} {len(v[0])}" for k, v in sets.items()), flush=True)
    failed = []
    for run in runs:
        try:
            score_run(run, sets, digest, args.out_dir, args.device, args.data_root)
        except Exception as exc:  # one bad run must not stop the others; reported and exit code set
            failed.append(run)
            print(f"FAILED {Path(run).name}: {type(exc).__name__}: {exc}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
