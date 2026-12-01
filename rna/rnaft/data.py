"""Secondary-structure datasets: bpRNA (the pilot, the default) and CHANRG.

Dataset `bprna`, split roles (SPEC_pilot.md), prepared under rna/data/:
    train    = bpRNA-spot TR0   (in-distribution training set)
    val      = bpRNA-spot VL0   (all model selection)
    test_id  = bpRNA-spot TS0   (in-distribution test)
    test_ood = bpRNA-new        (Rfam families absent from bpRNA)

Dataset `chanrg` (HF `multimolecule/chanrg`, Chen et al. 2026, arXiv 2603.22330), prepared under
rna/data/chanrg/; the source split label is the `split` column:
    train     = Train
    val       = Validation  (all model selection)
    test_id   = Test        (same families as Train, different genomes)
    test_genA = GenA        (architecture `complex unclassified`, absent from Train)
    test_genC = GenC        (Rfam clans absent from Train)
    test_genF = GenF        (whole families held out)
CHANRG rows also carry `family`, `clan`, `architecture` and `super_family`; they are kept in the prepared
files (Example.meta) so results can be grouped by them, and `family_stratified_subsample` uses `family`.

The Hugging Face repo `multimolecule/bprna-spot` concatenates the bpRNA split with the PDB
transfer-learning sets (train = TR0 + TR1, validation = VL0 + VL1, test = TS0 + TS1 + TS2). The bpRNA
rows are the ones whose id starts with `bpRNA_`; the PDB rows (ids like `2a64-1-A`) are dropped.

Cleaning, in this order, with counts recorded at every step:
    1. normalise sequences (uppercase, T -> U, anything else outside ACGU -> N) and parse dot-bracket;
    2. drop sequences longer than MAX_LEN;
    3. drop exact duplicate sequences inside each split (first occurrence kept);
    4. drop from val / test_id / test_ood any sequence identical to a training sequence.
Row order follows the pinned source parquet files, so the output is deterministic. The same rules apply to
both datasets (the cross-split filter compares every eval split with train).

CLI: `python -m rnaft.data --prepare` downloads, cleans and writes `rna/data/{split}.jsonl`;
`python -m rnaft.data --prepare --dataset chanrg` writes `rna/data/chanrg/{split}.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

RNA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = RNA_ROOT / "data"
DEFAULT_HF_HOME = RNA_ROOT / "cache" / "hf"

SPLITS = ("train", "val", "test_id", "test_ood")  # bpRNA, the pilot
SplitName = Literal["train", "val", "test_id", "test_ood", "test_genA", "test_genC", "test_genF"]
MAX_LEN = 512

DATASETS = ("bprna", "chanrg")
DEFAULT_DATASET = "bprna"
# dataset -> its splits, train first; every split after train is an eval split
DATASET_SPLITS = {
    "bprna": SPLITS,
    "chanrg": ("train", "val", "test_id", "test_genA", "test_genC", "test_genF"),
}
# dataset -> the out-of-distribution eval splits (val and test_id are the in-distribution ones)
OOD_SPLITS = {"bprna": ("test_ood",), "chanrg": ("test_genA", "test_genC", "test_genF")}
ALL_SPLITS = tuple(dict.fromkeys(name for splits in DATASET_SPLITS.values() for name in splits))
# per-sequence annotations kept in the prepared files when the source has them (CHANRG)
META_KEYS = ("family", "clan", "architecture", "super_family")
SUBSAMPLE_SEED = 0  # fixed: every run that asks for the same subsample size trains on the same sequences

SPOT_REPO = "multimolecule/bprna-spot"
SPOT_REVISION = "6e7d03109512d302f836244d55bd0dd7304fef66"
NEW_REPO = "multimolecule/bprna-new"
NEW_REVISION = "ec7286ffe90588452e4b847ec0078acaaa5a1497"

CHANRG_REPO = "multimolecule/chanrg"
CHANRG_REVISION = "469835a2c1440bcd11dd40b7325090abe9fc22ad"
# our split -> (parquet file, value of the `split` column)
CHANRG_SOURCES = {
    "train": ("train.parquet", "Train"),
    "val": ("validation.parquet", "Validation"),
    "test_id": ("test.parquet", "Test"),
    "test_genA": ("test.parquet", "GenA"),
    "test_genC": ("test.parquet", "GenC"),
    "test_genF": ("test.parquet", "GenF"),
}

# split -> (repo, pinned revision, parquet file, keep only bpRNA-spot component 0)
SOURCES = {
    "train": (SPOT_REPO, SPOT_REVISION, "train.parquet", True),
    "val": (SPOT_REPO, SPOT_REVISION, "validation.parquet", True),
    "test_id": (SPOT_REPO, SPOT_REVISION, "test.parquet", True),
    "test_ood": (NEW_REPO, NEW_REVISION, "test.parquet", False),
}

OPENERS = {"(": ")", "[": "]", "{": "}", "<": ">"}
CLOSERS = {close: open_ for open_, close in OPENERS.items()}


@dataclass
class Example:
    """One RNA with its reference secondary structure."""

    id: str
    seq: str  # uppercase ACGUN
    pairs: np.ndarray  # int32 (P, 2), i < j, 0-based
    meta: dict | None = None  # CHANRG: family, clan, architecture, super_family (None where upstream is null)


@dataclass(frozen=True)
class Record:
    """One raw row as stored upstream, before normalisation."""

    id: str
    sequence: str
    structure: str
    meta: dict | None = field(default=None, compare=False)


def normalize_sequence(seq: str) -> str:
    """Uppercase, map T to U and every other non-ACGU symbol to N."""
    seq = seq.upper().replace("T", "U")
    return "".join(c if c in "ACGU" else "N" for c in seq)


def parse_dot_bracket(structure: str, seq_id: str = "?") -> np.ndarray:
    """Parse dot-bracket into an int32 (P, 2) array of 0-based pairs (i < j), sorted by i.

    Supports (), [], {}, <> and letter pairs (uppercase opens, matching lowercase closes), so
    pseudoknotted pairs written in higher bracket tiers are kept. '.' is unpaired. Any other
    symbol, or an unbalanced bracket, raises ValueError naming the sequence id.
    """
    stacks: dict[str, list[int]] = {}
    pairs: list[tuple[int, int]] = []
    for pos, char in enumerate(structure):
        if char == ".":
            continue
        if char in OPENERS or char in string.ascii_uppercase:
            stacks.setdefault(char, []).append(pos)
        elif char in CLOSERS or char in string.ascii_lowercase:
            opener = CLOSERS.get(char, char.upper())
            if not stacks.get(opener):
                raise ValueError(f"{seq_id}: unmatched closing {char!r} at position {pos}")
            pairs.append((stacks[opener].pop(), pos))
        else:
            raise ValueError(f"{seq_id}: unexpected structure symbol {char!r} at position {pos}")
    unclosed = [char for char, stack in stacks.items() if stack]
    if unclosed:
        raise ValueError(f"{seq_id}: unclosed {unclosed!r} in structure")
    pairs.sort()
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 2)


def pair_matrix(ex: Example) -> np.ndarray:
    """Symmetric (L, L) uint8 contact map with 1 at (i, j) and (j, i) for every pair."""
    length = len(ex.seq)
    mat = np.zeros((length, length), dtype=np.uint8)
    mat[ex.pairs[:, 0], ex.pairs[:, 1]] = 1
    mat[ex.pairs[:, 1], ex.pairs[:, 0]] = 1
    return mat


def to_example(record: Record) -> Example:
    """Normalise one raw record and parse its structure; lengths must agree."""
    if len(record.sequence) != len(record.structure):
        raise ValueError(
            f"{record.id}: sequence length {len(record.sequence)} != "
            f"structure length {len(record.structure)}"
        )
    return Example(
        id=record.id,
        seq=normalize_sequence(record.sequence),
        pairs=parse_dot_bracket(record.structure, record.id),
        meta=record.meta,
    )


def _dedupe(examples: list[Example]) -> tuple[list[Example], int]:
    """Keep the first example of each distinct sequence; also count duplicates whose pairs differ."""
    first: dict[str, Example] = {}
    conflicts = 0
    for ex in examples:
        if ex.seq not in first:
            first[ex.seq] = ex
        elif not np.array_equal(first[ex.seq].pairs, ex.pairs):
            conflicts += 1
    return list(first.values()), conflicts


def clean_splits(
    raw: dict[str, list[Record]], max_len: int = MAX_LEN
) -> tuple[dict[str, list[Example]], dict[str, dict[str, int]]]:
    """Apply the spec's cleaning (parse, length cap, in-split dedupe, train overlap removal).

    `raw` must contain a "train" entry; any other split is cleaned the same way and then has every
    sequence that also occurs in the cleaned training set removed. Returns the cleaned splits and,
    per split, the row count after each step.
    """
    if "train" not in raw:
        raise ValueError("clean_splits needs a 'train' split for the cross-split filter")
    cleaned: dict[str, list[Example]] = {}
    counts: dict[str, dict[str, int]] = {}
    for name, records in raw.items():
        examples = [to_example(r) for r in records]
        kept = [ex for ex in examples if len(ex.seq) <= max_len]
        deduped, conflicts = _dedupe(kept)
        cleaned[name] = deduped
        counts[name] = {
            "parsed": len(examples),
            "dropped_too_long": len(examples) - len(kept),
            "dropped_in_split_duplicates": len(kept) - len(deduped),
            "in_split_duplicates_with_different_structure": conflicts,
        }
    train_seqs = {ex.seq for ex in cleaned["train"]}
    for name, examples in cleaned.items():
        if name == "train":
            overlap_free = examples
        else:
            overlap_free = [ex for ex in examples if ex.seq not in train_seqs]
        cleaned[name] = overlap_free
        counts[name]["dropped_identical_to_train"] = len(examples) - len(overlap_free)
        counts[name]["final"] = len(overlap_free)
        ids = [ex.id for ex in overlap_free]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}: duplicate sequence ids after cleaning")
    return cleaned, counts


def default_data_root(dataset: str = DEFAULT_DATASET) -> Path:
    """Where `prepare` writes a dataset: rna/data for bpRNA (unchanged), rna/data/{dataset} otherwise."""
    check_dataset(dataset)
    return DEFAULT_DATA_ROOT if dataset == "bprna" else DEFAULT_DATA_ROOT / dataset


def results_base(dataset: str = DEFAULT_DATASET, smoke: bool = False) -> Path:
    """Results directory of a dataset: results/pilot (smoke: results/smoke) for bpRNA, as in the pilot;
    results/{dataset} (smoke: results/{dataset}/smoke) otherwise. Run files go to `runs/` inside it."""
    check_dataset(dataset)
    if dataset == "bprna":
        return RNA_ROOT / "results" / ("smoke" if smoke else "pilot")
    base = RNA_ROOT / "results" / dataset
    return base / "smoke" if smoke else base


def check_dataset(dataset: str) -> None:
    """Raise ValueError for an unknown dataset name."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")


def eval_splits(dataset: str = DEFAULT_DATASET) -> tuple[str, ...]:
    """The splits a run is scored on: val, test_id and the dataset's OOD splits."""
    check_dataset(dataset)
    return DATASET_SPLITS[dataset][1:]


def result_dataset(payload: dict) -> str:
    """Dataset of an existing run file: `config.dataset` if present (every non-default training run has it);
    else the non-default dataset whose OOD splits all appear in `results` (a CHANRG vienna file, which keeps the
    pilot's vienna schema); else the default, bpRNA (the pilot's run files carry no dataset key)."""
    config_dataset = payload.get("config", {}).get("dataset")
    if config_dataset:
        return config_dataset
    results = payload.get("results", {})
    for dataset in DATASETS:
        if dataset != DEFAULT_DATASET and all(split in results for split in OOD_SPLITS[dataset]):
            return dataset
    return DEFAULT_DATASET


def check_existing_result(path: Path, dataset: str) -> None:
    """Raise ValueError if the run file at `path` was written for another dataset than `dataset`.

    Called before a run is skipped because its file exists, so that a run pointed at another dataset's
    runs directory fails loudly instead of "succeeding" on the other dataset's file.
    """
    existing = result_dataset(json.loads(Path(path).read_text()))
    if existing != dataset:
        raise ValueError(f"{path} exists but holds a {existing!r} run, not {dataset!r}: wrong runs directory? "
                         f"(pass the {dataset} runs directory, or move the file)")


def family_of(ex: Example) -> str:
    """Rfam family of an example; ValueError if the dataset has no family annotation (bpRNA)."""
    if not ex.meta or not ex.meta.get("family"):
        raise ValueError(f"{ex.id}: no family annotation (only CHANRG has one)")
    return ex.meta["family"]


def allocate_quotas(sizes: np.ndarray, n: int) -> np.ndarray:
    """Per-group sample sizes summing to `n`: one per group, the rest proportional to (size - 1).

    The remainder after flooring goes to the largest fractional parts (ties to the earlier group).
    Requires len(sizes) <= n <= sizes.sum(); no quota exceeds its group size.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    if not len(sizes) <= n <= sizes.sum():
        raise ValueError(f"cannot draw {n} from {len(sizes)} groups holding {sizes.sum()} items")
    weights = sizes - 1
    extra = n - len(sizes)
    if extra == 0 or weights.sum() == 0:
        return np.ones_like(sizes)
    exact = extra * weights / weights.sum()
    quota = np.floor(exact).astype(np.int64)
    leftover = extra - int(quota.sum())
    order = np.argsort(-(exact - quota), kind="stable")
    quota[order[:leftover]] += 1
    return quota + 1


def family_stratified_subsample(examples: list[Example], n: int, seed: int = SUBSAMPLE_SEED) -> list[Example]:
    """`n` examples drawn without replacement, stratified by Rfam family, in their original order.

    Every family keeps at least one sequence (so no test_id family becomes unseen); the remaining n - F
    slots (F families) are shared out in proportion to (family size - 1), so a family's share of the
    subsample stays close to its share of the full set. Within a family the draw is uniform, from
    numpy's default_rng(seed) with families visited in sorted order: the same input, n and seed always give
    the same subsample. n >= len(examples) returns everything.
    """
    if n >= len(examples):
        return list(examples)
    by_family: dict[str, list[int]] = {}
    for k, ex in enumerate(examples):
        by_family.setdefault(family_of(ex), []).append(k)
    families = sorted(by_family)
    quotas = allocate_quotas(np.array([len(by_family[f]) for f in families]), n)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for family, quota in zip(families, quotas):
        chosen.extend(int(k) for k in rng.choice(by_family[family], size=int(quota), replace=False))
    return [examples[k] for k in sorted(chosen)]


def is_bprna_component(seq_id: str) -> bool:
    """True for bpRNA-spot component 0 (TR0/VL0/TS0) rows; False for PDB rows (TR1/VL1/TS1/TS2)."""
    return seq_id.startswith("bpRNA_")


def hf_cache_dir() -> Path:
    """The huggingface_hub cache under $HF_HOME (default rna/cache/hf, as the spec asks)."""
    return Path(os.environ.get("HF_HOME", DEFAULT_HF_HOME)) / "hub"


def download_raw() -> tuple[dict[str, list[Record]], dict[str, dict[str, int]]]:
    """Fetch the pinned parquet files and return raw records per split, PDB rows already removed.

    Also returns, per split, the upstream row count and how many PDB rows were excluded.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    raw: dict[str, list[Record]] = {}
    counts: dict[str, dict[str, int]] = {}
    for name, (repo, revision, filename, bprna_only) in SOURCES.items():
        path = hf_hub_download(
            repo, filename, repo_type="dataset", revision=revision, cache_dir=hf_cache_dir()
        )
        frame = pd.read_parquet(path, columns=["id", "sequence", "secondary_structure"])
        records = [Record(*row) for row in frame.itertuples(index=False)]
        kept = [r for r in records if is_bprna_component(r.id)] if bprna_only else records
        raw[name] = kept
        counts[name] = {"upstream_rows": len(records), "dropped_pdb_rows": len(records) - len(kept)}
    return raw, counts


def chanrg_records(frame) -> dict[str, list[Record]]:
    """Raw CHANRG records per split from a frame holding the parquet columns (rows in frame order).

    Null annotations become None. Raises ValueError on a split label outside CHANRG_SOURCES.
    """
    label_to_split = {label: name for name, (_, label) in CHANRG_SOURCES.items()}
    unknown = set(frame["split"]) - set(label_to_split)
    if unknown:
        raise ValueError(f"unexpected CHANRG split labels {sorted(unknown)}")
    raw: dict[str, list[Record]] = {name: [] for name in CHANRG_SOURCES}
    columns = ["id", "sequence", "secondary_structure", "split", *META_KEYS]
    for row in frame[columns].itertuples(index=False):
        meta = {key: (None if _is_null(value) else str(value)) for key, value in zip(META_KEYS, row[4:])}
        raw[label_to_split[row.split]].append(Record(row.id, row.sequence, row.secondary_structure, meta))
    return raw


def _is_null(value) -> bool:
    """True for None and pandas/numpy missing values."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value) in ("<NA>", "nan")


def download_chanrg_raw() -> tuple[dict[str, list[Record]], dict[str, dict[str, int]]]:
    """Fetch the pinned CHANRG parquet files (gated: needs an accepted HF token, or a warm cache with
    HF_HUB_OFFLINE=1) and return raw records per split plus each split's upstream row count."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    files = sorted({filename for filename, _ in CHANRG_SOURCES.values()})
    frames = [
        pd.read_parquet(hf_hub_download(CHANRG_REPO, filename, repo_type="dataset", revision=CHANRG_REVISION,
                                        cache_dir=hf_cache_dir()))
        for filename in files
    ]
    raw = chanrg_records(pd.concat(frames, ignore_index=True))
    return raw, {name: {"upstream_rows": len(records)} for name, records in raw.items()}


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file and os.replace so readers never see a partial file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_split(examples: list[Example], path: Path) -> None:
    """Store one split as JSON lines: id, seq and pairs (list of [i, j]), then the META_KEYS annotations
    of examples that have them (CHANRG; bpRNA lines have only the first three keys)."""
    lines = []
    for ex in examples:
        row = {"id": ex.id, "seq": ex.seq, "pairs": ex.pairs.tolist()}
        if ex.meta is not None:
            row.update({key: ex.meta.get(key) for key in META_KEYS})
        lines.append(json.dumps(row))
    _atomic_write_text(path, "\n".join(lines) + "\n")


def load_split(name: SplitName, root: Path = DEFAULT_DATA_ROOT) -> list[Example]:
    """Load a cleaned split written by `prepare` (file order is the deterministic split order).

    `name` is any split of any dataset (ALL_SPLITS); `root` decides the dataset (see default_data_root).
    """
    if name not in ALL_SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {ALL_SPLITS}")
    path = Path(root) / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m rnaft.data --prepare` first")
    examples = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            pairs = np.asarray(row["pairs"], dtype=np.int32).reshape(-1, 2)
            meta = {key: row[key] for key in META_KEYS if key in row} or None
            examples.append(Example(id=row["id"], seq=row["seq"], pairs=pairs, meta=meta))
    return examples


def has_pseudoknot(pairs: np.ndarray) -> bool:
    """True if any two pairs cross (i < k < j < l), i.e. the structure is not nested."""
    i, j = pairs[:, 0][:, None], pairs[:, 1][:, None]
    k, l = pairs[:, 0][None, :], pairs[:, 1][None, :]
    return bool(np.any((i < k) & (k < j) & (j < l)))


def split_stats(examples: list[Example]) -> dict[str, float]:
    """Summary numbers for the data report: size, length quantiles, pair density, pseudoknots."""
    lengths = np.array([len(ex.seq) for ex in examples])
    n_pairs = np.array([len(ex.pairs) for ex in examples])
    q = np.quantile(lengths, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    short = sum(int(np.sum(ex.pairs[:, 1] - ex.pairs[:, 0] < 4)) for ex in examples)
    return {
        "n": len(examples),
        "len_min": float(q[0]),
        "len_p05": float(q[1]),
        "len_p25": float(q[2]),
        "len_median": float(q[3]),
        "len_p75": float(q[4]),
        "len_p95": float(q[5]),
        "len_max": float(q[6]),
        "mean_pairs_per_nt": float(np.mean(n_pairs / lengths)),
        "paired_nt_fraction": float(2 * n_pairs.sum() / lengths.sum()),
        "no_pair_fraction": float(np.mean(n_pairs == 0)),
        "pseudoknot_fraction": float(np.mean([has_pseudoknot(ex.pairs) for ex in examples])),
        "pairs_with_span_lt4": short,
        "n_fraction": float(sum(ex.seq.count("N") for ex in examples) / lengths.sum()),
    }


def annotation_overlap(cleaned: dict[str, list[Example]]) -> dict[str, dict[str, dict[str, float]]]:
    """For every eval split and annotation in META_KEYS: how much of it also occurs in train.

    Per split and key: `distinct` labels (nulls excluded), `shared_with_train` labels, `rows` with a
    non-null label, `rows_label_in_train` and `rows_label_in_train_fraction` (of all rows), `rows_null`.
    """
    train_labels = {key: {ex.meta.get(key) for ex in cleaned["train"]} - {None} for key in META_KEYS}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, examples in cleaned.items():
        if name == "train":
            continue
        out[name] = {}
        for key in META_KEYS:
            labels = [ex.meta.get(key) for ex in examples]
            distinct = set(labels) - {None}
            in_train = sum(label in train_labels[key] for label in labels if label is not None)
            out[name][key] = {
                "distinct": len(distinct),
                "shared_with_train": len(distinct & train_labels[key]),
                "rows": len(labels) - labels.count(None),
                "rows_null": labels.count(None),
                "rows_label_in_train": in_train,
                "rows_label_in_train_fraction": in_train / len(labels) if labels else 0.0,
            }
    return out


def length_cap_effect(raw: dict[str, list[Record]], max_len: int = MAX_LEN) -> dict[str, dict[str, float]]:
    """What the length cap removes from each raw split: rows, fraction of rows, and families.

    `families_lost` counts families with every sequence above the cap (they vanish from the split);
    `max_family_fraction_removed` is the largest per-family fraction removed among the other families.
    """
    out = {}
    for name, records in raw.items():
        by_family: dict[str, list[bool]] = {}
        for r in records:
            by_family.setdefault((r.meta or {}).get("family"), []).append(len(r.sequence) > max_len)
        removed = [sum(flags) for flags in by_family.values()]
        sizes = [len(flags) for flags in by_family.values()]
        too_long = sum(removed)
        partial = [k / n for k, n in zip(removed, sizes) if k < n]
        out[name] = {
            "rows": len(records),
            "removed": too_long,
            "removed_fraction": too_long / len(records) if records else 0.0,
            "families": len(by_family),
            "families_lost": sum(k == n for k, n in zip(removed, sizes)),
            "families_touched": sum(k > 0 for k in removed),
            "max_family_fraction_removed": max(partial, default=0.0),
        }
    return out


def prepare_chanrg(root: Path | None = None) -> dict:
    """Clean CHANRG with the pilot's rules and write every split plus `prepare_stats.json` under `root`
    (default rna/data/chanrg). The stats add, beyond the bpRNA ones, the length-cap effect per raw split
    and the family / clan / architecture / super-family overlap of every cleaned eval split with train."""
    root = Path(root) if root is not None else default_data_root("chanrg")
    root.mkdir(parents=True, exist_ok=True)
    raw, source_counts = download_chanrg_raw()
    cleaned, clean_counts = clean_splits(raw)
    splits = DATASET_SPLITS["chanrg"]
    for name in splits:
        write_split(cleaned[name], root / f"{name}.jsonl")
    stats = {
        "dataset": "chanrg",
        "source": {"repo": CHANRG_REPO, "revision": CHANRG_REVISION,
                   "splits": {name: {"file": f, "label": label} for name, (f, label) in CHANRG_SOURCES.items()}},
        "max_len": MAX_LEN,
        "counts": {name: {**source_counts[name], **clean_counts[name]} for name in splits},
        "length_cap": length_cap_effect(raw),
        "summary": {name: {**split_stats(cleaned[name]),
                           "families": len({ex.meta["family"] for ex in cleaned[name]})} for name in splits},
        "overlap_with_train": annotation_overlap(cleaned),
    }
    _atomic_write_text(root / "prepare_stats.json", json.dumps(stats, indent=2) + "\n")
    return stats


def prepare(root: Path = DEFAULT_DATA_ROOT) -> dict:
    """Download, clean and write every split under `root`; also write and return `prepare_stats.json`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    raw, source_counts = download_raw()
    cleaned, clean_counts = clean_splits(raw)
    for name in SPLITS:
        write_split(cleaned[name], root / f"{name}.jsonl")
    stats = {
        "sources": {
            name: {"repo": repo, "revision": rev, "file": filename}
            for name, (repo, rev, filename, _) in SOURCES.items()
        },
        "max_len": MAX_LEN,
        "counts": {name: {**source_counts[name], **clean_counts[name]} for name in SPLITS},
        "summary": {name: split_stats(cleaned[name]) for name in SPLITS},
    }
    _atomic_write_text(root / "prepare_stats.json", json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--prepare", action="store_true", help="download, clean and write splits")
    parser.add_argument("--dataset", choices=DATASETS, default=DEFAULT_DATASET)
    parser.add_argument("--root", type=Path, help="output directory (default rna/data, or rna/data/chanrg)")
    args = parser.parse_args(argv)
    if not args.prepare:
        parser.error("nothing to do; pass --prepare")
    root = args.root or default_data_root(args.dataset)
    stats = prepare(root) if args.dataset == "bprna" else prepare_chanrg(root)
    print(json.dumps(stats["counts"], indent=2))
    print(json.dumps(stats["summary"], indent=2))
    if "length_cap" in stats:
        print(json.dumps(stats["length_cap"], indent=2))
        print(json.dumps(stats["overlap_with_train"], indent=2))
    names = DATASET_SPLITS[args.dataset]
    print(f"wrote {', '.join(f'{name}.jsonl' for name in names)} and prepare_stats.json to {root}")


if __name__ == "__main__":
    main()
