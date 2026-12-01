"""E5: pretraining exposure of the test sets (README section 6, E5; docs/exposure.md).

NOTES (2026-11-21, E5 postponed mid-build; nothing here has been run on the full corpora):
    done     corpus pinning (below); sequence-level pipeline (exact/containment anchor scan, MMseqs2 best hits per
             corpus, tiers), family-level counts, per-sequence / summary / family tables, the stratified analysis
             (`analyze`), tests (tests/test_exposure.py, incl. a real MMseqs2 18-8cc5c test when RNAFT_MMSEQS is
             set). Benchmarked on worker_a (12 threads, --split-memory-limit 12G, MMseqs2 peak RSS ~11.3 GB): 2M
             RNAcentral-22 records (1.67 Gnt) took 111 s exact scan + 104 s MMseqs2; the anchor scan found 1,488
             contained test sequences and MMseqs2 1,487 of them (300k Rfam records: 5,709 vs 5,704).
    not done the full `build` run (estimated 1-2 h on worker_a at 12 threads for ~30 Gnt; RNAcentral 21 must be downloaded
             again, its partial download was deleted); `analyze` on the bpRNA pilot and on CHANRG; the README rows
             (E5 status, C6 / non-claim, lit-review change 1, sections 8, 9 and 11) and docs/exposure.md; the full
             test suite in a sandbox. The section-9 pre-registration paragraph (primary threshold, secondary
             descriptive interaction, no Holm) must be added to the README before `analyze` is run.
    on worker_a   /workers/worker_a/rna-e5/downloads keeps rnacentral22_active.fasta.gz (7,281,938,321 bytes = the FTP
             Content-Length; md5 2ca91d7b1bb5e7218ba2dd16603eb6ca computed locally: RNAcentral publishes no file
             checksum, its md5/ directory holds per-sequence md5s), both releases' rfam_annotations.tsv.gz and Rfam
             14.9 Rfam.fa.gz / Rfam.full_region.gz; MMseqs2 18-8cc5c in bin/ (GitHub asset sha256 verified).
    update   2026-11-21: `build` ran on worker_g with this code at 7ab39fb (41 min, 28 threads; tables on worker_a
             results/exposure/, README "E5 findings"). `analyze` still not run (pre-registration pending).
    added    2026-11-21 (branch feat/rna-unexposed-screen), for the search for an unexposed test set:
             `subset`   set 2: per test split, the ids of the sequences with tier none against ERNIE-RNA's corpus,
                        RiNALMo's, both, and those unexposed (primary definition) in both; counts with Rfam families.
                        Run on the real table (worker_g, from worker_a's exposure_sequences.csv, md5 5735f971...).
             `build --extra NAME=PATH.jsonl [--only-extra]`  new test sets (rnaft.data.write_split JSONL, families
                        from the rows or a sidecar meta.csv) searched in the same corpus pass, as dataset NAME, split
                        `test`, appended after the standard rows (the standard tables stay byte-identical; tested).
                        A work directory is stamped with its queries' sha256 and refused for other queries (the
                        original build's work dir has no stamp: give a new --out / --work). Not run on the corpus.
             `trainoverlap`  every query row (standard and/or extra) against the fine-tuning sets (bpRNA TR0, VL0;
                        CHANRG Train, its 30k family-stratified subsample, Validation) with the same tiers; run on
                        the standard test splits.
             Note: query sequences without a 16-mer free of N take a slow brute-force path in the exact scan (none
             in the standard splits); keep very short extra sequences few.

Question. The "unseen-family" test sets are unseen at adaptation, but their sequences or families may have been in
the models' pretraining corpora (lit/scope.md threat 9; lit/scoping_review.md gap G4). This module measures how much
of each test set the corpora already held, and whether the frozen-vs-fine-tuned contrast differs between exposed
and unexposed test sequences.

Corpora (pinned from the papers; quotes and URLs in docs/exposure.md):
    ernierna  RNAcentral release 21 (Oct 2022), `rnacentral_active.fasta.gz`, sequences <= ERNIE_MAX_LEN nt
              (Yin et al. 2025, Methods: "RNAcentral database (release 21)", CD-HIT-EST at 100%, "filtered out
              sequences longer than 1024"). 100% dedup does not change what a sequence is exposed to.
    rinalmo   RNAcentral release 22 (Feb 2023) + Rfam 14.9 `Rfam.fa`, RINALMO_MIN_LEN..RINALMO_MAX_LEN nt (Penić et
              al. 2025: "RNAcentral, nt, Rfam and Ensembl", lengths 16-8192, "seqkit rmdup", "mmseqs easy-linclust
              --min-seq-id 0.7 -c 0.8"). The paper names Ensembl release 109 (Feb 2023) and the Rfam CURRENT
              `fasta_files/Rfam.fa` but no RNAcentral or Rfam release; the releases current while Ensembl 109 was
              current are RNAcentral 22.0 and Rfam 14.9 (inferred). nt and Ensembl are not searched, so every
              RiNALMo number is a lower bound; and RiNALMo samples one sequence per cluster per epoch, so a corpus
              hit means the corpus held the sequence, not that the model saw that exact sequence in every epoch.

Corpus records of both releases are streamed once: RNAcentral 22 (every record; ernierna as well when its URS is in
release 21 and it is short enough), then the release-21 records whose URS is not in release 22 (ernierna only),
then the Rfam 14.9 records whose sequence is not already in release 22 (rinalmo only). A URS identifies one
sequence, so membership by URS is membership by sequence.

Sequence-level exposure, per unique test sequence and corpus (sequences normalised: uppercase, U -> T for the
search, every non-ACGU symbol -> N):
    exact       identical to a corpus sequence over its full length
    contained   an exact substring of a corpus sequence (exact implies contained). Both from an exact k-mer anchor
                scan (ANCHOR_K-mer anchors, every candidate verified by string comparison), independent of MMseqs2
    best hit    MMseqs2 nucleotide search (`--search-type 3 --strand 1`), test sequences as queries against the
                corpus in chunks; per test sequence the highest identity (`fident`) among hits that cover at least
                COVERAGE of the test sequence, with that coverage; and the best hit by bit score regardless of
                coverage (identity, coverage). MMseqs2's nucleotide prefilter needs exact shared k-mers, so remote
                homologs (below ~70-80% identity) and very short sequences can be missed; the tiers stop at 80%.
Tiers (fixed 2026-11-21, before any model score was stratified; README section 9):
    exact_or_contained  exact or contained
    id95_cov80          best identity >= 0.95 with >= 80% coverage of the test sequence
    id80_cov80          best identity >= 0.80 with >= 80% coverage
    none                otherwise
Primary exposure definition: exact_or_contained or id95_cov80 ("exposed"); everything else "unexposed".

Family-level exposure: RNAcentral's Rfam annotations of that release (`rfam/rfam_annotations.tsv.gz`) give the
number of corpus sequences (distinct URS, after the corpus length filter) per Rfam family; for rinalmo the Rfam 14.9
full regions (`Rfam.full_region.gz`) are counted too. CHANRG sequences carry their Rfam 15.0 family; bpRNA has no
family labels (the Rfam family of the best corpus hit is reported per sequence as `best_hit_rfam`, a proxy only).

Stratified analysis (`analyze`): for each split, model and arm at the val-selected LR (the report's rule, with the
pre-registered diverged-run rule of rnaft.divergence applied), the seed-mean F1 on exposed and on unexposed test
sequences (and per tier, descriptive), the contrasts frozen_last - full and lp_ft - full within each stratum, and
the interaction (exposed minus unexposed contrast), with a bootstrap of the seed-averaged per-sequence F1:
family-cluster on CHANRG (report.cluster_bootstrap_means), sequences on bpRNA (report.bootstrap_means). Secondary
and descriptive by pre-registration (no Holm). Stratum means inside one resample are ratios of means
(mean(v * in_stratum) / mean(in_stratum)), so one joint resample serves both strata; resamples without a sequence
of a stratum are dropped (`n_boot_valid`). Models without pretraining (onehot, ViennaRNA) and random_init are
stratified too, by both corpora: they are controls for how much harder or easier the exposed sequences are.

CLI:
    python -m rnaft.exposure build --out results/exposure --downloads DIR --mmseqs PATH [--threads 12]
        [--extra NAME=PATH.jsonl ...] [--only-extra (with a separate --out)]
    python -m rnaft.exposure subset [--table results/exposure/exposure_sequences.csv] [--out <table dir>/subsets]
    python -m rnaft.exposure trainoverlap --mmseqs PATH [--out results/exposure/train_overlap]
        [--extra NAME=PATH.jsonl ...] [--only-extra] [--chanrg-subsample 30000] [--threads 8]
    python -m rnaft.exposure analyze --runs-dir results/pilot/runs --table results/exposure/exposure_sequences.csv
        [--train-subsample N] [--data-root DIR] [--out results/exposure/analysis_<dataset>]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from rnaft.data import OOD_SPLITS, RNA_ROOT, default_data_root, load_split

# ---- fixed definitions (pre-registered 2026-11-21) -----------------------------------------------------------------
TIERS = ("exact_or_contained", "id95_cov80", "id80_cov80", "none")
EXPOSED_TIERS = ("exact_or_contained", "id95_cov80")  # primary exposure definition
COVERAGE = 0.80
ID_HIGH, ID_LOW = 0.95, 0.80

CORPORA = ("ernierna", "rinalmo")
CORPUS_BIT = {corpus: 1 << c for c, corpus in enumerate(CORPORA)}  # column c of Exposure = flag bit 1 << c
MODEL_CORPUS = {"ernierna": "ernierna", "rinalmo-mega": "rinalmo", "rinalmo-micro": "rinalmo", "rnafm": "rnafm",
                "structrfm": "structrfm", "rnaernie": "rnaernie"}
NO_PRETRAINING_MODEL = "none"  # onehot and vienna: stratified by every built corpus
# RNA-FM's corpus (Chen et al. 2022, arXiv 2204.00300, Methods): "collected from RNAcentral", about 27 million sequences
# from 47 member databases, identical sequences removed with cd-hit-est at 100% -> 23.7 million ("RNAcentral100"); no
# length filter on the corpus (inputs capped at 1,024 in training). The release is not stated (the paper cites the
# RNAcentral 2021 NAR paper; the preprint is from April 2022), so it is UNPINNED and not built: `build` knows only
# CORPORA. Until it is pinned and built, `analyze` refuses RNA-FM runs (see `--exclude-models`).
UNBUILT_CORPORA = {"rnafm": "RNAcentral, release not stated by the paper (unpinned), cd-hit-est 100%, no length "
                            "filter; not built",
                   # structRFM's exact corpus is published (Zenodo 10.5281/zenodo.16754363); rnaft.exposure_structrfm
                   "structrfm": "structRFM's published corpus CSV (RNAcentral, <= 512 nt); build it with "
                                "rnaft.exposure_structrfm",
                   # RNAErnie (Wang et al. 2024): "a subset of RNAcentral", about 23 million sequences shorter than
                   # 512 nt; the release is not stated (docs/rnaernie_note.md), so its column is inferred
                   "rnaernie": "a subset of RNAcentral, ~23M sequences < 512 nt, release not stated by the authors "
                               "(inferred, not exact); build it with rnaft.exposure_rnaernie, whose --primary gives "
                               "the `rnaernie` column"}
ERNIE_MAX_LEN = 1024
RINALMO_MIN_LEN, RINALMO_MAX_LEN = 16, 8192
CORPUS_DESCRIPTION = {
    "ernierna": "RNAcentral 21.0 active, length <= 1024",
    "rinalmo": "RNAcentral 22.0 active + Rfam 14.9 Rfam.fa, length 16-8192 (nt, Ensembl not searched: lower bound)",
}

ANCHOR_K = 16  # exact-scan anchor length; every test sequence is >= 22 nt
SCAN_BLOCK = 50_000_000  # residues per numpy block in the exact scan
CHUNK_RESIDUES = 2_500_000_000  # corpus residues per MMseqs2 target chunk
MMSEQS_MAX_SEQS = 300

# (dataset, split, display name); bpRNA from the pilot data root, CHANRG from data/chanrg
TEST_SPLITS = (
    ("bprna", "test_id", "TS0"),
    ("bprna", "test_ood", "bpRNA-new"),
    ("chanrg", "test_id", "CHANRG Test"),
    ("chanrg", "test_genA", "GenA"),
    ("chanrg", "test_genC", "GenC"),
    ("chanrg", "test_genF", "GenF"),
)
SPLIT_NAME = {(d, s): name for d, s, name in TEST_SPLITS}

SEQUENCE_COLUMNS = ["dataset", "split", "split_name", "id", "family", "length", "corpus", "exact", "contained",
                    "exact_or_contained_hit", "best_identity", "best_coverage", "best_hit", "best_hit_rfam",
                    "best_any_identity", "best_any_coverage", "tier", "exposed"]

_DNA = str.maketrans({c: "N" for c in "BDEFHIJKLMNOPQRSVWXYZ*-."} | {"U": "T"})
_CODE = np.full(256, 4, dtype=np.uint8)
for _k, _c in enumerate(b"ACGT"):
    _CODE[_c] = _k


def to_dna(seq: str) -> str:
    """Uppercase, U -> T, every symbol other than A, C, G, T -> N (the search alphabet)."""
    seq = seq.upper().translate(_DNA)
    return seq if set(seq) <= set("ACGTN") else "".join(c if c in "ACGTN" else "N" for c in seq)


def tier_of(exact_or_contained: bool, identity: float, coverage: float) -> str:
    """The exposure tier of one test sequence against one corpus (TIERS order; identity/coverage of the best hit
    with coverage >= COVERAGE, NaN when there is none)."""
    if exact_or_contained:
        return "exact_or_contained"
    if np.isfinite(identity) and coverage >= COVERAGE:
        if identity >= ID_HIGH:
            return "id95_cov80"
        if identity >= ID_LOW:
            return "id80_cov80"
    return "none"


def urs_int(urs: str) -> int:
    """RNAcentral URS id -> integer (URS0000000001 -> 1); species-specific suffixes (_9606) are dropped."""
    return int(urs.split("_")[0][3:], 16)


# ---- test sequences ----------------------------------------------------------------------------------------------

def load_test_rows(bprna_root: Path, chanrg_root: Path) -> list[dict]:
    """One row per test sequence of TEST_SPLITS: dataset, split, id, family, seq (search alphabet)."""
    rows = []
    for dataset, split, _ in TEST_SPLITS:
        root = bprna_root if dataset == "bprna" else chanrg_root
        for ex in load_split(split, root):
            family = (ex.meta or {}).get("family") or ""
            rows.append({"dataset": dataset, "split": split, "id": ex.id, "family": family, "seq": to_dna(ex.seq)})
    return rows


EXTRA_SPLIT = "test"  # the split of every extra query set (`build --extra NAME=PATH`); its dataset is NAME
_EXTRA_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
FAMILY_KEYS = ("family", "rfam", "rfam_family")  # family field of an extra set's row or of its sidecar meta.csv


def parse_extra(spec: str) -> tuple[str, Path]:
    """`NAME=PATH.jsonl` -> (NAME, PATH). NAME becomes the `dataset` of the set's rows and may not be a standard
    dataset or training-reference name."""
    name, sep, path = spec.partition("=")
    if not sep or not path or not _EXTRA_NAME.match(name):
        raise argparse.ArgumentTypeError(f"--extra expects NAME=PATH.jsonl, NAME of [A-Za-z0-9_.-], got {spec!r}")
    if name in {d for d, _, _ in TEST_SPLITS} | set(TRAIN_REFERENCES):
        raise argparse.ArgumentTypeError(f"--extra name {name!r} is reserved")
    return name, Path(path)


def extras_dict(specs: list[tuple[str, Path]] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for name, path in specs or []:
        if name in out:
            raise SystemExit(f"--extra {name} given twice")
        out[name] = path
    return out


def _sidecar_families(path: Path) -> dict[str, str]:
    """id -> family from a sidecar `<stem>.meta.csv`, else `meta.csv`, next to the JSONL (when it has an `id` column
    and one of FAMILY_KEYS)."""
    for meta in (path.with_name(path.stem + ".meta.csv"), path.with_name("meta.csv")):
        if not meta.exists():
            continue
        with meta.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            key = next((k for k in FAMILY_KEYS if k in fields), None)
            if "id" not in fields or key is None:
                return {}
            return {r["id"]: (r[key] or "").strip() for r in reader}
    return {}


def load_extra_rows(name: str, path: Path) -> list[dict]:
    """Rows of one extra query set in the `rnaft.data.write_split` JSONL format (id, seq, pairs; a family field if
    any, else the sidecar meta.csv's): dataset = NAME, split = EXTRA_SPLIT, file order. Ids must be unique."""
    path = Path(path)
    families = _sidecar_families(path)
    rows, seen = [], set()
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "id" not in rec or "seq" not in rec:
                raise ValueError(f"{path}:{line_no}: every row needs `id` and `seq`")
            seq_id = str(rec["id"])
            if seq_id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {seq_id!r}")
            seen.add(seq_id)
            seq = to_dna(str(rec["seq"]))
            if not seq:
                raise ValueError(f"{path}:{line_no}: empty sequence")
            family = next((rec[k] for k in FAMILY_KEYS if rec.get(k)), None) or families.get(seq_id, "")
            rows.append({"dataset": name, "split": EXTRA_SPLIT, "id": seq_id, "family": str(family), "seq": seq})
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def query_rows(bprna_root: Path | None, chanrg_root: Path | None, extras: dict[str, Path] | None = None,
               standard: bool = True) -> list[dict]:
    """The standard test rows (TEST_SPLITS order; none when `standard` is False), then every extra set's rows in the
    order given. Extras come last, so adding them leaves the standard rows and tables unchanged."""
    rows = load_test_rows(bprna_root, chanrg_root) if standard else []
    for name, path in (extras or {}).items():
        rows += load_extra_rows(name, path)
    return rows


def split_name(dataset: str, split: str) -> str:
    """Display name of a split (an extra set's is its NAME)."""
    return SPLIT_NAME.get((dataset, split), dataset)


def split_keys(rows: list[dict]) -> list[tuple[str, str]]:
    """(dataset, split) of the rows: the TEST_SPLITS present, in that order, then the others by first appearance."""
    present = dict.fromkeys((r["dataset"], r["split"]) for r in rows)
    return [(d, s) for d, s, _ in TEST_SPLITS if (d, s) in present] + [k for k in present if k not in SPLIT_NAME]


def queries_fingerprint(uniq: list[str]) -> str:
    """sha256 of the distinct query sequences (a work directory's cached results index exactly these)."""
    digest = hashlib.sha256()
    for seq in uniq:
        digest.update(seq.encode() + b"\n")
    return digest.hexdigest()


def check_work_queries(work: Path, uniq: list[str]) -> None:
    """Stamp `work` with the queries' fingerprint, or refuse a work directory made for other queries: its cached
    chunks and query DB index other sequences (e.g. a build without --extra resumed with it)."""
    stamp = work / "queries.sha256"
    fp = queries_fingerprint(uniq)
    if stamp.exists():
        if stamp.read_text().strip() != fp:
            raise SystemExit(f"{work} holds results for other query sequences (queries.sha256 differs); use another "
                             "--work (or --out)")
        return
    cached = [p for p in (work / "chunks", work / "testsdb.dbtype") if p.exists()]
    if any(p.is_file() or any(p.iterdir()) for p in cached):
        raise SystemExit(f"{work} has cached results but no queries.sha256 stamp; use another --work (or --out)")
    work.mkdir(parents=True, exist_ok=True)
    stamp.write_text(fp + "\n")


def unique_sequences(rows: list[dict]) -> tuple[list[str], np.ndarray]:
    """The distinct test sequences (sorted) and each row's index into them."""
    uniq = sorted({row["seq"] for row in rows})
    index = {seq: k for k, seq in enumerate(uniq)}
    return uniq, np.array([index[row["seq"]] for row in rows], dtype=np.int64)


# ---- exact / containment scan ------------------------------------------------------------------------------------

def kmer_codes(codes: np.ndarray, k: int = ANCHOR_K) -> tuple[np.ndarray, np.ndarray]:
    """2-bit k-mer code of every window of `codes` (uint8, 0-3 = ACGT, 4 = anything else) and whether the window is
    free of non-ACGT symbols. Windows start at 0 .. len - k."""
    n = len(codes) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=bool)
    bad = np.concatenate([[0], np.cumsum(codes >= 4, dtype=np.int64)])
    valid = (bad[k:] - bad[:n]) == 0
    c = np.minimum(codes, 3).astype(np.uint64)
    out = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        out = (out << np.uint64(2)) | c[j:j + n]
    return out, valid


class AnchorIndex:
    """Exact containment of many short test sequences in a stream of corpus sequences.

    Each test sequence gets one anchor: its first ANCHOR_K-mer without N (offset `off`). A corpus window equal to an
    anchor is a candidate; it is a hit when the test sequence matches the corpus text starting `off` bases earlier.
    Test sequences without an N-free anchor are checked by plain substring search.
    """

    def __init__(self, seqs: list[str], k: int = ANCHOR_K):
        self.k, self.seqs = k, seqs
        self.encoded = [s.encode() for s in seqs]
        by_code: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.no_anchor: list[int] = []
        for t, seq in enumerate(seqs):
            codes = _CODE[np.frombuffer(seq.encode(), dtype=np.uint8)]
            kc, valid = kmer_codes(codes, k)
            pos = np.flatnonzero(valid)
            if len(pos) == 0:
                self.no_anchor.append(t)
                continue
            by_code[int(kc[pos[0]])].append((t, int(pos[0])))
        self.codes = np.array(sorted(by_code), dtype=np.uint64)
        self.by_code = dict(by_code)

    def scan(self, records: list[str]) -> list[tuple[int, int, bool]]:
        """(test index, record index, exact) for every test sequence contained in a record (each pair once)."""
        if not records:
            return []
        buf = b"\n".join(r.encode() for r in records)
        lengths = np.array([len(r) for r in records], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths + 1)[:-1]])
        found: set[tuple[int, int]] = set()
        k = self.k
        arr = np.frombuffer(buf, dtype=np.uint8)
        for b0 in range(0, len(arr), SCAN_BLOCK):
            block = _CODE[arr[b0:b0 + SCAN_BLOCK + k - 1]]
            kc, valid = kmer_codes(block, k)
            if len(self.codes) == 0 or len(kc) == 0:
                continue
            idx = np.searchsorted(self.codes, kc)
            idx[idx >= len(self.codes)] = 0
            hit = np.flatnonzero(valid & (self.codes[idx] == kc))
            recs = np.searchsorted(starts, b0 + hit, side="right") - 1
            for p, rec, code in zip(hit.tolist(), recs.tolist(), kc[hit].tolist()):
                pos = b0 + p
                for t, off in self.by_code[code]:
                    s = pos - off
                    if s < starts[rec]:
                        continue
                    pat = self.encoded[t]
                    if buf[s:s + len(pat)] == pat:
                        found.add((t, rec))
        for t in self.no_anchor:  # rare: brute force
            pat = self.seqs[t]
            for rec, r in enumerate(records):
                if pat in r:
                    found.add((t, rec))
        return [(t, rec, len(self.seqs[t]) == len(records[rec])) for t, rec in sorted(found)]


# ---- per-corpus best hits ----------------------------------------------------------------------------------------

class Exposure:
    """Per unique test sequence x corpus: exact / contained (with one corpus id), the best hit with coverage >=
    COVERAGE (identity, coverage, corpus id), and the best hit by bit score (identity, coverage)."""

    def __init__(self, n_tests: int, n_columns: int = len(CORPORA)):
        if n_columns > 8:
            raise ValueError("at most 8 columns (corpus flags are uint8 bit masks, column c = bit 1 << c)")
        shape = (n_tests, n_columns)
        self.exact = np.zeros(shape, dtype=bool)
        self.contained = np.zeros(shape, dtype=bool)
        self.contained_id = np.full(shape, "", dtype=object)
        self.ident = np.full(shape, np.nan)
        self.cov = np.full(shape, np.nan)
        self.hit_id = np.full(shape, "", dtype=object)
        self.any_bits = np.full(shape, -np.inf)
        self.any_ident = np.full(shape, np.nan)
        self.any_cov = np.full(shape, np.nan)

    def add_scan(self, scan_hits: list[tuple[int, int, bool]], flags: np.ndarray, ids: list[str]) -> None:
        for t, rec, exact in scan_hits:
            for c in range(self.exact.shape[1]):
                if flags[rec] & (1 << c):
                    if not self.contained[t, c] or (exact and not self.exact[t, c]):
                        self.contained_id[t, c] = ids[rec]
                    self.contained[t, c] = True
                    self.exact[t, c] |= exact

    def add_alignments(self, q: np.ndarray, target: np.ndarray, fident: np.ndarray, qcov: np.ndarray,
                       bits: np.ndarray, flags: np.ndarray, ids: list[str]) -> None:
        """Alignment rows (query = test index, target = record index in the chunk)."""
        for c in range(self.exact.shape[1]):
            keep = (flags[target] & (1 << c)) > 0
            if not keep.any():
                continue
            qq, tt, ff, cc, bb = q[keep], target[keep], fident[keep], qcov[keep], bits[keep]
            # best by bit score, any coverage
            order = np.lexsort((-bb, qq))
            first = np.ones(len(order), dtype=bool)
            first[1:] = qq[order][1:] != qq[order][:-1]
            for i in order[first]:
                if bb[i] > self.any_bits[qq[i], c]:
                    self.any_bits[qq[i], c] = bb[i]
                    self.any_ident[qq[i], c], self.any_cov[qq[i], c] = ff[i], cc[i]
            # best identity among hits covering >= COVERAGE of the test sequence (ties: higher coverage)
            cov_ok = cc >= COVERAGE
            if not cov_ok.any():
                continue
            qq, tt, ff, cc = qq[cov_ok], tt[cov_ok], ff[cov_ok], cc[cov_ok]
            order = np.lexsort((-cc, -ff, qq))
            first = np.ones(len(order), dtype=bool)
            first[1:] = qq[order][1:] != qq[order][:-1]
            for i in order[first]:
                cur_i, cur_c = self.ident[qq[i], c], self.cov[qq[i], c]
                if not np.isfinite(cur_i) or (ff[i], cc[i]) > (cur_i, cur_c):
                    self.ident[qq[i], c], self.cov[qq[i], c] = ff[i], cc[i]
                    self.hit_id[qq[i], c] = ids[tt[i]]

    def merge(self, other: "Exposure") -> None:
        newly = other.contained & ~self.contained
        upgrade = other.exact & ~self.exact
        self.contained_id = np.where(newly | upgrade, other.contained_id, self.contained_id)
        self.contained |= other.contained
        self.exact |= other.exact
        better = np.isfinite(other.ident) & (~np.isfinite(self.ident) | (other.ident > self.ident) |
                                             ((other.ident == self.ident) & (other.cov > self.cov)))
        self.ident = np.where(better, other.ident, self.ident)
        self.cov = np.where(better, other.cov, self.cov)
        self.hit_id = np.where(better, other.hit_id, self.hit_id)
        better_any = other.any_bits > self.any_bits
        for name in ("any_bits", "any_ident", "any_cov"):
            setattr(self, name, np.where(better_any, getattr(other, name), getattr(self, name)))

    def tiers(self) -> np.ndarray:
        out = np.empty(self.exact.shape, dtype=object)
        for t in range(out.shape[0]):
            for c in range(out.shape[1]):
                out[t, c] = tier_of(bool(self.contained[t, c]), self.ident[t, c], self.cov[t, c])
        return out

    def save(self, path: Path) -> None:
        """npz without pickled objects (string arrays are stored as fixed-width unicode)."""
        np.savez(path, **{k: (v.astype(str) if v.dtype == object else v) for k, v in vars(self).items()})

    @classmethod
    def load(cls, path: Path) -> "Exposure":
        data = np.load(path)
        out = cls(*data["exact"].shape)
        for k, v in vars(out).items():
            setattr(out, k, data[k].astype(object) if v.dtype == object else data[k])
        return out


# ---- corpus streaming --------------------------------------------------------------------------------------------

def open_text(path: Path):
    """Text lines of a (gzipped) file; pigz when available."""
    path = Path(path)
    if path.suffix != ".gz":
        return path.open()
    tool = "pigz" if shutil.which("pigz") else "gzip" if shutil.which("gzip") else None
    if tool:  # decompress in a separate process
        return _process_lines([tool, "-dc", str(path)])
    return gzip.open(path, "rt")


def _process_lines(cmd: list[str]):
    """Lines of a decompressor's stdout; raises if it exits non-zero (a truncated or corrupt download)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    yield from proc.stdout
    if proc.wait() != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited with {proc.returncode}")


def iter_fasta(path: Path):
    """(first header word, sequence) of every record."""
    name, parts = None, []
    for line in open_text(path):
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(parts)
            name, parts = line[1:].split(None, 1)[0], []
        else:
            parts.append(line.strip())
    if name is not None:
        yield name, "".join(parts)


def fasta_urs_ids(path: Path) -> np.ndarray:
    """Sorted integer URS ids of every record of an RNAcentral FASTA (headers only)."""
    cat = "pigz -dc" if shutil.which("pigz") else "gzip -dc"
    proc = subprocess.run(f"{cat} {shlex.quote(str(path))} | grep '^>' | cut -c5-14", shell=True, check=True,
                          capture_output=True)
    ids = np.array([int(x, 16) for x in proc.stdout.split()], dtype=np.int64)
    return np.unique(ids)


def seq_hash(seq: str) -> int:
    return int.from_bytes(hashlib.blake2b(seq.encode(), digest_size=8).digest(), "little", signed=True)


def in_sorted(values: np.ndarray, sorted_arr: np.ndarray) -> np.ndarray:
    if len(sorted_arr) == 0:
        return np.zeros(len(values), dtype=bool)
    idx = np.searchsorted(sorted_arr, values)
    idx[idx >= len(sorted_arr)] = 0
    return sorted_arr[idx] == values


def ernie_ok(lengths: np.ndarray) -> np.ndarray:
    return lengths <= ERNIE_MAX_LEN


def rinalmo_ok(lengths: np.ndarray) -> np.ndarray:
    return (lengths >= RINALMO_MIN_LEN) & (lengths <= RINALMO_MAX_LEN)


def corpus_batches(sources: dict, urs21: np.ndarray, urs22: np.ndarray, state: dict, batch: int = 200_000):
    """Yield (kind, ids, seqs, flags) batches of the union corpus (module docstring): RNAcentral 22, then the
    release-21 records whose URS is not in release 22, then the Rfam records whose sequence is not in release 22.
    Records in neither corpus are dropped. `state` collects the URS and lengths of every RNAcentral record streamed
    (for the family counts)."""
    state.setdefault("urs", []), state.setdefault("urs_len", [])
    hash22: list[np.ndarray] = []
    hash22_sorted = np.zeros(0, dtype=np.int64)

    def flush(kind, ids, raw):
        if kind in ("rnacentral22", "rnacentral21_only"):
            urs = np.array([urs_int(i) for i in ids], dtype=np.int64)
            if kind == "rnacentral21_only":  # the release-22 records were streamed already
                new = np.flatnonzero(~in_sorted(urs, urs22))
                ids, raw, urs = [ids[i] for i in new], [raw[i] for i in new], urs[new]
        seqs = [to_dna(s) for s in raw]
        if kind == "rfam":
            new = np.flatnonzero(~in_sorted(np.array([seq_hash(s) for s in seqs], dtype=np.int64), hash22_sorted))
            ids, seqs = [ids[i] for i in new], [seqs[i] for i in new]
        lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        flags = np.zeros(len(seqs), dtype=np.uint8)
        if kind == "rnacentral22":
            flags |= np.where(rinalmo_ok(lengths), CORPUS_BIT["rinalmo"], 0).astype(np.uint8)
            flags |= np.where(ernie_ok(lengths) & in_sorted(urs, urs21), CORPUS_BIT["ernierna"], 0).astype(np.uint8)
            hash22.append(np.array([seq_hash(s) for s in seqs], dtype=np.int64))
        elif kind == "rnacentral21_only":
            flags |= np.where(ernie_ok(lengths), CORPUS_BIT["ernierna"], 0).astype(np.uint8)
        else:
            flags |= np.where(rinalmo_ok(lengths), CORPUS_BIT["rinalmo"], 0).astype(np.uint8)
        if kind != "rfam":
            state["urs"].append(urs)
            state["urs_len"].append(lengths)
        keep = np.flatnonzero(flags)
        return [ids[i] for i in keep], [seqs[i] for i in keep], flags[keep]

    for kind in ("rnacentral22", "rnacentral21_only", "rfam"):
        if kind == "rfam":
            hash22_sorted = np.unique(np.concatenate(hash22)) if hash22 else np.zeros(0, np.int64)
            hash22.clear()
        ids, raw = [], []
        for name, seq in iter_fasta(sources[kind]):
            ids.append(name)
            raw.append(seq)
            if len(raw) >= batch:
                yield (kind, *flush(kind, ids, raw))
                ids, raw = [], []
        if raw:
            yield (kind, *flush(kind, ids, raw))


def corpus_chunks(batches, chunk_residues: int = CHUNK_RESIDUES):
    """Group batches into chunks of about `chunk_residues` residues: (ids, seqs, flags, kinds summary)."""
    ids, seqs, flags, residues, kinds = [], [], [], 0, defaultdict(int)
    for kind, b_ids, b_seqs, b_flags in batches:
        ids += b_ids
        seqs += b_seqs
        flags.append(b_flags)
        residues += sum(len(s) for s in b_seqs)
        kinds[kind] += len(b_seqs)
        if residues >= chunk_residues:
            yield ids, seqs, np.concatenate(flags), dict(kinds), residues
            ids, seqs, flags, residues, kinds = [], [], [], 0, defaultdict(int)
    if seqs:
        yield ids, seqs, np.concatenate(flags), dict(kinds), residues


# ---- MMseqs2 -----------------------------------------------------------------------------------------------------

def run(cmd: list[str], log) -> None:
    log.write(f"$ {' '.join(map(str, cmd))}\n")
    log.flush()
    subprocess.run([str(c) for c in cmd], check=True, stdout=log, stderr=subprocess.STDOUT)


def write_fasta(path: Path, names, seqs) -> None:
    with open(path, "w", buffering=1 << 22) as handle:
        for name, seq in zip(names, seqs):
            handle.write(f">{name}\n{seq}\n")


def mmseqs_search(mmseqs: str, query_db: Path, seqs: list[str], work: Path, threads: int, log,
                  split_memory: str = "12G", max_seqs: int = MMSEQS_MAX_SEQS) -> tuple[np.ndarray, ...]:
    """Search the test query DB against one corpus chunk; returns (query, target, fident, qcov, bits) arrays, with
    query and target the integer FASTA names (test index, record index in the chunk)."""
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "chunk.fasta"
    write_fasta(fasta, range(len(seqs)), seqs)
    target = work / "chunkdb"
    run([mmseqs, "createdb", fasta, target, "--dbtype", "2", "--threads", threads], log)
    fasta.unlink()
    aln, tmp, tsv = work / "aln", work / "tmp", work / "aln.tsv"
    run([mmseqs, "search", query_db, target, aln, tmp, "--search-type", "3", "--strand", "1", "--threads", threads,
         "--max-seqs", max_seqs, "-e", "10", "--split-memory-limit", split_memory, "--remove-tmp-files", "1"], log)
    run([mmseqs, "convertalis", query_db, target, aln, tsv, "--search-type", "3", "--threads", threads,
         "--format-output", "query,target,fident,qstart,qend,qlen,bits"], log)
    if tsv.stat().st_size:
        import pandas as pd

        data = pd.read_csv(tsv, sep="\t", header=None, dtype=np.float64).to_numpy()
    else:
        data = np.zeros((0, 7))
    for path in work.iterdir():
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    q, t = data[:, 0].astype(np.int64), data[:, 1].astype(np.int64)
    qcov = (data[:, 4] - data[:, 3] + 1) / data[:, 5]
    return q, t, data[:, 2], qcov, data[:, 6]


# ---- family counts -----------------------------------------------------------------------------------------------

def family_counts_rnacentral(path: Path, urs: np.ndarray, ok: np.ndarray) -> dict[str, int]:
    """Rfam family -> number of distinct URS with an annotation of that family whose `ok` flag is set (`urs` sorted,
    `ok` aligned); URS absent from `urs` are not in the corpus."""
    seen: dict[str, set[int]] = defaultdict(set)
    for line in open_text(path):
        parts = line.split("\t", 2)
        if len(parts) < 2 or not parts[0].startswith("URS"):
            continue
        seen[parts[1]].add(urs_int(parts[0]))
    out = {}
    for fam, members in seen.items():
        arr = np.fromiter(members, dtype=np.int64, count=len(members))
        idx = np.searchsorted(urs, arr)
        idx[idx >= len(urs)] = 0
        out[fam] = int((ok[idx] & (urs[idx] == arr)).sum())
    return out


def urs_rfam_best(path: Path, wanted: set[int]) -> dict[int, str]:
    """URS -> Rfam family of its highest-scoring annotation, for the URS in `wanted`."""
    best: dict[int, tuple[float, str]] = {}
    for line in open_text(path):
        parts = line.split("\t")
        if len(parts) < 3 or not parts[0].startswith("URS"):
            continue
        u = urs_int(parts[0])
        if u in wanted:
            score = float(parts[2])
            if u not in best or score > best[u][0]:
                best[u] = (score, parts[1])
    return {u: fam for u, (_, fam) in best.items()}


def family_counts_rfam_regions(path: Path) -> dict[str, int]:
    """Rfam family -> number of full-region sequences within RiNALMo's length filter (Rfam.full_region)."""
    out: dict[str, int] = defaultdict(int)
    for line in open_text(path):
        parts = line.split("\t")
        if len(parts) < 4 or not parts[0].startswith("RF"):
            continue
        length = abs(int(parts[3]) - int(parts[2])) + 1
        if RINALMO_MIN_LEN <= length <= RINALMO_MAX_LEN:
            out[parts[0]] += 1
    return dict(out)


# ---- build -------------------------------------------------------------------------------------------------------

def check_only_extra_out(out_dir: Path) -> None:
    """--only-extra must not overwrite a table that holds the standard splits."""
    table = Path(out_dir) / "exposure_sequences.csv"
    if not table.exists():
        return
    standard = {d for d, _, _ in TEST_SPLITS}
    with table.open() as handle:
        if any(r["dataset"] in standard for r in csv.DictReader(handle)):
            raise SystemExit(f"{table} holds the standard splits; --only-extra writes to a separate --out")


def build(out_dir: Path, downloads: Path, mmseqs: str, bprna_root: Path | None, chanrg_root: Path | None,
          threads: int = 12, chunk_residues: int = CHUNK_RESIDUES, work: Path | None = None,
          split_memory: str = "12G", extras: dict[str, Path] | None = None, only_extra: bool = False) -> None:
    """Every stage of E5's tables; resumable (finished chunks are kept in `work/chunks`, valid only for the same
    query sequences: see check_work_queries). `extras` (NAME -> JSONL) are searched in the same pass and appended
    as dataset NAME, split `test`; `only_extra` searches only them (standard tables untouched: separate out_dir)."""
    if only_extra:
        if not extras:
            raise SystemExit("--only-extra needs at least one --extra NAME=PATH")
        check_only_extra_out(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work or out_dir / "work")
    rows = query_rows(bprna_root, chanrg_root, extras, standard=not only_extra)
    uniq, row_index = unique_sequences(rows)
    check_work_queries(work, uniq)
    (work / "chunks").mkdir(parents=True, exist_ok=True)
    log = (out_dir / "build.log").open("a")
    t0 = time.time()

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{(time.time() - t0) / 60:.1f} min] {msg}\n")
        log.flush()

    sources = {"rnacentral21": downloads / "rnacentral21_active.fasta.gz",
               "rnacentral22": downloads / "rnacentral22_active.fasta.gz",
               "rnacentral21_only": downloads / "rnacentral21_active.fasta.gz",
               "rfam": downloads / "rfam14.9_Rfam.fa.gz"}
    note(f"{len(rows)} test sequences, {len(uniq)} distinct"
         + (f"; extra sets {', '.join(f'{k}={v}' for k, v in extras.items())}" if extras else "")
         + ("; only the extra sets" if only_extra else ""))
    query_fasta, query_db = work / "tests.fasta", work / "testsdb"
    if not Path(str(query_db) + ".dbtype").exists():
        write_fasta(query_fasta, range(len(uniq)), uniq)
        run([mmseqs, "createdb", query_fasta, query_db, "--dbtype", "2"], log)
    ids_path = work / "urs_ids.npz"
    if ids_path.exists():
        data = np.load(ids_path)
        urs21, urs22 = data["urs21"], data["urs22"]
    else:
        urs21 = fasta_urs_ids(sources["rnacentral21"])
        urs22 = fasta_urs_ids(sources["rnacentral22"])
        np.savez(ids_path, urs21=urs21, urs22=urs22)
    note(f"RNAcentral 21: {len(urs21)} active URS; 22: {len(urs22)}; 21 not in 22: "
         f"{int((~in_sorted(urs21, urs22)).sum())}")

    index = AnchorIndex(uniq)
    total = Exposure(len(uniq))
    state: dict = {}
    stats = {"chunks": [], "records": defaultdict(int), "residues": 0}
    for k, (ids, seqs, flags, kinds, residues) in enumerate(
            corpus_chunks(corpus_batches(sources, urs21, urs22, state), chunk_residues)):
        done = work / "chunks" / f"chunk{k:03d}.npz"
        for kind, n in kinds.items():
            stats["records"][kind] += n
        stats["residues"] += residues
        bits = {c: int(((flags & CORPUS_BIT[c]) > 0).sum()) for c in CORPORA}
        stats["chunks"].append({"chunk": k, "records": len(seqs), "residues": residues, "kinds": kinds,
                                **{f"records_{c}": n for c, n in bits.items()}})
        if done.exists():
            total.merge(Exposure.load(done))
            note(f"chunk {k}: already done ({len(seqs)} records)")
            continue
        note(f"chunk {k}: {len(seqs)} records, {residues / 1e9:.2f} Gnt, {kinds}, {bits}")
        part = Exposure(len(uniq))
        part.add_scan(index.scan(seqs), flags, ids)
        note(f"chunk {k}: exact scan done ({int(part.contained.any(1).sum())} test sequences contained)")
        q, t, f, c, b = mmseqs_search(mmseqs, query_db, seqs, work / "mm", threads, log, split_memory)
        part.add_alignments(q, t, f, c, b, flags, ids)
        note(f"chunk {k}: MMseqs2 done ({len(q)} alignments)")
        part.save(done)
        total.merge(part)
        del ids, seqs, flags, q, t, f, c, b
    urs = np.concatenate(state["urs"])
    urs_len = np.concatenate(state["urs_len"])
    order = np.argsort(urs)
    urs, urs_len = urs[order], urs_len[order]
    note(f"corpus streamed: {dict(stats['records'])}, {stats['residues'] / 1e9:.2f} Gnt")
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=1, default=int))

    # family-level counts
    ernie_ok_urs = ernie_ok(urs_len) & in_sorted(urs, urs21)
    rinalmo_ok_urs = rinalmo_ok(urs_len) & in_sorted(urs, urs22)
    fam = {"ernierna": family_counts_rnacentral(downloads / "rnacentral21_rfam_annotations.tsv.gz", urs,
                                                ernie_ok_urs),
           "rinalmo_rnacentral": family_counts_rnacentral(downloads / "rnacentral22_rfam_annotations.tsv.gz", urs,
                                                          rinalmo_ok_urs),
           "rinalmo_rfam": family_counts_rfam_regions(downloads / "rfam14.9_Rfam.full_region.gz")}
    (out_dir / "corpus_family_counts.json").write_text(json.dumps(fam))
    note("family counts done")
    hit_urs = {urs_int(h) for h in np.concatenate([total.hit_id.ravel(), total.contained_id.ravel()])
               if h and h.startswith("URS")}
    rfam_of = urs_rfam_best(downloads / "rnacentral22_rfam_annotations.tsv.gz", hit_urs)
    rfam_of.update({u: f for u, f in urs_rfam_best(downloads / "rnacentral21_rfam_annotations.tsv.gz",
                                                    hit_urs - set(rfam_of)).items()})
    total.save(out_dir / "exposure_unique.npz")
    write_tables(out_dir, rows, row_index, total, fam, rfam_of)
    note("tables written")


def _hit_rfam(hit: str, rfam_of: dict[int, str]) -> str:
    return rfam_of.get(urs_int(hit), "") if hit.startswith("URS") else ""


def sequence_rows(rows: list[dict], row_index: np.ndarray, total: Exposure, rfam_of: dict[int, str]) -> list[dict]:
    tiers = total.tiers()
    out = []
    for row, t in zip(rows, row_index):
        for c, corpus in enumerate(CORPORA):
            hit = total.contained_id[t, c] if total.contained[t, c] else total.hit_id[t, c]
            tier = tiers[t, c]
            out.append({"dataset": row["dataset"], "split": row["split"],
                        "split_name": split_name(row["dataset"], row["split"]), "id": row["id"],
                        "family": row["family"], "length": len(row["seq"]), "corpus": corpus,
                        "exact": int(total.exact[t, c]), "contained": int(total.contained[t, c]),
                        "exact_or_contained_hit": total.contained_id[t, c],
                        "best_identity": total.ident[t, c], "best_coverage": total.cov[t, c],
                        "best_hit": total.hit_id[t, c], "best_hit_rfam": _hit_rfam(hit, rfam_of) if hit else "",
                        "best_any_identity": total.any_ident[t, c], "best_any_coverage": total.any_cov[t, c],
                        "tier": tier, "exposed": int(tier in EXPOSED_TIERS)})
    return out


def summary_rows(seq_rows: list[dict], fam: dict[str, dict[str, int]]) -> list[dict]:
    """Per split x corpus: sequence fractions per tier, the MMseqs2 check on contained sequences, and family-level
    coverage (CHANRG and extra sets with family labels; bpRNA has none). Standard splits first, extra sets after."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in seq_rows:
        groups[(r["dataset"], r["split"], r["corpus"])].append(r)
    out = []
    for dataset, split in split_keys(seq_rows):
        for corpus in CORPORA:
            g = groups.get((dataset, split, corpus), [])
            if not g:
                continue
            n = len(g)
            row = {"dataset": dataset, "split": split, "split_name": split_name(dataset, split), "corpus": corpus,
                   "corpus_description": CORPUS_DESCRIPTION[corpus], "n_seqs": n,
                   "frac_exact": sum(r["exact"] for r in g) / n}
            for tier in TIERS:
                row[f"frac_{tier}"] = sum(r["tier"] == tier for r in g) / n
            row["frac_exposed_primary"] = sum(r["exposed"] for r in g) / n
            contained = [r for r in g if r["contained"]]
            row["mmseqs_missed_contained"] = sum(not (r["best_identity"] >= ID_HIGH) for r in contained)
            fams = sorted({r["family"] for r in g if r["family"]})
            row["n_families"] = len(fams)
            for thr in (1, 10):
                if not fams:
                    row[f"frac_families_ge{thr}"] = float("nan")
                    continue
                if corpus == "ernierna":
                    counts = [fam["ernierna"].get(f, 0) for f in fams]
                else:
                    counts = [max(fam["rinalmo_rnacentral"].get(f, 0), fam["rinalmo_rfam"].get(f, 0)) for f in fams]
                row[f"frac_families_ge{thr}"] = sum(c >= thr for c in counts) / len(fams)
            if fams:
                known = set(fam["rinalmo_rfam"]) | set(fam["rinalmo_rnacentral"]) | set(fam["ernierna"])
                row["n_families_unknown_to_corpus_annotations"] = sum(f not in known for f in fams)
            else:
                row["n_families_unknown_to_corpus_annotations"] = float("nan")
            out.append(row)
    return out


SUMMARY_COLUMNS = ["dataset", "split", "split_name", "corpus", "corpus_description", "n_seqs", "frac_exact",
                   *[f"frac_{t}" for t in TIERS], "frac_exposed_primary", "mmseqs_missed_contained", "n_families",
                   "frac_families_ge1", "frac_families_ge10", "n_families_unknown_to_corpus_annotations"]


def family_rows(seq_rows: list[dict], fam: dict[str, dict[str, int]]) -> list[dict]:
    """Per labelled split x family: size, corpus counts and the exposed fraction of its sequences per corpus. Sorted
    by (dataset, split, family), the standard splits before the extra sets."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in seq_rows:
        if r["family"]:
            groups[(r["dataset"], r["split"], r["family"])].append(r)
    out = []
    for (dataset, split, family), g in sorted(groups.items(), key=lambda kv: (kv[0][:2] not in SPLIT_NAME, kv[0])):
        row = {"dataset": dataset, "split": split, "split_name": split_name(dataset, split), "family": family,
               "n_seqs": len(g) // len(CORPORA), "ernierna_corpus_seqs": fam["ernierna"].get(family, 0),
               "rinalmo_rnacentral_seqs": fam["rinalmo_rnacentral"].get(family, 0),
               "rinalmo_rfam_regions": fam["rinalmo_rfam"].get(family, 0)}
        for corpus in CORPORA:
            gc = [r for r in g if r["corpus"] == corpus]
            row[f"{corpus}_frac_exposed"] = sum(r["exposed"] for r in gc) / len(gc)
        out.append(row)
    return out


FAMILY_COLUMNS = ["dataset", "split", "split_name", "family", "n_seqs", "ernierna_corpus_seqs",
                  "rinalmo_rnacentral_seqs", "rinalmo_rfam_regions", "ernierna_frac_exposed", "rinalmo_frac_exposed"]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summary_markdown(summary: list[dict]) -> str:
    lines = ["# E5: pretraining exposure of the test sets", "",
             "Fractions of each test split per exposure tier (README section 9; tiers fixed before any model score "
             "was stratified). `exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence "
             "(the primary definition). Family columns: fraction of the split's Rfam families with >= 1 / >= 10 "
             "corpus sequences annotated to the family (CHANRG only; bpRNA has no family labels).", "",
             "| split | corpus | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed | fam >= 1 | "
             "fam >= 10 | families |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        fam = (f"{r['frac_families_ge1']:.2f} | {r['frac_families_ge10']:.2f} | {r['n_families']}"
               if r["n_families"] else "- | - | -")
        lines.append(f"| {r['split_name']} | {r['corpus']} | {r['n_seqs']} | {r['frac_exact']:.3f} | "
                     f"{r['frac_exact_or_contained']:.3f} | {r['frac_id95_cov80']:.3f} | {r['frac_id80_cov80']:.3f} | "
                     f"{r['frac_none']:.3f} | **{r['frac_exposed_primary']:.3f}** | {fam} |")
    lines += ["", "Corpora: " + "; ".join(f"`{c}` = {d}" for c, d in CORPUS_DESCRIPTION.items()) + ".", ""]
    return "\n".join(lines)


def write_tables(out_dir: Path, rows, row_index, total: Exposure, fam, rfam_of) -> None:
    seq_rows = sequence_rows(rows, row_index, total, rfam_of)
    write_csv(out_dir / "exposure_sequences.csv", seq_rows, SEQUENCE_COLUMNS)
    summary = summary_rows(seq_rows, fam)
    write_csv(out_dir / "exposure_summary.csv", summary, SUMMARY_COLUMNS)
    write_csv(out_dir / "exposure_families.csv", family_rows(seq_rows, fam), FAMILY_COLUMNS)
    (out_dir / "exposure_summary.md").write_text(summary_markdown(summary))


# ---- unexposed subsets ("set 2") ---------------------------------------------------------------------------------

SUBSETS = ("none_ernierna", "none_rinalmo", "none_both", "unexposed_primary_both")
SUBSET_DESCRIPTION = {
    "none_ernierna": "tier none against the ERNIE-RNA corpus",
    "none_rinalmo": "tier none against the RiNALMo corpus",
    "none_both": "tier none against both corpora",
    "unexposed_primary_both": "not exposed by the primary definition (exact/contained or >=95%/80%) in either corpus",
}
SUBSET_COUNT_COLUMNS = ["dataset", "split", "split_name", "subset", "n_split", "n", "frac", "n_families_split",
                        "n_families", "frac_families"]


def in_subset(subset: str, tiers: dict[str, str]) -> bool:
    """Whether a sequence with these per-corpus tiers belongs to `subset` (SUBSETS)."""
    if subset == "none_both":
        return all(tiers[c] == "none" for c in CORPORA)
    if subset == "unexposed_primary_both":
        return all(tiers[c] not in EXPOSED_TIERS for c in CORPORA)
    if subset.startswith("none_") and subset[5:] in CORPORA:
        return tiers[subset[5:]] == "none"
    raise ValueError(f"unknown subset {subset!r}")


def read_sequence_table(path: Path) -> dict[tuple[str, str], list[dict]]:
    """(dataset, split) -> one entry per sequence in table order: id, split_name, family, tiers {corpus: tier}.
    Checks one row per (dataset, split, id, corpus), every corpus present, and `exposed` agreeing with the tier."""
    by_split: dict[tuple[str, str], dict[str, dict]] = {}
    with Path(path).open(newline="") as handle:
        for r in csv.DictReader(handle):
            seqs = by_split.setdefault((r["dataset"], r["split"]), {})
            entry = seqs.setdefault(r["id"], {"id": r["id"], "split_name": r["split_name"], "family": r["family"],
                                              "tiers": {}})
            if r["corpus"] in entry["tiers"]:
                raise ValueError(f"{path}: duplicate row {r['dataset']}/{r['split']}/{r['id']}/{r['corpus']}")
            if r["tier"] not in TIERS:
                raise ValueError(f"{path}: unknown tier {r['tier']!r}")
            if r.get("exposed", "") not in ("", str(int(r["tier"] in EXPOSED_TIERS))):
                raise ValueError(f"{path}: exposed={r['exposed']} disagrees with tier {r['tier']} for {r['id']}")
            entry["tiers"][r["corpus"]] = r["tier"]
    for (dataset, split), seqs in by_split.items():
        for entry in seqs.values():
            if set(entry["tiers"]) != set(CORPORA):
                raise ValueError(f"{path}: {dataset}/{split}/{entry['id']} lacks a corpus: {sorted(entry['tiers'])}")
    return {key: list(seqs.values()) for key, seqs in by_split.items()}


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def subset_counts_markdown(counts: list[dict], source: str) -> str:
    lines = ["# E5 set 2: unexposed subsets of the test splits", "",
             f"From `{source}` (`python -m rnaft.exposure subset`). Tiers as fixed in `rnaft/exposure.py` before any "
             "model score was stratified. " + "; ".join(f"`{k}` = {v}" for k, v in SUBSET_DESCRIPTION.items()) +
             ". Families: Rfam families covered (CHANRG and labelled extra sets; bpRNA has no labels).", "",
             "| split | subset | n | of split | fraction | families | of families |", "|---|---|---|---|---|---|---|"]
    for r in counts:
        fam = (f"{r['n_families']} | {r['n_families_split']}" if r["n_families_split"] != "" else "- | -")
        lines.append(f"| {r['split_name']} | {r['subset']} | {r['n']} | {r['n_split']} | {r['frac']:.3f} | {fam} |")
    return "\n".join(lines) + "\n"


def subsets(table: Path, out_dir: Path) -> list[dict]:
    """Write the set-2 id lists, `{dataset}/{split}.{subset}.txt` (one id per line, table order), `counts.csv` and
    `counts.md` under out_dir. Deterministic; a rerun rewrites the same bytes and removes list files of earlier runs
    that this table no longer produces."""
    table = Path(table)
    by_split = read_sequence_table(table)
    keys = [(d, s) for d, s, _ in TEST_SPLITS if (d, s) in by_split] + \
        [k for k in by_split if k not in SPLIT_NAME]
    written, counts = set(), []
    for dataset, split in keys:
        seqs = by_split[(dataset, split)]
        fams_split = {e["family"] for e in seqs if e["family"]}
        for subset in SUBSETS:
            chosen = [e for e in seqs if in_subset(subset, e["tiers"])]
            path = Path(out_dir) / dataset / f"{split}.{subset}.txt"
            _write_atomic(path, "".join(e["id"] + "\n" for e in chosen))
            written.add(path)
            fams = {e["family"] for e in chosen if e["family"]}
            counts.append({"dataset": dataset, "split": split, "split_name": seqs[0]["split_name"], "subset": subset,
                           "n_split": len(seqs), "n": len(chosen), "frac": len(chosen) / len(seqs),
                           "n_families_split": len(fams_split) if fams_split else "",
                           "n_families": len(fams) if fams_split else "",
                           "frac_families": len(fams) / len(fams_split) if fams_split else ""})
    for stale in Path(out_dir).glob("*/*.txt"):
        parts = stale.name.split(".")
        if stale not in written and len(parts) >= 3 and parts[-2] in SUBSETS:
            stale.unlink()
    out = Path(out_dir)
    tmp = out / "counts.csv.tmp"
    write_csv(tmp, counts, SUBSET_COUNT_COLUMNS)
    os.replace(tmp, out / "counts.csv")
    sha = hashlib.sha256(table.read_bytes()).hexdigest()
    _write_atomic(out / "counts.md", subset_counts_markdown(counts, f"{table.name}, sha256 {sha[:16]}"))
    _write_atomic(out / "SOURCE.txt", f"table: {table.name}\nsha256: {sha}\n")
    return counts


# ---- overlap with the fine-tuning data ---------------------------------------------------------------------------

# reference name -> (dataset, split, description); plus `chanrg_train<N>`, the family-stratified subsample the CHANRG
# runs train on (rnaft.data.family_stratified_subsample, seed SUBSAMPLE_SEED; `grid --train-subsample N`)
TRAIN_REFERENCES = {
    "bprna_train": ("bprna", "train", "bpRNA-spot TR0 (bpRNA training split)"),
    "bprna_val": ("bprna", "val", "bpRNA-spot VL0 (bpRNA validation split)"),
    "chanrg_train": ("chanrg", "train", "CHANRG Train, full"),
    "chanrg_val": ("chanrg", "val", "CHANRG Validation"),
}
TRAIN_SUBSAMPLE = 30_000
TRAIN_OVERLAP_MAX_SEQS = 1000  # the training sets are redundant (many near-identical tRNAs, rRNAs): more hits per query
OVERLAP_COLUMNS = ["dataset", "split", "split_name", "id", "family", "length", "reference", "reference_description",
                   "exact", "contained", "contained_hit", "best_identity", "best_coverage", "best_hit",
                   "best_any_identity", "best_any_coverage", "tier", "overlap"]
OVERLAP_SUMMARY_COLUMNS = ["dataset", "split", "split_name", "reference", "reference_description", "n_seqs",
                           "frac_exact", *[f"frac_{t}" for t in TIERS], "frac_overlap_primary"]


def reference_sets(bprna_root: Path, chanrg_root: Path, subsample: int = TRAIN_SUBSAMPLE) -> list[tuple]:
    """(name, description, ids, sequences in the search alphabet) of every fine-tuning reference set, in order:
    bprna_train, bprna_val, chanrg_train, chanrg_train<subsample> (when subsample > 0), chanrg_val."""
    from rnaft.data import family_stratified_subsample

    out = []
    for name, (dataset, split, desc) in TRAIN_REFERENCES.items():
        examples = load_split(split, bprna_root if dataset == "bprna" else chanrg_root)
        out.append((name, desc, [e.id for e in examples], [to_dna(e.seq) for e in examples]))
        if name == "chanrg_train" and subsample:
            sub = family_stratified_subsample(examples, subsample)
            out.append((f"chanrg_train{subsample}", f"CHANRG Train, the {len(sub)}-sequence family-stratified "
                        "subsample the runs train on", [e.id for e in sub], [to_dna(e.seq) for e in sub]))
    return out


def overlap_summary_rows(rows: list[dict], refs: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["split"], r["reference"])].append(r)
    out = []
    for dataset, split in split_keys(rows):
        for ref in refs:
            g = groups[(dataset, split, ref)]
            n = len(g)
            row = {"dataset": dataset, "split": split, "split_name": split_name(dataset, split), "reference": ref,
                   "reference_description": g[0]["reference_description"], "n_seqs": n,
                   "frac_exact": sum(r["exact"] for r in g) / n,
                   **{f"frac_{t}": sum(r["tier"] == t for r in g) / n for t in TIERS},
                   "frac_overlap_primary": sum(r["overlap"] for r in g) / n}
            out.append(row)
    return out


def overlap_markdown(summary: list[dict]) -> str:
    lines = ["# Overlap of the test sequences with the fine-tuning data", "",
             "Same tiers as E5 (`rnaft/exposure.py`), with each training / validation set as the corpus. `overlap` = "
             "exact/contained or >= 95% identity over >= 80% of the test sequence. Identical sequences were already "
             "removed from each dataset's own eval splits by `rnaft.data` (cleaning step 4); containment and near "
             "matches were not.", "",
             "| split | reference | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | overlap |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['split_name']} | {r['reference']} | {r['n_seqs']} | {r['frac_exact']:.3f} | "
                     f"{r['frac_exact_or_contained']:.3f} | {r['frac_id95_cov80']:.3f} | {r['frac_id80_cov80']:.3f} | "
                     f"{r['frac_none']:.3f} | **{r['frac_overlap_primary']:.3f}** |")
    lines += ["", "References: " + "; ".join(f"`{k}` = {v[2]}" for k, v in TRAIN_REFERENCES.items()) +
              "; `chanrg_train<N>` = the family-stratified N-sequence subsample of CHANRG Train the runs train on.", ""]
    return "\n".join(lines)


def train_overlap(out_dir: Path, mmseqs: str, bprna_root: Path, chanrg_root: Path,
                  extras: dict[str, Path] | None = None, only_extra: bool = False, threads: int = 8,
                  split_memory: str = "12G", subsample: int = TRAIN_SUBSAMPLE, max_seqs: int = TRAIN_OVERLAP_MAX_SEQS,
                  work: Path | None = None) -> list[dict]:
    """Search every query row (standard test splits and/or extra sets) against each fine-tuning reference set with
    E5's exact/containment scan and MMseqs2 tiers; writes train_overlap.csv (per sequence x reference),
    train_overlap_summary.csv / .md. Resumable per reference (work/refs)."""
    if only_extra and not extras:
        raise SystemExit("--only-extra needs at least one --extra NAME=PATH")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work or out_dir / "work")
    rows = query_rows(bprna_root, chanrg_root, extras, standard=not only_extra)
    uniq, row_index = unique_sequences(rows)
    check_work_queries(work, uniq)
    (work / "refs").mkdir(parents=True, exist_ok=True)
    log = (out_dir / "trainoverlap.log").open("a")
    t0 = time.time()

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{(time.time() - t0) / 60:.1f} min] {msg}\n")
        log.flush()

    refs = reference_sets(bprna_root, chanrg_root, subsample)
    note(f"{len(rows)} query sequences, {len(uniq)} distinct; references "
         + ", ".join(f"{name} ({len(ids)})" for name, _, ids, _ in refs))
    query_fasta, query_db = work / "tests.fasta", work / "testsdb"
    if not Path(str(query_db) + ".dbtype").exists():
        write_fasta(query_fasta, range(len(uniq)), uniq)
        run([mmseqs, "createdb", query_fasta, query_db, "--dbtype", "2"], log)
    index = AnchorIndex(uniq)
    total = Exposure(len(uniq), len(refs))
    for c, (name, _, ids, seqs) in enumerate(refs):
        done = work / "refs" / f"{name}.npz"
        if done.exists():
            total.merge(Exposure.load(done))
            note(f"{name}: already done")
            continue
        flags = np.full(len(seqs), 1 << c, dtype=np.uint8)
        part = Exposure(len(uniq), len(refs))
        part.add_scan(index.scan(seqs), flags, ids)
        q, t, f, cv, b = mmseqs_search(mmseqs, query_db, seqs, work / "mm", threads, log, split_memory=split_memory,
                                       max_seqs=max_seqs)
        part.add_alignments(q, t, f, cv, b, flags, ids)
        part.save(done)
        total.merge(part)
        note(f"{name}: {int(part.contained[:, c].sum())} contained, {len(q)} alignments")
    tiers = total.tiers()
    out_rows = []
    for row, ti in zip(rows, row_index):
        for c, (name, desc, _, _) in enumerate(refs):
            tier = tiers[ti, c]
            out_rows.append({"dataset": row["dataset"], "split": row["split"],
                             "split_name": split_name(row["dataset"], row["split"]), "id": row["id"],
                             "family": row["family"], "length": len(row["seq"]), "reference": name,
                             "reference_description": desc, "exact": int(total.exact[ti, c]),
                             "contained": int(total.contained[ti, c]), "contained_hit": total.contained_id[ti, c],
                             "best_identity": total.ident[ti, c], "best_coverage": total.cov[ti, c],
                             "best_hit": total.hit_id[ti, c], "best_any_identity": total.any_ident[ti, c],
                             "best_any_coverage": total.any_cov[ti, c], "tier": tier,
                             "overlap": int(tier in EXPOSED_TIERS)})
    write_csv(out_dir / "train_overlap.csv", out_rows, OVERLAP_COLUMNS)
    summary = overlap_summary_rows(out_rows, [name for name, *_ in refs])
    write_csv(out_dir / "train_overlap_summary.csv", summary, OVERLAP_SUMMARY_COLUMNS)
    (out_dir / "train_overlap_summary.md").write_text(overlap_markdown(summary))
    note("tables written")
    return summary


# ---- stratified analysis -----------------------------------------------------------------------------------------

STRATIFIED_COLUMNS = ["dataset", "split", "split_name", "model", "arm", "lr", "n_seeds", "corpus", "stratum",
                      "n_seqs", "f1_mean"]
CONTRAST_COLUMNS = ["dataset", "split", "split_name", "model", "arm", "reference", "lr", "n_seeds", "ref_lr",
                    "ref_n_seeds", "corpus", "role", "n_exposed", "n_unexposed", "f1_arm_exposed", "f1_ref_exposed",
                    "f1_arm_unexposed", "f1_ref_unexposed", "contrast_exposed", "ci_low_exposed", "ci_high_exposed",
                    "contrast_unexposed", "ci_low_unexposed", "ci_high_unexposed", "interaction", "ci_low_interaction",
                    "ci_high_interaction", "p_two_sided_interaction", "bootstrap", "n_boot_valid", "corpus_basis"]
SECONDARY_ARMS = ("frozen_last", "lp_ft")  # contrasts with `full`, pre-registered as secondary / descriptive


def load_exposure_table(path: Path) -> dict[tuple[str, str, str, str], str]:
    """(dataset, split, id, corpus) -> tier."""
    with Path(path).open() as handle:
        return {(r["dataset"], r["split"], r["id"], r["corpus"]): r["tier"] for r in csv.DictReader(handle)}


def corpora_of(model: str, built: set[str] | frozenset[str] = frozenset()) -> tuple[str, ...]:
    """The corpus that stratifies a model (for the models without pretraining, `none`: every built primary corpus,
    i.e. CORPORA plus `rnafm` when its table is loaded, as controls). A model with no corpus mapped is an error,
    never silently given both."""
    if model == NO_PRETRAINING_MODEL:
        return CORPORA + tuple(c for c in LATE_CORPORA if c in built)
    if model not in MODEL_CORPUS:
        raise ValueError(f"no pretraining corpus mapped for model {model!r} (rnaft.exposure.MODEL_CORPUS)")
    return (MODEL_CORPUS[model],)


# RNA-FM's corpus is built by rnaft.exposure_rnafm into its own table (README section 9, addendum 2026-11-24):
# `rnafm` (RNAcentral 17.0 or 18.0) is primary; the single releases and the registered bounds are sensitivity rows.
# structrfm: its exact published corpus (rnaft.exposure_structrfm); rnaernie: an inferred release bracket and the
# authors' published file (rnaft.exposure_rnaernie), `rnaernie` primary (its --primary releases), the rest sensitivity
LATE_CORPORA = ("rnafm", "structrfm", "rnaernie")
SENSITIVITY_CORPORA = {"rnafm": ("rnafm_r17", "rnafm_r18", "rnafm_r16", "rnafm_r21")}
SENSITIVITY_PREFIX = {"rnaernie": "rnaernie_"}  # every rnaernie_* column in the tables (--releases is a list)
SENSITIVITY_ROLE = "sensitivity (inferred corpus release; descriptive)"
AUTHORS_FILE_ROLE = "sensitivity (authors' published file; descriptive)"
BUILDER = {"rnafm": "rnaft.exposure_rnafm", "structrfm": "rnaft.exposure_structrfm",
           "rnaernie": "rnaft.exposure_rnaernie with --primary"}


def corpus_basis(corpus: str) -> str:
    """How a corpus column was obtained, for the `corpus_basis` column of the contrasts."""
    if corpus in CORPORA:
        return "registered corpus (README section 9, rule 1)"
    if corpus == "structrfm":
        return "exact corpus (the authors' published pretraining file)"
    if corpus == "rnaernie_authors_file":
        return "authors' published file (not verified to be the exact pretraining file)"
    if corpus.startswith(("rnafm", "rnaernie")):
        return "inferred RNAcentral release (not stated by the authors)"
    return ""


def load_exposure_tables(table: Path, extra_tables: tuple[Path, ...] = ()) -> dict[tuple[str, str, str, str], str]:
    """The main table plus extra tables (rnaft.exposure_rnafm's); a key in two tables with different tiers is an
    error."""
    tiers = load_exposure_table(table)
    for path in extra_tables:
        for key, tier in load_exposure_table(path).items():
            if tiers.setdefault(key, tier) != tier:
                raise ValueError(f"{path}: {key} has tier {tier}, {tiers[key]} in an earlier table")
    return tiers


def stratum_bootstrap(diff: np.ndarray, exposed: np.ndarray, groups: np.ndarray | None, n_boot: int,
                      seed: int = 0) -> dict:
    """Bootstrap of the stratum means of `diff` and their difference (exposed - unexposed): sequences resampled
    (groups None) or families then sequences (report.cluster_bootstrap_means)."""
    from rnaft.report import bootstrap_means, cluster_bootstrap_means, summarize_diff

    rng = np.random.default_rng(seed)
    e = exposed.astype(float)
    values = [diff * e, e, diff * (1 - e), 1 - e]
    means = (bootstrap_means(values, len(diff), n_boot, rng) if groups is None
             else cluster_bootstrap_means(values, groups, n_boot, rng))
    with np.errstate(invalid="ignore", divide="ignore"):
        ce, cu = means[:, 0] / means[:, 1], means[:, 2] / means[:, 3]
    ok = np.isfinite(ce) & np.isfinite(cu)
    nan = float("nan")
    est_e = float(diff[exposed].mean()) if exposed.any() else nan
    est_u = float(diff[~exposed].mean()) if (~exposed).any() else nan
    out = {"contrast_exposed": est_e, "contrast_unexposed": est_u, "interaction": est_e - est_u,
           "n_boot_valid": int(ok.sum())}
    if ok.sum() < 2:
        return out | {k: nan for k in ("ci_low_exposed", "ci_high_exposed", "ci_low_unexposed", "ci_high_unexposed",
                                       "ci_low_interaction", "ci_high_interaction", "p_two_sided_interaction")}
    se, su, si = (summarize_diff(est, s[ok]) for est, s in ((est_e, ce), (est_u, cu), (est_e - est_u, ce - cu)))
    return out | {"ci_low_exposed": se["ci_low"], "ci_high_exposed": se["ci_high"],
                  "ci_low_unexposed": su["ci_low"], "ci_high_unexposed": su["ci_high"],
                  "ci_low_interaction": si["ci_low"], "ci_high_interaction": si["ci_high"],
                  "p_two_sided_interaction": si["p_two_sided"]}


def analyze(runs_dir: Path, table: Path, out_dir: Path, train_subsample: int | None = None,
            data_root: Path | None = None, n_boot: int = 10_000,
            exclude_models: tuple[str, ...] = (), extra_tables: tuple[Path, ...] = ()) -> tuple[list[dict], list[dict]]:
    """Stratified F1 and the exposure interaction of the arm - full contrasts (module docstring). A model whose
    corpus is not in the tables (RNA-FM's without `extra_tables`, UNBUILT_CORPORA) is refused unless named in
    `exclude_models`, whose runs are then left out (the other models' rows are unchanged). With RNA-FM's table in
    `extra_tables`, RNA-FM is stratified by `rnafm` and, as labelled sensitivity rows, by each corpus of
    SENSITIVITY_CORPORA present; the models without pretraining are stratified by `rnafm` too."""
    from rnaft.divergence import apply_rule, flagged_keys
    from rnaft.report import (cell_order, chosen_seeds, dataset_of, family_codes, group_runs, load_runs,
                              load_split_info, lookup, seed_averaged, select_subsample)

    runs = select_subsample(load_runs(runs_dir), train_subsample)
    runs = [r for r in runs if r["config"]["model"] not in exclude_models]
    if not runs:
        raise SystemExit(f"no run files in {runs_dir}")
    dataset = dataset_of(runs)
    grouped = apply_rule(group_runs(runs), flagged_keys(runs))
    tiers = load_exposure_tables(table, tuple(extra_tables))
    in_table = {key[3] for key in tiers}
    for model in sorted({r["config"]["model"] for r in runs}):
        missing = [c for c in corpora_of(model, in_table) if c not in in_table]
        if missing:
            raise ValueError(f"{model}: corpus {missing} is not in {table} ({UNBUILT_CORPORA.get(missing[0], '')}); "
                             f"build it first ({BUILDER.get(missing[0], 'rnaft.exposure')}) and pass its table with "
                             f"--extra-table, or leave the model out with --exclude-models {model}")

    def stratifying(model: str) -> list[tuple[str, bool]]:
        """(corpus, is_sensitivity) pairs for a model."""
        main = [(c, False) for c in corpora_of(model, in_table)]
        prefix = SENSITIVITY_PREFIX.get(model)
        sens = sorted(c for c in in_table if c.startswith(prefix)) if prefix else SENSITIVITY_CORPORA.get(model, ())
        return main + [(c, True) for c in sens if c in in_table]
    splits = ("test_id", *OOD_SPLITS[dataset])
    split_info = (load_split_info(data_root or default_data_root(dataset), splits) if dataset == "chanrg"
                  else None)
    chosen = {key: chosen_seeds(grouped[key]) for key in sorted(grouped, key=cell_order)}
    strat_rows, contrast_rows = [], []
    for split in splits:
        name = SPLIT_NAME[(dataset, split)]
        averaged = {key: seed_averaged(runs_, split) for key, (_, runs_) in chosen.items()}
        for (model, arm), (lr, runs_) in chosen.items():
            f1 = averaged[(model, arm)]
            for corpus, sensitivity in stratifying(model):
                ids = sorted(f1)
                tier = [tiers.get((dataset, split, i, corpus)) for i in ids]
                if any(t is None for t in tier):
                    missing = sum(t is None for t in tier)
                    raise ValueError(f"{dataset}/{split}: {missing} run sequence ids not in the exposure table")
                values = np.array([f1[i] for i in ids])
                tier = np.array(tier)
                exposed = np.isin(tier, EXPOSED_TIERS)
                for stratum, mask in (("exposed", exposed), ("unexposed", ~exposed),
                                      *((t, tier == t) for t in TIERS), ("all", np.ones(len(ids), bool))):
                    strat_rows.append({"dataset": dataset, "split": split, "split_name": name, "model": model,
                                       "arm": arm, "lr": lr, "n_seeds": len(runs_), "corpus": corpus,
                                       "stratum": stratum, "n_seqs": int(mask.sum()),
                                       "f1_mean": float(values[mask].mean()) if mask.any() else float("nan")})
                ref_key = (model, "full")
                if arm == "full" or ref_key not in chosen or model not in MODEL_CORPUS:
                    continue
                ref = averaged[ref_key]
                common = sorted(set(f1) & set(ref))
                a = np.array([f1[i] for i in common])
                r = np.array([ref[i] for i in common])
                exp_c = np.isin(np.array([tiers[(dataset, split, i, corpus)] for i in common]), EXPOSED_TIERS)
                groups = (family_codes([fam for _, fam in lookup(split_info[split], split, common)])
                          if split_info is not None else None)
                stats = stratum_bootstrap(a - r, exp_c, groups, n_boot)
                nan = float("nan")
                contrast_rows.append({
                    "dataset": dataset, "split": split, "split_name": name, "model": model, "arm": arm,
                    "reference": "full", "lr": lr, "n_seeds": len(runs_), "ref_lr": chosen[ref_key][0],
                    "ref_n_seeds": len(chosen[ref_key][1]), "corpus": corpus,
                    "role": ((AUTHORS_FILE_ROLE if corpus == "rnaernie_authors_file" else SENSITIVITY_ROLE)
                             if sensitivity else "secondary (pre-registered, descriptive; no Holm)" if arm in SECONDARY_ARMS
                             else "exploratory"),
                    "n_exposed": int(exp_c.sum()), "n_unexposed": int((~exp_c).sum()),
                    "f1_arm_exposed": float(a[exp_c].mean()) if exp_c.any() else nan,
                    "f1_ref_exposed": float(r[exp_c].mean()) if exp_c.any() else nan,
                    "f1_arm_unexposed": float(a[~exp_c].mean()) if (~exp_c).any() else nan,
                    "f1_ref_unexposed": float(r[~exp_c].mean()) if (~exp_c).any() else nan,
                    "bootstrap": "family cluster" if groups is not None else "sequence", **stats,
                    "corpus_basis": corpus_basis(corpus)})
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "stratified_f1.csv", strat_rows, STRATIFIED_COLUMNS)
    write_csv(out_dir / "exposure_contrasts.csv", contrast_rows, CONTRAST_COLUMNS)
    (out_dir / "exposure_contrasts.md").write_text(contrast_markdown(dataset, strat_rows, contrast_rows))
    return strat_rows, contrast_rows


def contrast_markdown(dataset: str, strat_rows: list[dict], contrast_rows: list[dict]) -> str:
    lines = [f"# E5 stratified analysis ({dataset})", "",
             "Secondary, descriptive analysis (pre-registered 2026-11-21, README section 9; no Holm). Exposed = "
             "exact/contained or >= 95% identity over >= 80% of the test sequence, against the model's own corpus "
             "(models without pretraining: both corpora, as controls). F1 = seed mean at the val-selected LR "
             "(diverged-run rule applied). Interval: 95% bootstrap (" +
             ("families then sequences" if dataset == "chanrg" else "sequences") + ").", "",
             "## Contrasts with `full` within each stratum", "",
             "| split | model | arm | corpus | n exp / unexp | arm - full, exposed | arm - full, unexposed | "
             "interaction (exp - unexp) | role |", "|---|---|---|---|---|---|---|---|---|"]
    for r in contrast_rows:
        def ci(est, lo, hi):
            return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]" if np.isfinite(est) else "-"
        lines.append(f"| {r['split_name']} | {r['model']} | {r['arm']} | {r['corpus']} | {r['n_exposed']} / "
                     f"{r['n_unexposed']} | {ci(r['contrast_exposed'], r['ci_low_exposed'], r['ci_high_exposed'])} | "
                     f"{ci(r['contrast_unexposed'], r['ci_low_unexposed'], r['ci_high_unexposed'])} | "
                     f"{ci(r['interaction'], r['ci_low_interaction'], r['ci_high_interaction'])} | "
                     f"{r['role'].split(' ')[0]} |")
    lines += ["", "## Seed-mean F1 by stratum", "",
              "| split | model | arm | corpus | exposed (n) | unexposed (n) | all |", "|---|---|---|---|---|---|---|"]
    by = defaultdict(dict)
    for r in strat_rows:
        by[(r["split_name"], r["model"], r["arm"], r["corpus"])][r["stratum"]] = r
    for (split, model, arm, corpus), s in by.items():
        e, u, a = s["exposed"], s["unexposed"], s["all"]
        lines.append(f"| {split} | {model} | {arm} | {corpus} | {e['f1_mean']:.3f} ({e['n_seqs']}) | "
                     f"{u['f1_mean']:.3f} ({u['n_seqs']}) | {a['f1_mean']:.3f} |")
    late = sorted({r["corpus"] for r in strat_rows} - set(CORPORA))
    if late:
        lines += ["", "Corpus basis: " + "; ".join(f"`{c}` {corpus_basis(c)}" for c in late) + "."]
    return "\n".join(lines) + "\n"


# ---- CLI ---------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="exposure tables (downloads the nothing: pass the release files)")
    b.add_argument("--out", type=Path, default=RNA_ROOT / "results" / "exposure")
    b.add_argument("--downloads", type=Path, required=True,
                   help="rnacentral{21,22}_active.fasta.gz, rnacentral{21,22}_rfam_annotations.tsv.gz, "
                        "rfam14.9_Rfam.fa.gz, rfam14.9_Rfam.full_region.gz")
    b.add_argument("--mmseqs", default="mmseqs")
    b.add_argument("--bprna-root", type=Path, default=default_data_root("bprna"))
    b.add_argument("--chanrg-root", type=Path, default=default_data_root("chanrg"))
    b.add_argument("--threads", type=int, default=12)
    b.add_argument("--chunk-residues", type=float, default=CHUNK_RESIDUES)
    b.add_argument("--split-memory", default="12G")
    b.add_argument("--work", type=Path, default=None)
    extra_help = ("extra query set, NAME=PATH.jsonl in rnaft.data.write_split format (repeatable); its rows get "
                  "dataset NAME, split test")
    b.add_argument("--extra", type=parse_extra, action="append", default=[], metavar="NAME=PATH", help=extra_help)
    b.add_argument("--only-extra", action="store_true",
                   help="search only the --extra sets; --out must not hold the standard tables")
    s = sub.add_parser("subset", help="set 2: id lists of the unexposed test sequences and their counts")
    s.add_argument("--table", type=Path, default=RNA_ROOT / "results" / "exposure" / "exposure_sequences.csv")
    s.add_argument("--out", type=Path, default=None, help="default: <table dir>/subsets")
    t = sub.add_parser("trainoverlap", help="overlap of the query sequences with the fine-tuning train/val sets")
    t.add_argument("--out", type=Path, default=RNA_ROOT / "results" / "exposure" / "train_overlap")
    t.add_argument("--mmseqs", default="mmseqs")
    t.add_argument("--bprna-root", type=Path, default=default_data_root("bprna"))
    t.add_argument("--chanrg-root", type=Path, default=default_data_root("chanrg"))
    t.add_argument("--extra", type=parse_extra, action="append", default=[], metavar="NAME=PATH", help=extra_help)
    t.add_argument("--only-extra", action="store_true", help="search only the --extra sets")
    t.add_argument("--chanrg-subsample", type=int, default=TRAIN_SUBSAMPLE,
                   help="also report the family-stratified CHANRG Train subsample of this size (0: off)")
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--split-memory", default="12G",
                   help="MMseqs2 --split-memory-limit (8G does not fit its nucleotide k-mer index)")
    t.add_argument("--max-seqs", type=int, default=TRAIN_OVERLAP_MAX_SEQS)
    t.add_argument("--work", type=Path, default=None)
    a = sub.add_parser("analyze", help="stratified F1 and exposure interaction from run JSONs")
    a.add_argument("--runs-dir", type=Path, required=True)
    a.add_argument("--table", type=Path, default=RNA_ROOT / "results" / "exposure" / "exposure_sequences.csv")
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--train-subsample", type=int, default=None)
    a.add_argument("--data-root", type=Path, default=None)
    a.add_argument("--n-boot", type=int, default=10_000)
    a.add_argument("--exclude-models", default="",
                   help="comma-separated models to leave out (e.g. rnafm while its corpus is not built)")
    a.add_argument("--extra-table", type=Path, action="append", default=[],
                   help="another exposure_sequences.csv merged in (repeatable: RNA-FM's, structRFM's, RNAErnie's, "
                        "from rnaft.exposure_rnafm / _structrfm / _rnaernie build)")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.out, args.downloads, args.mmseqs, args.bprna_root, args.chanrg_root, args.threads,
              int(args.chunk_residues), args.work, args.split_memory, extras_dict(args.extra), args.only_extra)
    elif args.command == "subset":
        out = args.out or args.table.parent / "subsets"
        counts = subsets(args.table, out)
        print(f"wrote {out} ({len(counts)} subset lists)", file=sys.stderr)
    elif args.command == "trainoverlap":
        train_overlap(args.out, args.mmseqs, args.bprna_root, args.chanrg_root, extras_dict(args.extra),
                      args.only_extra, args.threads, args.split_memory, args.chanrg_subsample, args.max_seqs,
                      args.work)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        from rnaft.report import dataset_of, load_runs

        out = args.out or args.table.parent / f"analysis_{dataset_of(load_runs(args.runs_dir))}"
        analyze(args.runs_dir, args.table, out, args.train_subsample, args.data_root, args.n_boot,
                tuple(filter(None, args.exclude_models.split(","))), tuple(args.extra_table))
        print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
