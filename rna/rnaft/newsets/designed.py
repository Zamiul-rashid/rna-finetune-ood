"""Set 3: designed RNAs whose target structures are supported by chemical mapping (docs/newsets_designed.md).

Designed sequences are new at both sequence and family level, so unlike the bpRNA and CHANRG test sets (E5 audit,
README section 6) they cannot be in the pretraining corpora of ERNIE-RNA or RiNALMo, unless a design copies a natural
sequence (see the identity filter and `target_origin` below). A design's target structure is used as the label only
when its own chemical-mapping profile agrees with it, by the source papers' own criteria. The rule was fixed from the
papers before any model was run on these sequences:

tier `strong`  (OpenKnot AI challenge, Townley et al., Science 393:931, 2026; data release OpenKnotAIDesignData)
    1. not a starting-sequence control (method != "Starting sequence");
    2. sequence identity to the target's starting sequence < 0.80 (`seqid`; the paper's filter, which also removes
       the near-natural mutants of natural starting sequences and the M2 single mutants);
    3. SN_filter == 1 (signal-to-noise > 1.0 and > 100 reads; the paper uses signal-to-noise > 1.0, the release
       README asks to ignore SN_filter == 0);
    4. official target OpenKnot score > 90 (the paper's success threshold);
    a design whose structure was solved by cryo-EM (PDB 10ZT, 10ZU, 11EH, 11AG; P20 designs) is strong when it
    passes 1-3 whatever its score. The paper's extra Round 3-4 filter on RibonanzaNet-predicted F1 >= 0.8 is NOT
    applied (it would select designs that a neural predictor folds correctly); `RNet_F1` is kept in meta.csv.
tier `secondary`  (EternaBench-CM, Wayment-Steele et al., Nat Methods 19:1234, 2022; HF mirror)
    1. design name does not mark a natural sequence (Rfam/GenBank accessions, rRNA windows, ncRNA ids);
    2. signal-to-noise > 1.0;
    3. the target has at least one base pair in the design region and no pair leaves it;
    4. >= 50% of the design region has reactivity data;
    5. Eterna Classic Score > 90 over the probed design residues, computed here with the OpenKnot thresholds
       (target-paired residues with reactivity > 0.5 and target-unpaired residues with reactivity < 0.125 count as
       mismatches) after scaling all reactivities so that their 90th percentile is 1.0 (OpenKnotScoreMATLAB README;
       Townley 2026 methods). "Above 90" is the success level of Lee et al., PNAS 111:2122 (2014). The Lee 2014
       thresholds (unpaired > 0.25, paired < 0.5) are kept as a second score column.

The ECS implementation used for the secondary tier is checked against the official per-design scores of the OpenKnot
data (`validation` in provenance.json).

Each design is written twice, with the same id:
    {tier}.jsonl            the design region only: every position was probed and scored, no constant flanks;
    {tier}_construct.jsonl  the whole measured construct (constant 5' hairpin / leader, padding, barcode hairpin,
                            3' tail); meta.csv gives the design region and the flank segments for masking.
Exact duplicates of the design sequence are collapsed (best-supported row kept) and the remaining designs are
clustered with MMseqs2 at 80% identity / 80% coverage; the cluster count is the effective sample size.

CLI: python -m rnaft.newsets.designed build --out OUT --downloads DIR --mmseqs PATH [--threads 4]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rnaft.data import Example, has_pseudoknot, normalize_sequence, parse_dot_bracket, write_split

# ---- sources (pinned) -------------------------------------------------------------------------------------------

OKAI_REPO = "eternagame/OpenKnotAIDesignData"
OKAI_COMMIT = "d4018717c0b3a5c03472d55bcbda5d5ebfd9a926"  # main on 2026-11-21 (release v4.5.3)
OKAI_URL = "https://media.githubusercontent.com/media/{repo}/{commit}/{path}"
OKAI_LICENSE = "Apache-2.0 (repository LICENSE)"
# repo path -> git-lfs sha256 oid (checked after download)
OKAI_FILES = {
    "Data/OpenKnotBench_data.v4.5.3.csv": "61388174d286daf1a06d30b387e555ecdd4beef3b17fd02d8e7918048e838f3f",
    "Data/OK7a_M2R_data.v4.5.1.csv": "00d62f7d39b37e48507ca5a949ec8358121b306b3d680b2976c4369b3038a31b",
    "Data/OK7a_M2_data.v4.5.2.csv": "33b353538c836ed28a366d3f5d5b2ddb10c378108505001ede3ba43781681a83",
    "Targets/Rounds1and2_targets.csv": "aa3ced8fc2af1a56f52bea4958a85ffab0243ed15f5f112cae8aad55292a5d7b",
    "Targets/Round3_targets.csv": "f784e713679ce58ac94f4cf450f57dd1463140526d5d8ca3c69a4db537e274b4",
    "Targets/Round4_targets.csv": "c4cc18923380fe7e044001f7577896f37ed0eb086c6e943553fd687691a7b6e1",
}
# the RMDB depositions of the same four rounds (Townley 2026 data statement); used only to cross-check our scoring
# and construct labels against the per-design scores and full-construct structures stored in the RDAT files
RMDB_URL = "https://github.com/DasLab/rmdb.github.io/releases/download/data-eterna/{entry}.rdat"
RMDB_LICENSE = "CC0 1.0 (rmdb.stanford.edu/about)"
RMDB_OK_ENTRIES = ("OK45LIB_2A3_0000", "OK6LIB_2A3_0000", "OK7ALIB_2A3_0000", "OK7BLIB_2A3_0000", "OK7BLIB_2A3_0001")

EBCM_REPO = "multimolecule/eternabench-cm"
EBCM_REVISION = "6b0b45e1123cbb741e55d2c7e0abaf74f4ec40e8"
EBCM_FILES = ("train.parquet", "test.parquet")
EBCM_LICENSE = ("AGPL-3.0 per the unofficial MultiMolecule mirror card; upstream EternaBench repository MIT, "
                "underlying Cloud Lab RDATs in RMDB CC0")

# cryo-EM structures of P20 ("Kissing multiloops") designs, Townley 2026 Table S6 / data statement
CRYOEM_PDB = ("10ZT", "10ZU", "11EH", "11AG")
CRYOEM_PUZZLE = "P20"
RCSB_FASTA_URL = "https://www.rcsb.org/fasta/entry/{pdb}"
RCSB_LICENSE = "CC0 1.0 (wwPDB data usage policy; not re-checked here)"

# ---- the label rule (fixed before any model prediction; see module docstring) ----------------------------------

OK_SCORE_MIN = 90.0  # strict: target OpenKnot score > 90 (Townley 2026)
SEQID_MAX = 0.80  # strict: identity to the starting sequence < 0.80 (Townley 2026)
SN_MIN = 1.0  # strict: signal-to-noise > 1.0 (Townley 2026; Ribonanza SN_filter)
ECS_MIN = 90.0  # strict: Eterna Classic Score > 90 (Lee 2014 "successful designs (above 90)")
PROBED_MIN = 0.5  # our choice: at least half of the design region has data
PAIRED_MAX = 0.5  # OpenKnot / Eterna classic: paired residue with reactivity above this is a mismatch
UNPAIRED_MIN = 0.125  # ... unpaired residue with reactivity below this is a mismatch
CROSSED_MAX = 0.25  # crossed-pair residues count as good below this (OpenKnotBench README)
LEE_PAIRED_MAX = 0.5  # Lee 2014: a paired residue scores if reactivity < 0.50
LEE_UNPAIRED_MIN = 0.25  # Lee 2014: an unpaired residue scores if reactivity > 0.25
NORM_QUANTILE = 90.0  # reactivities scaled so this percentile is 1.0

MIN_LEN, MAX_LEN = 20, 1024
CLUSTER_ID, CLUSTER_COV = 0.8, 0.8

# constructs
OK_FLANK5 = "GGGAACGACUCGAGUAGAGUCGAAAA"  # OpenKnot 5' constant: hairpin + AAAA
OK_FLANK5_STRUCTURE = ".....((((((.....))))))...."
TAIL3 = "AAAGAAACAACAACAACAAC"  # 3' constant (Tail2) shared by Cloud Lab and OpenKnot constructs
OK_LINKER = 1  # one A between the barcode hairpin and the tail in the OpenKnot RDAT structures
BARCODE_LOOP = 4
BARCODE_STEMS = (4, 16)
WOBBLE = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}

# OpenKnot targets that come from natural RNA: PDB / Pseudobase / Rfam / RNAcentral sources (Tables S4, S5 and
# the Targets/*.csv files), and W12 / W13, the two Round 1-2 targets "scanned from natural RNA" (Townley 2026
# methods; identified by their titles "S. aureus" and "S. tuberosum" -- an inference, not stated per target)
NATURAL_SOURCE = re.compile(r"^\d[A-Za-z0-9]{3}\b|^PKB\d+|^RF\d{5}|^URS[0-9A-F]{8,}", re.I)
NATURAL_FROM_NAME = ("W12", "W13")

# EternaBench-CM design names that mark natural sequences (Rfam seeds, GenBank windows, rRNA windows, ncRNA ids)
NATURAL_NAME = re.compile(
    r"RF\d{5}|[A-Z]{1,6}_?\d{5,}\.\d+\s*[_/:]\s*\d+-\d+|\bE\.?\s?coli\s*:\s*\d+-\d+|^\d+s(sc)?;|^ncRNA_\d+", re.I)

TIERS = ("strong", "secondary")


# ---- small utilities ----------------------------------------------------------------------------------------------

def log(msg: str, handle=None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if handle is not None:
        handle.write(line + "\n")
        handle.flush()


def file_digests(path: Path) -> dict[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "bytes": path.stat().st_size}


def fetch(url: str, dest: Path) -> None:
    """Download url to dest (atomic); no credentials are ever sent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "rnaft-newsets/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    tmp.replace(dest)


def pair_table(pairs: np.ndarray, length: int) -> np.ndarray:
    """partner[i] = j for paired i, -1 otherwise."""
    partner = np.full(length, -1, dtype=np.int64)
    if len(pairs):
        partner[pairs[:, 0]] = pairs[:, 1]
        partner[pairs[:, 1]] = pairs[:, 0]
    return partner


def crossed_residues(pairs: np.ndarray, length: int) -> np.ndarray:
    """Boolean mask of residues in a pair that crosses another pair (i < k < j < l)."""
    mask = np.zeros(length, dtype=bool)
    if len(pairs) < 2:
        return mask
    i, j = pairs[:, 0][:, None], pairs[:, 1][:, None]
    k, l = pairs[:, 0][None, :], pairs[:, 1][None, :]
    cross = ((i < k) & (k < j) & (j < l)) | ((k < i) & (i < l) & (l < j))
    hit = cross.any(axis=1)
    mask[pairs[hit, 0]] = True
    mask[pairs[hit, 1]] = True
    return mask


def structure_of(pairs: np.ndarray, length: int) -> str:
    """Dot-bracket with () for a nested layer and [] {} <> for further layers (greedy layering)."""
    chars = ["."] * length
    layers: list[list[tuple[int, int]]] = []
    for i, j in sorted(map(tuple, np.asarray(pairs).tolist())):
        for layer in layers:
            if not any(a < i < b < j or i < a < j < b for a, b in layer):
                layer.append((i, j))
                break
        else:
            layers.append([(i, j)])
    for layer, (op, cl) in zip(layers, ("()", "[]", "{}", "<>")):
        for i, j in layer:
            chars[i], chars[j] = op, cl
    if len(layers) > 4:
        raise ValueError("more than four pseudoknot layers")
    return "".join(chars)


# ---- scoring ------------------------------------------------------------------------------------------------------

def mapping_scores(reactivity: np.ndarray, pairs: np.ndarray, start: int, end: int) -> dict[str, float]:
    """Agreement of one reactivity profile with a target over residues start..end-1 (0-based) that have data.

    `pairs` index the same coordinates as `reactivity`. Returns ecs (Eterna Classic Score, OpenKnot thresholds),
    ecs_lee2014 (Lee 2014 thresholds), cpq (crossed-pair quality: crossed-pair residues with reactivity < 0.25),
    openknot (mean of ecs and cpq; nan when the target has no crossed pair), probed (residues with data) and
    probed_frac.
    """
    length = len(reactivity)
    paired = pair_table(pairs, length) >= 0
    crossed = crossed_residues(pairs, length)
    idx = np.arange(start, end)
    r = np.asarray(reactivity, dtype=float)[idx]
    have = np.isfinite(r)
    idx, r = idx[have], r[have]
    out = {"probed": int(len(idx)), "probed_frac": len(idx) / max(end - start, 1)}
    if not len(idx):
        return out | {"ecs": math.nan, "ecs_lee2014": math.nan, "cpq": math.nan, "openknot": math.nan}
    p = paired[idx]
    bad = np.where(p, r > PAIRED_MAX, r < UNPAIRED_MIN)
    lee_good = np.where(p, r < LEE_PAIRED_MAX, r > LEE_UNPAIRED_MIN)
    out["ecs"] = 100.0 * float(1.0 - bad.mean())
    out["ecs_lee2014"] = 100.0 * float(lee_good.mean())
    c = crossed[idx]
    out["cpq"] = 100.0 * float((r[c] < CROSSED_MAX).mean()) if c.any() else math.nan
    out["openknot"] = (out["ecs"] + out["cpq"]) / 2 if c.any() else math.nan
    return out


def normalization_scale(profiles: list[np.ndarray], quantile: float = NORM_QUANTILE) -> float:
    """The value of the given percentile over all finite reactivities (divide by it to set that percentile to 1)."""
    values = np.concatenate([np.asarray(p, dtype=float)[np.isfinite(p)] for p in profiles])
    return float(np.percentile(values, quantile))


# ---- RDAT ---------------------------------------------------------------------------------------------------------

def parse_annotation(field_text: str) -> tuple[str, str]:
    """Split one RDAT annotation 'key:value'. Eterna scores and signal_to_noise keep their last field as the value
    ('Eterna:score:target_openknot_score:94.6', 'signal_to_noise:medium:4.8' -> key 'signal_to_noise');
    other 'Eterna:' fields split after the second colon; everything else after the first."""
    if field_text.startswith("Eterna:score:"):
        key, _, value = field_text.rpartition(":")
    elif field_text.startswith("signal_to_noise:"):
        key, value = "signal_to_noise", field_text.rpartition(":")[2]
    elif field_text.startswith("Eterna:"):
        parts = field_text.split(":", 2)
        key, value = ":".join(parts[:2]), parts[2] if len(parts) > 2 else ""
    else:
        key, _, value = field_text.partition(":")
    return key, value


def parse_rdat(lines, reactivity: bool = True) -> dict:
    """Parse RDAT text (v0.3x): header fields, SEQPOS and per-construct annotations (and reactivities).

    Returns {"name", "offset", "seqpos": [int], "entries": [{"annotations": {...}, "reactivity": array|None}]}.
    REACTIVITY values are aligned with SEQPOS (1-based sequence positions, possibly prefixed by the residue letter).
    """
    out: dict = {"name": None, "offset": 0, "seqpos": [], "entries": []}
    entries: dict[int, dict] = {}
    for raw in lines:
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        head, _, rest = line.partition("\t")
        head = head.strip()
        if head == "NAME":
            out["name"] = rest.strip()
        elif head == "OFFSET":
            out["offset"] = int(rest.strip() or 0)
        elif head == "SEQPOS":
            out["seqpos"] = [int(re.sub(r"^[A-Za-z]", "", tok)) for tok in rest.split()]
        elif head.startswith("ANNOTATION_DATA:"):
            k = int(head.split(":")[1])
            ann = {}
            for item in rest.split("\t"):
                item = item.strip()
                if item:
                    key, value = parse_annotation(item)
                    ann[key] = value
            entries.setdefault(k, {"annotations": {}, "reactivity": None})["annotations"] = ann
        elif reactivity and head.startswith("REACTIVITY:"):
            k = int(head.split(":")[1])
            vals = np.array([float(v) if v.lower() != "nan" else np.nan for v in rest.split()], dtype=float)
            entries.setdefault(k, {"annotations": {}, "reactivity": None})["reactivity"] = vals
    out["entries"] = [entries[k] for k in sorted(entries)]
    return out


# ---- constructs, flanks, barcodes ---------------------------------------------------------------------------------

def barcode_from_pairs(pairs: np.ndarray, length: int, tail_len: int = len(TAIL3), max_gap: int = 6):
    """The barcode hairpin of a construct whose target covers it: the helix closed by the last paired residue
    before the 3' tail, if that residue lies within max_gap of the tail and the helix is self-contained.
    Returns (start, end) half-open or None."""
    if not len(pairs):
        return None
    tail_start = length - tail_len
    partner = pair_table(pairs, length)
    before = np.nonzero(partner[:tail_start] >= 0)[0]
    if not len(before):
        return None
    j = int(before[-1])
    if j < tail_start - 1 - max_gap or partner[j] > j:
        return None
    i = int(partner[j])
    inside = partner[i:j + 1]
    if np.any((inside >= 0) & ((inside < i) | (inside > j))):
        return None
    return i, j + 1


def barcode_by_complementarity(seq: str, end: int, loop: int = BARCODE_LOOP, stems=BARCODE_STEMS, floor: int = 0):
    """The longest perfect hairpin (Watson-Crick or GU stem, `loop`-nt loop) ending just before `end`, starting at or
    after `floor`. Returns (start, stem) or None."""
    for stem in range(stems[1], stems[0] - 1, -1):
        start = end - 2 * stem - loop
        if start < floor:
            continue
        if all((seq[start + t], seq[end - 1 - t]) in WOBBLE for t in range(stem)):
            return start, stem
    return None


def openknot_construct_pairs(seq: str, design_start: int, design_end: int,
                             design_pairs: np.ndarray) -> tuple[np.ndarray, dict]:
    """Full-construct target for an OpenKnot row: the constant 5' hairpin, the design target and the barcode
    hairpin (found by complementarity before the linker and 3' tail). Returns pairs and the segment map."""
    length = len(seq)
    pairs = [tuple(p) for p in (np.asarray(design_pairs).reshape(-1, 2) + design_start).tolist()]
    seg: dict = {"flank5": None, "barcode": None, "tail": None}
    if seq.startswith(OK_FLANK5):
        pairs += [tuple(p) for p in parse_dot_bracket(OK_FLANK5_STRUCTURE).tolist()]
        seg["flank5"] = (0, len(OK_FLANK5))
    if seq.endswith(TAIL3):
        tail_start = length - len(TAIL3)
        seg["tail"] = (tail_start - OK_LINKER, length)
        found = barcode_by_complementarity(seq, tail_start - OK_LINKER, floor=design_end)
        if found:
            start, stem = found
            end = tail_start - OK_LINKER
            pairs += [(start + t, end - 1 - t) for t in range(stem)]
            seg["barcode"] = (start, end)
    out = np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2)
    return out, seg


# ---- candidates ---------------------------------------------------------------------------------------------------

@dataclass
class Candidate:
    """One measured design, before the label rule."""

    id: str
    source: str  # "openknot" | "eternabench_cm"
    construct: str  # full measured sequence (normalised)
    construct_pairs: np.ndarray
    design_start: int  # 0-based, half-open design region in the construct
    design_end: int
    info: dict = field(default_factory=dict)
    tier: str | None = None  # after the rule
    reasons: list[str] = field(default_factory=list)  # failed criteria
    profile: np.ndarray | None = field(default=None, repr=False)  # normalised reactivity, construct coordinates

    @property
    def design(self) -> str:
        return self.construct[self.design_start:self.design_end]

    @property
    def design_pairs(self) -> np.ndarray:
        p = self.construct_pairs
        inside = (p[:, 0] >= self.design_start) & (p[:, 1] < self.design_end)
        return (p[inside] - self.design_start).astype(np.int32)


def openknot_rule(info: dict) -> list[str]:
    """Failed strong-tier criteria of one OpenKnot row (empty list = strong)."""
    fails = ["bad_structure"] if info.get("bad_structure") else []
    if info["method"] == "Starting sequence":
        fails.append("starting_sequence")
    if not (info["seqid"] < SEQID_MAX):  # nan fails
        fails.append("seqid_ge_0.8")
    if info["SN_filter"] != 1:
        fails.append("sn_filter")
    if not (info["n_pairs_design"] > 0):
        fails.append("no_pairs")
    if not (MIN_LEN <= info["design_len"] <= MAX_LEN):
        fails.append("length")
    info["strong_by"] = "openknot_score"
    if not (info["openknot_score"] > OK_SCORE_MIN):
        if info.get("cryoem_pdb"):
            info["strong_by"] = "cryo-EM"
        else:
            fails.append("openknot_score_le_90")
    return fails


def eternabench_rule(info: dict) -> list[str]:
    """Failed secondary-tier criteria of one EternaBench-CM row (empty list = secondary)."""
    fails = ["bad_structure"] if info.get("bad_structure") else []
    if info["natural_name"]:
        fails.append("natural_name")
    if not (info["signal_to_noise"] > SN_MIN):
        fails.append("sn")
    if info["pairs_cross_region"]:
        fails.append("pairs_cross_region")
    if not (info["n_pairs_design"] > 0):
        fails.append("no_pairs")
    if not (MIN_LEN <= info["design_len"] <= MAX_LEN):
        fails.append("length")
    if not (info["probed_frac"] >= PROBED_MIN):
        fails.append("probed_lt_0.5")
    if not (info["ecs"] > ECS_MIN):  # nan fails
        fails.append("ecs_le_90")
    return fails


def target_origins(targets: dict[str, list[dict]], starts: dict[str, str]) -> dict[str, dict]:
    """puzzle -> {"title", "source", "origin"} by matching each puzzle's starting sequence to the Targets tables."""
    rows = []
    for name, table in targets.items():
        for row in table:
            seq = row.get("Starting sequence") or row.get("Sequence") or ""
            title = row.get("Title") or row.get("Source") or ""
            source = row.get("Source") or ""
            rows.append((normalize_sequence(seq.strip()), title.strip(), source.strip(), row.get("ID", "").strip()))
    out = {}
    for puzzle, start in starts.items():
        match = [r for r in rows if r[0] and (r[0] == start or r[3] == puzzle)]
        if not match:  # W09: the released starting sequence carries one extra A
            match = [r for r in rows if r[0] and (r[0].startswith(start) or start.startswith(r[0]))]
        if not match:
            out[puzzle] = {"title": "", "source": "", "origin": "unknown"}
            continue
        _, title, source, _ = match[0]
        src = source.removeprefix("Eterna ").strip()
        natural = bool(NATURAL_SOURCE.search(src)) or puzzle in NATURAL_FROM_NAME
        out[puzzle] = {"title": title, "source": source, "origin": "natural" if natural else "synthetic"}
    return out


def contains_split(design: str, target: str, min_piece: int = 20, max_gap: int = 4) -> bool:
    """True if `design` occurs in `target` whole, or as an ordered 5' and 3' piece (each >= min_piece nt) with at
    most max_gap design residues between them replaced (the cryo-EM constructs insert a scaffold into one loop)."""
    if design in target:
        return True
    for k in range(min_piece, len(design) - min_piece + 1):
        ia = target.find(design[:k])
        if ia < 0:
            break
        for gap in range(max_gap + 1):
            tail = design[k + gap:]
            if len(tail) >= min_piece and target.find(tail, ia + k) >= 0:
                return True
    return False


def read_fasta(text: str) -> dict[str, str]:
    out, name = {}, None
    for line in text.splitlines():
        if line.startswith(">"):
            name = line[1:].split("|")[0].strip()
            out[name] = ""
        elif name:
            out[name] += line.strip()
    return out


def load_openknot(downloads: Path, cryoem: dict[str, str], logf=None) -> tuple[list[Candidate], dict]:
    """Candidates from OpenKnotBench_data (all four rounds), with official and recomputed scores."""
    import pandas as pd

    base = downloads / "okai"
    path = base / "OpenKnotBench_data.v4.5.3.csv"
    head = pd.read_csv(path, nrows=0).columns
    react_cols = [c for c in head if c.startswith("reactivity_") and not c.startswith("reactivity_error")]
    meta_cols = ["id", "sequence", "reads", "signal_to_noise", "SN_filter", "round", "puzzle", "method",
                 "target_openknot_score", "sub_start", "sub_end", "design_sequence", "target_structure", "RNet_F1",
                 "seqid", "eterna_id", "eterna_author", "eterna_title", "dataset_name"]
    df = pd.read_csv(path, usecols=meta_cols + react_cols, low_memory=False,
                     dtype={c: "float32" for c in react_cols} | {"eterna_author": str, "eterna_title": str})
    log(f"openknot: {len(df)} rows", logf)
    react = df[react_cols].to_numpy(dtype=np.float32)

    targets = {}
    for name in ("Rounds1and2_targets.csv", "Round3_targets.csv", "Round4_targets.csv"):
        with open(base / name, newline="") as handle:
            targets[name] = list(csv.DictReader(handle))
    starts = {p: normalize_sequence(s) for p, s in
              df[df.method == "Starting sequence"].groupby("puzzle").design_sequence.first().items()}
    origins = target_origins(targets, starts)

    m2r = m2r_support(base / "OK7a_M2R_data.v4.5.1.csv")
    m2 = m2_support(base / "OK7a_M2_data.v4.5.2.csv")

    cands = []
    for k, row in enumerate(df.itertuples(index=False)):
        seq = normalize_sequence(row.sequence)
        s0, e0 = int(row.sub_start) - 1, int(row.sub_end)
        design = normalize_sequence(row.design_sequence)
        if seq[s0:e0] != design:
            raise ValueError(f"openknot row {k}: design_sequence does not match sequence[sub_start-1:sub_end]")
        try:
            dpairs, bad = parse_dot_bracket(row.target_structure, row.id), False
        except ValueError:  # a few upstream targets have unbalanced brackets
            dpairs, bad = np.zeros((0, 2), dtype=np.int32), True
        cpairs, seg = openknot_construct_pairs(seq, s0, e0, dpairs)
        prof = react[k, :len(seq)]
        sc = mapping_scores(prof, cpairs, s0, e0)
        cid = f"ok_r{int(row.round)}_{row.puzzle}_{k:05d}"
        pdb = cryoem.get(design) if row.puzzle == CRYOEM_PUZZLE else None
        info = {
            "source": "openknot", "round": int(row.round), "puzzle": row.puzzle, "method": row.method,
            "upstream_id": row.id, "eterna_id": None if pd.isna(row.eterna_id) else int(row.eterna_id),
            "author": None if pd.isna(row.eterna_author) else row.eterna_author,
            "title": None if pd.isna(row.eterna_title) else row.eterna_title,
            "dataset_name": row.dataset_name, "reads": int(row.reads), "signal_to_noise": float(row.signal_to_noise),
            "SN_filter": int(row.SN_filter), "openknot_score": float(row.target_openknot_score),
            "seqid": float(row.seqid), "RNet_F1": float(row.RNet_F1),
            "target_title": origins.get(row.puzzle, {}).get("title", ""),
            "target_source": origins.get(row.puzzle, {}).get("source", ""),
            "target_origin": origins.get(row.puzzle, {}).get("origin", "unknown"),
            "bad_structure": bad, "cryoem_pdb": pdb, "m2r_median_rescue": m2r.get(design, (math.nan, 0))[0],
            "m2r_n_double": m2r.get(design, (math.nan, 0))[1], "m2_f1": m2.get(design, math.nan),
            "flank5": seg["flank5"], "barcode": seg["barcode"], "tail": seg["tail"],
            "target_covers": "5' hairpin, design, barcode hairpin (constructed; padding and tail unpaired)",
            **{f"{key}_ours": value for key, value in sc.items()},
        }
        cands.append(Candidate(cid, "openknot", seq, cpairs, s0, e0, info, profile=prof))
    return cands, {"targets": origins}


def m2r_support(path: Path) -> dict[str, tuple[float, int]]:
    """design sequence -> (median rescue factor over double mutants with SN_filter 1, count), per puzzle x method."""
    import pandas as pd

    cols = ["sequence", "SN_filter", "puzzle", "method", "sub_start", "sub_end", "mutA", "mutB", "rescue_factor"]
    df = pd.read_csv(path, usecols=cols)
    out = {}
    for (_, _), grp in df.groupby(["puzzle", "method"]):
        wt = grp[grp.mutA.isna() & grp.mutB.isna()]
        dbl = grp[grp.mutB.notna() & grp.rescue_factor.notna() & (grp.SN_filter == 1)]
        if not len(dbl):
            continue
        value = (float(dbl.rescue_factor.median()), int(len(dbl)))
        for seq, a, b in zip(wt.sequence, wt.sub_start, wt.sub_end):
            out[normalize_sequence(seq)[int(a) - 1:int(b)]] = value
    return out


def m2_support(path: Path) -> dict[str, float]:
    """design sequence -> M2_F1 (ShapeKnots structure from the mutate-and-map Z-score map vs the target)."""
    import pandas as pd

    cols = ["sequence", "sub_start", "sub_end", "mutA", "M2_F1"]
    df = pd.read_csv(path, usecols=cols)
    wt = df[df.mutA.isna() & df.M2_F1.notna()]
    return {normalize_sequence(s)[int(a) - 1:int(b)]: float(f) for s, a, b, f in
            zip(wt.sequence, wt.sub_start, wt.sub_end, wt.M2_F1)}


def load_eternabench(downloads: Path, logf=None) -> tuple[list[Candidate], dict]:
    """Candidates from the EternaBench-CM mirror (both files), scored with the Eterna Classic Score."""
    import pandas as pd

    frames = []
    for name in EBCM_FILES:
        frames.append(pd.read_parquet(ebcm_path(downloads, name)).assign(hf_file=name))
    df = pd.concat(frames, ignore_index=True)
    log(f"eternabench-cm: {len(df)} rows", logf)
    profiles = []
    for seq, r in zip(df.sequence, df.reactivity):
        r = np.asarray(r, dtype=float).copy()
        r[len(seq) - len(TAIL3):] = np.nan  # the mirror pads the unprobed 3' tail with zeros
        profiles.append(r)
    scale = normalization_scale(profiles)
    log(f"eternabench-cm: {NORM_QUANTILE:.0f}th percentile of reactivity = {scale:.4f} (divided out)", logf)
    cands = []
    for k, row in enumerate(df.itertuples(index=False)):
        seq = normalize_sequence(row.sequence)
        try:
            pairs, bad = parse_dot_bracket(row.secondary_structure, row.id), False
        except ValueError:
            pairs, bad = np.zeros((0, 2), dtype=np.int32), True
        length = len(seq)
        bc = barcode_from_pairs(pairs, length)
        tail = (length - len(TAIL3), length) if seq.endswith(TAIL3) else None
        d_end = bc[0] if bc else (tail[0] if tail else length)
        cross = bool(np.any((pairs[:, 0] < d_end) & (pairs[:, 1] >= d_end))) if len(pairs) else False
        prof = (profiles[k] / scale).astype(np.float32)
        sc = mapping_scores(prof, pairs, 0, d_end)
        stem = f"{row.hf_file.split('.')[0]}_{row.id}"
        cid = "ebcm_" + re.sub(r"[^A-Za-z0-9_.-]", "_", stem)
        info = {
            "source": "eternabench_cm", "hf_file": row.hf_file, "upstream_id": row.id, "title": row.design,
            "natural_name": bool(NATURAL_NAME.search(str(row.design or ""))),
            "signal_to_noise": float(row.signal_to_noise), "pairs_cross_region": cross, "bad_structure": bad,
            "flank5": None, "barcode": bc, "tail": tail,
            "target_covers": "whole construct as deposited (leader, design, barcode hairpin; tail unpaired)",
            "target_origin": "player design",
            **sc,
        }
        cands.append(Candidate(cid, "eternabench_cm", seq, pairs, 0, d_end, info, profile=prof))
    ids = [c.id for c in cands]
    if len(set(ids)) != len(ids):
        raise ValueError("eternabench-cm ids are not unique")
    return cands, {"reactivity_scale": scale}


def ebcm_path(downloads: Path, name: str) -> Path:
    return downloads / "hf" / "eternabench-cm" / name


# ---- rule, dedup, clustering --------------------------------------------------------------------------------------

def finish_info(c: Candidate) -> None:
    """Fields both sources share, computed from the design region."""
    dp = c.design_pairs
    c.info["design_len"] = c.design_end - c.design_start
    c.info["construct_len"] = len(c.construct)
    c.info["n_pairs_design"] = int(len(dp))
    c.info["n_pairs_construct"] = int(len(c.construct_pairs))
    c.info["has_pseudoknot"] = bool(len(dp) and has_pseudoknot(dp))
    c.info["frac_N"] = c.design.count("N") / max(len(c.design), 1)


def apply_rule(c: Candidate) -> None:
    finish_info(c)
    if c.source == "openknot":
        c.reasons = openknot_rule(c.info)
        c.tier = None if c.reasons else "strong"
    else:
        c.reasons = eternabench_rule(c.info)
        c.tier = None if c.reasons else "secondary"


def support_key(c: Candidate) -> tuple:
    """Sort key: best-supported first (strong before secondary, cryo-EM first, higher score, higher S/N)."""
    score = c.info.get("openknot_score") if c.source == "openknot" else c.info.get("ecs")
    return (TIERS.index(c.tier), 0 if c.info.get("cryoem_pdb") else 1, -(score or 0.0),
            -(c.info.get("signal_to_noise") or 0.0), c.id)


def dedup(cands: list[Candidate]) -> tuple[list[Candidate], dict]:
    """Collapse identical design sequences among labelled candidates, keeping the best-supported one; count the
    duplicates and those whose target differs from the kept one."""
    groups: dict[str, list[Candidate]] = {}
    for c in cands:
        groups.setdefault(c.design, []).append(c)
    kept, conflicts = [], 0
    for seq, grp in groups.items():
        grp.sort(key=support_key)
        best = grp[0]
        best.info["dup_count"] = len(grp) - 1
        best.info["dup_ids"] = ";".join(g.id for g in grp[1:])
        n_conf = sum(not np.array_equal(g.design_pairs, best.design_pairs) for g in grp[1:])
        best.info["dup_target_conflicts"] = n_conf
        conflicts += n_conf
        kept.append(best)
    kept.sort(key=lambda c: (TIERS.index(c.tier), c.id))
    return kept, {"duplicates_removed": len(cands) - len(kept), "duplicates_with_other_target": conflicts}


def mmseqs_cluster(seqs: dict[str, str], mmseqs: str, work: Path, threads: int, logf=None) -> dict[str, str]:
    """id -> representative id, MMseqs2 `cluster` at CLUSTER_ID identity and CLUSTER_COV coverage of both
    sequences (--cov-mode 0), nucleotide databases."""
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "in.fasta"
    fasta.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))
    db, clu, tsv, tmp = work / "db", work / "clu", work / "clu.tsv", work / "tmp"
    for p in work.glob("clu*"):
        p.unlink() if p.is_file() else shutil.rmtree(p)
    cmds = [
        [mmseqs, "createdb", fasta, db, "--dbtype", "2"],
        [mmseqs, "cluster", db, clu, tmp, "--min-seq-id", CLUSTER_ID, "-c", CLUSTER_COV, "--cov-mode", "0",
         "--threads", threads],
        [mmseqs, "createtsv", db, db, clu, tsv, "--threads", threads],
    ]
    for cmd in cmds:
        cmd = [str(x) for x in cmd]
        log("$ " + " ".join(cmd), logf)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"mmseqs failed: {' '.join(cmd)}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    rep = {}
    for line in tsv.read_text().splitlines():
        a, b = line.split("\t")[:2]
        rep[b] = a
    missing = set(seqs) - set(rep)
    if missing:
        raise RuntimeError(f"mmseqs left {len(missing)} sequences unclustered")
    return rep


def assign_clusters(kept: list[Candidate], rep: dict[str, str]) -> dict:
    reps = sorted(set(rep.values()))
    cid = {r: f"c{n:05d}" for n, r in enumerate(reps)}
    sizes: dict[str, int] = {}
    for c in kept:
        sizes[rep[c.id]] = sizes.get(rep[c.id], 0) + 1
    for c in kept:
        c.info["cluster_id"] = cid[rep[c.id]]
        c.info["cluster_rep"] = rep[c.id]
        c.info["is_representative"] = rep[c.id] == c.id
        c.info["cluster_size"] = sizes[rep[c.id]]
    return {"n_clusters": len(reps)}


# ---- downloads ----------------------------------------------------------------------------------------------------

def download_all(downloads: Path, logf=None, offline: bool = False) -> dict:
    """Fetch every source into `downloads` (skipping files already there) and return their provenance."""
    prov: dict = {"openknot_ai_design_data": [], "rmdb": [], "eternabench_cm": [], "rcsb": []}
    retrieved = time.strftime("%Y-%m-%d")
    for path, sha in OKAI_FILES.items():
        dest = downloads / "okai" / Path(path).name
        url = OKAI_URL.format(repo=OKAI_REPO, commit=OKAI_COMMIT, path=path)
        if not dest.exists():
            if offline:
                raise FileNotFoundError(dest)
            log(f"download {url}", logf)
            fetch(url, dest)
        dig = file_digests(dest)
        if dig["sha256"] != sha:
            raise ValueError(f"{dest}: sha256 {dig['sha256']} != pinned git-lfs oid {sha}")
        prov["openknot_ai_design_data"].append({"url": url, "file": dest.name, **dig})
    for entry in RMDB_OK_ENTRIES:
        dest = downloads / "rmdb" / f"{entry}.rdat"
        url = RMDB_URL.format(entry=entry)
        if not dest.exists():
            if offline:
                raise FileNotFoundError(dest)
            log(f"download {url}", logf)
            fetch(url, dest)
        prov["rmdb"].append({"url": url, "file": dest.name, **file_digests(dest)})
    for name in EBCM_FILES:
        dest = ebcm_path(downloads, name)
        url = f"https://huggingface.co/datasets/{EBCM_REPO}/resolve/{EBCM_REVISION}/{name}"
        if not dest.exists():
            if offline:
                raise FileNotFoundError(dest)
            log(f"download {url} (anonymous)", logf)
            fetch(url, dest)
        prov["eternabench_cm"].append({"url": url, "file": name, **file_digests(dest)})
    for pdb in CRYOEM_PDB:
        dest = downloads / "rcsb" / f"{pdb}.fasta"
        url = RCSB_FASTA_URL.format(pdb=pdb)
        if not dest.exists():
            if offline:
                raise FileNotFoundError(dest)
            log(f"download {url}", logf)
            fetch(url, dest)
        prov["rcsb"].append({"url": url, "file": dest.name, **file_digests(dest)})
    prov["retrieved"] = retrieved
    return prov


def cryoem_designs(downloads: Path, okai_csv: Path) -> tuple[dict[str, str], dict]:
    """P20 design sequence -> PDB id, for designs found (whole or split by the scaffold insertion) in the deposited
    cryo-EM construct sequences."""
    import pandas as pd

    pdb_seq = {}
    for pdb in CRYOEM_PDB:
        fasta = read_fasta((downloads / "rcsb" / f"{pdb}.fasta").read_text())
        pdb_seq[pdb] = normalize_sequence(next(iter(fasta.values())))
    df = pd.read_csv(okai_csv, usecols=["puzzle", "method", "design_sequence"], low_memory=False)
    p20 = df[(df.puzzle == CRYOEM_PUZZLE) & (df.method != "Starting sequence")]
    out, found = {}, {}
    for design, method in zip(p20.design_sequence, p20.method):
        design = normalize_sequence(design)
        for pdb, seq in pdb_seq.items():
            if contains_split(design, seq):
                out[design] = pdb
                found.setdefault(pdb, set()).add(method)
    return out, {pdb: sorted(found.get(pdb, [])) for pdb in CRYOEM_PDB}


# ---- validation of our scoring against the official scores ---------------------------------------------------------

def validate_scoring(ok_cands: list[Candidate], downloads: Path, logf=None) -> dict:
    """Agreement of our recomputed scores with (a) the official target OpenKnot scores of the release and (b) the
    per-design Eterna Classic Scores in the RMDB RDATs; and of our constructed full-construct targets with the RDAT
    structures."""
    out: dict = {}
    ours = np.array([c.info["openknot_ours"] for c in ok_cands], dtype=float)
    official = np.array([c.info["openknot_score"] for c in ok_cands], dtype=float)
    out["openknot_vs_release"] = agreement(ours, official)
    by_seq = {c.construct: c for c in ok_cands}
    ecs_ours, ecs_rdat, same_struct, n_struct = [], [], 0, 0
    for entry in RMDB_OK_ENTRIES:
        with open(downloads / "rmdb" / f"{entry}.rdat") as handle:
            rdat = parse_rdat(handle, reactivity=False)
        for e in rdat["entries"]:
            ann = e["annotations"]
            c = by_seq.get(normalize_sequence(ann.get("sequence", "")))
            if c is None:
                continue
            st = ann.get("structure", "")
            if st and set(st) - {"."} and len(st) == len(c.construct):
                n_struct += 1
                same_struct += np.array_equal(parse_dot_bracket(st), c.construct_pairs)
            if "Eterna:score:target_eterna_classic_score" in ann:
                ecs_rdat.append(float(ann["Eterna:score:target_eterna_classic_score"]))
                ecs_ours.append(c.info["ecs_ours"])
    out["ecs_vs_rmdb"] = agreement(np.array(ecs_ours), np.array(ecs_rdat))
    out["construct_structure_vs_rmdb"] = {"n": n_struct, "identical": same_struct,
                                          "frac_identical": same_struct / max(n_struct, 1)}
    log(f"validation: {json.dumps(out)}", logf)
    return out


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return {"n": int(len(a))}
    d = np.abs(a - b)
    return {"n": int(len(a)), "pearson": float(np.corrcoef(a, b)[0, 1]), "median_abs_diff": float(np.median(d)),
            "mean_abs_diff": float(d.mean()), "frac_within_1": float((d <= 1).mean()),
            "frac_within_5": float((d <= 5).mean()),
            "same_side_of_90": float(((a > 90) == (b > 90)).mean())}


def wrong_target_check(cands: list[Candidate], metric: str, true_key: str, score_reason: str, group,
                       threshold: float, seed: int = 0) -> dict:
    """Specificity of the score threshold: score each eligible profile (one failing at most the score criterion)
    against the target of a random other design with the same construct length and design region but another
    group (puzzle / target structure), and compare pass rates with the true and the wrong target."""
    rng = np.random.default_rng(seed)
    elig = [c for c in cands if c.profile is not None and set(c.reasons) <= {score_reason}]
    pools: dict[tuple, list[Candidate]] = {}
    for c in elig:
        pools.setdefault((len(c.construct), c.design_start, c.design_end), []).append(c)
    key = {c.id: group(c) for c in elig}
    true_s, wrong_s = [], []
    for c in elig:
        pool = pools[(len(c.construct), c.design_start, c.design_end)]
        other = None
        for _ in range(20):  # rejection sampling of a design from another group
            o = pool[int(rng.integers(len(pool)))]
            if key[o.id] != key[c.id]:
                other = o
                break
        if other is None:
            continue
        if np.array_equal(other.design_pairs, c.design_pairs):
            continue
        s = mapping_scores(c.profile, other.design_pairs + c.design_start, c.design_start, c.design_end)[metric]
        if math.isfinite(s) and math.isfinite(c.info[true_key]):
            true_s.append(c.info[true_key])
            wrong_s.append(s)
    t, w = np.array(true_s), np.array(wrong_s)
    if not len(t):
        return {"n": 0}
    return {"n": int(len(t)), "metric": metric, "threshold": threshold,
            "pass_true_target": float((t > threshold).mean()), "pass_wrong_target": float((w > threshold).mean()),
            "median_true": float(np.median(t)), "median_wrong": float(np.median(w))}


# ---- outputs ------------------------------------------------------------------------------------------------------

META_COLUMNS = (
    "id", "tier", "source", "strong_by", "round", "puzzle", "method", "hf_file", "upstream_id", "eterna_id", "author",
    "title", "target_title", "target_source", "target_origin", "design_len", "construct_len", "design_start",
    "design_end", "flank5_start", "flank5_end", "barcode_start", "barcode_end", "tail_start", "tail_end",
    "target_covers", "n_pairs_design", "n_pairs_construct", "has_pseudoknot", "frac_N", "reads", "signal_to_noise",
    "SN_filter", "openknot_score", "openknot_ours", "ecs_ours", "cpq_ours", "ecs_lee2014_ours", "probed_frac_ours",
    "ecs", "ecs_lee2014", "cpq", "probed_frac", "seqid", "RNet_F1", "m2_f1", "m2r_median_rescue", "m2r_n_double",
    "cryoem_pdb", "natural_name", "dup_count", "dup_target_conflicts", "dup_ids", "cluster_id", "cluster_rep",
    "is_representative", "cluster_size", "target_group", "failed",
)


def meta_row(c: Candidate) -> dict:
    row = {k: c.info.get(k) for k in META_COLUMNS}
    row.update(id=c.id, tier=c.tier, source=c.source, design_start=c.design_start, design_end=c.design_end,
               failed=";".join(c.reasons))
    for seg in ("flank5", "barcode", "tail"):
        span = c.info.get(seg)
        row[f"{seg}_start"], row[f"{seg}_end"] = (span if span else (None, None))
    row["target_group"] = hashlib.md5(structure_of(c.design_pairs, len(c.design)).encode()).hexdigest()[:10]
    return {k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in row.items()}


def write_csv(rows: list[dict], path: Path, columns, gz: bool = False) -> None:
    opener = gzip.open if gz else open
    with opener(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(out: Path, downloads: Path, mmseqs: str, threads: int = 4, offline: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    downloads.mkdir(parents=True, exist_ok=True)
    logf = open(out / "build.log", "a")
    log(f"build: out={out} downloads={downloads}", logf)
    sources = download_all(downloads, logf, offline)
    counts: dict = {}

    cryo, cryo_found = cryoem_designs(downloads, downloads / "okai" / "OpenKnotBench_data.v4.5.3.csv")
    log(f"cryo-EM designs matched: {cryo_found}", logf)
    ok_cands, ok_extra = load_openknot(downloads, cryo, logf)
    eb_cands, eb_extra = load_eternabench(downloads, logf)
    cands = ok_cands + eb_cands
    for c in cands:
        apply_rule(c)
    validation = validate_scoring(ok_cands, downloads, logf)
    validation["wrong_target_openknot"] = wrong_target_check(
        ok_cands, "openknot", "openknot_ours", "openknot_score_le_90", lambda c: c.info["puzzle"], OK_SCORE_MIN)
    validation["wrong_target_eternabench"] = wrong_target_check(
        eb_cands, "ecs", "ecs", "ecs_le_90", lambda c: structure_of(c.design_pairs, len(c.design)), ECS_MIN)
    log(f"wrong-target check: {validation['wrong_target_openknot']} {validation['wrong_target_eternabench']}", logf)

    for name, group in (("openknot", ok_cands), ("eternabench_cm", eb_cands)):
        fails: dict[str, int] = {}
        for c in group:
            for r in c.reasons:
                fails[r] = fails.get(r, 0) + 1
        counts[name] = {"rows": len(group), "failed_criterion": dict(sorted(fails.items())),
                        "passed": sum(c.tier is not None for c in group)}
        # sequential view (each step applied to the survivors of the previous ones)
        order = (["bad_structure", "starting_sequence", "seqid_ge_0.8", "sn_filter", "no_pairs", "length",
                  "openknot_score_le_90"] if name == "openknot" else
                 ["bad_structure", "natural_name", "sn", "pairs_cross_region", "no_pairs", "length",
                  "probed_lt_0.5", "ecs_le_90"])
        alive, steps = list(group), []
        for crit in order:
            alive = [c for c in alive if crit not in c.reasons]
            steps.append({"after": crit, "remaining": len(alive)})
        counts[name]["sequential"] = steps
    labelled = [c for c in cands if c.tier]
    kept, dd = dedup(labelled)
    counts["dedup"] = dd | {"labelled": len(labelled), "kept": len(kept)}
    log(f"labelled {len(labelled)}, after exact dedup {len(kept)}", logf)

    rep = mmseqs_cluster({c.id: c.design for c in kept}, mmseqs, out / "mmseqs_work", threads, logf)
    cl = assign_clusters(kept, rep)
    shutil.rmtree(out / "mmseqs_work", ignore_errors=True)
    for tier in TIERS:
        mem = [c for c in kept if c.tier == tier]
        tg = {meta_row(c)["target_group"] for c in mem}
        counts[tier] = {
            "designs": len(mem), "clusters": len({c.info["cluster_id"] for c in mem}),
            "target_structures": len(tg), "with_pseudoknot": sum(bool(c.info["has_pseudoknot"]) for c in mem),
            "design_len_median": float(np.median([len(c.design) for c in mem])) if mem else None,
        }
        if tier == "strong":
            counts[tier]["puzzles"] = len({c.info["puzzle"] for c in mem})
            counts[tier]["by_round"] = {r: sum(c.info["round"] == r for c in mem) for r in (1, 2, 3, 4)}
            counts[tier]["by_target_origin"] = {o: sum(c.info["target_origin"] == o for c in mem)
                                                for o in ("synthetic", "natural", "unknown")}
            counts[tier]["clusters_synthetic_targets"] = len(
                {c.info["cluster_id"] for c in mem if c.info["target_origin"] == "synthetic"})
            counts[tier]["seqid_lt_0.5"] = sum(c.info["seqid"] < 0.5 for c in mem)
            counts[tier]["cryoem"] = sum(bool(c.info.get("cryoem_pdb")) for c in mem)
            counts[tier]["by_method"] = dict(sorted({m: sum(c.info["method"] == m for c in mem)
                                                     for m in {c.info["method"] for c in mem}}.items()))
    counts["clusters_all"] = cl["n_clusters"]

    # outputs
    for tier in TIERS:
        mem = [c for c in kept if c.tier == tier]
        write_split([Example(c.id, c.design, c.design_pairs) for c in mem], out / f"{tier}.jsonl")
        write_split([Example(c.id, c.construct, c.construct_pairs) for c in mem], out / f"{tier}_construct.jsonl")
    write_csv([meta_row(c) for c in kept], out / "meta.csv", META_COLUMNS)
    (out / "sequences.fasta").write_text("".join(
        f">{c.id} tier={c.tier} cluster={c.info['cluster_id']}\n{c.design}\n" for c in kept))
    cand_cols = META_COLUMNS + ("design_seq", "design_structure", "construct_seq", "construct_structure")
    rows = []
    for c in cands:
        row = meta_row(c)
        row.update(design_seq=c.design, design_structure=structure_of(c.design_pairs, len(c.design)),
                   construct_seq=c.construct, construct_structure=structure_of(c.construct_pairs, len(c.construct)))
        rows.append(row)
    write_csv(rows, out / "candidates.csv.gz", cand_cols, gz=True)

    prov = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "code": "rnaft/newsets/designed.py",
        "sources": {
            "openknot_ai_design_data": {"repo": f"https://github.com/{OKAI_REPO}", "commit": OKAI_COMMIT,
                                        "release": "v4.5.3 (OpenKnotBench_data), v4.5.1 (M2R), v4.5.2 (M2)",
                                        "license": OKAI_LICENSE,
                                        "paper": "Townley et al., Science 393:931 (2026), doi:10.1126/science.aeg6829",
                                        "files": sources["openknot_ai_design_data"]},
            "rmdb": {"release": "data-eterna (2026-05-16)", "license": RMDB_LICENSE, "use": "validation only",
                     "files": sources["rmdb"]},
            "eternabench_cm": {"repo": f"https://huggingface.co/datasets/{EBCM_REPO}", "revision": EBCM_REVISION,
                               "license": EBCM_LICENSE,
                               "paper": "Wayment-Steele et al., Nat Methods 19:1234 (2022)",
                               "files": sources["eternabench_cm"]},
            "rcsb": {"entries": list(CRYOEM_PDB), "license": RCSB_LICENSE, "files": sources["rcsb"],
                     "matched_methods": cryo_found},
            "retrieved": sources["retrieved"],
        },
        "rule": {"OK_SCORE_MIN (>)": OK_SCORE_MIN, "SEQID_MAX (<)": SEQID_MAX, "SN_MIN (>)": SN_MIN,
                 "ECS_MIN (>)": ECS_MIN, "PROBED_MIN (>=)": PROBED_MIN, "PAIRED_MAX": PAIRED_MAX,
                 "UNPAIRED_MIN": UNPAIRED_MIN, "CROSSED_MAX": CROSSED_MAX, "LEE_PAIRED_MAX": LEE_PAIRED_MAX,
                 "LEE_UNPAIRED_MIN": LEE_UNPAIRED_MIN, "NORM_QUANTILE": NORM_QUANTILE,
                 "eternabench_reactivity_scale": eb_extra["reactivity_scale"], "length": [MIN_LEN, MAX_LEN],
                 "mmseqs": {"min_seq_id": CLUSTER_ID, "coverage": CLUSTER_COV, "cov_mode": 0,
                            "sequences": "design region"}},
        "openknot_targets": ok_extra["targets"],
        "validation": validation,
        "counts": counts,
        "outputs": {p.name: file_digests(p) for p in sorted(out.iterdir())
                    if p.is_file() and p.name not in ("provenance.json", "build.log")},
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    log(f"done: {json.dumps({t: counts[t] for t in TIERS}, default=str)}", logf)
    logf.close()
    return prov


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rnaft.newsets.designed", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="download the sources, apply the label rule, write the set")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--downloads", type=Path, required=True)
    b.add_argument("--mmseqs", required=True, help="path to the MMseqs2 binary")
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--offline", action="store_true", help="fail instead of downloading a missing file")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        build(args.out, args.downloads, args.mmseqs, args.threads, args.offline)


if __name__ == "__main__":
    sys.exit(main())
