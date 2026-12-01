"""Structure-labelled RNA test set from PDB entries released after the backbones' pretraining cutoffs ("set 1").

ERNIE-RNA was pretrained on RNAcentral 21 (released 2022-10-20); RiNALMo on RNAcentral 22 (2023-02-23), Rfam 14.9,
NCBI nt and Ensembl 109 (conservative cutoff 2023-07-31). Every entity here comes from a PDB entry first released
after 2022-10-20 (`post_ernie`); `post_rinalmo` marks the ones released after 2023-07-31. Release date alone does not
prove a sequence is unseen (the same sequence can sit in RNAcentral from another source); the exposure screen
(`rnaft.exposure`) is a separate step that reads test.jsonl.

Pipeline (counts of every step go to provenance.json; decisions and the counts table: docs/newsets_pdb.md):
  1. RCSB Search API: polymer entities with entity_poly.rcsb_entity_polymer_type == "RNA" (DNA/RNA hybrids are a
     separate type and are not included) and initial release date after 2022-10-20; experimental entries only, every
     method; entities in protein complexes included.
  2. RCSB Data API (GraphQL): sequence, chemical components, source organism, entry method / resolution / dates /
     title, and per-instance unobserved-residue coverage.
  3. SEQRES sequence: one residue per token of pdbx_seq_one_letter_code; a modified residue "(XXX)" becomes its
     parent base when the parent chain of mon_nstd_parent_comp_id (followed up to 3 levels) ends in exactly one of
     A/C/G/U (DNA parents DA/DC/DG/DT/DU map to A/C/G/U), else N. Keep 30-1024 nt with <= 10% N.
  4. Quality tier: `primary` = NMR, or X-ray / cryo-EM with resolution <= 4.0 A; everything else is kept with
     quality = "flagged" and a reason in `quality_note`.
  5. Exact-duplicate sequences -> one representative, ranked: primary tier first, then best resolution (NMR after
     every X-ray / EM structure), then earliest release, then entity id. Structures are processed lazily: the
     top-ranked member is tried first and the next one only if it fails the structure filters (at most
     MAX_ATTEMPTS members per sequence), so a ribosome 5S rRNA shared by 300 entries costs one download.
  6. Structure (one chain per entity: the instance with the fewest unobserved residues, ties by RCSB asym order),
     first model only, fetched from the RCSB ModelServer as mmCIF. FR3D (BGSU, open source) annotates base pairs;
     we keep cWW pairs whose SEQRES-mapped bases are A-U, G-C or G-U (pseudoknots and lone pairs included; j - i >= 4),
     intra-chain, identity symmetry operator. Positions are SEQRES positions (label_seq_id - 1), so unobserved
     residues are unpaired. A base in more than one kept pair: `resolve_conflicts`. Drop chains with no kept pair
     or with < 50% of SEQRES residues observed.
  7. MMseqs2 clustering of the kept sequences at 80% identity / 80% bidirectional coverage. All members are kept;
     `cluster_id` is the id of the cluster's best-ranked member (same ranking as step 5), `cluster_rep` marks it.
  8. Sanity check: exact matches to every bpRNA and CHANRG split (`exact_match` in meta).
  9. Same sequence already in the PDB: the earliest release date of an identical (same mapping) RNA entity
     released on or before 2023-07-31 (`prior_pdb_release`, `seq_in_pdb_pre_ernie`, `seq_in_pdb_pre_rinalmo`).
     RNAcentral imports PDB RNA chains, so these are exposed by construction; the full screen is rnaft.exposure.

Output (generated, not in git), under --out:
  test.jsonl       rnaft.data.write_split format (id, seq, pairs as 0-based [i, j], i < j) plus "meta" (a dict);
                   rnaft.data.load_split reads only id/seq/pairs and the CHANRG META_KEYS, so "meta" is ignored
                   there and duplicated in meta.csv. `load_set` here reads it back with meta.
  meta.csv         one row per id with every meta field.
  sequences.fasta  >id then the sequence.
  groups.tsv       representative id -> every entity id with the identical sequence.
  provenance.json  query time, endpoints, tool versions, parameters, counts at every step, drop reasons.

CLI (needs network, gemmi, FR3D and an MMseqs2 binary):
    python -m rnaft.newsets.pdb build --out DIR --work DIR --mmseqs PATH [--workers 6] [--threads 8]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rnaft.data import Example, has_pseudoknot

ERNIE_CUTOFF = "2022-10-20"  # RNAcentral 21 release
RINALMO_CUTOFF = "2023-07-31"  # conservative: RNAcentral 22 (2023-02-23), Rfam 14.9, nt, Ensembl 109
MIN_LEN, MAX_LEN = 30, 1024
MAX_N_FRAC = 0.10
MAX_RESOLUTION = 4.0
MIN_OBSERVED_FRAC = 0.5
MIN_SPAN = 4  # j - i >= 4 (hairpin loop >= 3 nt), = rnaft.head.MIN_SEPARATION; shorter cWW pairs are dropped
MAX_ATTEMPTS = 5  # structures tried per distinct sequence before giving up on it
CLUSTER_MIN_ID, CLUSTER_COV = 0.8, 0.8
SYNTHETIC_TAXON = 32630  # NCBI "synthetic construct"

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
MODEL_URL = "https://models.rcsb.org/v1/{entry}/atoms"
GRAPHQL_BATCH = 100

STANDARD = {"A": "A", "C": "C", "G": "G", "U": "U", "DA": "A", "DC": "C", "DG": "G", "DT": "U", "DU": "U"}
CANONICAL = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
PAIR_STRENGTH = {"GC": 0, "CG": 0, "AU": 1, "UA": 1, "GU": 2, "UG": 2}  # lower = preferred (3 H-bonds first)

# mmCIF _chem_comp.type vocabulary for nucleotides. The ModelServer writes these lowercase ("rna linking"), and
# FR3D only treats exact-case types as nucleotides, so `fix_chem_comp_types` restores the dictionary spelling.
NUCLEOTIDE_TYPES = ("RNA linking", "DNA linking", "L-RNA linking", "L-DNA linking", "RNA OH 3 prime terminus",
                    "RNA OH 5 prime terminus", "DNA OH 3 prime terminus", "DNA OH 5 prime terminus")
_TYPE_CASE = {t.lower(): t for t in NUCLEOTIDE_TYPES}

GRAPHQL_FIELDS = """
  rcsb_id
  entity_poly { pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can rcsb_entity_polymer_type
                rcsb_sample_sequence_length }
  rcsb_polymer_entity { pdbx_description }
  rcsb_entity_source_organism { ncbi_taxonomy_id ncbi_scientific_name source_type }
  rcsb_polymer_entity_container_identifiers { entry_id entity_id asym_ids auth_asym_ids }
  rcsb_polymer_entity_annotation { type annotation_id name }
  chem_comp_monomers { chem_comp { id mon_nstd_parent_comp_id type } }
  entry { rcsb_accession_info { initial_release_date deposit_date } exptl { method }
          rcsb_entry_info { resolution_combined polymer_entity_count_protein } struct { title } }
  polymer_entity_instances { rcsb_polymer_entity_instance_container_identifiers { asym_id auth_asym_id }
                             rcsb_polymer_instance_feature_summary { type coverage } }
"""

# the earlier PDB, for the "sequence already in the PDB before the cutoff" flag: sequence and release date only
PRIOR_FIELDS = """
  rcsb_id
  entity_poly { pdbx_seq_one_letter_code rcsb_entity_polymer_type }
  chem_comp_monomers { chem_comp { id mon_nstd_parent_comp_id } }
  entry { rcsb_accession_info { initial_release_date } }
"""


# ----------------------------------------------------------------------------------------------- sequences


def tokenize_one_letter(code: str) -> list[str]:
    """Split pdbx_seq_one_letter_code into residues: single letters, or "(XXX)" for a non-standard component."""
    code = re.sub(r"\s+", "", code or "")
    tokens, pos = [], 0
    while pos < len(code):
        if code[pos] == "(":
            end = code.index(")", pos)
            tokens.append(code[pos + 1:end])
            pos = end + 1
        else:
            tokens.append(code[pos])
            pos += 1
    return tokens


def parent_base(comp_id: str, parents: dict[str, list[str] | None], depth: int = 3) -> str:
    """A/C/G/U for a standard or modified nucleotide whose parent chain is unambiguous, else N.

    `parents` maps a component id to its mon_nstd_parent_comp_id list (None for standard components).
    """
    comp = comp_id.upper()
    if comp in STANDARD:
        return STANDARD[comp]
    if depth <= 0:
        return "N"
    up = parents.get(comp) or []
    bases = {parent_base(p, parents, depth - 1) for p in up}
    return bases.pop() if len(bases) == 1 and len(up) >= 1 and "N" not in bases else "N"


def map_entity_sequence(code: str, parents: dict[str, list[str] | None]) -> tuple[str, list[str], int]:
    """SEQRES one-letter code -> (ACGUN sequence, component id per position, number of modified residues).

    Single letters A/C/G/U are standard ribonucleotides; any other single letter (X, N, ...) is N. "(XXX)" tokens
    go through `parent_base`. The component list keeps the SEQRES chemistry for the atom_site cross-check.
    """
    seq, comps, n_modified = [], [], 0
    for tok in tokenize_one_letter(code):
        if len(tok) == 1:
            letter = tok.upper()
            seq.append(letter if letter in "ACGU" else "N")
            comps.append(letter)
        else:
            n_modified += 1
            seq.append(parent_base(tok, parents))
            comps.append(tok.upper())
    return "".join(seq), comps, n_modified


def sequence_filter(seq: str) -> str | None:
    """Drop reason for a mapped sequence, or None if it is kept (30-1024 nt, <= 10% N)."""
    if len(seq) < MIN_LEN:
        return "too_short"
    if len(seq) > MAX_LEN:
        return "too_long"
    if seq.count("N") > MAX_N_FRAC * len(seq):
        return "too_many_N"
    return None


# ----------------------------------------------------------------------------------------------- metadata


def source_kind(organisms: list[dict] | None) -> str:
    """natural / synthetic / metagenomic / unknown from the entity's source organisms.

    synthetic: any organism is NCBI taxon 32630 ("synthetic construct"); metagenomic: a scientific name containing
    "metagenome"; natural: any other named taxon; unknown: no organism recorded. The RCSB `source_type`
    ("natural", "genetically engineered", "synthetic") says how the molecule was made, not where the sequence
    comes from (a chemically synthesised human miRNA is still natural), so it is kept in meta but not used here.
    """
    orgs = organisms or []
    names = [(o.get("ncbi_scientific_name") or "").lower() for o in orgs]
    taxa = [o.get("ncbi_taxonomy_id") for o in orgs]
    if SYNTHETIC_TAXON in taxa or any("synthetic construct" in n for n in names):
        return "synthetic"
    if any("metagenome" in n for n in names):
        return "metagenomic"
    if any(t is not None for t in taxa) or any(names):
        return "natural"
    return "unknown"


_CLASS_RULES = (
    ("tRNA", r"\btrna|t-rna|transfer rna"),
    ("rRNA", r"\brrna\b|ribosomal rna|\b(5|5\.8|12|16|18|23|25|28)s\b"),
    ("riboswitch", r"riboswitch"),
    ("ribozyme", r"ribozyme|self-cleaving|hammerhead|twister|hatchet|pistol|group i+ intron|rnase p rna|\bm1 rna"),
    ("designed", r"designed|de novo|aptamer|origami|synthetic|engineered|scaffold"),
)


def rna_class(description: str | None, title: str | None) -> str:
    """Cheap keyword guess: rRNA, tRNA, riboswitch, ribozyme, designed or other.

    The entity description decides first (in a ribosome entry the title says "ribosome" for every chain, tRNA and
    mRNA included); the entry title is used only for riboswitch / ribozyme, which are usually alone in their entry.
    """
    desc = (description or "").lower()
    for label, pattern in _CLASS_RULES:
        if re.search(pattern, desc):
            return label
    tit = (title or "").lower()
    for label, pattern in _CLASS_RULES[2:4]:
        if re.search(pattern, tit):
            return label
    return "other"


def quality_tier(methods: list[str], resolution: float | None) -> tuple[str, str]:
    """("primary" | "flagged", note). Primary: NMR, or X-ray / cryo-EM at <= 4.0 A."""
    upper = [m.upper() for m in methods]
    if any("NMR" in m for m in upper):
        return "primary", "nmr"
    diffraction_or_em = [m for m in upper if m in ("X-RAY DIFFRACTION", "ELECTRON MICROSCOPY")]
    if diffraction_or_em:
        if resolution is None:
            return "flagged", "no_resolution"
        if resolution <= MAX_RESOLUTION:
            return "primary", "resolution_ok"
        return "flagged", "resolution_gt_4"
    return "flagged", "other_method"


@dataclass
class Entity:
    """One RNA polymer entity with what the pipeline needs from the Data API."""

    entry: str
    entity: str
    seq: str
    comps: list[str]
    n_modified: int
    release_date: str  # YYYY-MM-DD
    deposit_date: str
    methods: list[str]
    resolution: float | None
    title: str
    description: str
    organisms: list[dict]
    n_protein_entities: int
    instances: list[tuple[str, str, float]]  # (label asym id, auth asym id, unobserved coverage), best first
    rfam: list[str] = field(default_factory=list)
    can_mismatch: int = 0  # positions where our parent mapping differs from RCSB's _can sequence

    @property
    def entity_id(self) -> str:
        return f"{self.entry}_{self.entity}"

    @property
    def tier(self) -> tuple[str, str]:
        return quality_tier(self.methods, self.resolution)


def rank_key(ent: Entity) -> tuple:
    """Representative ranking: primary tier, best resolution (NMR / missing last), earliest release, entity id."""
    tier, note = ent.tier
    res = ent.resolution if ent.resolution is not None and note != "nmr" else float("inf")
    return (tier != "primary", res, ent.release_date, ent.entry, int(ent.entity) if ent.entity.isdigit() else 0)


def parse_entity(raw: dict) -> tuple[Entity | None, str | None]:
    """GraphQL polymer_entity -> (Entity, None) or (None, drop reason)."""
    poly = raw.get("entity_poly") or {}
    if poly.get("rcsb_entity_polymer_type") != "RNA":
        return None, "not_rna"
    parents = {}
    for mono in raw.get("chem_comp_monomers") or []:
        cc = mono.get("chem_comp") or {}
        if cc.get("id"):
            parents[cc["id"].upper()] = cc.get("mon_nstd_parent_comp_id")
    seq, comps, n_mod = map_entity_sequence(poly.get("pdbx_seq_one_letter_code") or "", parents)
    expected = poly.get("rcsb_sample_sequence_length")
    if expected is not None and expected != len(seq):
        return None, "seqres_parse_mismatch"
    can = re.sub(r"\s+", "", poly.get("pdbx_seq_one_letter_code_can") or "").upper().replace("T", "U")
    can = "".join(c if c in "ACGU" else "N" for c in can)
    mismatch = sum(a != b for a, b in zip(seq, can)) + abs(len(seq) - len(can))
    ids = raw.get("rcsb_polymer_entity_container_identifiers") or {}
    entry = raw.get("entry") or {}
    info = entry.get("rcsb_entry_info") or {}
    acc = entry.get("rcsb_accession_info") or {}
    res = info.get("resolution_combined") or []
    res = [r for r in res if r is not None]
    instances = []
    for order, inst in enumerate(raw.get("polymer_entity_instances") or []):
        cid = inst.get("rcsb_polymer_entity_instance_container_identifiers") or {}
        unobs = sum(f.get("coverage") or 0.0 for f in inst.get("rcsb_polymer_instance_feature_summary") or []
                    if f.get("type") == "UNOBSERVED_RESIDUE_XYZ")
        instances.append((order, cid.get("asym_id"), cid.get("auth_asym_id"), unobs))
    instances.sort(key=lambda x: (x[3], x[0]))
    rfam = sorted({a.get("annotation_id") for a in raw.get("rcsb_polymer_entity_annotation") or []
                   if (a.get("type") or "").lower() == "rfam" and a.get("annotation_id")})
    return Entity(
        entry=ids.get("entry_id") or raw["rcsb_id"].split("_")[0],
        entity=str(ids.get("entity_id") or raw["rcsb_id"].split("_")[1]),
        seq=seq, comps=comps, n_modified=n_mod,
        release_date=(acc.get("initial_release_date") or "")[:10],
        deposit_date=(acc.get("deposit_date") or "")[:10],
        methods=[e.get("method") or "" for e in entry.get("exptl") or []],
        resolution=min(res) if res else None,
        title=(entry.get("struct") or {}).get("title") or "",
        description=(raw.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "",
        organisms=raw.get("rcsb_entity_source_organism") or [],
        n_protein_entities=info.get("polymer_entity_count_protein") or 0,
        instances=[(a, b, c) for _, a, b, c in instances if a],
        rfam=rfam, can_mismatch=mismatch,
    ), None


def group_identical(entities: list[Entity]) -> list[list[Entity]]:
    """Exact-duplicate sequences -> groups, each sorted by rank_key; groups ordered by their best member."""
    groups: dict[str, list[Entity]] = {}
    for ent in entities:
        groups.setdefault(ent.seq, []).append(ent)
    out = [sorted(g, key=rank_key) for g in groups.values()]
    out.sort(key=lambda g: rank_key(g[0]))
    return out


# ----------------------------------------------------------------------------------------------- base pairs


def parse_unit_id(uid: str) -> dict:
    """FR3D unit id PDB|model|chain|comp|number[|atom|alt|ins|symmetry] -> fields (missing ones empty)."""
    parts = uid.split("|") + [""] * 9
    return {"model": parts[1], "chain": parts[2], "comp": parts[3], "number": parts[4], "alt": parts[6],
            "ins": parts[7], "sym": parts[8]}


def residue_key(chain: str, number, ins: str) -> tuple[str, str, str]:
    ins = "" if ins in (None, "?", ".") else str(ins)
    return (str(chain), str(number), ins)


@dataclass
class ChainResidues:
    """atom_site of one chain, first model: author residue key -> 0-based SEQRES index, and the comp there."""

    model: str
    index: dict[tuple[str, str, str], int]
    comp_at: dict[int, str]

    @property
    def observed(self) -> set[int]:
        return set(self.comp_at)


def chain_residues_from_rows(rows: list[dict]) -> ChainResidues:
    """Rows with model, auth_asym_id, auth_seq_id, ins_code, label_seq_id, label_comp_id (one per atom or residue).

    Only the first model (lowest model number) is used; rows without a label_seq_id (non-polymer) are skipped.
    With microheterogeneity the first component seen at a position wins.
    """
    models = sorted({str(r["model"]) for r in rows}, key=lambda m: int(m) if m.isdigit() else 0)
    first = models[0] if models else "1"
    index, comp_at = {}, {}
    for r in rows:
        if str(r["model"]) != first or r["label_seq_id"] in (None, ".", "?", ""):
            continue
        pos = int(r["label_seq_id"]) - 1
        index.setdefault(residue_key(r["auth_asym_id"], r["auth_seq_id"], r["ins_code"]), pos)
        comp_at.setdefault(pos, str(r["label_comp_id"]).upper())
    return ChainResidues(first, index, comp_at)


def candidate_pairs(fr3d_rows: list[tuple[str, str, str]], residues: ChainResidues, seq: str
                    ) -> tuple[list[tuple[int, int]], dict]:
    """FR3D (unit1, family, unit2) rows -> canonical cWW candidates (i < j, SEQRES) and counts for meta.

    Kept: family exactly "cWW" (near interactions "ncWW" are not), both units in the first model, identity
    symmetry, mapped to SEQRES, j - i >= MIN_SPAN, and A-U / G-C / G-U on the SEQRES-mapped sequence (so a
    pseudouridine pairing with A counts as A-U, and a base mapped to N never pairs). A canonical cWW pair with
    j - i < MIN_SPAN (a hairpin loop under 3 nt: sterically implausible, usually a modelling artefact, and never
    predicted by the rnaft head, which masks j - i < 4) is dropped and counted. Every other annotated base pair
    between two distinct residues counts as non-canonical.
    """
    canonical, other, short = set(), set(), set()
    unmapped = 0
    for u1, family, u2 in fr3d_rows:
        if family.startswith("n"):
            continue
        a, b = parse_unit_id(u1), parse_unit_id(u2)
        if a["model"] != residues.model or b["model"] != residues.model:
            continue
        if a["sym"] not in ("", "1_555") or b["sym"] not in ("", "1_555"):
            continue
        i = residues.index.get(residue_key(a["chain"], a["number"], a["ins"]))
        j = residues.index.get(residue_key(b["chain"], b["number"], b["ins"]))
        if i is None or j is None:
            unmapped += 1
            continue
        if i == j:
            continue
        pair = (min(i, j), max(i, j))
        if family == "cWW" and (seq[pair[0]], seq[pair[1]]) in CANONICAL:
            (canonical if pair[1] - pair[0] >= MIN_SPAN else short).add(pair)
        else:
            other.add(pair)
    other -= canonical | short
    return sorted(canonical), {"n_noncanonical": len(other), "n_short_span_dropped": len(short),
                               "n_unmapped_annotations": unmapped}


def resolve_conflicts(pairs: list[tuple[int, int]], seq: str) -> tuple[list[tuple[int, int]], int]:
    """One partner per base. Greedy over the candidates in priority order; a pair is kept if neither base is taken.

    Priority: (1) stacked, i.e. (i+1, j-1) or (i-1, j+1) is also a candidate (part of a helix rather than a lone
    pair); (2) G-C before A-U before G-U; (3) shorter span j - i; (4) smaller i. Returns (kept pairs sorted by i,
    number of candidates dropped). Conflict-free input comes back unchanged.
    """
    cand = {(min(i, j), max(i, j)) for i, j in pairs}

    def priority(p):
        i, j = p
        stacked = (i + 1, j - 1) in cand or (i - 1, j + 1) in cand
        return (not stacked, PAIR_STRENGTH.get(seq[i] + seq[j], 3), j - i, i)

    used, kept = set(), []
    for i, j in sorted(cand, key=priority):
        if i in used or j in used:
            continue
        used.update((i, j))
        kept.append((i, j))
    kept.sort()
    return kept, len(cand) - len(kept)


def pairs_array(pairs: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2)


# ----------------------------------------------------------------------------------------------- I/O helpers


def fix_chem_comp_types(doc) -> int:
    """Restore dictionary case of nucleotide _chem_comp.type values in a gemmi cif.Document; returns # changed."""
    import gemmi

    changed = 0
    for block in doc:
        table = block.find("_chem_comp.", ["type"])
        for row in table:
            value = gemmi.cif.as_string(row[0])
            fixed = _TYPE_CASE.get(value.lower())
            if fixed and fixed != value:
                row[0] = gemmi.cif.quote(fixed)
                changed += 1
    return changed


def chain_rows_from_cif(doc, label_asym: str) -> list[dict]:
    """atom_site rows of one label_asym_id from a gemmi cif.Document (one row per atom)."""
    import gemmi

    block = doc.sole_block()
    cols = ["pdbx_PDB_model_num", "label_asym_id", "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code",
            "label_seq_id", "label_comp_id"]
    table = block.find("_atom_site.", cols)
    rows = []
    for r in table:
        if gemmi.cif.as_string(r[1]) != label_asym:
            continue
        rows.append({"model": gemmi.cif.as_string(r[0]), "auth_asym_id": gemmi.cif.as_string(r[2]),
                     "auth_seq_id": gemmi.cif.as_string(r[3]), "ins_code": gemmi.cif.as_string(r[4]),
                     "label_seq_id": gemmi.cif.as_string(r[5]), "label_comp_id": gemmi.cif.as_string(r[6])})
    return rows


def read_fr3d_txt(path: Path) -> list[tuple[str, str, str]]:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append((parts[0], parts[1], parts[2]))
    return rows


def _http(method: str, url: str, retries: int = 5, **kw):
    import requests

    for attempt in range(retries):
        try:
            resp = requests.request(method, url, timeout=120, **kw)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (400, 404):
                resp.raise_for_status()
        except requests.HTTPError:
            raise
        except requests.RequestException:
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{method} {url}: giving up after {retries} attempts")


def search_entity_ids(after: str | None = None, until: str | None = None) -> list[str]:
    """RCSB Search API: RNA polymer entities of experimental entries released after `after` (exclusive) and/or
    on or before `until`."""
    nodes = [{"type": "terminal", "service": "text", "parameters": {
        "attribute": "entity_poly.rcsb_entity_polymer_type", "operator": "exact_match", "value": "RNA"}}]
    for op, value in (("greater", after), ("less_or_equal", until)):
        if value:
            nodes.append({"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_accession_info.initial_release_date", "operator": op, "value": value}})
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "polymer_entity",
        "request_options": {"return_all_hits": True, "results_content_type": ["experimental"]},
    }
    data = _http("POST", SEARCH_URL, json=query).json()
    return sorted(hit["identifier"] for hit in data.get("result_set", []))


def fetch_entities(ids: list[str], cache: Path, log, fields: str = GRAPHQL_FIELDS) -> list[dict]:
    """RCSB Data API GraphQL in batches; each batch is cached as JSON so a rerun does not query again."""
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for start in range(0, len(ids), GRAPHQL_BATCH):
        batch = ids[start:start + GRAPHQL_BATCH]
        path = cache / f"entities_{start:06d}.json"
        if path.exists() and json.loads(path.read_text()).get("ids") == batch:
            out.extend(json.loads(path.read_text())["data"])
            continue
        query = "{ polymer_entities(entity_ids: %s) { %s } }" % (json.dumps(batch), fields)
        payload = _http("POST", GRAPHQL_URL, json={"query": query}).json()
        if payload.get("errors"):
            log(f"graphql errors in batch {start}: {str(payload['errors'])[:300]}")
        data = (payload.get("data") or {}).get("polymer_entities") or []
        path.write_text(json.dumps({"ids": batch, "data": data}))
        out.extend(data)
        log(f"  entities {start + len(batch)}/{len(ids)}")
    return out


# ----------------------------------------------------------------------------------------------- one structure


@dataclass
class ChainResult:
    ok: bool
    reason: str | None
    asym: str = ""
    auth_asym: str = ""
    pairs: list[tuple[int, int]] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def fetch_chain(entry: str, asym: str, chains_dir: Path) -> Path:
    """First model of one chain from the RCSB ModelServer, nucleotide chem_comp types fixed, gzipped mmCIF."""
    import gemmi

    path = chains_dir / f"{entry}_{asym}.cif.gz"
    if path.exists():
        return path
    resp = _http("GET", MODEL_URL.format(entry=entry.lower()),
                 params={"label_asym_id": asym, "model_nums": "1", "encoding": "cif"})
    doc = gemmi.cif.read_string(resp.text)
    fix_chem_comp_types(doc)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as handle:
        handle.write(doc.as_string())
    os.replace(tmp, path)
    return path


def run_fr3d(cif: Path, out_dir: Path) -> Path:
    """FR3D basepair annotation of one file (subprocess, single-threaded numpy); returns the txt output path."""
    stem = cif.name.replace(".cif.gz", "")
    out = out_dir / f"{stem}_basepair.txt"
    if out.exists():
        return out
    tmp_dir = out_dir.resolve() / f".tmp_{stem}"  # absolute: FR3D runs with cwd=tmp_dir
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([sys.executable, "-m", "fr3d.classifiers.NA_pairwise_interactions", "-c", "basepair",
                           "-f", "txt", "-o", str(tmp_dir), str(cif.resolve())],
                          cwd=tmp_dir, env=env, capture_output=True, text=True, timeout=1800)
    produced = tmp_dir / f"{stem}_basepair.txt"
    if proc.returncode != 0 or not produced.exists():
        raise RuntimeError(f"FR3D failed on {cif.name}: rc={proc.returncode} {proc.stderr[-300:]}")
    os.replace(produced, out)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def process_chain(ent: Entity, asym: str, auth_asym: str, work: Path) -> ChainResult:
    """Download, annotate and filter one chain of one entity."""
    import gemmi

    try:
        cif = fetch_chain(ent.entry, asym, work / "chains")
        doc = gemmi.cif.read(str(cif))
        residues = chain_residues_from_rows(chain_rows_from_cif(doc, asym))
        observed = residues.observed
        frac = len(observed) / len(ent.seq)
        comp_mismatch = sum(1 for pos, comp in residues.comp_at.items()
                            if pos >= len(ent.comps) or comp != ent.comps[pos])
        info = {"observed_frac": round(frac, 4), "seqres_comp_mismatch": comp_mismatch}
        if comp_mismatch > 0.1 * max(len(observed), 1):
            return ChainResult(False, "seqres_atom_mismatch", asym, auth_asym, info=info)
        if frac < MIN_OBSERVED_FRAC:
            return ChainResult(False, "observed_lt_50pct", asym, auth_asym, info=info)
        txt = run_fr3d(cif, work / "fr3d")
        cand, counts = candidate_pairs(read_fr3d_txt(txt), residues, ent.seq)
        kept, dropped = resolve_conflicts(cand, ent.seq)
        info.update(counts, n_conflict_dropped=dropped)
        if not kept:
            return ChainResult(False, "no_canonical_pair", asym, auth_asym, info=info)
        return ChainResult(True, None, asym, auth_asym, kept, info)
    except Exception as exc:  # network or parser failure of one structure: record, try the next member
        return ChainResult(False, f"error: {type(exc).__name__}: {str(exc)[:200]}", asym, auth_asym)


# ----------------------------------------------------------------------------------------------- clustering


def write_fasta(path: Path, ids: list[str], seqs: list[str], dna: bool = False) -> None:
    with path.open("w") as handle:
        for i, s in zip(ids, seqs):
            handle.write(f">{i}\n{s.replace('U', 'T') if dna else s}\n")


def mmseqs_cluster(mmseqs: str, ids: list[str], seqs: list[str], work: Path, threads: int, log) -> dict[str, str]:
    """member id -> MMseqs2 representative id (cluster at CLUSTER_MIN_ID identity, CLUSTER_COV bidirectional cov)."""
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "kept.fasta"
    write_fasta(fasta, ids, seqs, dna=True)
    db, clu, tsv, tmp = work / "db", work / "clu", work / "clusters.tsv", work / "tmp"
    for stale in work.glob("clu*"):
        stale.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    cmds = [
        [mmseqs, "createdb", str(fasta), str(db), "--dbtype", "2"],
        [mmseqs, "cluster", str(db), str(clu), str(tmp), "--min-seq-id", str(CLUSTER_MIN_ID), "-c",
         str(CLUSTER_COV), "--cov-mode", "0", "--threads", str(threads)],
        [mmseqs, "createtsv", str(db), str(db), str(clu), str(tsv), "--threads", str(threads)],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        if proc.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd[:2])} failed: {proc.stderr[-500:]}")
    log(f"  mmseqs cluster done ({len(ids)} sequences)")
    member_to_rep = {}
    for line in tsv.read_text().splitlines():
        rep, member = line.split("\t")[:2]
        member_to_rep[member] = rep
    return member_to_rep


def assign_clusters(member_to_mm_rep: dict[str, str], rank: dict[str, tuple]) -> dict[str, str]:
    """Re-label every MMseqs2 cluster by its best-ranked member: id -> cluster id (that member's id)."""
    clusters: dict[str, list[str]] = {}
    for member, rep in member_to_mm_rep.items():
        clusters.setdefault(rep, []).append(member)
    out = {}
    for members in clusters.values():
        best = min(members, key=lambda m: (rank[m], m))
        for m in members:
            out[m] = best
    return out


def prior_release_index(raws: list[dict]) -> dict[str, str]:
    """sequence (mapped exactly as for the set) -> earliest initial release date among the given RNA entities."""
    index: dict[str, str] = {}
    for raw in raws:
        poly = raw.get("entity_poly") or {}
        if poly.get("rcsb_entity_polymer_type") != "RNA":
            continue
        parents = {(m.get("chem_comp") or {}).get("id", "").upper(): (m.get("chem_comp") or {}).get(
            "mon_nstd_parent_comp_id") for m in raw.get("chem_comp_monomers") or []}
        seq, _, _ = map_entity_sequence(poly.get("pdbx_seq_one_letter_code") or "", parents)
        date = (((raw.get("entry") or {}).get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        if seq and date and (seq not in index or date < index[seq]):
            index[seq] = date
    return index


def exact_match_index(roots: dict[str, Path]) -> dict[str, list[str]]:
    """sequence -> ["dataset:split", ...] over every *.jsonl split under each root."""
    index: dict[str, set[str]] = {}
    for name, root in roots.items():
        for path in sorted(Path(root).glob("*.jsonl")):
            with path.open() as handle:
                for line in handle:
                    seq = json.loads(line)["seq"]
                    index.setdefault(seq, set()).add(f"{name}:{path.stem}")
    return {k: sorted(v) for k, v in index.items()}


# ----------------------------------------------------------------------------------------------- output


def meta_row(ent: Entity, res: ChainResult, n_identical: int) -> dict:
    tier, note = ent.tier
    return {
        "pdb_id": ent.entry, "entity_id": ent.entity, "asym_id": res.asym, "auth_asym_id": res.auth_asym,
        "release_date": ent.release_date, "deposit_date": ent.deposit_date,
        "method": ";".join(ent.methods), "resolution": ent.resolution, "quality": tier, "quality_note": note,
        "post_ernie": ent.release_date > ERNIE_CUTOFF, "post_rinalmo": ent.release_date > RINALMO_CUTOFF,
        "source_kind": source_kind(ent.organisms),
        "source_type": ";".join(sorted({o.get("source_type") or "" for o in ent.organisms})),
        "organism": ";".join(o.get("ncbi_scientific_name") or "" for o in ent.organisms),
        "taxon_id": ";".join(str(o.get("ncbi_taxonomy_id") or "") for o in ent.organisms),
        "rna_class": rna_class(ent.description, ent.title), "rfam": ";".join(ent.rfam),
        "description": ent.description, "title": ent.title,
        "in_protein_complex": ent.n_protein_entities > 0,
        "length": len(ent.seq), "n_N": ent.seq.count("N"), "n_modified": ent.n_modified,
        "n_pairs": len(res.pairs), "has_pseudoknot": bool(has_pseudoknot(pairs_array(res.pairs))),
        **res.info, "n_identical": n_identical, "can_mismatch": ent.can_mismatch,
    }


def write_outputs(out: Path, examples: list[Example], groups: dict[str, list[str]], provenance: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "test.jsonl").open("w") as handle:
        for ex in examples:
            handle.write(json.dumps({"id": ex.id, "seq": ex.seq, "pairs": ex.pairs.tolist(), "meta": ex.meta})
                         + "\n")
    keys = list(dict.fromkeys(k for ex in examples for k in ex.meta))
    with (out / "meta.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", *keys])
        writer.writeheader()
        for ex in examples:
            writer.writerow({"id": ex.id, **ex.meta})
    write_fasta(out / "sequences.fasta", [ex.id for ex in examples], [ex.seq for ex in examples])
    with (out / "groups.tsv").open("w") as handle:
        handle.write("id\tidentical_entities\n")
        for rid, members in groups.items():
            handle.write(f"{rid}\t{';'.join(members)}\n")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def load_set(path: Path) -> list[Example]:
    """Read a test.jsonl written here, meta included (rnaft.data.load_split ignores the "meta" key)."""
    examples = []
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)
            examples.append(Example(row["id"], row["seq"], np.asarray(row["pairs"], dtype=np.int32).reshape(-1, 2),
                                    row.get("meta")))
    return examples


def tool_versions(mmseqs: str) -> dict:
    from importlib import metadata

    versions = {"python": sys.version.split()[0], "numpy": np.__version__}
    for pkg in ("fr3d", "gemmi", "requests"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    try:
        direct = json.loads(metadata.distribution("fr3d").read_text("direct_url.json") or "{}")
        versions["fr3d_source"] = f"{direct.get('url')}@{(direct.get('vcs_info') or {}).get('commit_id')}"
    except Exception:
        pass
    try:
        versions["mmseqs"] = subprocess.run([mmseqs, "version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        versions["mmseqs"] = None
    return versions


# ----------------------------------------------------------------------------------------------- build


def build(out: Path, work: Path, mmseqs: str, workers: int = 6, threads: int = 8, after: str = ERNIE_CUTOFF,
          match_roots: dict[str, Path] | None = None, limit: int | None = None, prior_pdb: bool = True) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    (work / "chains").mkdir(exist_ok=True)
    (work / "fr3d").mkdir(exist_ok=True)
    log_path = work / "build.log"

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        with log_path.open("a") as handle:
            handle.write(line + "\n")

    counts: dict[str, int] = {}
    drops: dict[str, dict[str, int]] = {}

    def drop(step: str, reason: str) -> None:
        drops.setdefault(step, {}).setdefault(reason, 0)
        drops[step][reason] += 1

    query_time = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    ids_path = work / "search_ids.json"
    if ids_path.exists():
        cached = json.loads(ids_path.read_text())
        ids, query_time = cached["ids"], cached["query_time"]
        log(f"search: {len(ids)} entity ids (cached from {query_time})")
    else:
        ids = search_entity_ids(after)
        ids_path.write_text(json.dumps({"query_time": query_time, "after": after, "ids": ids}))
        log(f"search: {len(ids)} entity ids")
    if limit:
        ids = ids[:limit]
    counts["1_search_rna_entities"] = len(ids)

    raws = fetch_entities(ids, work / "graphql", log)
    counts["2_data_api_records"] = len(raws)
    entities = []
    for raw in raws:
        ent, reason = parse_entity(raw)
        if ent is None:
            drop("3_parse", reason)
            continue
        if ent.release_date <= after:
            drop("3_parse", "released_before_cutoff")
            continue
        reason = sequence_filter(ent.seq)
        if reason:
            drop("3_sequence", reason)
            continue
        if not ent.instances:
            drop("3_sequence", "no_instance")
            continue
        entities.append(ent)
    counts["3_after_sequence_filters"] = len(entities)
    counts["3_primary_tier_entities"] = sum(e.tier[0] == "primary" for e in entities)

    groups = group_identical(entities)
    counts["4_distinct_sequences"] = len(groups)
    log(f"{len(entities)} entities pass the sequence filters; {len(groups)} distinct sequences")

    results: dict[int, tuple[Entity, ChainResult]] = {}
    attempts = [0] * len(groups)
    pending = list(range(len(groups)))
    tries = 0
    for rnd in range(MAX_ATTEMPTS):
        todo = [g for g in pending if rnd < len(groups[g])]
        if not todo:
            break
        log(f"structure round {rnd + 1}: {len(todo)} chains")

        def task(g: int, rnd=rnd):
            ent = groups[g][rnd]
            asym, auth, _ = ent.instances[0]
            return g, ent, process_chain(ent, asym, auth, work)

        next_pending = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, (g, ent, res) in enumerate(pool.map(task, todo), 1):
                tries += 1
                attempts[g] += 1
                if res.ok:
                    results[g] = (ent, res)
                else:
                    drop("5_structure_attempts", res.reason if not res.reason.startswith("error") else "error")
                    if res.reason.startswith("error"):
                        log(f"  {ent.entity_id} {res.asym}: {res.reason}")
                    next_pending.append(g)
                if done % 200 == 0:
                    log(f"  {done}/{len(todo)} done, {len(results)} kept so far")
        pending = next_pending
    counts["5_structures_tried"] = tries
    counts["5_sequences_with_valid_structure"] = len(results)
    failed = [g for g in range(len(groups)) if g not in results]
    counts["5_sequences_without_valid_structure"] = len(failed)
    for g in failed:  # every member tried (or MAX_ATTEMPTS of them) failed a structure filter
        drop("5_sequences_without_valid_structure",
             "all_members_failed" if attempts[g] == len(groups[g]) else f"first_{MAX_ATTEMPTS}_members_failed")

    order = sorted(results)
    examples, group_members, rank = [], {}, {}
    for g in order:
        ent, res = results[g]
        eid = f"{ent.entity_id}_{res.asym}"
        meta = meta_row(ent, res, len(groups[g]))
        examples.append(Example(eid, ent.seq, pairs_array(res.pairs), meta))
        group_members[eid] = [e.entity_id for e in groups[g]]
        rank[eid] = rank_key(ent)
    counts["6_kept"] = len(examples)
    counts["6_kept_primary"] = sum(ex.meta["quality"] == "primary" for ex in examples)
    counts["6_kept_post_rinalmo"] = sum(ex.meta["post_rinalmo"] for ex in examples)
    counts["6_kept_primary_post_rinalmo"] = sum(ex.meta["post_rinalmo"] and ex.meta["quality"] == "primary"
                                                for ex in examples)

    mm = mmseqs_cluster(mmseqs, [ex.id for ex in examples], [ex.seq for ex in examples], work / "mmseqs", threads,
                        log) if examples else {}
    cluster_of = assign_clusters(mm, rank)
    sizes: dict[str, int] = {}
    for c in cluster_of.values():
        sizes[c] = sizes.get(c, 0) + 1
    for ex in examples:
        c = cluster_of.get(ex.id, ex.id)
        ex.meta.update(cluster_id=c, cluster_rep=c == ex.id, cluster_size=sizes.get(c, 1))
    counts["7_clusters_80"] = len({ex.meta["cluster_id"] for ex in examples})
    counts["7_clusters_80_primary_reps"] = sum(ex.meta["cluster_rep"] and ex.meta["quality"] == "primary"
                                               for ex in examples)

    index = exact_match_index(match_roots or {})
    for ex in examples:
        ex.meta["exact_match"] = ";".join(index.get(ex.seq, []))
    counts["8_exact_match_any_bprna_chanrg_split"] = sum(bool(ex.meta["exact_match"]) for ex in examples)
    if prior_pdb:  # identical sequence in an RNA entity of an earlier PDB entry (PDB feeds RNAcentral)
        prior_path = work / "prior_ids.json"
        if prior_path.exists():
            prior_ids = json.loads(prior_path.read_text())["ids"]
        else:
            prior_ids = search_entity_ids(until=RINALMO_CUTOFF)
            prior_path.write_text(json.dumps({"query_time": dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"), "until": RINALMO_CUTOFF, "ids": prior_ids}))
        log(f"prior PDB: {len(prior_ids)} RNA entities released on or before {RINALMO_CUTOFF}")
        prior = prior_release_index(fetch_entities(prior_ids, work / "graphql_prior", log, PRIOR_FIELDS))
        counts["9_prior_pdb_rna_entities"] = len(prior_ids)
        for ex in examples:
            first = prior.get(ex.seq, "")
            ex.meta.update(prior_pdb_release=first, seq_in_pdb_pre_ernie=bool(first) and first <= ERNIE_CUTOFF,
                           seq_in_pdb_pre_rinalmo=bool(first) and first <= RINALMO_CUTOFF)
        counts["9_seq_in_pdb_pre_ernie"] = sum(ex.meta["seq_in_pdb_pre_ernie"] for ex in examples)
        counts["9_seq_in_pdb_pre_rinalmo"] = sum(ex.meta["seq_in_pdb_pre_rinalmo"] for ex in examples)
    split_hits: dict[str, int] = {}
    for ex in examples:
        for s in index.get(ex.seq, []):
            split_hits[s] = split_hits.get(s, 0) + 1

    provenance = {
        "query_time_utc": query_time,
        "endpoints": {"search": SEARCH_URL, "graphql": GRAPHQL_URL, "model_server": MODEL_URL},
        "search": {"polymer_type": "RNA", "initial_release_date_after": after, "content": "experimental"},
        "parameters": {"min_len": MIN_LEN, "max_len": MAX_LEN, "max_n_frac": MAX_N_FRAC,
                       "max_resolution": MAX_RESOLUTION, "min_observed_frac": MIN_OBSERVED_FRAC, "min_span": MIN_SPAN,
                       "max_attempts_per_sequence": MAX_ATTEMPTS, "cluster_min_seq_id": CLUSTER_MIN_ID,
                       "cluster_coverage": CLUSTER_COV, "cluster_cov_mode": 0, "ernie_cutoff": ERNIE_CUTOFF,
                       "rinalmo_cutoff": RINALMO_CUTOFF},
        "tools": tool_versions(mmseqs),
        "counts": counts, "drop_reasons": drops, "exact_match_by_split": split_hits,
        "match_roots": {k: str(v) for k, v in (match_roots or {}).items()},
    }
    write_outputs(out, examples, group_members, provenance)
    log(f"wrote {len(examples)} sequences to {out}")
    return provenance


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="query RCSB, annotate base pairs, write the set")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--work", type=Path, default=None, help="downloads and caches (default: OUT/../work)")
    b.add_argument("--mmseqs", default=shutil.which("mmseqs") or "mmseqs")
    b.add_argument("--workers", type=int, default=6, help="concurrent downloads / FR3D processes")
    b.add_argument("--threads", type=int, default=8, help="MMseqs2 threads")
    b.add_argument("--after", default=ERNIE_CUTOFF, help="initial release date strictly after (YYYY-MM-DD)")
    b.add_argument("--bprna-root", type=Path, default=None, help="bpRNA split dir for the exact-match check")
    b.add_argument("--chanrg-root", type=Path, default=None, help="CHANRG split dir for the exact-match check")
    b.add_argument("--limit", type=int, default=None, help="first N entity ids only (smoke test)")
    b.add_argument("--no-prior-pdb", action="store_true", help="skip the identical-sequence-in-earlier-PDB flag")
    args = p.parse_args(argv)
    roots = {k: v for k, v in (("bprna", args.bprna_root), ("chanrg", args.chanrg_root)) if v is not None}
    work = args.work or args.out.parent / "work"
    prov = build(args.out, work, args.mmseqs, args.workers, args.threads, args.after, roots, args.limit,
                 not args.no_prior_pdb)
    print(json.dumps(prov["counts"], indent=2))


if __name__ == "__main__":
    main()
