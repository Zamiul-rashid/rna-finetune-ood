"""E5 for RNA-FM: pretraining exposure of the test sets to RNA-FM's corpus, whose RNAcentral release is not stated.

RNA-FM (Chen et al. 2022, arXiv 2204.00300) was pretrained on RNAcentral: about 27 million sequences from 47 member
databases, identical sequences removed with cd-hit-est at 100% -> 23.7 million ("RNAcentral100"); no length filter on
the corpus. The paper gives no release and the authors had not answered by 2026-11-24 (asked 2026-11-23). README
section 9 ("RNA-FM exposure and unexposed sets", and its 2026-11-24 addendum) fixes the inference:

    rnafm      best guess: RNAcentral 17.0 (2021-03-01) or 18.0 (2021-06-22), the only releases whose notes list 47
               Expert Databases (16.0: 45, 19.0: 48, 20.0: 49, 21.0: 51); release 17.0 has 26,129,714 active sequences
               ("about 27 million"). A test sequence counts for `rnafm` when it is exposed to either release (their
               union: the corpus is one of the two).
    rnafm_r16  lower bound registered on 2026-11-23 (release 16.0, Sep 2020)
    rnafm_r17, rnafm_r18   each release alone
    rnafm_r21  upper bound registered on 2026-11-23 (release 21.0, Oct 2022), here without ERNIE-RNA's length filter

Corpus records are streamed once, newest release first (21, 18, 17, 16); a record whose URS was in a release already
streamed is skipped (a URS is one sequence), and every record gets one flag bit per column it belongs to (membership
by URS in each release's `rnacentral_active.fasta.gz`). No length filter (RNA-FM crops inputs to 1,024 nt in
training, so a hit inside a longer corpus sequence means the corpus held it, not that the model saw that window).
Tiers, primary exposure definition, exact/containment scan and MMseqs2 search are rnaft.exposure's, unchanged.
Family-level counts are not built (secondary; RNA-FM's corpus has no per-release annotation file here).

The ERNIE-RNA / RiNALMo tables (rnaft.exposure build) are untouched; this writes its own directory.

CLI:
    python -m rnaft.exposure_rnafm build --out results/exposure_rnafm --downloads DIR --mmseqs PATH
        [--threads 12] [--chunk-residues 5e8] [--split-memory 8G] [--extra NAME=PATH.jsonl ...]
    downloads DIR holds rnacentral{16,17,18,21}_active.fasta.gz (and optionally rnacentral21_rfam_annotations.tsv.gz
    for the best hit's Rfam family).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from rnaft.data import RNA_ROOT, default_data_root
from rnaft.exposure import (CHUNK_RESIDUES, EXPOSED_TIERS, ID_HIGH, SEQUENCE_COLUMNS, TIERS, AnchorIndex, Exposure,
                            _hit_rfam, check_work_queries, corpus_chunks, extras_dict, fasta_urs_ids, in_sorted,
                            iter_fasta, mmseqs_search, parse_extra, query_rows, run, split_keys, split_name, to_dna,
                            unique_sequences, urs_int, urs_rfam_best, write_csv, write_fasta)

RELEASES = ("21", "18", "17", "16")  # streamed newest first
PRIMARY_RELEASES = ("17", "18")
COLUMNS = ("rnafm", "rnafm_r16", "rnafm_r17", "rnafm_r18", "rnafm_r21")
COLUMN_BIT = {c: 1 << k for k, c in enumerate(COLUMNS)}
DESCRIPTION = {
    "rnafm": "RNAcentral 17.0 or 18.0 active (union; best guess: the 47-database releases), no length filter",
    "rnafm_r16": "RNAcentral 16.0 active, no length filter (registered lower bound)",
    "rnafm_r17": "RNAcentral 17.0 active, no length filter",
    "rnafm_r18": "RNAcentral 18.0 active, no length filter",
    "rnafm_r21": "RNAcentral 21.0 active, no length filter (registered upper bound)",
}


def release_flags(urs: np.ndarray, urs_sets: dict[str, np.ndarray]) -> np.ndarray:
    """uint8 column flags of records with these URS (COLUMN_BIT; `rnafm` = in release 17 or 18)."""
    flags = np.zeros(len(urs), dtype=np.uint8)
    member = {r: in_sorted(urs, urs_sets[r]) for r in RELEASES}
    for r in RELEASES:
        flags |= np.where(member[r], COLUMN_BIT[f"rnafm_r{r}"], 0).astype(np.uint8)
    flags |= np.where(member["17"] | member["18"], COLUMN_BIT["rnafm"], 0).astype(np.uint8)
    return flags


def rnafm_batches(sources: dict[str, Path], urs_sets: dict[str, np.ndarray], batch: int = 200_000,
                  releases: tuple[str, ...] = RELEASES, flags_of=release_flags, max_len: int | None = None):
    """Yield (kind, ids, seqs, flags) of the union corpus: release 21, then each older release's records whose URS
    is in no newer release (kind `rnacentral<R>` / `rnacentral<R>_only`). Every yielded record has a flag.
    rnaft.exposure_rnaernie passes its own `releases` (newest first), `flags_of(urs, urs_sets)` and `max_len`
    (records of length >= max_len are dropped; None: no length filter, RNA-FM's case)."""
    streamed: list[str] = []

    def flush(rel, ids, raw):
        urs = np.array([urs_int(i) for i in ids], dtype=np.int64)
        keep = np.ones(len(urs), dtype=bool)
        if max_len is not None:
            keep &= np.array([len(s) < max_len for s in raw], dtype=bool)
        for newer in streamed:
            keep &= ~in_sorted(urs, urs_sets[newer])
        idx = np.flatnonzero(keep)
        ids, urs = [ids[i] for i in idx], urs[idx]
        seqs = [to_dna(raw[i]) for i in idx]
        flags = flags_of(urs, urs_sets)
        if len(flags) and not flags.all():
            raise ValueError(f"release {rel}: a record whose URS is not in its own release's id list")
        return ids, seqs, flags

    for rel in releases:
        kind = f"rnacentral{rel}" if not streamed else f"rnacentral{rel}_only"
        ids, raw = [], []
        for name, seq in iter_fasta(sources[rel]):
            ids.append(name)
            raw.append(seq)
            if len(raw) >= batch:
                yield (kind, *flush(rel, ids, raw))
                ids, raw = [], []
        if raw:
            yield (kind, *flush(rel, ids, raw))
        streamed.append(rel)


def sequence_rows(rows: list[dict], row_index: np.ndarray, total: Exposure, rfam_of: dict[int, str],
                  columns: tuple[str, ...] = COLUMNS) -> list[dict]:
    tiers = total.tiers()
    out = []
    for row, t in zip(rows, row_index):
        for c, corpus in enumerate(columns):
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


SUMMARY_COLUMNS = ["dataset", "split", "split_name", "corpus", "corpus_description", "n_seqs", "frac_exact",
                   *[f"frac_{t}" for t in TIERS], "frac_exposed_primary", "mmseqs_missed_contained"]


def summary_rows(seq_rows: list[dict], description: dict[str, str] = DESCRIPTION) -> list[dict]:
    """Per split and corpus of `description` (RNA-FM's columns by default; rnaft.exposure_structrfm passes its own)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in seq_rows:
        groups[(r["dataset"], r["split"], r["corpus"])].append(r)
    out = []
    for dataset, split in split_keys(seq_rows):
        for corpus in description:
            g = groups.get((dataset, split, corpus), [])
            if not g:
                continue
            n = len(g)
            row = {"dataset": dataset, "split": split, "split_name": split_name(dataset, split), "corpus": corpus,
                   "corpus_description": description[corpus], "n_seqs": n,
                   "frac_exact": sum(r["exact"] for r in g) / n,
                   **{f"frac_{t}": sum(r["tier"] == t for r in g) / n for t in TIERS},
                   "frac_exposed_primary": sum(r["exposed"] for r in g) / n,
                   "mmseqs_missed_contained": sum(not (r["best_identity"] >= ID_HIGH) for r in g if r["contained"])}
            out.append(row)
    return out


def summary_markdown(summary: list[dict]) -> str:
    lines = ["# E5 for RNA-FM: pretraining exposure of the test sets", "",
             "Fractions of each test split per exposure tier against RNA-FM's corpus, whose RNAcentral release is "
             "inferred (README section 9): `rnafm` = release 17.0 or 18.0 (best guess), `rnafm_r16` and `rnafm_r21` "
             "the registered bounds. `exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence "
             "(the primary definition, as for ERNIE-RNA and RiNALMo).", "",
             "| split | corpus | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['split_name']} | {r['corpus']} | {r['n_seqs']} | {r['frac_exact']:.3f} | "
                     f"{r['frac_exact_or_contained']:.3f} | {r['frac_id95_cov80']:.3f} | {r['frac_id80_cov80']:.3f} | "
                     f"{r['frac_none']:.3f} | **{r['frac_exposed_primary']:.3f}** |")
    lines += ["", "Corpora: " + "; ".join(f"`{c}` = {d}" for c, d in DESCRIPTION.items()) + ".", ""]
    return "\n".join(lines)


def build(out_dir: Path, downloads: Path, mmseqs: str, bprna_root: Path | None, chanrg_root: Path | None,
          threads: int = 12, chunk_residues: float = CHUNK_RESIDUES, work: Path | None = None,
          split_memory: str = "12G", extras: dict[str, Path] | None = None) -> None:
    """The RNA-FM exposure tables for the standard test splits (and `extras`, appended as dataset NAME, split
    `test`). Resumable like rnaft.exposure.build (finished chunks in `work/chunks`, stamped with the queries)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work or out_dir / "work")
    rows = query_rows(bprna_root, chanrg_root, extras)
    uniq, row_index = unique_sequences(rows)
    check_work_queries(work, uniq)
    (work / "chunks").mkdir(parents=True, exist_ok=True)
    log = (out_dir / "build.log").open("a")
    t0 = time.time()

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{(time.time() - t0) / 60:.1f} min] {msg}\n")
        log.flush()

    sources = {r: downloads / f"rnacentral{r}_active.fasta.gz" for r in RELEASES}
    missing = [str(p) for p in sources.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing downloads: {', '.join(missing)}")
    note(f"{len(rows)} test sequences, {len(uniq)} distinct"
         + (f"; extra sets {', '.join(f'{k}={v}' for k, v in extras.items())}" if extras else ""))
    query_fasta, query_db = work / "tests.fasta", work / "testsdb"
    if not Path(str(query_db) + ".dbtype").exists():
        write_fasta(query_fasta, range(len(uniq)), uniq)
        run([mmseqs, "createdb", query_fasta, query_db, "--dbtype", "2"], log)
    ids_path = work / "urs_ids.npz"
    if ids_path.exists():
        data = np.load(ids_path)
        urs_sets = {r: data[f"urs{r}"] for r in RELEASES}
    else:
        urs_sets = {}
        for r in RELEASES:
            urs_sets[r] = fasta_urs_ids(sources[r])
            note(f"release {r}: {len(urs_sets[r])} active URS")
        np.savez(ids_path, **{f"urs{r}": v for r, v in urs_sets.items()})
    counts = {r: len(v) for r, v in urs_sets.items()}
    counts["17_or_18"] = len(np.union1d(urs_sets["17"], urs_sets["18"]))
    for older in ("16", "17", "18"):
        counts[f"{older}_not_in_21"] = int((~in_sorted(urs_sets[older], urs_sets["21"])).sum())
    note(f"active URS per release: {counts}")

    index = AnchorIndex(uniq)
    total = Exposure(len(uniq), len(COLUMNS))
    stats = {"urs_counts": counts, "chunks": [], "records": defaultdict(int), "residues": 0}
    for k, (ids, seqs, flags, kinds, residues) in enumerate(
            corpus_chunks(rnafm_batches(sources, urs_sets), int(chunk_residues))):
        done = work / "chunks" / f"chunk{k:03d}.npz"
        for kind, n in kinds.items():
            stats["records"][kind] += n
        stats["residues"] += residues
        bits = {c: int(((flags & COLUMN_BIT[c]) > 0).sum()) for c in COLUMNS}
        stats["chunks"].append({"chunk": k, "records": len(seqs), "residues": residues, "kinds": kinds,
                                **{f"records_{c}": n for c, n in bits.items()}})
        if done.exists():
            total.merge(Exposure.load(done))
            note(f"chunk {k}: already done ({len(seqs)} records)")
            continue
        note(f"chunk {k}: {len(seqs)} records, {residues / 1e9:.2f} Gnt, {kinds}, {bits}")
        part = Exposure(len(uniq), len(COLUMNS))
        part.add_scan(index.scan(seqs), flags, ids)
        note(f"chunk {k}: exact scan done ({int(part.contained.any(1).sum())} test sequences contained)")
        q, t, f, c, b = mmseqs_search(mmseqs, query_db, seqs, work / "mm", threads, log, split_memory)
        part.add_alignments(q, t, f, c, b, flags, ids)
        note(f"chunk {k}: MMseqs2 done ({len(q)} alignments)")
        part.save(done)
        total.merge(part)
        del ids, seqs, flags, q, t, f, c, b
    note(f"corpus streamed: {dict(stats['records'])}, {stats['residues'] / 1e9:.2f} Gnt")
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=1, default=int))

    rfam_of: dict[int, str] = {}
    annotations = downloads / "rnacentral21_rfam_annotations.tsv.gz"
    if annotations.exists():
        hit_urs = {urs_int(h) for h in np.concatenate([total.hit_id.ravel(), total.contained_id.ravel()])
                   if h and h.startswith("URS")}
        rfam_of = urs_rfam_best(annotations, hit_urs)
    total.save(out_dir / "exposure_unique.npz")
    seq_rows = sequence_rows(rows, row_index, total, rfam_of)
    write_csv(out_dir / "exposure_sequences.csv", seq_rows, SEQUENCE_COLUMNS)
    summary = summary_rows(seq_rows)
    write_csv(out_dir / "exposure_summary.csv", summary, SUMMARY_COLUMNS)
    (out_dir / "exposure_summary.md").write_text(summary_markdown(summary))
    note("tables written")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rnaft.exposure_rnafm", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="RNA-FM exposure tables (pass the release files in --downloads)")
    b.add_argument("--out", type=Path, default=RNA_ROOT / "results" / "exposure_rnafm")
    b.add_argument("--downloads", type=Path, required=True)
    b.add_argument("--mmseqs", default="mmseqs")
    b.add_argument("--bprna-root", type=Path, default=default_data_root("bprna"))
    b.add_argument("--chanrg-root", type=Path, default=default_data_root("chanrg"))
    b.add_argument("--threads", type=int, default=12)
    b.add_argument("--chunk-residues", type=float, default=CHUNK_RESIDUES)
    b.add_argument("--split-memory", default="12G")
    b.add_argument("--work", type=Path, default=None)
    b.add_argument("--extra", type=parse_extra, action="append", default=[], metavar="NAME=PATH")
    args = p.parse_args(argv)
    if args.cmd == "build":
        build(args.out, args.downloads, args.mmseqs, args.bprna_root, args.chanrg_root, args.threads,
              args.chunk_residues, args.work, args.split_memory, extras_dict(args.extra))


if __name__ == "__main__":
    main()
