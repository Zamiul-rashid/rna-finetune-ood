"""E5 for RNAErnie: pretraining exposure of the test sets to RNAErnie's corpus, whose RNAcentral release is not stated.

RNAErnie (Wang et al., Nature Machine Intelligence 2024) was pretrained on "a subset of RNAcentral", about 23 million
sequences shorter than 512 nt ("nts<512"); the release is not stated (docs/rnaernie_note.md). Two inputs, both
optional, at least one required, each giving columns of one output table with rule 1's tiers, scan and search:

    rnaernie_r<R>          release bracket: RNAcentral release R's active sequences shorter than --max-len (default
                           512, exclusive), one column per release of --releases (default 16 17 18 21), role
                           sensitivity. corpus_stats.json gives, per release, the active sequences and those under the
                           bound: the release whose count is closest to the authors' "about 23 million" is the evidence
                           for the best-guess release.
    rnaernie               only with --primary R [R ...]: exposed when exposed to any of those releases (their union,
                           as RNA-FM's `rnafm`). It is derived from the per-release columns when the tables are written
                           (Exposure.merge, the same best-hit order as the search), so setting --primary after seeing
                           the counts reuses every searched chunk.
    rnaernie_authors_file  --authors-fasta: a FASTA (plain or .gz) the authors publish as their pretraining set, with
                           the same length bound; records before and after it are counted. Not verified to be the exact
                           pretraining file unless shown to be.

The release FASTAs are streamed newest release first, each URS once (rnaft.exposure_rnafm.rnafm_batches with this
module's releases, flags and length bound). The authors' file is streamed on its own (its headers need not be URS ids),
so a sequence in both inputs is searched twice; each column only ever sees its own records. Each input has its own chunk directory, named by its parameters (releases and bound; file name, size and bound), so a
build resumes from finished chunks, and adding the authors' file later or changing --primary reuses the bracket's
chunks; changing --releases or --max-len starts that input afresh. Family-level counts and the hit's Rfam family are
not built.

CLI:
    python -m rnaft.exposure_rnaernie build --out results/exposure_rnaernie --downloads DIR --mmseqs PATH
        [--releases 16 17 18 21] [--primary R ...] [--max-len 512] [--authors-fasta PATH.fa[.gz]]
        [--threads 12] [--chunk-residues 5e8] [--split-memory 12G] [--extra NAME=PATH.jsonl ...]
    DIR holds rnacentral{R}_active.fasta.gz for every R of --releases.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rnaft.data import RNA_ROOT, default_data_root
from rnaft.exposure import (CHUNK_RESIDUES, SEQUENCE_COLUMNS, AnchorIndex, Exposure, check_work_queries, corpus_chunks,
                            extras_dict, fasta_urs_ids, in_sorted, iter_fasta, mmseqs_search, parse_extra, query_rows,
                            run, to_dna, unique_sequences, write_csv, write_fasta)
from rnaft.exposure_rnafm import SUMMARY_COLUMNS, rnafm_batches, sequence_rows, summary_rows

RELEASES = ("16", "17", "18", "21")
MAX_LEN = 512  # exclusive: the authors' "nts<512"
AUTHORS_COLUMN = "rnaernie_authors_file"
AUTHORS_23M = 23_000_000  # the authors' "about 23 million"


def release_order(releases) -> tuple[str, ...]:
    """Distinct releases, oldest first (the column order); streamed in reverse."""
    return tuple(sorted(set(releases), key=float))


def bracket_flags(releases: tuple[str, ...]):
    """flags_of(urs, urs_sets) for rnafm_batches: bit k = in releases[k] (oldest first)."""
    def flags_of(urs: np.ndarray, urs_sets: dict[str, np.ndarray]) -> np.ndarray:
        flags = np.zeros(len(urs), dtype=np.uint8)
        for k, r in enumerate(releases):
            flags |= np.where(in_sorted(urs, urs_sets[r]), 1 << k, 0).astype(np.uint8)
        return flags
    return flags_of


def authors_batches(path: Path, max_len: int, counts: dict, batch: int = 200_000):
    """Yield (kind, ids, seqs, flags) of the records of a FASTA shorter than `max_len` (streamed); `counts` gets the
    records read, kept, and dropped as empty."""
    for key in ("records", "records_lt_max_len", "records_empty"):
        counts[key] = 0
    ids, seqs = [], []
    for name, seq in iter_fasta(path):
        counts["records"] += 1
        if not seq:
            counts["records_empty"] += 1
            continue
        if len(seq) >= max_len:
            continue
        counts["records_lt_max_len"] += 1
        ids.append(name)
        seqs.append(to_dna(seq))
        if len(seqs) >= batch:
            yield "authors_file", ids, seqs, np.ones(len(seqs), dtype=np.uint8)
            ids, seqs = [], []
    if seqs:
        yield "authors_file", ids, seqs, np.ones(len(seqs), dtype=np.uint8)


def column(total: Exposure, c: int) -> Exposure:
    out = Exposure(total.exact.shape[0], 1)
    for k in vars(out):
        setattr(out, k, getattr(total, k)[:, [c]].copy())
    return out


def union_column(total: Exposure, cols: list[int]) -> Exposure:
    """One column: the corpus that is the union of `cols` (best hit over them, as one search over the union)."""
    out = column(total, cols[0])
    for c in cols[1:]:
        out.merge(column(total, c))
    return out


def concat(parts: list[Exposure]) -> Exposure:
    out = Exposure(parts[0].exact.shape[0], 0)
    for k in vars(out):
        setattr(out, k, np.concatenate([getattr(p, k) for p in parts], axis=1))
    return out


def descriptions(releases: tuple[str, ...], primary: tuple[str, ...], max_len: int,
                 authors: Path | None) -> dict[str, str]:
    out = {}
    if primary:
        out["rnaernie"] = (f"RNAcentral {' or '.join(primary)} active, length < {max_len} (union; release inferred, "
                           "not stated by the authors)")
    for r in releases:
        out[f"rnaernie_r{r}"] = f"RNAcentral {r} active, length < {max_len} (release bracket; sensitivity)"
    if authors is not None:
        out[AUTHORS_COLUMN] = (f"authors' published pretraining FASTA {Path(authors).name}, length < {max_len} "
                               "(not verified to be the exact pretraining file)")
    return out


def summary_markdown(summary: list[dict], description: dict[str, str], stats: dict) -> str:
    """Exposed fraction (rule 1, primary definition) of each split per column, side by side."""
    cols = list(description)
    by = {(r["split_name"], r["corpus"]): r for r in summary}
    splits = list(dict.fromkeys(r["split_name"] for r in summary))
    lines = ["# E5 for RNAErnie: pretraining exposure of the test sets", "",
             "Fraction of each test split exposed (exact/contained or >= 95% identity over >= 80% of the test "
             "sequence, the primary definition, as for the other models) per corpus column. RNAErnie's RNAcentral "
             "release is not stated by its authors: the `rnaernie_r*` columns are a length-filtered release bracket "
             f"(inferred), `{AUTHORS_COLUMN}` is the file the authors publish.", "",
             "| split | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for s in splits:
        n = next(by[(s, c)]["n_seqs"] for c in cols if (s, c) in by)
        lines.append(f"| {s} | {n} | " + " | ".join(
            f"{by[(s, c)]['frac_exposed_primary']:.3f}" if (s, c) in by else "-" for c in cols) + " |")
    lines += ["", "Corpora: " + "; ".join(f"`{c}` = {d}" for c, d in description.items()) + ".", ""]
    if "releases" in stats:
        lines += [f"Active sequences per release (all; length < {stats['max_len_exclusive']}): " + "; ".join(
            f"{r}: {v['active']:,}; {v['active_lt_max_len']:,}" for r, v in stats["releases"].items())
            + f". Closest to the authors' about 23 million: release {stats['closest_to_23M']}.", ""]
    if "authors_file" in stats:
        a = stats["authors_file"]
        lines += [f"Authors' file: {a['records']:,} records, {a['records_lt_max_len']:,} shorter than "
                  f"{stats['max_len_exclusive']} nt ({a['records_empty']:,} empty).", ""]
    return "\n".join(lines)


def build(out_dir: Path, mmseqs: str, bprna_root: Path | None, chanrg_root: Path | None,
          downloads: Path | None = None, releases=RELEASES, primary=(), max_len: int = MAX_LEN,
          authors_fasta: Path | None = None, threads: int = 12, chunk_residues: float = CHUNK_RESIDUES,
          work: Path | None = None, split_memory: str = "12G", extras: dict[str, Path] | None = None) -> None:
    """The RNAErnie exposure tables for the standard test splits (and `extras`, as dataset NAME, split `test`) against
    the release bracket (`downloads`) and/or the authors' file. Resumable per input (module docstring)."""
    releases, primary = release_order(releases), release_order(primary)
    if downloads is None and authors_fasta is None:
        raise SystemExit("give --downloads (release bracket) or --authors-fasta, or both")
    if primary and downloads is None:
        raise SystemExit("--primary needs the release bracket (--downloads)")
    if set(primary) - set(releases):
        raise SystemExit(f"--primary {sorted(set(primary) - set(releases))} not in --releases {list(releases)}")
    if len(releases) > 8:
        raise SystemExit("at most 8 releases (one flag bit each)")
    sources = {r: Path(downloads) / f"rnacentral{r}_active.fasta.gz" for r in releases} if downloads else {}
    missing = [str(p) for p in [*sources.values(), *([authors_fasta] if authors_fasta else [])] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing inputs: {', '.join(missing)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work or out_dir / "work")
    rows = query_rows(bprna_root, chanrg_root, extras)
    uniq, row_index = unique_sequences(rows)
    check_work_queries(work, uniq)
    log = (out_dir / "build.log").open("a")
    t0 = time.time()

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{(time.time() - t0) / 60:.1f} min] {msg}\n")
        log.flush()

    note(f"{len(rows)} test sequences, {len(uniq)} distinct; releases {list(releases) if sources else 'none'}, "
         f"primary {list(primary)}, length < {max_len}; authors' file {authors_fasta}")
    query_fasta, query_db = work / "tests.fasta", work / "testsdb"
    if not Path(str(query_db) + ".dbtype").exists():
        write_fasta(query_fasta, range(len(uniq)), uniq)
        run([mmseqs, "createdb", query_fasta, query_db, "--dbtype", "2"], log)
    index = AnchorIndex(uniq)

    def search(chunks, chunk_dir: Path, n_columns: int) -> tuple[Exposure, list[dict]]:
        """Scan and search every chunk (or load it if finished); the merged Exposure and per-chunk stats."""
        chunk_dir.mkdir(parents=True, exist_ok=True)
        total, chunk_stats = Exposure(len(uniq), n_columns), []
        for k, (ids, seqs, flags, kinds, residues) in enumerate(chunks):
            done = chunk_dir / f"chunk{k:03d}.npz"
            bits = [int(((flags & (1 << c)) > 0).sum()) for c in range(n_columns)]
            chunk_stats.append({"chunk": k, "records": len(seqs), "residues": residues, "kinds": kinds,
                                "records_per_column": bits})
            if done.exists():
                total.merge(Exposure.load(done))
                note(f"{chunk_dir.name} chunk {k}: already done ({len(seqs)} records)")
                continue
            note(f"{chunk_dir.name} chunk {k}: {len(seqs)} records, {residues / 1e9:.2f} Gnt, {kinds}, {bits}")
            part = Exposure(len(uniq), n_columns)
            part.add_scan(index.scan(seqs), flags, ids)
            q, t, f, c, b = mmseqs_search(mmseqs, query_db, seqs, work / "mm", threads, log, split_memory)
            part.add_alignments(q, t, f, c, b, flags, ids)
            note(f"{chunk_dir.name} chunk {k}: scan and MMseqs2 done ({int(part.contained.any(1).sum())} contained, "
                 f"{len(q)} alignments)")
            part.save(done)
            total.merge(part)
            del ids, seqs, flags, q, t, f, c, b
        return total, chunk_stats

    stats: dict = {"max_len_exclusive": max_len}
    parts, columns = [], []
    if sources:
        ids_path = work / "urs_ids.npz"
        stored = dict(np.load(ids_path)) if ids_path.exists() else {}
        urs_sets = {}
        for r in releases:
            if f"urs{r}" not in stored:
                stored[f"urs{r}"] = fasta_urs_ids(sources[r])
                note(f"release {r}: {len(stored[f'urs{r}'])} active URS")
                np.savez(ids_path, **stored)
            urs_sets[r] = stored[f"urs{r}"]
        batches = rnafm_batches(sources, urs_sets, releases=releases[::-1], flags_of=bracket_flags(releases),
                                max_len=max_len)
        total, chunk_stats = search(corpus_chunks(batches, int(chunk_residues)),
                                    work / "chunks" / f"bracket_r{'-'.join(releases)}_lt{max_len}", len(releases))
        under = [sum(s["records_per_column"][k] for s in chunk_stats) for k in range(len(releases))]
        stats["releases"] = {r: {"active": int(len(urs_sets[r])), "active_lt_max_len": n}
                             for r, n in zip(releases, under)}
        stats["closest_to_23M"] = min(releases, key=lambda r: abs(stats["releases"][r]["active_lt_max_len"]
                                                                  - AUTHORS_23M))
        stats["bracket_chunks"] = chunk_stats
        note(f"bracket streamed: {stats['releases']}")
        if primary:
            parts.append(union_column(total, [releases.index(r) for r in primary]))
            columns.append("rnaernie")
        parts.append(total)
        columns += [f"rnaernie_r{r}" for r in releases]
    if authors_fasta is not None:
        authors_fasta = Path(authors_fasta)
        counts: dict = {"path": str(authors_fasta)}
        tag = f"authors_{authors_fasta.name}_{authors_fasta.stat().st_size}_lt{max_len}"
        # ponytail: no dedup against the bracket's records (searched twice); dedup by sequence hash if time matters
        total, chunk_stats = search(corpus_chunks(authors_batches(authors_fasta, max_len, counts), int(chunk_residues)),
                                    work / "chunks" / tag, 1)
        stats["authors_file"] = {**counts, "chunks": chunk_stats}
        note(f"authors' file streamed: {counts}")
        parts.append(total)
        columns.append(AUTHORS_COLUMN)
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=1, default=int))

    total = concat(parts)
    total.save(out_dir / "exposure_unique.npz")
    description = descriptions(releases if sources else (), primary, max_len, authors_fasta)
    assert list(description) == columns
    seq_rows = sequence_rows(rows, row_index, total, {}, tuple(columns))
    write_csv(out_dir / "exposure_sequences.csv", seq_rows, SEQUENCE_COLUMNS)
    summary = summary_rows(seq_rows, description)
    write_csv(out_dir / "exposure_summary.csv", summary, SUMMARY_COLUMNS)
    (out_dir / "exposure_summary.md").write_text(summary_markdown(summary, description, stats))
    note(f"tables written: columns {columns}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rnaft.exposure_rnaernie", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="RNAErnie exposure tables (release bracket and/or the authors' FASTA)")
    b.add_argument("--out", type=Path, default=RNA_ROOT / "results" / "exposure_rnaernie")
    b.add_argument("--downloads", type=Path, default=None, help="holds rnacentral{R}_active.fasta.gz per --releases")
    b.add_argument("--releases", nargs="+", default=list(RELEASES), metavar="R")
    b.add_argument("--primary", nargs="+", default=[], metavar="R",
                   help="releases OR-combined into the column `rnaernie` (set after reading corpus_stats.json)")
    b.add_argument("--max-len", type=int, default=MAX_LEN, help="keep corpus sequences shorter than this (exclusive)")
    b.add_argument("--authors-fasta", type=Path, default=None, help="the authors' pretraining FASTA (plain or .gz)")
    b.add_argument("--mmseqs", default="mmseqs")
    b.add_argument("--bprna-root", type=Path, default=default_data_root("bprna"))
    b.add_argument("--chanrg-root", type=Path, default=default_data_root("chanrg"))
    b.add_argument("--threads", type=int, default=12)
    b.add_argument("--chunk-residues", type=float, default=CHUNK_RESIDUES)
    b.add_argument("--split-memory", default="12G")
    b.add_argument("--work", type=Path, default=None)
    b.add_argument("--extra", type=parse_extra, action="append", default=[], metavar="NAME=PATH")
    args = p.parse_args(argv)
    build(args.out, args.mmseqs, args.bprna_root, args.chanrg_root, args.downloads, args.releases, args.primary,
          args.max_len, args.authors_fasta, args.threads, args.chunk_residues, args.work, args.split_memory,
          extras_dict(args.extra))
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
