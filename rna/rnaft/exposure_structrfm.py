"""E5 for structRFM: pretraining exposure of the test sets to structRFM's published pretraining corpus.

structRFM (Zhu et al., Nature 2026) was pretrained on about 21 million RNAcentral sequences of at most 512 nt paired
with predicted secondary structures. The authors publish that corpus (Zenodo 10.5281/zenodo.16754363,
`RNAcentral_512_SS_connects.csv.tar.gz`, md5 24c6c7789fe366299ae00640f5f1a744), a CSV with columns `name`, `seq`,
`connects` (the columns the authors' loader reads, src/structRFM/data/RNAdata.py). So exposure is measured against the
actual corpus, not inferred from an RNAcentral release (docs/structrfm_note.md).

    structrfm  every row of that CSV, no further filter. The authors' pretraining script holds out a seeded 5%
               (`train_test_split(test_size=0.05)`) as its validation set; those rows are kept, so the table is an
               upper bound on what the model was trained on (it saw the 5% only through validation loss).

Only the corpus reader is new: query rows, tiers, the primary exposure definition, the exact/containment anchor scan,
the MMseqs2 search, chunking and resumption are rnaft.exposure's, and the table rows are rnaft.exposure_rnafm's
(`sequence_rows`, `summary_rows` with this module's single column). Family-level counts are not built.

CLI:
    tar -xzf RNAcentral_512_SS_connects.csv.tar.gz          # the reader takes a .csv or a .csv.gz, not the tar
    python -m rnaft.exposure_structrfm build --out results/exposure_structrfm --corpus PATH.csv --mmseqs PATH
        [--threads 12] [--chunk-residues 5e8] [--split-memory 12G] [--extra NAME=PATH.jsonl ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from rnaft.data import RNA_ROOT, default_data_root
from rnaft.exposure import (CHUNK_RESIDUES, SEQUENCE_COLUMNS, AnchorIndex, Exposure, check_work_queries, corpus_chunks,
                            extras_dict, mmseqs_search, open_text, parse_extra, query_rows, run, to_dna,
                            unique_sequences, write_csv, write_fasta)
from rnaft.exposure_rnafm import SUMMARY_COLUMNS, sequence_rows, summary_rows

COLUMNS = ("structrfm",)
DESCRIPTION = {"structrfm": "structRFM's published pretraining corpus (Zenodo 10.5281/zenodo.16754363, "
                            "RNAcentral_512_SS_connects.csv: RNAcentral, <= 512 nt), every row incl. the authors' "
                            "5% validation split"}
ID_COLUMN, SEQ_COLUMN = "name", "seq"


def csv_batches(path: Path, batch: int = 200_000):
    """Yield (kind, ids, seqs, flags) batches of a corpus CSV with `name` and `seq` columns (.csv or .csv.gz);
    every record belongs to the one column (flag 1). Sequences go to the search alphabet (rnaft.exposure.to_dna)."""
    if str(path).endswith((".tar.gz", ".tgz", ".tar")):
        raise SystemExit(f"{path}: extract the CSV first (tar -xzf); the reader takes a .csv or .csv.gz")
    reader = csv.DictReader(open_text(path))
    missing = {ID_COLUMN, SEQ_COLUMN} - set(reader.fieldnames or ())
    if missing:
        raise ValueError(f"{path}: no column {sorted(missing)} (header: {reader.fieldnames})")
    ids, seqs = [], []
    for row in reader:
        ids.append(row[ID_COLUMN])
        seqs.append(to_dna(row[SEQ_COLUMN]))
        if len(seqs) >= batch:
            yield "csv", ids, seqs, np.ones(len(seqs), dtype=np.uint8)
            ids, seqs = [], []
    if seqs:
        yield "csv", ids, seqs, np.ones(len(seqs), dtype=np.uint8)


def summary_markdown(summary: list[dict]) -> str:
    lines = ["# E5 for structRFM: pretraining exposure of the test sets", "",
             "Fractions of each test split per exposure tier against structRFM's published pretraining corpus "
             "(`exposed` = exact/contained or >= 95% identity over >= 80% of the test sequence, the primary "
             "definition, as for the other models).", "",
             "| split | n | exact | exact/contained | >=95%/80% | >=80%/80% | none | exposed |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['split_name']} | {r['n_seqs']} | {r['frac_exact']:.3f} | "
                     f"{r['frac_exact_or_contained']:.3f} | {r['frac_id95_cov80']:.3f} | {r['frac_id80_cov80']:.3f} | "
                     f"{r['frac_none']:.3f} | **{r['frac_exposed_primary']:.3f}** |")
    return "\n".join(lines + ["", f"Corpus: {DESCRIPTION['structrfm']}.", ""])


def build(out_dir: Path, corpus: Path, mmseqs: str, bprna_root: Path | None, chanrg_root: Path | None,
          threads: int = 12, chunk_residues: float = CHUNK_RESIDUES, work: Path | None = None,
          split_memory: str = "12G", extras: dict[str, Path] | None = None) -> None:
    """The structRFM exposure tables for the standard test splits (and `extras`, as dataset NAME, split `test`).
    Resumable like rnaft.exposure.build (finished chunks in `work/chunks`, stamped with the queries)."""
    if not Path(corpus).exists():
        raise SystemExit(f"missing corpus: {corpus}")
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

    note(f"{len(rows)} test sequences, {len(uniq)} distinct; corpus {corpus}")
    query_fasta, query_db = work / "tests.fasta", work / "testsdb"
    if not Path(str(query_db) + ".dbtype").exists():
        write_fasta(query_fasta, range(len(uniq)), uniq)
        run([mmseqs, "createdb", query_fasta, query_db, "--dbtype", "2"], log)
    index = AnchorIndex(uniq)
    total = Exposure(len(uniq), len(COLUMNS))
    stats = {"corpus": str(corpus), "chunks": [], "records": 0, "residues": 0}
    for k, (ids, seqs, flags, _, residues) in enumerate(corpus_chunks(csv_batches(corpus), int(chunk_residues))):
        done = work / "chunks" / f"chunk{k:03d}.npz"
        stats["records"] += len(seqs)
        stats["residues"] += residues
        stats["chunks"].append({"chunk": k, "records": len(seqs), "residues": residues})
        if done.exists():
            total.merge(Exposure.load(done))
            note(f"chunk {k}: already done ({len(seqs)} records)")
            continue
        note(f"chunk {k}: {len(seqs)} records, {residues / 1e9:.2f} Gnt")
        part = Exposure(len(uniq), len(COLUMNS))
        part.add_scan(index.scan(seqs), flags, ids)
        q, t, f, c, b = mmseqs_search(mmseqs, query_db, seqs, work / "mm", threads, log, split_memory)
        part.add_alignments(q, t, f, c, b, flags, ids)
        note(f"chunk {k}: scan and MMseqs2 done ({int(part.contained.any(1).sum())} contained, {len(q)} alignments)")
        part.save(done)
        total.merge(part)
    note(f"corpus streamed: {stats['records']} records, {stats['residues'] / 1e9:.2f} Gnt")
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=1, default=int))
    total.save(out_dir / "exposure_unique.npz")
    seq_rows = sequence_rows(rows, row_index, total, {}, COLUMNS)
    write_csv(out_dir / "exposure_sequences.csv", seq_rows, SEQUENCE_COLUMNS)
    summary = summary_rows(seq_rows, DESCRIPTION)
    write_csv(out_dir / "exposure_summary.csv", summary, SUMMARY_COLUMNS)
    (out_dir / "exposure_summary.md").write_text(summary_markdown(summary))
    note("tables written")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rnaft.exposure_structrfm", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="structRFM exposure tables against its corpus CSV")
    b.add_argument("--out", type=Path, default=RNA_ROOT / "results" / "exposure_structrfm")
    b.add_argument("--corpus", type=Path, required=True, help="RNAcentral_512_SS_connects.csv (or .csv.gz)")
    b.add_argument("--mmseqs", default="mmseqs")
    b.add_argument("--bprna-root", type=Path, default=default_data_root("bprna"))
    b.add_argument("--chanrg-root", type=Path, default=default_data_root("chanrg"))
    b.add_argument("--threads", type=int, default=12)
    b.add_argument("--chunk-residues", type=float, default=CHUNK_RESIDUES)
    b.add_argument("--split-memory", default="12G")
    b.add_argument("--work", type=Path, default=None)
    b.add_argument("--extra", type=parse_extra, action="append", default=[], metavar="NAME=PATH")
    args = p.parse_args(argv)
    build(args.out, args.corpus, args.mmseqs, args.bprna_root, args.chanrg_root, args.threads, args.chunk_residues,
          args.work, args.split_memory, extras_dict(args.extra))
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
