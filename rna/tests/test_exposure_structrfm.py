"""Tests for rnaft.exposure_structrfm: the corpus CSV reader and an end-to-end build with a mock search."""

import csv
import gzip

import numpy as np
import pytest

from rnaft import exposure_structrfm as xs
from tests.test_exposure import fake_mmseqs, rand_seq, write_split


def test_csv_batches_reads_name_and_seq(tmp_path):
    path = tmp_path / "c.csv.gz"
    with gzip.open(path, "wt") as handle:
        handle.write('name,seq,connects\nURS1_9606,acgu,"[0, 0, 0, 0]"\nURS2,GGNNX,"[0]"\n')
    batches = list(xs.csv_batches(path, batch=1))
    assert [b[1] for b in batches] == [["URS1_9606"], ["URS2"]]
    assert [b[2] for b in batches] == [["ACGT"], ["GGNNN"]] and all(b[3].tolist() == [1] for b in batches)
    bad = tmp_path / "bad.csv"
    bad.write_text("id,sequence\nx,ACGU\n")
    with pytest.raises(ValueError, match="no column"):
        list(xs.csv_batches(bad))
    with pytest.raises(SystemExit, match="extract the CSV"):
        list(xs.csv_batches(tmp_path / "RNAcentral_512_SS_connects.csv.tar.gz"))


def test_build_end_to_end_with_mock_search(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    s = {k: rand_seq(rng, 40) for k in ("inside", "near", "none")}
    bprna, chanrg = tmp_path / "data", tmp_path / "data" / "chanrg"
    write_split(bprna, "test_id", [{"id": "tin", "seq": s["inside"], "pairs": []}])
    write_split(bprna, "test_ood", [{"id": "tnear", "seq": s["near"], "pairs": []},
                                    {"id": "tnone", "seq": s["none"], "pairs": []}])
    meta = {"family": "RF00001", "clan": None, "architecture": None, "super_family": None}
    for split in ("test_id", "test_genA", "test_genC", "test_genF"):
        write_split(chanrg, split, [{"id": f"c_{split}", "seq": s["none"], "pairs": [], **meta}])
    near = s["near"][:20] + ("A" if s["near"][20] != "A" else "C") + s["near"][21:]
    corpus = tmp_path / "corpus.csv"
    corpus.write_text(f'name,seq,connects\nURS0000000001,GG{s["inside"].replace("T", "U")},"[]"\n'
                      f'URS0000000002,{near},"[]"\n')
    holder = {}
    real_unique = xs.unique_sequences

    def capture(rows):
        uniq, idx = real_unique(rows)
        holder["uniq"] = uniq
        return uniq, idx

    monkeypatch.setattr(xs, "unique_sequences", capture)
    monkeypatch.setattr(xs, "run", lambda cmd, log: None)
    monkeypatch.setattr(xs, "mmseqs_search", fake_mmseqs(lambda: holder["uniq"]))
    out = tmp_path / "out"
    xs.build(out, corpus, "mmseqs", bprna, chanrg, threads=1, chunk_residues=40)
    with (out / "exposure_sequences.csv").open() as handle:
        rows = {(r["id"], r["corpus"]): r for r in csv.DictReader(handle)}
    assert {c for _, c in rows} == {"structrfm"}
    assert rows[("tin", "structrfm")]["tier"] == "exact_or_contained"
    assert rows[("tin", "structrfm")]["exact_or_contained_hit"] == "URS0000000001"
    assert rows[("tnear", "structrfm")]["tier"] == "id95_cov80" and rows[("tnone", "structrfm")]["tier"] == "none"
    with (out / "exposure_summary.csv").open() as handle:
        summary = {r["split_name"]: r for r in csv.DictReader(handle)}
    assert float(summary["TS0"]["frac_exposed_primary"]) == 1.0
    assert float(summary["bpRNA-new"]["frac_exposed_primary"]) == 0.5
    assert (out / "exposure_summary.md").read_text().startswith("# E5 for structRFM")
    first = (out / "exposure_sequences.csv").read_bytes()
    xs.build(out, corpus, "mmseqs", bprna, chanrg, threads=1, chunk_residues=40)  # resumes from the finished chunks
    assert (out / "exposure_sequences.csv").read_bytes() == first
    with pytest.raises(SystemExit, match="missing corpus"):
        xs.build(tmp_path / "y", tmp_path / "nope.csv", "mmseqs", bprna, chanrg)


# sha256 prefixes of the tables built by main at 0956e0e (corpus_stats.json holds the tmp path: not compared)
STRUCTRFM_GOLDEN = {"exposure_sequences.csv": "5459bd5640d3bc5f", "exposure_summary.csv": "b189c4d77128e7f8",
                    "exposure_summary.md": "72552be04ae29ccf"}


def test_build_outputs_unchanged(tmp_path, monkeypatch):
    """structRFM's tables on a fixed fixture are byte-identical to those built before rnaft.exposure_rnaernie."""
    import hashlib

    rng = np.random.default_rng(7)
    s = {k: rand_seq(rng, 40) for k in ("inside", "near", "none")}
    bprna, chanrg = tmp_path / "data", tmp_path / "data" / "chanrg"
    write_split(bprna, "test_id", [{"id": "tin", "seq": s["inside"], "pairs": []}])
    write_split(bprna, "test_ood", [{"id": "tnear", "seq": s["near"], "pairs": []},
                                    {"id": "tnone", "seq": s["none"], "pairs": []}])
    meta = {"family": "RF00001", "clan": None, "architecture": None, "super_family": None}
    for split in ("test_id", "test_genA", "test_genC", "test_genF"):
        write_split(chanrg, split, [{"id": f"c_{split}", "seq": s["none"], "pairs": [], **meta}])
    near = s["near"][:20] + ("A" if s["near"][20] != "A" else "C") + s["near"][21:]
    corpus = tmp_path / "corpus.csv"
    corpus.write_text(f'name,seq,connects\nURS0000000001,GG{s["inside"].replace("T", "U")},"[]"\n'
                      f'URS0000000002,{near},"[]"\n')
    holder = {}
    real_unique = xs.unique_sequences
    monkeypatch.setattr(xs, "unique_sequences", lambda rows: holder.setdefault("u", real_unique(rows)))
    monkeypatch.setattr(xs, "run", lambda cmd, log: None)
    monkeypatch.setattr(xs, "mmseqs_search", fake_mmseqs(lambda: holder["u"][0]))
    out = tmp_path / "out"
    xs.build(out, corpus, "mmseqs", bprna, chanrg, threads=1, chunk_residues=40)
    got = {n: hashlib.sha256((out / n).read_bytes()).hexdigest()[:16]
           for n in ("exposure_sequences.csv", "exposure_summary.csv", "exposure_summary.md")}
    assert got == STRUCTRFM_GOLDEN, got
