"""Tests for rnaft.exposure_rnaernie: the length-filtered release bracket, the authors' FASTA, the derived primary
column, resumption, and an end-to-end build with the MMseqs2 search mocked (as in test_exposure_structrfm)."""

import csv
import json

import numpy as np
import pytest

from rnaft import exposure_rnaernie as xe
from rnaft.exposure import TIERS
from tests.test_exposure import fake_mmseqs, rand_seq, write_gz, write_split


def test_bracket_stream_length_bound_is_exclusive_and_flags_per_release(tmp_path):
    rels = xe.release_order(["21", "16", "17"])
    assert rels == ("16", "17", "21")
    write_gz(tmp_path / "r21.fa.gz", ">URS0000000001 a\nACGU\n>URS0000000002 b\n" + "A" * 9 + "\n"
             ">URS0000000003 c\n" + "C" * 10 + "\n")
    write_gz(tmp_path / "r17.fa.gz", ">URS0000000001 a\nACGU\n>URS0000000004 d\nGGGG\n")
    write_gz(tmp_path / "r16.fa.gz", ">URS0000000004 d\nGGGG\n")
    sources = {r: tmp_path / f"r{r}.fa.gz" for r in rels}
    urs_sets = {"21": np.array([1, 2, 3]), "17": np.array([1, 4]), "16": np.array([4])}
    got = {}
    for kind, ids, seqs, flags in xe.rnafm_batches(sources, urs_sets, batch=1, releases=rels[::-1],
                                                   flags_of=xe.bracket_flags(rels), max_len=10):
        for i, s, f in zip(ids, seqs, flags):
            assert i not in got
            got[i] = (kind, s, int(f))
    assert got["URS0000000001"] == ("rnacentral21", "ACGT", 0b110)  # in 17 and 21
    assert got["URS0000000002"] == ("rnacentral21", "A" * 9, 0b100)  # 9 < 10: kept
    assert "URS0000000003" not in got  # 10 nt: not shorter than the bound
    assert got["URS0000000004"] == ("rnacentral17_only", "GGGG", 0b011)
    assert len(got) == 3


def test_authors_batches_counts_and_bound(tmp_path):
    fa = tmp_path / "pretrain.fa"
    fa.write_text(">s1 x\nacgu\nACGU\n>s2\n" + "G" * 10 + "\n>s3\n>s4\nNNNN\n")
    counts = {}
    batches = list(xe.authors_batches(fa, 10, counts, batch=1))
    assert [b[1] for b in batches] == [["s1"], ["s4"]] and [b[2] for b in batches] == [["ACGTACGT"], ["NNNN"]]
    assert counts == {"records": 4, "records_lt_max_len": 2, "records_empty": 1}
    write_gz(tmp_path / "pretrain.fa.gz", fa.read_text())
    gz_counts = {}
    assert [b[1] for b in xe.authors_batches(tmp_path / "pretrain.fa.gz", 10, gz_counts)] == [["s1", "s4"]]
    assert gz_counts == counts


@pytest.fixture
def rnaernie_data(tmp_path):
    rng = np.random.default_rng(11)
    s = {k: rand_seq(rng, 40) for k in ("in17", "only21", "only16", "near18", "edge", "long", "auth", "none")}
    bprna, chanrg = tmp_path / "data", tmp_path / "data" / "chanrg"
    write_split(bprna, "test_id", [{"id": "t17", "seq": s["in17"], "pairs": []},
                                   {"id": "t21", "seq": s["only21"], "pairs": []},
                                   {"id": "tedge", "seq": s["edge"], "pairs": []}])
    write_split(bprna, "test_ood", [{"id": "t16", "seq": s["only16"], "pairs": []},
                                    {"id": "tnear", "seq": s["near18"], "pairs": []},
                                    {"id": "tlong", "seq": s["long"], "pairs": []},
                                    {"id": "tauth", "seq": s["auth"], "pairs": []}])
    meta = {"family": "RF00001", "clan": None, "architecture": None, "super_family": None}
    for split in ("test_id", "test_genA", "test_genC", "test_genF"):
        write_split(chanrg, split, [{"id": f"c_{split}", "seq": s["none"], "pairs": [], **meta}])
    dl = tmp_path / "dl"
    dl.mkdir()
    near = s["near18"][:20] + ("A" if s["near18"][20] != "A" else "C") + s["near18"][21:]
    pad = "U" * 471  # 471 + 40 = 511 nt: kept; 472 + 40 = 512 nt: dropped
    write_gz(dl / "rnacentral21_active.fasta.gz",
             f">URS0000000001 x\nGG{s['in17']}\n>URS0000000002 x\n{s['only21']}\n"
             f">URS0000000006 x\n{pad}{s['edge']}\n>URS0000000007 x\nU{pad}{s['long']}\n")
    write_gz(dl / "rnacentral18_active.fasta.gz", f">URS0000000001 x\nGG{s['in17']}\n>URS0000000003 x\n{near}\n")
    write_gz(dl / "rnacentral17_active.fasta.gz", f">URS0000000001 x\nGG{s['in17']}\n")
    write_gz(dl / "rnacentral16_active.fasta.gz", f">URS0000000004 x\n{s['only16']}\n")
    authors = tmp_path / "rnaernie_pretrain.fa.gz"
    write_gz(authors, f">a1\n{s['auth']}\n>a2\nCC{s['in17']}\n>a3\n{'A' * 600}\n")
    return tmp_path, bprna, chanrg, dl, authors


def mock(monkeypatch):
    holder, calls = {}, []
    real_unique = xe.unique_sequences
    search = fake_mmseqs(lambda: holder["u"][0])

    def counted(*args, **kwargs):
        calls.append(1)
        return search(*args, **kwargs)

    monkeypatch.setattr(xe, "unique_sequences", lambda rows: holder.setdefault("u", real_unique(rows)))
    monkeypatch.setattr(xe, "run", lambda cmd, log: None)
    monkeypatch.setattr(xe, "mmseqs_search", counted)
    return calls


def table(out):
    with (out / "exposure_sequences.csv").open() as handle:
        return {(r["id"], r["corpus"]): r for r in csv.DictReader(handle)}


def test_build_bracket_then_primary_then_authors_file(rnaernie_data, monkeypatch):
    tmp, bprna, chanrg, dl, authors = rnaernie_data
    calls = mock(monkeypatch)
    out = tmp / "out"
    xe.build(out, "mmseqs", bprna, chanrg, downloads=dl, threads=1, chunk_residues=200)
    rows = table(out)
    assert {c for _, c in rows} == {"rnaernie_r16", "rnaernie_r17", "rnaernie_r18", "rnaernie_r21"}  # no primary
    tier = {k: r["tier"] for k, r in rows.items()}
    assert tier[("t17", "rnaernie_r17")] == tier[("t17", "rnaernie_r21")] == "exact_or_contained"
    assert tier[("t17", "rnaernie_r16")] == "none" and tier[("t16", "rnaernie_r16")] == "exact_or_contained"
    assert tier[("tnear", "rnaernie_r18")] == "id95_cov80" and tier[("tnear", "rnaernie_r17")] == "none"
    assert tier[("tedge", "rnaernie_r21")] == "exact_or_contained"  # 511-nt record kept
    assert all(tier[("tlong", f"rnaernie_r{r}")] == "none" for r in xe.RELEASES)  # 512-nt record dropped
    stats = json.loads((out / "corpus_stats.json").read_text())
    assert stats["max_len_exclusive"] == 512
    assert stats["releases"] == {"16": {"active": 1, "active_lt_max_len": 1},
                                 "17": {"active": 1, "active_lt_max_len": 1},
                                 "18": {"active": 2, "active_lt_max_len": 2},
                                 "21": {"active": 4, "active_lt_max_len": 3}}
    assert "authors_file" not in stats
    first_calls, first = len(calls), (out / "exposure_sequences.csv").read_bytes()
    assert first_calls > 0

    # --primary afterwards: no new search, the per-release rows unchanged, `rnaernie` = union of 17 and 18
    xe.build(out, "mmseqs", bprna, chanrg, downloads=dl, primary=["18", "17"], threads=1, chunk_residues=200)
    assert len(calls) == first_calls
    rows = table(out)
    assert {k: r for k, r in rows.items() if k[1] != "rnaernie"} == table_from(first)
    for tid in ("t17", "t21", "t16", "tnear", "tedge", "tlong", "tauth", "c_test_id"):
        r17, r18, u = rows[(tid, "rnaernie_r17")], rows[(tid, "rnaernie_r18")], rows[(tid, "rnaernie")]
        assert int(u["exposed"]) == max(int(r17["exposed"]), int(r18["exposed"]))
        assert u["tier"] == min(r17["tier"], r18["tier"], key=xe_tier_rank)
    assert rows[("tnear", "rnaernie")]["tier"] == "id95_cov80" and rows[("t21", "rnaernie")]["tier"] == "none"
    assert "RNAcentral 17 or 18 active, length < 512" in (out / "exposure_summary.md").read_text()

    # the authors' file added later: only its chunks are searched; both inputs side by side in the summary
    xe.build(out, "mmseqs", bprna, chanrg, downloads=dl, primary=["17", "18"], authors_fasta=authors, threads=1,
             chunk_residues=200)
    assert len(calls) > first_calls
    rows = table(out)
    assert rows[("tauth", "rnaernie_authors_file")]["tier"] == "exact_or_contained"
    assert rows[("t17", "rnaernie_authors_file")]["exact_or_contained_hit"] == "a2"
    assert rows[("tauth", "rnaernie")]["tier"] == "none"
    stats = json.loads((out / "corpus_stats.json").read_text())
    assert {k: stats["authors_file"][k] for k in ("records", "records_lt_max_len", "records_empty")} == \
        {"records": 3, "records_lt_max_len": 2, "records_empty": 0}
    md = (out / "exposure_summary.md").read_text()
    assert "| split | n | rnaernie | rnaernie_r16 | rnaernie_r17 | rnaernie_r18 | rnaernie_r21 | " \
           "rnaernie_authors_file |" in md
    assert "Authors' file: 3 records, 2 shorter than 512 nt" in md


def table_from(raw: bytes):
    rows = csv.DictReader(raw.decode().splitlines())
    return {(r["id"], r["corpus"]): r for r in rows}


def xe_tier_rank(tier):
    return TIERS.index(tier)


def test_build_authors_file_only_and_errors(rnaernie_data, monkeypatch):
    tmp, bprna, chanrg, dl, authors = rnaernie_data
    mock(monkeypatch)
    out = tmp / "auth_only"
    xe.build(out, "mmseqs", bprna, chanrg, authors_fasta=authors, max_len=50, threads=1, chunk_residues=200)
    rows = table(out)
    assert {c for _, c in rows} == {"rnaernie_authors_file"}
    assert rows[("tauth", "rnaernie_authors_file")]["tier"] == "exact_or_contained"
    assert rows[("t17", "rnaernie_authors_file")]["tier"] == "exact_or_contained"  # 42 nt < 50
    stats = json.loads((out / "corpus_stats.json").read_text())
    assert stats["authors_file"]["records_lt_max_len"] == 2 and "releases" not in stats
    with pytest.raises(SystemExit, match="--downloads"):
        xe.build(tmp / "e1", "mmseqs", bprna, chanrg)
    with pytest.raises(SystemExit, match="needs the release bracket"):
        xe.build(tmp / "e2", "mmseqs", bprna, chanrg, authors_fasta=authors, primary=["17"])
    with pytest.raises(SystemExit, match="not in --releases"):
        xe.build(tmp / "e3", "mmseqs", bprna, chanrg, downloads=dl, primary=["19"])
    with pytest.raises(SystemExit, match="missing inputs"):
        xe.build(tmp / "e4", "mmseqs", bprna, chanrg, downloads=dl, releases=["21", "22"])


def test_cli_parses_lists(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(xe, "build", lambda *a: seen.setdefault("args", a))
    xe.main(["build", "--out", str(tmp_path), "--downloads", "dl", "--releases", "16", "21", "22",
             "--primary", "21", "--max-len", "500", "--authors-fasta", "a.fa"])
    a = seen["args"]
    assert a[5] == ["16", "21", "22"] and a[6] == ["21"] and a[7] == 500 and str(a[8]) == "a.fa"
