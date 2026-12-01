"""Tests for rnaft.exposure_rnafm (E5 for RNA-FM): per-release flags, the deduplicated newest-first stream, and the
tables of an end-to-end build with MMseqs2 mocked (rnaft.exposure's scan and merge are tested in test_exposure)."""

import csv

import numpy as np
import pytest

from rnaft import exposure_rnafm as xr
from tests.test_exposure import fake_mmseqs, rand_seq, write_gz, write_split

B = xr.COLUMN_BIT


def test_release_flags():
    urs_sets = {"21": np.array([1, 2, 3]), "18": np.array([1, 2, 4]), "17": np.array([1, 5]), "16": np.array([5, 6])}
    flags = xr.release_flags(np.array([1, 2, 3, 5, 6, 7]), urs_sets).tolist()
    assert flags[0] == B["rnafm"] | B["rnafm_r21"] | B["rnafm_r18"] | B["rnafm_r17"]
    assert flags[1] == B["rnafm"] | B["rnafm_r21"] | B["rnafm_r18"]
    assert flags[2] == B["rnafm_r21"]  # only in 21: not in the best-guess corpus
    assert flags[3] == B["rnafm"] | B["rnafm_r17"] | B["rnafm_r16"]
    assert flags[4] == B["rnafm_r16"]
    assert flags[5] == 0


def test_stream_newest_first_each_urs_once(tmp_path):
    write_gz(tmp_path / "r21.fa.gz", ">URS0000000001 a\nACGUACGUAC\n>URS0000000002 b\nGGGGCCCC\n")
    write_gz(tmp_path / "r18.fa.gz", ">URS0000000001 a\nACGUACGUAC\n>URS0000000003 deprecated before 21\nUUUUAAAA\n")
    write_gz(tmp_path / "r17.fa.gz", ">URS0000000003 c\nUUUUAAAA\n>URS0000000004 only 17\nCCCCAAAA\n")
    write_gz(tmp_path / "r16.fa.gz", ">URS0000000004 d\nCCCCAAAA\n>URS0000000005_9606 only 16\nGGGGAAAA\n")
    sources = {r: tmp_path / f"r{r}.fa.gz" for r in xr.RELEASES}
    urs_sets = {"21": np.array([1, 2]), "18": np.array([1, 3]), "17": np.array([3, 4]), "16": np.array([4, 5])}
    got = {}
    for kind, ids, seqs, flags in xr.rnafm_batches(sources, urs_sets, batch=1):
        for i, s, f in zip(ids, seqs, flags):
            assert i not in got, f"{i} streamed twice"
            got[i] = (kind, s, int(f))
    assert got["URS0000000001"] == ("rnacentral21", "ACGTACGTAC", B["rnafm"] | B["rnafm_r21"] | B["rnafm_r18"])
    assert got["URS0000000002"][2] == B["rnafm_r21"]
    assert got["URS0000000003"] == ("rnacentral18_only", "TTTTAAAA", B["rnafm"] | B["rnafm_r18"] | B["rnafm_r17"])
    assert got["URS0000000004"] == ("rnacentral17_only", "CCCCAAAA", B["rnafm"] | B["rnafm_r17"] | B["rnafm_r16"])
    assert got["URS0000000005_9606"] == ("rnacentral16_only", "GGGGAAAA", B["rnafm_r16"])
    assert len(got) == 5
    # a record whose URS is missing from its own release's id list is an error, never silently unflagged
    bad = dict(urs_sets, **{"21": np.array([1])})
    with pytest.raises(ValueError, match="own release"):
        list(xr.rnafm_batches(sources, bad))


@pytest.fixture
def rnafm_data(tmp_path):
    rng = np.random.default_rng(5)
    s = {k: rand_seq(rng, 40) for k in ("in17", "only21", "only16", "near18", "none")}
    bprna, chanrg = tmp_path / "data", tmp_path / "data" / "chanrg"
    write_split(bprna, "test_id", [{"id": "t17", "seq": s["in17"], "pairs": []},
                                   {"id": "t21", "seq": s["only21"], "pairs": []}])
    write_split(bprna, "test_ood", [{"id": "t16", "seq": s["only16"], "pairs": []},
                                    {"id": "tnear", "seq": s["near18"], "pairs": []}])
    meta = {"family": "RF00001", "clan": None, "architecture": None, "super_family": None}
    for split in ("test_id", "test_genA", "test_genC", "test_genF"):
        write_split(chanrg, split, [{"id": f"c_{split}", "seq": s["none"], "pairs": [], **meta}])
    dl = tmp_path / "dl"
    dl.mkdir()
    near = s["near18"][:20] + ("A" if s["near18"][20] != "A" else "C") + s["near18"][21:]
    write_gz(dl / "rnacentral21_active.fasta.gz",
             f">URS0000000001 x\nGG{s['in17']}\n>URS0000000002 x\n{s['only21']}\n")
    write_gz(dl / "rnacentral18_active.fasta.gz", f">URS0000000001 x\nGG{s['in17']}\n>URS0000000003 x\n{near}\n")
    write_gz(dl / "rnacentral17_active.fasta.gz", f">URS0000000001 x\nGG{s['in17']}\n")
    write_gz(dl / "rnacentral16_active.fasta.gz", f">URS0000000004 x\n{s['only16']}\n")
    write_gz(dl / "rnacentral21_rfam_annotations.tsv.gz", "URS0000000001\tRF00005\t50\t1e-9\t0\t40\t1\t40\tx\n")
    return tmp_path, bprna, chanrg, dl


def test_build_end_to_end_with_mock_search(rnafm_data, monkeypatch):
    tmp, bprna, chanrg, dl = rnafm_data
    holder = {}
    real_unique = xr.unique_sequences

    def capture(rows):
        uniq, idx = real_unique(rows)
        holder["uniq"] = uniq
        return uniq, idx

    monkeypatch.setattr(xr, "unique_sequences", capture)
    monkeypatch.setattr(xr, "run", lambda cmd, log: None)
    monkeypatch.setattr(xr, "mmseqs_search", fake_mmseqs(lambda: holder["uniq"]))
    out = tmp / "out"
    xr.build(out, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60)
    with (out / "exposure_sequences.csv").open() as handle:
        rows = {(r["id"], r["corpus"]): r for r in csv.DictReader(handle)}
    assert {c for _, c in rows} == set(xr.COLUMNS)
    tier = {k: r["tier"] for k, r in rows.items()}
    for c in ("rnafm", "rnafm_r17", "rnafm_r18", "rnafm_r21"):
        assert tier[("t17", c)] == "exact_or_contained"
    assert tier[("t17", "rnafm_r16")] == "none"
    assert rows[("t17", "rnafm")]["best_hit_rfam"] == "RF00005"
    assert tier[("t21", "rnafm_r21")] == "exact_or_contained" and tier[("t21", "rnafm")] == "none"
    assert tier[("t16", "rnafm_r16")] == "exact_or_contained" and tier[("t16", "rnafm")] == "none"
    assert tier[("tnear", "rnafm")] == "id95_cov80" and tier[("tnear", "rnafm_r18")] == "id95_cov80"
    assert tier[("tnear", "rnafm_r17")] == "none" and tier[("tnear", "rnafm_r21")] == "none"
    assert tier[("c_test_genA", "rnafm")] == "none"
    with (out / "exposure_summary.csv").open() as handle:
        summary = {(r["split_name"], r["corpus"]): r for r in csv.DictReader(handle)}
    assert float(summary[("TS0", "rnafm")]["frac_exposed_primary"]) == 0.5
    assert float(summary[("bpRNA-new", "rnafm")]["frac_exposed_primary"]) == 0.5
    assert float(summary[("bpRNA-new", "rnafm_r16")]["frac_exposed_primary"]) == 0.5
    assert (out / "exposure_summary.md").read_text().startswith("# E5 for RNA-FM")
    first = (out / "exposure_sequences.csv").read_bytes()
    xr.build(out, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60)  # resumes from the finished chunks
    assert (out / "exposure_sequences.csv").read_bytes() == first
    with pytest.raises(SystemExit, match="missing downloads"):
        xr.build(tmp / "y", tmp, "mmseqs", bprna, chanrg)


def digests(out, names):
    import hashlib

    return {n: hashlib.sha256((out / n).read_bytes()).hexdigest()[:16] for n in names}


# sha256 prefixes of the tables built by main at 0956e0e (before rnaft.exposure_rnaernie generalised rnafm_batches)
RNAFM_GOLDEN = {"exposure_sequences.csv": "17c2a09cd6fa6277", "exposure_summary.csv": "8486d9d1780bbd61",
                "exposure_summary.md": "610480fb35199f12", "corpus_stats.json": "5301a5eed99a78c3"}


def test_build_outputs_unchanged_by_rnaernie_generalisation(rnafm_data, monkeypatch):
    """RNA-FM's tables on the fixture are byte-identical to those built before rnafm_batches gained its optional
    `releases`, `flags_of` and `max_len` arguments."""
    tmp, bprna, chanrg, dl = rnafm_data
    holder = {}
    real_unique = xr.unique_sequences
    monkeypatch.setattr(xr, "unique_sequences", lambda rows: holder.setdefault("u", real_unique(rows)))
    monkeypatch.setattr(xr, "run", lambda cmd, log: None)
    monkeypatch.setattr(xr, "mmseqs_search", fake_mmseqs(lambda: holder["u"][0]))
    out = tmp / "out"
    xr.build(out, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60)
    got = digests(out, ("exposure_sequences.csv", "exposure_summary.csv", "exposure_summary.md", "corpus_stats.json"))
    assert got == RNAFM_GOLDEN, got
