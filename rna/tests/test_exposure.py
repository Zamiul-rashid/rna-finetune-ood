"""Tests for rnaft.exposure (E5): exact / containment scan, best hits, tiers, the corpus stream, the tables and the
stratified analysis. MMseqs2 is mocked except in test_mmseqs_real (runs only when RNAFT_MMSEQS names a binary)."""

import csv
import gzip
import json
import os

import numpy as np
import pytest

from rnaft import exposure
from rnaft.exposure import CORPORA, Exposure

E, R = exposure.CORPUS_BIT["ernierna"], exposure.CORPUS_BIT["rinalmo"]


def rand_seq(rng, n):
    return "".join(rng.choice(list("ACGT"), size=n))


def test_to_dna_and_tiers():
    assert exposure.to_dna("acgu-RYn") == "ACGTNNNN"
    assert exposure.tier_of(True, float("nan"), float("nan")) == "exact_or_contained"
    assert exposure.tier_of(False, 0.95, 0.80) == "id95_cov80"
    assert exposure.tier_of(False, 0.949, 0.99) == "id80_cov80"
    assert exposure.tier_of(False, 0.80, 0.80) == "id80_cov80"
    assert exposure.tier_of(False, 1.0, 0.79) == "none"  # high identity, too little of the test sequence
    assert exposure.tier_of(False, 0.79, 1.0) == "none"
    assert exposure.tier_of(False, float("nan"), float("nan")) == "none"
    assert exposure.urs_int("URS000000000A") == 10 and exposure.urs_int("URS000000000A_9606") == 10


def test_anchor_scan_exact_contained_near_none():
    rng = np.random.default_rng(0)
    exact = rand_seq(rng, 40)
    inner = rand_seq(rng, 30)
    near = rand_seq(rng, 50)
    near_mut = near[:25] + ("A" if near[25] != "A" else "C") + near[26:]
    absent = rand_seq(rng, 60)
    with_n = "NNNN" + rand_seq(rng, 10) + "N" + rand_seq(rng, 25)
    tests = [exact, inner, near_mut, absent, with_n]
    records = [rand_seq(rng, 20) + inner + rand_seq(rng, 20),  # inner contained
               exact,  # exact
               near,  # one mismatch away from near_mut: not contained
               rand_seq(rng, 100) + with_n[3:] + "A",  # with_n not contained (its leading N's are absent)
               "N" + with_n + "G"]  # contained, N matches N
    hits = exposure.AnchorIndex(tests).scan(records)
    assert sorted(hits) == [(0, 1, True), (1, 0, False), (4, 4, False)]


def test_anchor_scan_block_boundaries(monkeypatch):
    rng = np.random.default_rng(1)
    monkeypatch.setattr(exposure, "SCAN_BLOCK", 37)  # anchors straddle numpy blocks
    tests = [rand_seq(rng, 25) for _ in range(5)]
    records = [rand_seq(rng, 13) + t + rand_seq(rng, 7) for t in tests] + tests[:2]
    hits = exposure.AnchorIndex(tests).scan(records)
    expected = {(t, t, False) for t in range(5)} | {(0, 5, True), (1, 6, True)}
    assert set(hits) == expected
    # a test sequence never matches across the boundary of two records
    split = [tests[2][:12], tests[2][12:]]
    assert exposure.AnchorIndex(tests).scan(split) == []


def test_exposure_add_scan_and_alignments_and_merge():
    ex = Exposure(4)
    flags = np.array([E | R, R, E], dtype=np.uint8)
    ids = ["URS01", "URS02", "URS03"]
    ex.add_scan([(0, 0, True), (1, 1, False)], flags, ids)
    assert ex.exact[0].tolist() == [True, True] and ex.contained[1].tolist() == [False, True]
    assert ex.contained_id[1, 1] == "URS02"
    # test 2: 0.97 over 90% (record 2, ernierna) and 0.85 over 95% (record 1, rinalmo); test 3: 1.0 over 50% only
    q = np.array([2, 2, 3, 2])
    t = np.array([2, 1, 0, 2])
    fident = np.array([0.97, 0.85, 1.0, 0.99])
    qcov = np.array([0.90, 0.95, 0.50, 0.40])
    bits = np.array([80.0, 60.0, 30.0, 90.0])
    ex.add_alignments(q, t, fident, qcov, bits, flags, ids)
    assert ex.ident[2].tolist() == [0.97, 0.85] and ex.hit_id[2].tolist() == ["URS03", "URS02"]
    assert ex.any_ident[2, 0] == 0.99 and ex.any_cov[2, 0] == 0.40  # best bit score, any coverage
    tiers = ex.tiers()
    assert tiers[:, 0].tolist() == ["exact_or_contained", "none", "id95_cov80", "none"]
    assert tiers[:, 1].tolist() == ["exact_or_contained", "exact_or_contained", "id80_cov80", "none"]
    # merging a later chunk: a better hit replaces, a worse one does not; containment accumulates
    other = Exposure(4)
    other.add_scan([(3, 0, False)], flags, ["URS09", "URS02", "URS03"])
    other.add_alignments(np.array([2, 2]), np.array([1, 0]), np.array([0.99, 0.5]), np.array([0.9, 0.9]),
                         np.array([99.0, 10.0]), flags, ["URS09", "URS08", "URS03"])
    ex.merge(other)
    assert ex.contained[3].tolist() == [True, True] and ex.contained_id[3, 0] == "URS09"
    assert ex.ident[2, 1] == 0.99 and ex.hit_id[2, 1] == "URS08"
    assert ex.ident[2, 0] == 0.97  # 0.5 from URS09 did not replace 0.97


def test_exposure_save_load_roundtrip(tmp_path):
    ex = Exposure(2)
    ex.add_scan([(1, 0, True)], np.array([E | R], dtype=np.uint8), ["URS0A"])
    ex.save(tmp_path / "x.npz")
    back = Exposure.load(tmp_path / "x.npz")
    assert back.contained_id[1, 0] == "URS0A" and back.exact.tolist() == ex.exact.tolist()
    assert np.isnan(back.ident).all()


def write_gz(path, text):
    with gzip.open(path, "wt") as handle:
        handle.write(text)


def test_corpus_batches_flags_and_dedup(tmp_path):
    long = "A" * (exposure.ERNIE_MAX_LEN + 1)
    write_gz(tmp_path / "r22.fa.gz", ">URS0000000001 both\nACGUACGUACGUACGUAC\n"
                                     ">URS0000000002 rinalmo only (not in 21)\nGGGGCCCCAAAAUUUUGG\n"
                                     f">URS0000000003 too long for ERNIE\n{long[:60]}\n{long[60:]}\n"
                                     ">URS0000000004 too short for RiNALMo\nACGUACGU\n")
    write_gz(tmp_path / "r21.fa.gz", ">URS0000000001 also in 22\nACGUACGUACGUACGUAC\n"
                                     ">URS0000000005 only in 21\nCCCCGGGGAAAAUUUUCC\n"
                                     ">URS0000000004 in both\nACGUACGU\n")
    write_gz(tmp_path / "rfam.fa.gz", ">X1/1-18 same as a release-22 sequence\nACGTACGTACGTACGTAC\n"
                                      ">X2/1-18 new\nUUUUAAAACCCCGGGGUU\n")
    sources = {"rnacentral22": tmp_path / "r22.fa.gz", "rnacentral21_only": tmp_path / "r21.fa.gz",
               "rfam": tmp_path / "rfam.fa.gz"}
    urs21 = np.array([1, 4, 5])
    urs22 = np.array([1, 2, 3, 4])
    state = {}
    got = {}
    for kind, ids, seqs, flags in exposure.corpus_batches(sources, urs21, urs22, state, batch=2):
        for i, s, f in zip(ids, seqs, flags):
            got[i] = (kind, s, int(f))
    assert got["URS0000000001"] == ("rnacentral22", "ACGTACGTACGTACGTAC", E | R)
    assert got["URS0000000002"][2] == R
    assert got["URS0000000003"][2] == R and len(got["URS0000000003"][1]) == exposure.ERNIE_MAX_LEN + 1
    assert got["URS0000000004"] == ("rnacentral22", "ACGTACGT", E)  # 8 nt: ERNIE only
    assert got["URS0000000005"] == ("rnacentral21_only", "CCCCGGGGAAAATTTTCC", E)
    assert "X1/1-18" not in got and got["X2/1-18"] == ("rfam", "TTTTAAAACCCCGGGGTT", R)
    assert sorted(np.concatenate(state["urs"]).tolist()) == [1, 2, 3, 4, 5]
    chunks = list(exposure.corpus_chunks(iter([("k", ["a", "b"], ["AC", "GT"], np.array([1, 2], np.uint8)),
                                               ("k", ["c"], ["A" * 5], np.array([3], np.uint8))]), 4))
    assert [c[0] for c in chunks] == [["a", "b"], ["c"]]


def write_split(root, split, rows):
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{split}.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


@pytest.fixture
def mini_data(tmp_path):
    """Six tiny test splits and the downloads directory of a synthetic corpus."""
    rng = np.random.default_rng(3)
    seqs = {name: rand_seq(rng, 40) for name in ("exact", "contained", "near", "low", "none", "fam")}
    bprna, chanrg = tmp_path / "data", tmp_path / "data" / "chanrg"
    to_rna = str.maketrans("T", "U")
    write_split(bprna, "test_id", [{"id": "ts_exact", "seq": seqs["exact"].translate(to_rna), "pairs": []},
                                   {"id": "ts_none", "seq": seqs["none"], "pairs": []}])
    write_split(bprna, "test_ood", [{"id": "new_cont", "seq": seqs["contained"], "pairs": []},
                                    {"id": "new_near", "seq": seqs["near"], "pairs": []}])
    meta = {"clan": None, "architecture": None, "super_family": None}
    write_split(chanrg, "test_id", [{"id": "c1", "seq": seqs["exact"], "pairs": [], "family": "RF00001", **meta}])
    write_split(chanrg, "test_genA", [{"id": "a1", "seq": seqs["low"], "pairs": [], "family": "RF00002", **meta}])
    write_split(chanrg, "test_genC", [{"id": "g1", "seq": seqs["fam"], "pairs": [], "family": "RF00003", **meta}])
    write_split(chanrg, "test_genF", [{"id": "f1", "seq": seqs["none"], "pairs": [], "family": "RF99999", **meta}])
    dl = tmp_path / "dl"
    dl.mkdir()
    near_corpus = seqs["near"][:20] + ("A" if seqs["near"][20] != "A" else "C") + seqs["near"][21:]
    write_gz(dl / "rnacentral22_active.fasta.gz",
             f">URS0000000001 x\n{seqs['exact']}\n>URS0000000002 x\nGG{seqs['contained']}CC\n"
             f">URS0000000003 x\n{near_corpus}\n>URS0000000004 x\n{rand_seq(rng, 50)}\n")
    write_gz(dl / "rnacentral21_active.fasta.gz",
             f">URS0000000001 x\n{seqs['exact']}\n>URS0000000009 x\n{seqs['fam'][:30]}\n")
    write_gz(dl / "rfam14.9_Rfam.fa.gz", f">X/1-40 x\n{seqs['low']}\n")
    write_gz(dl / "rnacentral21_rfam_annotations.tsv.gz",
             "URS0000000001\tRF00001\t50\t1e-9\t0\t40\t1\t40\tx\nURS0000000009\tRF00003\t50\t1e-9\t0\t30\t1\t30\tx\n")
    write_gz(dl / "rnacentral22_rfam_annotations.tsv.gz",
             "URS0000000001\tRF00001\t50\t1e-9\t0\t40\t1\t40\tx\nURS0000000003\tRF00002\t40\t1e-9\t0\t40\t1\t40\tx\n")
    write_gz(dl / "rfam14.9_Rfam.full_region.gz", "RF00002\tX\t1\t40\t30\t1e-5\t1\t40\t0\tfull\n")
    return tmp_path, bprna, chanrg, dl, seqs


def fake_mmseqs(index_of):
    """A stand-in for mmseqs_search: identity from the Hamming distance of the best ungapped placement."""
    def search(mmseqs, query_db, seqs, work, threads, log, split_memory="10G", max_seqs=300):
        uniq = index_of()
        rows = []
        for qi, q in enumerate(uniq):
            for ti, t in enumerate(seqs):
                best = None
                for off in range(-len(q) + 10, len(t) - 9):
                    lo, hi = max(0, off), min(len(t), off + len(q))
                    if hi - lo < 10:
                        continue
                    same = sum(t[i] == q[i - off] for i in range(lo, hi))
                    cand = (same / (hi - lo), (hi - lo) / len(q), float(same))
                    best = cand if best is None or cand[2] > best[2] else best
                if best and best[0] >= 0.7:
                    rows.append((qi, ti, *best))
        arr = np.array(rows, dtype=float).reshape(-1, 5)
        return arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2], arr[:, 3], arr[:, 4]
    return search


def test_build_end_to_end_with_mock_search(mini_data, monkeypatch):
    tmp, bprna, chanrg, dl, seqs = mini_data
    holder = {}
    real_unique = exposure.unique_sequences

    def capture(rows):
        uniq, idx = real_unique(rows)
        holder["uniq"] = uniq
        return uniq, idx

    monkeypatch.setattr(exposure, "unique_sequences", capture)
    monkeypatch.setattr(exposure, "run", lambda cmd, log: None)  # createdb of the query DB
    monkeypatch.setattr(exposure, "mmseqs_search", fake_mmseqs(lambda: holder["uniq"]))
    out = tmp / "out"
    exposure.build(out, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60)
    with (out / "exposure_sequences.csv").open() as handle:
        rows = {(r["split"] if r["dataset"] == "bprna" else "c_" + r["split"], r["id"], r["corpus"]): r
                for r in csv.DictReader(handle)}
    assert rows[("test_id", "ts_exact", "ernierna")]["tier"] == "exact_or_contained"
    assert rows[("test_id", "ts_exact", "ernierna")]["exact"] == "1"
    assert rows[("test_ood", "new_cont", "rinalmo")]["tier"] == "exact_or_contained"
    assert rows[("test_ood", "new_cont", "rinalmo")]["exact"] == "0"
    assert rows[("test_ood", "new_cont", "ernierna")]["tier"] == "none"  # URS2 is not in release 21
    assert rows[("test_ood", "new_near", "rinalmo")]["tier"] == "id95_cov80"  # 39 of 40
    assert float(rows[("test_ood", "new_near", "rinalmo")]["best_identity"]) == pytest.approx(39 / 40)
    assert rows[("c_test_genA", "a1", "rinalmo")]["tier"] == "exact_or_contained"  # from Rfam.fa
    assert rows[("c_test_genA", "a1", "ernierna")]["tier"] == "none"
    assert rows[("c_test_genC", "g1", "ernierna")]["tier"] == "none"  # 30 of 40 nt: coverage 0.75
    assert rows[("test_id", "ts_none", "rinalmo")]["tier"] == "none"
    assert rows[("test_id", "ts_exact", "rinalmo")]["best_hit_rfam"] == "RF00001"
    with (out / "exposure_summary.csv").open() as handle:
        summary = {(r["split_name"], r["corpus"]): r for r in csv.DictReader(handle)}
    assert float(summary[("TS0", "ernierna")]["frac_exposed_primary"]) == 0.5
    assert float(summary[("GenC", "ernierna")]["frac_families_ge1"]) == 1.0  # URS9 annotated RF00003
    assert float(summary[("GenC", "rinalmo")]["frac_families_ge1"]) == 0.0
    assert float(summary[("GenA", "rinalmo")]["frac_families_ge1"]) == 1.0  # RNAcentral 22 and Rfam regions
    assert summary[("GenF", "rinalmo")]["n_families_unknown_to_corpus_annotations"] == "1"
    assert int(summary[("TS0", "ernierna")]["mmseqs_missed_contained"]) == 0
    assert (out / "exposure_summary.md").read_text().startswith("# E5")
    # resumable: a second build reuses the finished chunks
    exposure.build(out, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60)
    assert "already done" in (out / "build.log").read_text()


@pytest.mark.skipif(not os.environ.get("RNAFT_MMSEQS"), reason="set RNAFT_MMSEQS to an MMseqs2 binary")
def test_mmseqs_real(tmp_path):
    rng = np.random.default_rng(5)
    queries = [rand_seq(rng, 120) for _ in range(3)]
    near = list(queries[1])
    for pos in (10, 50, 90):
        near[pos] = "A" if near[pos] != "A" else "G"
    corpus = [rand_seq(rng, 30) + queries[0] + rand_seq(rng, 30), "".join(near), rand_seq(rng, 300)]
    work = tmp_path / "w"
    work.mkdir()
    exposure.write_fasta(work / "q.fasta", range(3), queries)
    with (tmp_path / "log").open("w") as log:
        exposure.run([os.environ["RNAFT_MMSEQS"], "createdb", work / "q.fasta", work / "qdb", "--dbtype", "2"], log)
        q, t, f, c, b = exposure.mmseqs_search(os.environ["RNAFT_MMSEQS"], work / "qdb", corpus, tmp_path / "mm",
                                               1, log)
    hits = {(int(a), int(b_)): (fi, ci) for a, b_, fi, ci in zip(q, t, f, c)}
    assert hits[(0, 0)][0] == pytest.approx(1.0) and hits[(0, 0)][1] == pytest.approx(1.0)
    assert hits[(1, 1)][0] == pytest.approx(117 / 120, abs=0.002)
    assert not any(a == 2 for a, _ in hits)


def per_seq_run(model, arm, lr, seed, ids, f1, dataset_splits=("val", "test_id", "test_ood")):
    results = {}
    for split in dataset_splits:
        vals = f1[split]
        results[split] = {"n": len(ids[split]), "f1": float(np.mean(vals)), "f1_shift": float(np.mean(vals)),
                          "ids": ids[split], "per_seq_f1": list(map(float, vals)),
                          "per_seq_f1_shift": list(map(float, vals))}
    return {"config": {"model": model, "arm": arm, "lr": lr, "seed": seed}, "results": results,
            "curves": [{"epoch": e, "val_f1": 0.6} for e in (1, 2, 3)], "best_epoch": 3, "epochs_run": 3,
            "threshold": 0.5}


def test_stratified_analysis(tmp_path):
    n = 40
    ids = {s: [f"{s}{k}" for k in range(n)] for s in ("val", "test_id", "test_ood")}
    exposed = np.arange(n) < 10  # first 10 test_ood and test_id sequences exposed (ernierna corpus)
    table = tmp_path / "exposure_sequences.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=exposure.SEQUENCE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for split in ("test_id", "test_ood"):
            for k, seq_id in enumerate(ids[split]):
                for corpus in CORPORA:
                    tier = ("id95_cov80" if k % 2 else "exact_or_contained") if exposed[k] and corpus == "ernierna" \
                        else ("id80_cov80" if k == 20 else "none")
                    writer.writerow({"dataset": "bprna", "split": split, "id": seq_id, "corpus": corpus,
                                     "tier": tier})

    def f1s(exp_val, unexp_val):
        out = {"val": np.full(n, 0.6)}
        for split in ("test_id", "test_ood"):
            out[split] = np.where(exposed, exp_val, unexp_val)
        return out

    runs = [per_seq_run("ernierna", "full", 1e-5, s, ids, f1s(0.50, 0.40)) for s in (0, 1)]
    # frozen_last: +0.20 over full on exposed, +0.05 on unexposed -> interaction +0.15
    runs += [per_seq_run("ernierna", "frozen_last", 1e-3, s, ids, f1s(0.70, 0.45)) for s in (0, 1)]
    # a diverged screen run at another LR (C1) must not be selected even though its val is higher
    bad = per_seq_run("ernierna", "frozen_last", 3e-3, 0, ids, f1s(0.0, 0.0))
    bad["curves"] = [{"epoch": 1, "val_f1": 0.9}, {"epoch": 2, "val_f1": 0.1}]
    bad["results"]["val"]["f1"] = 0.9
    runs.append(bad)
    runs.append(per_seq_run("none", "vienna", 0.0, 0, ids, f1s(0.3, 0.3)))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for k, run in enumerate(runs):
        (runs_dir / f"r{k}.json").write_text(json.dumps(run))
    strat, contrasts = exposure.analyze(runs_dir, table, tmp_path / "out", n_boot=500)
    c = next(r for r in contrasts if r["split"] == "test_ood" and r["arm"] == "frozen_last")
    assert c["lr"] == 1e-3 and c["corpus"] == "ernierna" and c["bootstrap"] == "sequence"
    assert c["n_exposed"] == 10 and c["n_unexposed"] == 30
    assert c["contrast_exposed"] == pytest.approx(0.20) and c["contrast_unexposed"] == pytest.approx(0.05)
    assert c["interaction"] == pytest.approx(0.15)
    assert c["ci_low_interaction"] == pytest.approx(0.15) and c["ci_high_interaction"] == pytest.approx(0.15)
    assert c["role"].startswith("secondary")
    by = {(r["split"], r["model"], r["arm"], r["corpus"], r["stratum"]): r for r in strat}
    assert by[("test_ood", "ernierna", "full", "ernierna", "exposed")]["f1_mean"] == pytest.approx(0.50)
    assert by[("test_ood", "ernierna", "full", "ernierna", "exact_or_contained")]["n_seqs"] == 5
    assert by[("test_ood", "ernierna", "full", "ernierna", "id80_cov80")]["n_seqs"] == 1
    # vienna (no pretraining) is stratified by both corpora, without a contrast
    assert ("test_ood", "none", "vienna", "rinalmo", "unexposed") in by
    assert by[("test_ood", "none", "vienna", "rinalmo", "exposed")]["n_seqs"] == 0
    assert not any(r["model"] == "none" for r in contrasts)
    assert "interaction" in (tmp_path / "out" / "exposure_contrasts.md").read_text()


def test_stratum_bootstrap_family_clusters():
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 0.1, size=200)
    exposed = np.zeros(200, bool)
    exposed[:50] = True
    diff[:50] += 0.3
    groups = np.repeat(np.arange(20), 10)
    out = exposure.stratum_bootstrap(diff, exposed, groups, 400)
    assert out["interaction"] == pytest.approx(diff[:50].mean() - diff[50:].mean())
    assert out["ci_low_interaction"] < out["interaction"] < out["ci_high_interaction"]
    assert out["ci_low_interaction"] > 0
    assert 0 < out["n_boot_valid"] <= 400


# ---- extra query sets, set-2 subsets, overlap with the fine-tuning data -----------------------------------------

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_parse_extra_and_load_extra_rows(tmp_path):
    import argparse

    assert exposure.parse_extra("pdb_2024=/x/y.jsonl") == ("pdb_2024", exposure.Path("/x/y.jsonl"))
    for bad in ("noequals", "=x.jsonl", "a b=x.jsonl", "bprna=x.jsonl", "chanrg_train=x.jsonl"):
        with pytest.raises(argparse.ArgumentTypeError):
            exposure.parse_extra(bad)
    with pytest.raises(SystemExit):
        exposure.extras_dict([("a", "x"), ("a", "y")])
    # family from the row, else from the sidecar meta.csv; sequences normalised like the test sets
    write_jsonl(tmp_path / "d" / "test.jsonl", [{"id": "p1", "seq": "acgu", "pairs": [], "family": "RF00005"},
                                                {"id": "p2", "seq": "GGGARY", "pairs": []},
                                                {"id": "p3", "seq": "CCCC", "pairs": [[0, 3]]}])
    (tmp_path / "d" / "meta.csv").write_text("id,source,family\np2,PDB,RF00001\np3,PDB,\n")
    rows = exposure.load_extra_rows("pdb", tmp_path / "d" / "test.jsonl")
    assert [(r["dataset"], r["split"], r["id"], r["family"], r["seq"]) for r in rows] == [
        ("pdb", "test", "p1", "RF00005", "ACGT"), ("pdb", "test", "p2", "RF00001", "GGGANN"),
        ("pdb", "test", "p3", "", "CCCC")]
    # a <stem>.meta.csv wins over meta.csv
    (tmp_path / "d" / "test.meta.csv").write_text("id,rfam\np2,RF00002\n")
    assert exposure.load_extra_rows("pdb", tmp_path / "d" / "test.jsonl")[1]["family"] == "RF00002"
    write_jsonl(tmp_path / "dup.jsonl", [{"id": "a", "seq": "AC"}, {"id": "a", "seq": "GU"}])
    with pytest.raises(ValueError, match="duplicate"):
        exposure.load_extra_rows("x", tmp_path / "dup.jsonl")


def mock_search(monkeypatch):
    """Patch MMseqs2 with fake_mmseqs over the query set unique_sequences produced last."""
    holder = {}
    real_unique = exposure.unique_sequences

    def capture(rows):
        uniq, idx = real_unique(rows)
        holder["uniq"] = uniq
        return uniq, idx

    monkeypatch.setattr(exposure, "unique_sequences", capture)
    monkeypatch.setattr(exposure, "run", lambda cmd, log: None)
    monkeypatch.setattr(exposure, "mmseqs_search", fake_mmseqs(lambda: holder["uniq"]))


def extra_sets(tmp, seqs, rng):
    """Two extra sets: `pdb` shares a sequence with the standard test sets (so a unique query), `designed` has its
    families in a sidecar meta.csv."""
    near = seqs["near"][:5] + ("A" if seqs["near"][5] != "A" else "C") + seqs["near"][6:]
    a = tmp / "extra" / "pdb" / "test.jsonl"
    write_jsonl(a, [{"id": "x_exact", "seq": seqs["exact"], "pairs": []},
                    {"id": "x_near", "seq": near, "pairs": []},
                    {"id": "x_new", "seq": rand_seq(rng, 45), "pairs": []}])
    b = tmp / "extra" / "designed" / "test.jsonl"
    write_jsonl(b, [{"id": "d1", "seq": "TT" + seqs["contained"][:30], "pairs": []},
                    {"id": "d2", "seq": rand_seq(rng, 38), "pairs": []}])
    (b.parent / "meta.csv").write_text("id,family\nd1,RF00002\nd2,RF77777\n")
    return {"pdb": a, "designed": b}


def lines(path):
    return path.read_bytes().splitlines(keepends=True)


def test_build_extras_leave_standard_tables_byte_identical(mini_data, monkeypatch):
    tmp, bprna, chanrg, dl, seqs = mini_data
    mock_search(monkeypatch)
    extras = extra_sets(tmp, seqs, np.random.default_rng(11))
    plain, with_extra, only = tmp / "plain", tmp / "with_extra", tmp / "only"
    exposure.build(plain, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60)
    exposure.build(with_extra, dl, "mmseqs", bprna, chanrg, threads=1, chunk_residues=60, extras=extras)
    # the standard rows come first, byte for byte; the extra sets' rows follow
    for name in ("exposure_sequences.csv", "exposure_summary.csv", "exposure_families.csv"):
        a, b = lines(plain / name), lines(with_extra / name)
        assert b[:len(a)] == a, name
        assert len(b) > len(a) and all(row.split(b",")[0] in (b"pdb", b"designed") for row in b[len(a):]), name
    assert len(lines(with_extra / "exposure_sequences.csv")) == len(lines(plain / "exposure_sequences.csv")) + 10
    md_b = [x for x in lines(with_extra / "exposure_summary.md") if not x.startswith((b"| pdb ", b"| designed "))]
    assert md_b == lines(plain / "exposure_summary.md")
    with (with_extra / "exposure_sequences.csv").open() as handle:
        rows = {(r["dataset"], r["id"], r["corpus"]): r for r in csv.DictReader(handle)}
    r = rows[("pdb", "x_exact", "ernierna")]
    assert (r["tier"], r["split"], r["split_name"]) == ("exact_or_contained", "test", "pdb")
    assert rows[("pdb", "x_near", "rinalmo")]["tier"] == "id95_cov80"  # 38 of 40
    assert rows[("pdb", "x_new", "rinalmo")]["tier"] == "none"
    assert rows[("designed", "d1", "rinalmo")]["tier"] == "id80_cov80"  # the fake search is ungapped: 30 of 32
    assert rows[("designed", "d1", "ernierna")]["family"] == "RF00002"
    with (with_extra / "exposure_summary.csv").open() as handle:
        summary = {(r["split_name"], r["corpus"]): r for r in csv.DictReader(handle)}
    assert summary[("designed", "rinalmo")]["n_families"] == "2"
    assert float(summary[("designed", "rinalmo")]["frac_families_ge1"]) == 0.5  # RF00002 has corpus sequences
    # --only-extra: the same extra rows, no standard rows; never over a standard table
    exposure.build(only, dl, "mmseqs", None, None, threads=1, chunk_residues=60, extras=extras, only_extra=True)
    extra_lines = [x for x in lines(with_extra / "exposure_sequences.csv") if x.startswith((b"pdb,", b"designed,"))]
    assert lines(only / "exposure_sequences.csv")[1:] == extra_lines
    with pytest.raises(SystemExit, match="standard"):
        exposure.build(with_extra, dl, "mmseqs", None, None, extras=extras, only_extra=True)
    with pytest.raises(SystemExit):
        exposure.build(tmp / "x", dl, "mmseqs", None, None, only_extra=True)
    # a work directory made for other queries is refused (its cached chunks index other sequences)
    with pytest.raises(SystemExit, match="other query"):
        exposure.build(tmp / "x", dl, "mmseqs", bprna, chanrg, chunk_residues=60, work=plain / "work",
                       extras=extras)


def write_seq_table(path, entries):
    """entries: (dataset, split, id, family, ernierna tier, rinalmo tier)."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=exposure.SEQUENCE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for dataset, split, seq_id, family, *tiers in entries:
            for corpus, tier in zip(CORPORA, tiers):
                writer.writerow({"dataset": dataset, "split": split,
                                 "split_name": exposure.split_name(dataset, split), "id": seq_id, "family": family,
                                 "corpus": corpus, "tier": tier, "exposed": int(tier in exposure.EXPOSED_TIERS)})


def test_subsets(tmp_path):
    entries = [("bprna", "test_ood", "b1", "", "none", "none"),
               ("bprna", "test_ood", "b2", "", "id80_cov80", "none"),
               ("bprna", "test_ood", "b3", "", "none", "exact_or_contained"),
               ("bprna", "test_ood", "b4", "", "id95_cov80", "id80_cov80"),
               ("chanrg", "test_genC", "c9", "RF00003", "id80_cov80", "id80_cov80"),
               ("chanrg", "test_genC", "c1", "RF00003", "none", "none"),
               ("chanrg", "test_genC", "c2", "RF00004", "exact_or_contained", "none"),
               ("chanrg", "test_id", "t1", "RF00001", "none", "none"),
               ("pdb", "test", "p1", "", "none", "none")]
    table = tmp_path / "exposure_sequences.csv"
    write_seq_table(table, entries)
    out = tmp_path / "subsets"
    counts = exposure.subsets(table, out)

    def ids(dataset, split, subset):
        return (out / dataset / f"{split}.{subset}.txt").read_text().split()

    assert ids("bprna", "test_ood", "none_ernierna") == ["b1", "b3"]
    assert ids("bprna", "test_ood", "none_rinalmo") == ["b1", "b2"]
    assert ids("bprna", "test_ood", "none_both") == ["b1"]
    assert ids("bprna", "test_ood", "unexposed_primary_both") == ["b1", "b2"]
    assert ids("chanrg", "test_genC", "unexposed_primary_both") == ["c9", "c1"]  # table order, not sorted
    assert ids("chanrg", "test_genC", "none_rinalmo") == ["c1", "c2"]
    assert ids("pdb", "test", "none_both") == ["p1"]
    by = {(c["dataset"], c["split"], c["subset"]): c for c in counts}
    assert [k[:2] for k in by][::4] == [("bprna", "test_ood"), ("chanrg", "test_id"), ("chanrg", "test_genC"),
                                        ("pdb", "test")]  # TEST_SPLITS order, then the extra sets
    c = by[("chanrg", "test_genC", "none_rinalmo")]
    assert (c["n"], c["n_split"], c["n_families"], c["n_families_split"]) == (2, 3, 2, 2)
    c = by[("chanrg", "test_genC", "none_both")]
    assert (c["n"], c["frac"], c["n_families"], c["frac_families"]) == (1, 1 / 3, 1, 0.5)
    assert by[("bprna", "test_ood", "none_both")]["n_families"] == ""
    assert by[("bprna", "test_ood", "none_both")]["frac"] == 0.25
    # idempotent: the same bytes again; a list of a split this table no longer has is removed, other files kept
    snapshot = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    (out / "bprna" / "test_gone.none_both.txt").write_text("old\n")
    (out / "bprna" / "notes.txt").write_text("keep\n")
    exposure.subsets(table, out)
    assert not (out / "bprna" / "test_gone.none_both.txt").exists() and (out / "bprna" / "notes.txt").exists()
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file() and p.name != "notes.txt"} == snapshot
    with (out / "counts.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 4 * len(exposure.SUBSETS)
    assert "unexposed_primary_both" in (out / "counts.md").read_text()
    # a sequence missing a corpus, or `exposed` disagreeing with the tier, is an error
    write_seq_table(table, entries[:1])
    with table.open("a") as handle:
        handle.write("bprna,test_ood,bpRNA-new,b9,,40,ernierna,,,,,,,,,,none,0\n")
    with pytest.raises(ValueError, match="lacks a corpus"):
        exposure.subsets(table, tmp_path / "s2")
    write_seq_table(table, entries[:1])
    table.write_text(table.read_text().replace("none,0", "none,1", 1))
    with pytest.raises(ValueError, match="disagrees"):
        exposure.subsets(table, tmp_path / "s3")


def test_train_overlap_with_mock_search(mini_data, monkeypatch):
    tmp, bprna, chanrg, dl, seqs = mini_data
    rng = np.random.default_rng(21)
    near = seqs["near"][:30] + ("A" if seqs["near"][30] != "A" else "C") + seqs["near"][31:]
    write_split(bprna, "train", [{"id": "tr_cont", "seq": "AAA" + seqs["contained"] + "CCC", "pairs": []},
                                 {"id": "tr_rand", "seq": rand_seq(rng, 60), "pairs": []}])
    write_split(bprna, "val", [{"id": "vl_near", "seq": near, "pairs": []}])
    meta = {"clan": None, "architecture": None, "super_family": None}
    fam_a = [{"id": f"ct_a{k}", "seq": rand_seq(rng, 40), "pairs": [], "family": "RF00010", **meta} for k in range(4)]
    write_split(chanrg, "train", fam_a + [{"id": "ct_low", "seq": seqs["low"], "pairs": [], "family": "RF00002",
                                           **meta}])
    write_split(chanrg, "val", [{"id": "cv_rand", "seq": rand_seq(rng, 50), "pairs": [], "family": "RF00010",
                                 **meta}])
    mock_search(monkeypatch)
    extras = extra_sets(tmp, seqs, np.random.default_rng(11))
    out = tmp / "overlap"
    # a 3-sequence subsample of CHANRG Train's 5: every family keeps one, so ct_low (RF00002's only one) is in it
    summary = exposure.train_overlap(out, "mmseqs", bprna, chanrg, extras=extras, threads=1, subsample=3)
    with (out / "train_overlap.csv").open() as handle:
        rows = {(r["dataset"], r["split"], r["id"], r["reference"]): r for r in csv.DictReader(handle)}
    refs = ["bprna_train", "bprna_val", "chanrg_train", "chanrg_train3", "chanrg_val"]
    assert sorted({k[3] for k in rows}) == sorted(refs)
    assert len(rows) == (8 + 5) * len(refs)  # 8 standard test rows, 5 extra rows
    r = rows[("bprna", "test_ood", "new_cont", "bprna_train")]
    assert (r["tier"], r["contained"], r["exact"], r["contained_hit"], r["overlap"]) == (
        "exact_or_contained", "1", "0", "tr_cont", "1")
    assert rows[("designed", "test", "d1", "bprna_train")]["tier"] == "id80_cov80"  # fake search: 30 of 32
    assert rows[("bprna", "test_ood", "new_near", "bprna_val")]["tier"] == "id95_cov80"
    assert rows[("bprna", "test_ood", "new_near", "bprna_val")]["best_hit"] == "vl_near"
    assert rows[("bprna", "test_ood", "new_near", "bprna_train")]["tier"] == "none"
    for ref in ("chanrg_train", "chanrg_train3"):
        assert rows[("chanrg", "test_genA", "a1", ref)]["tier"] == "exact_or_contained"
        assert rows[("chanrg", "test_genA", "a1", ref)]["exact"] == "1"
    assert rows[("chanrg", "test_genA", "a1", "chanrg_val")]["tier"] == "none"
    assert rows[("pdb", "test", "x_exact", "bprna_train")]["tier"] == "none"
    by = {(s["split_name"], s["reference"]): s for s in summary}
    assert by[("GenA", "chanrg_train")]["frac_overlap_primary"] == 1.0
    assert by[("bpRNA-new", "bprna_train")]["frac_exact_or_contained"] == 0.5
    assert [s["split_name"] for s in summary][-2 * len(refs)::len(refs)] == ["pdb", "designed"]
    assert "chanrg_train3" in (out / "train_overlap_summary.md").read_text()
    # resumable per reference; --only-extra gives the same extra rows
    exposure.train_overlap(out, "mmseqs", bprna, chanrg, extras=extras, threads=1, subsample=3)
    assert (out / "trainoverlap.log").read_text().count("already done") == len(refs)
    only = tmp / "overlap_only"
    exposure.train_overlap(only, "mmseqs", bprna, chanrg, extras=extras, only_extra=True, threads=1, subsample=3)
    keep = [x for x in lines(out / "train_overlap.csv") if x.startswith((b"pdb,", b"designed,"))]
    assert lines(only / "train_overlap.csv")[1:] == keep


def test_cli_subset(tmp_path):
    table = tmp_path / "exposure_sequences.csv"
    write_seq_table(table, [("chanrg", "test_genF", "f1", "RF00001", "none", "id80_cov80")])
    exposure.main(["subset", "--table", str(table)])
    assert (tmp_path / "subsets" / "chanrg" / "test_genF.none_ernierna.txt").read_text() == "f1\n"
    assert (tmp_path / "subsets" / "chanrg" / "test_genF.none_both.txt").read_text() == ""


@pytest.mark.skipif(not os.environ.get("RNAFT_MMSEQS"), reason="set RNAFT_MMSEQS to an MMseqs2 binary")
def test_mmseqs_real_hits_independent_of_other_queries(tmp_path):
    """Adding query sequences (extra sets) does not change MMseqs2's hits for the others."""
    rng = np.random.default_rng(8)
    base = [rand_seq(rng, 90) for _ in range(4)]
    mutated = list(base[1])
    for pos in (5, 40, 70):
        mutated[pos] = "C" if mutated[pos] != "C" else "T"
    corpus = [rand_seq(rng, 20) + base[0] + rand_seq(rng, 20), rand_seq(rng, 200), "".join(mutated)]
    extra = [rand_seq(rng, 80) for _ in range(6)] + [base[0][10:80]]

    def hits(queries, name):
        work = tmp_path / name
        work.mkdir()
        exposure.write_fasta(work / "q.fasta", range(len(queries)), queries)
        with (tmp_path / f"{name}.log").open("w") as log:
            exposure.run([os.environ["RNAFT_MMSEQS"], "createdb", work / "q.fasta", work / "qdb", "--dbtype", "2"],
                         log)
            q, t, f, c, b = exposure.mmseqs_search(os.environ["RNAFT_MMSEQS"], work / "qdb", corpus, work / "mm",
                                                   1, log)
        return {(queries[int(a)], int(b_)): (fi, ci, bi) for a, b_, fi, ci, bi in zip(q, t, f, c, b)}

    alone = hits(sorted(base), "alone")
    together = hits(sorted(base + extra), "together")
    assert alone and {k: v for k, v in together.items() if k[0] in base} == alone


def test_corpus_mapping_has_no_silent_default():
    """Every model maps to its own corpus; `none` (onehot, vienna) gets every built corpus; an unmapped model is an
    error instead of the old silent "both corpora"; RNA-FM's corpus is mapped but not built."""
    assert exposure.corpora_of("ernierna") == ("ernierna",)
    assert exposure.corpora_of("rinalmo-micro") == ("rinalmo",)
    assert exposure.corpora_of("none") == CORPORA
    assert exposure.corpora_of("rnafm") == ("rnafm",) and "rnafm" not in CORPORA
    assert "rnafm" in exposure.UNBUILT_CORPORA
    with pytest.raises(ValueError, match="no pretraining corpus mapped"):
        exposure.corpora_of("some-new-model")


def test_newsets_corpus_of_model_has_no_silent_default():
    from rnaft.newsets.evaluate import corpus_of_model

    assert corpus_of_model("ernierna") == "ernierna" and corpus_of_model("rinalmo-mega") == "rinalmo"
    assert corpus_of_model("rnafm") == "rnafm" and corpus_of_model("none") is None
    with pytest.raises(ValueError, match="no pretraining corpus mapped"):
        corpus_of_model("some-new-model")


def test_stratified_analysis_with_rnafm_table(tmp_path):
    """RNA-FM is refused without its table; with it (--extra-table) it is stratified by `rnafm` (primary role) and
    by the sensitivity corpora (labelled); vienna gets `rnafm` as a control; the ernierna rows are unchanged."""
    n = 20
    ids = {s: [f"{s}{k}" for k in range(n)] for s in ("val", "test_id", "test_ood")}
    exposed = np.arange(n) < 5
    main, extra = tmp_path / "main.csv", tmp_path / "rnafm.csv"

    def write(path, corpora, tier_of_k):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=exposure.SEQUENCE_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for split in ("test_id", "test_ood"):
                for k, seq_id in enumerate(ids[split]):
                    for corpus in corpora:
                        writer.writerow({"dataset": "bprna", "split": split, "id": seq_id, "corpus": corpus,
                                         "tier": tier_of_k(k, corpus)})

    write(main, CORPORA, lambda k, c: "none")
    # rnafm and r17/r18: first 5 exposed; r16: none exposed; r21: first 10 exposed
    write(extra, ("rnafm", "rnafm_r16", "rnafm_r17", "rnafm_r18", "rnafm_r21"),
          lambda k, c: "exact_or_contained" if (c == "rnafm_r21" and k < 10) or (c not in ("rnafm_r16", "rnafm_r21")
                                                                               and exposed[k]) else "none")

    def f1s(exp_val, unexp_val):
        return {"val": np.full(n, 0.6), **{s: np.where(exposed, exp_val, unexp_val) for s in ("test_id", "test_ood")}}

    runs = [per_seq_run("rnafm", "full", 1e-5, s, ids, f1s(0.50, 0.40)) for s in (0, 1)]
    runs += [per_seq_run("rnafm", "frozen_last", 1e-3, s, ids, f1s(0.70, 0.45)) for s in (0, 1)]
    runs += [per_seq_run("ernierna", "full", 1e-5, 0, ids, f1s(0.5, 0.5))]
    runs.append(per_seq_run("none", "vienna", 0.0, 0, ids, f1s(0.3, 0.3)))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for k, run in enumerate(runs):
        (runs_dir / f"r{k}.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="--extra-table"):
        exposure.analyze(runs_dir, main, tmp_path / "out0", n_boot=200)
    strat, contrasts = exposure.analyze(runs_dir, main, tmp_path / "out", n_boot=200, extra_tables=(extra,))
    by_c = {(r["split"], r["corpus"]): r for r in contrasts if r["model"] == "rnafm"}
    primary = by_c[("test_ood", "rnafm")]
    assert primary["role"].startswith("secondary") and primary["n_exposed"] == 5
    assert primary["interaction"] == pytest.approx(0.15)
    assert by_c[("test_ood", "rnafm_r16")]["role"] == exposure.SENSITIVITY_ROLE
    assert by_c[("test_ood", "rnafm_r16")]["n_exposed"] == 0
    assert by_c[("test_ood", "rnafm_r21")]["n_exposed"] == 10
    assert {c for _, c in by_c} == {"rnafm", "rnafm_r16", "rnafm_r17", "rnafm_r18", "rnafm_r21"}
    keys = {(r["model"], r["corpus"]) for r in strat}
    assert ("none", "rnafm") in keys and ("none", "rnafm_r16") not in keys
    assert {c for m, c in keys if m == "ernierna"} == {"ernierna"}
    # the same key with another tier in the extra table is an error
    clash = tmp_path / "clash.csv"
    write(clash, ("ernierna",), lambda k, c: "exact_or_contained")
    with pytest.raises(ValueError, match="earlier table"):
        exposure.load_exposure_tables(main, (clash,))


def test_structrfm_corpus_mapping():
    """structRFM maps to its own corpus (built by rnaft.exposure_structrfm), never to a registered one; the models
    without pretraining get it as a control only when its table is loaded."""
    from rnaft.newsets.evaluate import CUTOFF_FLAG, EXPOSURE_ONLY_CORPORA, LATE_CORPORA, corpus_of_model

    assert exposure.corpora_of("structrfm") == ("structrfm",) and "structrfm" in exposure.UNBUILT_CORPORA
    assert exposure.corpora_of("none") == CORPORA
    assert exposure.corpora_of("none", {"structrfm"}) == CORPORA + ("structrfm",)
    assert corpus_of_model("structrfm") == "structrfm"
    assert "structrfm" not in LATE_CORPORA and "structrfm" not in CUTOFF_FLAG  # set 1: no date cutoff,
    assert "structrfm" in EXPOSURE_ONLY_CORPORA  # membership by exposure in its own table alone


def test_rnaernie_corpus_mapping():
    """RNAErnie maps to its own corpus (rnaft.exposure_rnaernie, release inferred), never to a registered one; the
    models without pretraining get it as a control only when its table is loaded."""
    from rnaft.newsets.evaluate import CUTOFF_FLAG, EXPOSURE_ONLY_CORPORA, LATE_CORPORA, corpus_of_model

    assert exposure.corpora_of("rnaernie") == ("rnaernie",) and "rnaernie" in exposure.UNBUILT_CORPORA
    assert exposure.corpora_of("none") == CORPORA
    assert exposure.corpora_of("none", {"rnaernie", "rnaernie_r21"}) == CORPORA + ("rnaernie",)
    assert corpus_of_model("rnaernie") == "rnaernie"
    assert "rnaernie" not in LATE_CORPORA and "rnaernie" not in CUTOFF_FLAG  # set 1: no date cutoff,
    assert "rnaernie" in EXPOSURE_ONLY_CORPORA  # membership by exposure in its own table alone


def test_stratified_analysis_with_structrfm_and_rnaernie_tables(tmp_path):
    """Several --extra-table at once: structRFM by its exact corpus, RNAErnie by `rnaernie` (inferred) with every
    rnaernie_* column as a labelled sensitivity row (the authors' file labelled as such); RNAErnie without its
    primary column is refused; the ernierna rows are those of an analysis without the late tables."""
    n = 20
    ids = {s: [f"{s}{k}" for k in range(n)] for s in ("val", "test_id", "test_ood")}
    exposed = np.arange(n) < 5

    def write(path, corpora, tier_of_k):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=exposure.SEQUENCE_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for split in ("test_id", "test_ood"):
                for k, seq_id in enumerate(ids[split]):
                    for corpus in corpora:
                        writer.writerow({"dataset": "bprna", "split": split, "id": seq_id, "corpus": corpus,
                                         "tier": tier_of_k(k, corpus)})
        return path

    main = write(tmp_path / "main.csv", CORPORA, lambda k, c: "exact_or_contained" if k < 3 else "none")
    srfm = write(tmp_path / "structrfm.csv", ("structrfm",), lambda k, c: "id95_cov80" if exposed[k] else "none")
    ern_cols = ("rnaernie", "rnaernie_r16", "rnaernie_r21", "rnaernie_authors_file")
    ern = write(tmp_path / "rnaernie.csv", ern_cols,
                lambda k, c: "exact_or_contained" if exposed[k] or (c == "rnaernie_r21" and k < 8) else "none")
    no_primary = write(tmp_path / "rnaernie_bracket.csv", ern_cols[1:], lambda k, c: "none")

    def f1s(exp_val, unexp_val):
        return {"val": np.full(n, 0.6), **{s: np.where(exposed, exp_val, unexp_val) for s in ("test_id", "test_ood")}}

    runs = []
    for model in ("structrfm", "rnaernie", "ernierna"):
        runs += [per_seq_run(model, "full", 1e-5, s, ids, f1s(0.50, 0.40)) for s in (0, 1)]
        runs += [per_seq_run(model, "frozen_last", 1e-3, s, ids, f1s(0.70, 0.45)) for s in (0, 1)]
    runs.append(per_seq_run("none", "vienna", 0.0, 0, ids, f1s(0.3, 0.3)))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for k, run in enumerate(runs):
        (runs_dir / f"r{k}.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="rnaft.exposure_rnaernie with --primary"):
        exposure.analyze(runs_dir, main, tmp_path / "out0", n_boot=50, extra_tables=(srfm, no_primary))
    strat, contrasts = exposure.analyze(runs_dir, main, tmp_path / "out", n_boot=50, extra_tables=(srfm, ern))
    by_c = {(r["model"], r["split"], r["corpus"]): r for r in contrasts}
    s = by_c[("structrfm", "test_ood", "structrfm")]
    assert s["role"].startswith("secondary") and s["n_exposed"] == 5 and s["interaction"] == pytest.approx(0.15)
    assert s["corpus_basis"].startswith("exact corpus")
    assert {c for m, _, c in by_c if m == "structrfm"} == {"structrfm"}
    e = by_c[("rnaernie", "test_ood", "rnaernie")]
    assert e["role"].startswith("secondary") and e["corpus_basis"].startswith("inferred RNAcentral release")
    assert {c for m, _, c in by_c if m == "rnaernie"} == set(ern_cols)
    assert by_c[("rnaernie", "test_ood", "rnaernie_r21")]["role"] == exposure.SENSITIVITY_ROLE
    assert by_c[("rnaernie", "test_ood", "rnaernie_r21")]["n_exposed"] == 8
    authors = by_c[("rnaernie", "test_ood", "rnaernie_authors_file")]
    assert authors["role"] == exposure.AUTHORS_FILE_ROLE and authors["corpus_basis"].startswith("authors' published")
    keys = {(r["model"], r["corpus"]) for r in strat}
    assert {c for m, c in keys if m == "none"} == {"ernierna", "rinalmo", "structrfm", "rnaernie"}
    md = (tmp_path / "out" / "exposure_contrasts.md").read_text()
    assert "`structrfm` exact corpus" in md and "`rnaernie_authors_file` authors' published file" in md
    # the ernierna rows do not depend on the late tables
    ernie_runs = tmp_path / "runs_ernie"
    ernie_runs.mkdir()
    for k, run in enumerate(runs):
        if run["config"]["model"] in ("ernierna",):
            (ernie_runs / f"r{k}.json").write_text(json.dumps(run))
    _, alone = exposure.analyze(ernie_runs, main, tmp_path / "out_e", n_boot=50)
    assert [r for r in contrasts if r["model"] == "ernierna"] == alone
