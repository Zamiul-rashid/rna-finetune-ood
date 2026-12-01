"""rnaft.newsets.evaluate: the pre-registered inclusion rules and the flank masking."""

import csv
import json

import numpy as np
import pytest

from rnaft.newsets.evaluate import (LONG_CAP, manifest_counts, manifest_rows, mask_to_region, select_rnaernie,
                                    write_manifest)


def pdb_row(rid, length=100, post_ernie="True", post_rinalmo="True", quality="primary", cluster="c1"):
    return {"id": rid, "length": str(length), "post_ernie": post_ernie, "post_rinalmo": post_rinalmo,
            "quality": quality, "cluster_id": cluster}


def designed_row(rid, tier="strong", origin="synthetic", group="t1", length=80):
    return {"id": rid, "tier": tier, "target_origin": origin, "target_group": group, "design_len": str(length)}


def exposure(dataset, rid, corpus, exposed=0, tier="none"):
    return {"dataset": dataset, "id": rid, "corpus": corpus, "exposed": str(exposed), "tier": tier}


def overlap(dataset, rid, tier="none"):
    return {"dataset": dataset, "id": rid, "tier": tier}


def by_key(rows):
    return {(r["set"], r["id"], r["corpus"]): r for r in rows}


def test_pdb_rules_per_corpus():
    pdb = [pdb_row("ok"), pdb_row("old_for_ernie", post_ernie="False"), pdb_row("flagged", quality="flagged"),
           pdb_row("exp"), pdb_row("ft"), pdb_row("long", length=600), pdb_row("huge", length=LONG_CAP + 1),
           pdb_row("unscreened")]
    exp = [exposure("pdb", r["id"], c) for r in pdb if r["id"] != "unscreened" for c in ("ernierna", "rinalmo")]
    exp = [e if e["id"] != "exp" or e["corpus"] != "rinalmo" else {**e, "exposed": "1", "tier": "id95_cov80"}
           for e in exp]
    rows = by_key(manifest_rows(pdb, [], exp, [overlap("pdb", "ft", "id80_cov80"), overlap("pdb", "ok")]))
    assert rows[("pdb", "ok", "ernierna")]["included"] == 1
    assert rows[("pdb", "old_for_ernie", "ernierna")]["reason"] == "before_cutoff"
    assert rows[("pdb", "old_for_ernie", "rinalmo")]["included"] == 1
    assert rows[("pdb", "flagged", "rinalmo")]["reason"] == "quality"
    assert rows[("pdb", "exp", "rinalmo")]["reason"] == "exposed"
    assert rows[("pdb", "exp", "ernierna")]["included"] == 1
    assert rows[("pdb", "ft", "ernierna")]["reason"] == "finetune_overlap"
    assert rows[("pdb_long", "long", "ernierna")]["included"] == 1
    assert rows[("pdb_long", "huge", "ernierna")]["reason"] == "too_long"
    assert rows[("pdb", "unscreened", "ernierna")]["reason"] == "not_screened"


def test_designed_rules_and_counts():
    meta = [designed_row("a", group="t1"), designed_row("b", group="t1"), designed_row("c", origin="natural", group="t2"),
            designed_row("d", tier="secondary", group="t3"), designed_row("e", group="t4")]
    exp = [exposure(s, r["id"], c, exposed=int(r["id"] == "e"))
           for r in meta for s in ("designed_strong", "designed_secondary") for c in ("ernierna", "rinalmo")]
    rows = manifest_rows([], meta, exp, [])
    keyed = by_key(rows)
    assert ("designed_strong", "d", "ernierna") not in keyed  # secondary tier never in the strong set
    assert keyed[("designed_secondary", "d", "rinalmo")]["included"] == 1
    assert keyed[("designed_strong", "e", "rinalmo")]["reason"] == "exposed"
    counts = {(c["set"], c["corpus"], c["subset"]): c for c in manifest_counts(rows)}
    assert counts[("designed_strong", "ernierna", "all")] == {"set": "designed_strong", "corpus": "ernierna",
                                                              "subset": "all", "n": 3, "clusters": 2,
                                                              "role": "descriptive"}  # < 20 clusters
    assert counts[("designed_strong", "ernierna", "synthetic")]["n"] == 2
    assert counts[("designed_strong", "ernierna", "synthetic")]["clusters"] == 1


def test_mask_to_region_keeps_only_inside_pairs_shifted():
    pairs = np.array([[0, 5], [10, 20], [12, 30], [15, 18], [29, 40]], dtype=np.int32)
    scores = np.arange(5, dtype=np.float32)
    (kept, kept_scores), = mask_to_region([(pairs, scores)], [(10, 30)])
    assert kept.tolist() == [[0, 10], [5, 8]]  # (12, 30) touches position 30 = end (half-open): masked
    assert kept_scores.tolist() == [1.0, 3.0]
    (empty, empty_scores), = mask_to_region([(np.zeros((0, 2), np.int32), np.zeros(0, np.float32))], [(0, 5)])
    assert empty.shape == (0, 2) and empty_scores.shape == (0,)


def test_rnafm_rows_only_when_its_exposure_is_given():
    pdb = [pdb_row("ok", post_rinalmo="True", post_ernie="True"), pdb_row("mid", post_ernie="False")]
    base = [exposure("pdb", r["id"], c) for r in pdb for c in ("ernierna", "rinalmo")]
    assert {r["corpus"] for r in manifest_rows(pdb, [], base, [])} == {"ernierna", "rinalmo"}
    fm = [exposure("pdb", "ok", "rnafm"), exposure("pdb", "mid", "rnafm"),
          exposure("pdb", "ok", "rnafm_r16", exposed=1, tier="exact_or_contained")]  # sensitivity column: ignored
    rows = by_key(manifest_rows(pdb, [], base + fm, []))
    assert {k[2] for k in rows} == {"ernierna", "rinalmo", "rnafm"}
    assert rows[("pdb", "ok", "rnafm")]["included"] == 1
    assert rows[("pdb", "mid", "rnafm")]["reason"] == "before_cutoff"  # ERNIE-RNA's cutoff applies to rnafm


def test_late_models_set1_by_exposure_alone_no_cutoff():
    """structRFM and RNAErnie: the same candidate chains, no date cutoff, membership by exposure in their own table;
    the other rules (quality, length, fine-tuning overlap, not screened) as for every corpus."""
    pdb = [pdb_row("ok", post_ernie="False", post_rinalmo="False"), pdb_row("exp"), pdb_row("ft"),
           pdb_row("flagged", quality="flagged"), pdb_row("long", length=600), pdb_row("unscreened")]
    late = [exposure("pdb", r["id"], c, exposed=int(r["id"] == "exp"),
                     tier="id95_cov80" if r["id"] == "exp" else "none")
            for r in pdb if r["id"] != "unscreened" for c in ("structrfm", "rnaernie")]
    rows = by_key(manifest_rows(pdb, [designed_row("d")], late + [exposure("designed_strong", "d", "structrfm")],
                                [overlap("pdb", "ft", "id80_cov80")]))
    for c in ("structrfm", "rnaernie"):
        assert rows[("pdb", "ok", c)]["included"] == 1  # released before both registered cutoffs: no cutoff here
        assert rows[("pdb", "exp", c)]["reason"] == "exposed"
        assert rows[("pdb", "exp", c)]["exposure_tier"] == "id95_cov80"
        assert rows[("pdb", "ft", c)]["reason"] == "finetune_overlap"
        assert rows[("pdb", "flagged", c)]["reason"] == "quality"
        assert rows[("pdb_long", "long", c)]["included"] == 1
        assert rows[("pdb", "unscreened", c)]["reason"] == "not_screened"
    assert rows[("pdb", "ok", "ernierna")]["reason"] == "before_cutoff"  # the registered cutoffs still apply
    assert rows[("designed_strong", "d", "structrfm")]["included"] == 1
    assert rows[("designed_strong", "d", "rnaernie")]["reason"] == "not_screened"
    # without their tables, no rows for the late corpora
    assert {k[2] for k in by_key(manifest_rows(pdb, [], [], []))} == {"ernierna", "rinalmo"}


def test_counts_role_follows_the_20_cluster_rule():
    def rows_of(s, corpus, n):
        return [{"set": s, "corpus": corpus, "included": 1, "synthetic": "", "cluster": f"c{k}"} for k in range(n)]

    counts = {(c["set"], c["corpus"]): c for c in manifest_counts(
        rows_of("pdb", "structrfm", 20) + rows_of("pdb", "rnaernie", 19) + rows_of("pdb_long", "structrfm", 30))}
    assert counts[("pdb", "structrfm")]["role"] == "intervals" and counts[("pdb", "structrfm")]["clusters"] == 20
    assert counts[("pdb", "rnaernie")]["role"] == "descriptive"
    assert counts[("pdb_long", "structrfm")]["role"] == "descriptive"  # descriptive by rule 3 whatever its size


def test_select_rnaernie_column():
    rows = [exposure("pdb", "a", "ernierna"), exposure("pdb", "a", "rnaernie", exposed=1),
            exposure("pdb", "a", "rnaernie_r21", exposed=1), exposure("pdb", "a", "rnaernie_authors_file")]
    assert select_rnaernie(rows) == rows
    picked = select_rnaernie(rows, "rnaernie_authors_file")
    assert [(r["corpus"], r["exposed"]) for r in picked] == [("ernierna", "0"), ("rnaernie_r21", "1"),
                                                            ("rnaernie", "0")]
    assert select_rnaernie(rows[:1], "rnaernie_authors_file") == rows[:1]  # no RNAErnie table: nothing to pick
    with pytest.raises(SystemExit, match="no column 'rnaernie'"):
        select_rnaernie([rows[0], rows[2]])  # bracket built without --primary


def write_rows(path, rows, columns):
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def test_manifest_for_existing_corpora_byte_identical_with_late_tables(tmp_path):
    pdb_dir, designed_dir = tmp_path / "pdb", tmp_path / "designed"
    pdb_dir.mkdir()
    designed_dir.mkdir()
    pdb = [pdb_row("p1", post_rinalmo="False"), pdb_row("p2", cluster="c2"), pdb_row("p3", length=700)]
    write_rows(pdb_dir / "meta.csv", pdb, list(pdb[0]))
    meta = [designed_row("d1"), designed_row("d2", tier="secondary", origin="natural", group="t2")]
    write_rows(designed_dir / "meta.csv", meta, list(meta[0]))
    (pdb_dir / "test.jsonl").write_text("")
    for f in ("strong", "secondary", "strong_construct", "secondary_construct"):
        (designed_dir / f"{f}.jsonl").write_text("")
    keys = [("pdb", r["id"]) for r in pdb] + [("designed_strong", "d1"), ("designed_secondary", "d2")]

    def table(name, exposed_id):
        """exposed_id: corpus -> the one id exposed in it."""
        path = tmp_path / f"{name}.csv"
        write_rows(path, [exposure(d, i, c, exposed=int(i == e), tier="exact_or_contained" if i == e else "none")
                          for d, i in keys for c, e in exposed_id.items()],
                   ["dataset", "id", "corpus", "exposed", "tier"])
        return path

    main = table("main", {"ernierna": "p2", "rinalmo": "p2"})
    fm = table("rnafm", {"rnafm": "p1", "rnafm_r16": "p1"})
    srfm = table("structrfm", {"structrfm": "p1"})
    ern = table("rnaernie", {"rnaernie": "p2", "rnaernie_r21": "p2", "rnaernie_authors_file": "p3"})
    overlap_csv = tmp_path / "overlap.csv"
    write_rows(overlap_csv, [overlap("pdb", "p1")], ["dataset", "id", "tier"])
    write_manifest(tmp_path / "without.csv", pdb_dir, designed_dir, [main, fm], overlap_csv)
    write_manifest(tmp_path / "with.csv", pdb_dir, designed_dir, [main, fm, srfm, ern], overlap_csv)
    without, with_ = (tmp_path / "without.csv").read_text(), (tmp_path / "with.csv").read_text()
    assert with_.startswith(without)  # every ernierna, rinalmo and rnafm row byte-identical, in the same order
    extra = list(csv.DictReader([without.splitlines()[0], *with_[len(without):].splitlines()]))
    assert {r["corpus"] for r in extra} == {"structrfm", "rnaernie"}
    got = {(r["set"], r["id"], r["corpus"]): r["reason"] for r in extra}
    assert got[("pdb", "p1", "structrfm")] == "exposed" and got[("pdb", "p1", "rnaernie")] == ""
    assert got[("pdb", "p2", "rnaernie")] == "exposed" and got[("pdb", "p2", "structrfm")] == ""
    # RNAErnie's authors' file instead of its primary column
    write_manifest(tmp_path / "authors.csv", pdb_dir, designed_dir, [main, fm, srfm, ern], overlap_csv,
                   rnaernie_column="rnaernie_authors_file")
    authors = (tmp_path / "authors.csv").read_text()
    assert authors.startswith(without)
    assert {(r["id"], r["reason"]) for r in csv.DictReader(authors.splitlines())
            if r["corpus"] == "rnaernie" and r["set"] == "pdb"} == {("p1", ""), ("p2", "")}
    assert json.loads((tmp_path / "authors.json").read_text())["rules"]["rnaernie_column"] == "rnaernie_authors_file"
