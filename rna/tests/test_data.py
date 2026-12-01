"""Tests for rnaft.data: dot-bracket parsing, contact maps, cleaning and split I/O (no network)."""

import json

import numpy as np
import pytest

from rnaft.data import (
    Example,
    Record,
    clean_splits,
    has_pseudoknot,
    is_bprna_component,
    load_split,
    normalize_sequence,
    pair_matrix,
    parse_dot_bracket,
    split_stats,
    write_split,
)


def pairs_of(structure):
    return parse_dot_bracket(structure).tolist()


def test_parse_nested():
    assert pairs_of("((..))") == [[0, 5], [1, 4]]
    assert pairs_of("....") == []
    assert parse_dot_bracket("").shape == (0, 2)


def test_parse_pseudoknot_bracket_tiers():
    assert pairs_of("((..[[..))..]]") == [[0, 9], [1, 8], [4, 13], [5, 12]]
    assert pairs_of("(<{[.)>}]") == [[0, 5], [1, 6], [2, 7], [3, 8]]


def test_parse_letter_pairs():
    assert pairs_of("A(B.a)b") == [[0, 4], [1, 5], [2, 6]]
    assert pairs_of("AAaa") == [[0, 3], [1, 2]]


def test_parse_dtype_and_order():
    pairs = parse_dot_bracket("[(..)]")
    assert pairs.dtype == np.int32 and pairs.shape == (2, 2)
    assert np.all(pairs[:, 0] < pairs[:, 1])
    assert pairs[:, 0].tolist() == sorted(pairs[:, 0].tolist())


@pytest.mark.parametrize("bad", ["((..)", "(..))", "(..]", "A..", "..a", "(.x.)", "(.,.)"])
def test_parse_errors_name_the_id(bad):
    with pytest.raises(ValueError, match="seq42"):
        parse_dot_bracket(bad, "seq42")


def test_normalize_sequence():
    assert normalize_sequence("acgtTuNRYk") == "ACGUUUNNNN"


def test_pair_matrix_symmetric():
    ex = Example("x", "GGGAAACCC", parse_dot_bracket("(((...)))"))
    mat = pair_matrix(ex)
    assert mat.shape == (9, 9) and mat.dtype == np.uint8
    assert np.array_equal(mat, mat.T)
    assert mat.sum() == 2 * len(ex.pairs)
    assert mat[0, 8] == 1 and mat[8, 0] == 1 and mat[0, 7] == 0
    assert pair_matrix(Example("e", "AAAA", parse_dot_bracket("...."))).sum() == 0


def test_has_pseudoknot():
    assert has_pseudoknot(parse_dot_bracket("((..[[..))..]]"))
    assert not has_pseudoknot(parse_dot_bracket("((..))((..))"))
    assert not has_pseudoknot(parse_dot_bracket("...."))


def test_bprna_component_filter():
    assert is_bprna_component("bpRNA_RFAM_123")
    assert not is_bprna_component("2a64-1-A")


def test_clean_splits_dedupe_length_and_cross_split():
    raw = {
        "train": [
            Record("t1", "GGGAAACCC", "(((...)))"),
            Record("t2", "gggaaaccc", "((.....))"),  # same sequence after normalisation, other structure
            Record("t3", "A" * 20, "." * 20),  # longer than the cap below
            Record("t4", "ACGUACGU", "........"),
        ],
        "val": [
            Record("v1", "GGGAAACCC", "(((...)))"),  # identical to a training sequence
            Record("v2", "CCCAAAGGG", "(((...)))"),
            Record("v3", "CCCAAAGGG", "(((...)))"),  # in-split duplicate
        ],
        "test_ood": [Record("o1", "ACGTACGT", "........"), Record("o2", "UUUUCCCC", "........")],
    }
    cleaned, counts = clean_splits(raw, max_len=10)
    assert [ex.id for ex in cleaned["train"]] == ["t1", "t4"]
    assert [ex.id for ex in cleaned["val"]] == ["v2"]
    assert [ex.id for ex in cleaned["test_ood"]] == ["o2"]  # o1 equals t4 after T -> U
    assert counts["train"] == {
        "parsed": 4,
        "dropped_too_long": 1,
        "dropped_in_split_duplicates": 1,
        "in_split_duplicates_with_different_structure": 1,
        "dropped_identical_to_train": 0,
        "final": 2,
    }
    assert counts["val"]["dropped_in_split_duplicates"] == 1
    assert counts["val"]["dropped_identical_to_train"] == 1
    assert counts["test_ood"]["final"] == 1


def test_clean_splits_rejects_length_mismatch():
    with pytest.raises(ValueError, match="bad1"):
        clean_splits({"train": [Record("bad1", "ACGU", "...")]})


def test_write_and_load_roundtrip(tmp_path):
    examples = [
        Example("a", "GGGAAACCC", parse_dot_bracket("(((...)))")),
        Example("b", "ACGU", parse_dot_bracket("....")),
    ]
    write_split(examples, tmp_path / "val.jsonl")
    loaded = load_split("val", tmp_path)
    assert [ex.id for ex in loaded] == ["a", "b"]
    assert loaded[0].seq == "GGGAAACCC"
    assert np.array_equal(loaded[0].pairs, examples[0].pairs)
    assert loaded[1].pairs.shape == (0, 2) and loaded[1].pairs.dtype == np.int32
    with pytest.raises(FileNotFoundError):
        load_split("test_id", tmp_path)


def test_split_stats():
    examples = [
        Example("a", "GGGAAACCC", parse_dot_bracket("(((...)))")),
        Example("b", "GGAAGGCCAACC", parse_dot_bracket("((..[[))..]]")),
    ]
    stats = split_stats(examples)
    assert stats["n"] == 2 and stats["len_max"] == 12.0
    assert stats["pseudoknot_fraction"] == 0.5
    assert stats["paired_nt_fraction"] == (6 + 8) / (9 + 12)


# ---- CHANRG and the dataset dimension -------------------------------------------------------------------

from rnaft import data  # noqa: E402


def meta(family, clan=None, architecture=None, super_family=None):
    return {"family": family, "clan": clan, "architecture": architecture, "super_family": super_family}


def test_dataset_registry_keeps_bprna_paths():
    assert data.DATASET_SPLITS["bprna"] == data.SPLITS == ("train", "val", "test_id", "test_ood")
    assert data.eval_splits() == ("val", "test_id", "test_ood")
    assert data.eval_splits("chanrg") == ("val", "test_id", "test_genA", "test_genC", "test_genF")
    assert data.OOD_SPLITS["chanrg"] == ("test_genA", "test_genC", "test_genF")
    assert data.default_data_root() == data.DEFAULT_DATA_ROOT
    assert data.default_data_root("chanrg") == data.DEFAULT_DATA_ROOT / "chanrg"
    assert data.results_base() == data.RNA_ROOT / "results" / "pilot"
    assert data.results_base(smoke=True) == data.RNA_ROOT / "results" / "smoke"
    assert data.results_base("chanrg", smoke=True) == data.RNA_ROOT / "results" / "chanrg" / "smoke"
    with pytest.raises(ValueError):
        data.eval_splits("archiveii")


def test_chanrg_records_maps_labels_and_nulls():
    import pandas as pd

    frame = pd.DataFrame({
        "id": ["a", "b", "c", "d"],
        "sequence": ["ACGT", "GGGAAACCC", "ACGU", "UUUU"],
        "secondary_structure": ["....", "(((...)))", "....", "...."],
        "family": ["RF1", "RF2", "RF3", "RF1"],
        "clan": ["CL1", None, "CL3", "CL1"],
        "architecture": ["hairpin", None, "complex unclassified", "hairpin"],
        "super_family": ["x", None, "y", "x"],
        "split": ["Train", "GenC", "GenA", "Test"],
    }).astype("string")  # the parquet columns are pandas string dtype, nulls are pd.NA
    raw = data.chanrg_records(frame)
    assert set(raw) == set(data.DATASET_SPLITS["chanrg"])
    assert [r.id for r in raw["train"]] == ["a"] and [r.id for r in raw["test_id"]] == ["d"]
    assert raw["test_genC"][0].meta == meta("RF2")  # every null annotation becomes None
    assert raw["test_genA"][0].meta == meta("RF3", "CL3", "complex unclassified", "y")
    assert raw["val"] == [] and raw["test_genF"] == []
    with pytest.raises(ValueError, match="Bogus"):
        data.chanrg_records(frame.assign(split=["Train", "Bogus", "GenA", "Test"]))


def test_meta_round_trip_and_bprna_lines_unchanged(tmp_path):
    import json

    plain = [Example("a", "GGGAAACCC", parse_dot_bracket("(((...)))"))]
    write_split(plain, tmp_path / "train.jsonl")
    assert list(json.loads((tmp_path / "train.jsonl").read_text())) == ["id", "seq", "pairs"]
    assert load_split("train", tmp_path)[0].meta is None
    annotated = [Example("g", "ACGUACGU", parse_dot_bracket("........"), meta("RF9", None, "hairpin", "s"))]
    write_split(annotated, tmp_path / "test_genF.jsonl")
    row = json.loads((tmp_path / "test_genF.jsonl").read_text())
    assert row["family"] == "RF9" and row["clan"] is None
    assert load_split("test_genF", tmp_path)[0].meta == meta("RF9", None, "hairpin", "s")
    with pytest.raises(ValueError):
        load_split("test_genX", tmp_path)


def test_clean_splits_keeps_meta_and_filters_every_eval_split():
    raw = {
        "train": [Record("t1", "GGGAAACCC", "(((...)))", meta("RF1"))],
        "test_id": [Record("i1", "GGGAAACCC", "(((...)))", meta("RF1"))],  # identical to train
        "test_genA": [Record("a1", "CCCAAAGGG", "(((...)))", meta("RF7", architecture="complex unclassified")),
                      Record("a2", "A" * 30, "." * 30, meta("RF7"))],  # longer than the cap
    }
    cleaned, counts = clean_splits(raw, max_len=20)
    assert cleaned["test_id"] == [] and counts["test_id"]["dropped_identical_to_train"] == 1
    assert [ex.id for ex in cleaned["test_genA"]] == ["a1"] and counts["test_genA"]["dropped_too_long"] == 1
    assert cleaned["test_genA"][0].meta["architecture"] == "complex unclassified"


def test_allocate_quotas():
    sizes = np.array([1, 2, 10, 100, 887])
    quotas = data.allocate_quotas(sizes, 100)
    assert quotas.sum() == 100 and np.all(quotas >= 1) and np.all(quotas <= sizes)
    assert quotas.tolist() == [1, 1, 2, 10, 86]  # 95 extra slots shared in proportion to size - 1
    assert data.allocate_quotas(sizes, 5).tolist() == [1, 1, 1, 1, 1]
    assert data.allocate_quotas(sizes, int(sizes.sum())).tolist() == sizes.tolist()
    with pytest.raises(ValueError):
        data.allocate_quotas(sizes, 4)  # fewer slots than families
    with pytest.raises(ValueError):
        data.allocate_quotas(sizes, 1001)


def family_examples():
    """60 examples over 4 families of sizes 40, 15, 4 and 1, interleaved."""
    sizes = {"RF_a": 40, "RF_b": 15, "RF_c": 4, "RF_d": 1}
    families = [f for f, n in sizes.items() for _ in range(n)]
    order = np.random.default_rng(7).permutation(len(families))
    return [Example(f"s{k}", "ACGU", np.zeros((0, 2), np.int32), meta(families[i])) for k, i in enumerate(order)]


def test_family_stratified_subsample():
    examples = family_examples()
    sub = data.family_stratified_subsample(examples, 20)
    assert len(sub) == 20 and len({ex.id for ex in sub}) == 20
    position = {ex.id: k for k, ex in enumerate(examples)}
    assert [position[ex.id] for ex in sub] == sorted(position[ex.id] for ex in sub)  # original order kept
    counts = {f: sum(ex.meta["family"] == f for ex in sub) for f in ("RF_a", "RF_b", "RF_c", "RF_d")}
    # 16 extra slots in proportion to (39, 14, 3, 0): exact 11.14, 4.00, 0.86, 0 -> 11, 4, 1, 0
    assert counts == {"RF_a": 12, "RF_b": 5, "RF_c": 2, "RF_d": 1}
    again = data.family_stratified_subsample(examples, 20)
    assert [ex.id for ex in again] == [ex.id for ex in sub]  # deterministic
    other = data.family_stratified_subsample(examples, 20, seed=1)
    assert [ex.id for ex in other] != [ex.id for ex in sub]
    assert [ex.id for ex in data.family_stratified_subsample(examples, 100)] == [ex.id for ex in examples]
    with pytest.raises(ValueError, match="family"):
        data.family_stratified_subsample([Example("x", "ACGU", np.zeros((0, 2), np.int32))] * 3, 2)


def test_annotation_overlap_and_length_cap_effect():
    no_pairs = np.zeros((0, 2), np.int32)
    cleaned = {
        "train": [Example("t1", "A", no_pairs, meta("RF1", "CL1", "hairpin")),
                  Example("t2", "C", no_pairs, meta("RF2", None, "rRNA"))],
        "test_genC": [Example("c1", "G", no_pairs, meta("RF8", "CL9")),
                      Example("c2", "U", no_pairs, meta("RF1", "CL1", "hairpin"))],
    }
    overlap = data.annotation_overlap(cleaned)
    assert set(overlap) == {"test_genC"}
    assert overlap["test_genC"]["family"] == {"distinct": 2, "shared_with_train": 1, "rows": 2, "rows_null": 0,
                                             "rows_label_in_train": 1, "rows_label_in_train_fraction": 0.5}
    assert overlap["test_genC"]["architecture"]["rows_null"] == 1
    raw = {"test_genA": [Record("a", "A" * 10, "." * 10, meta("RF1")), Record("b", "A" * 3, "...", meta("RF1")),
                         Record("c", "A" * 12, "." * 12, meta("RF2"))]}
    effect = data.length_cap_effect(raw, max_len=5)["test_genA"]
    assert effect["removed"] == 2 and effect["removed_fraction"] == pytest.approx(2 / 3)
    assert effect["families_lost"] == 1 and effect["families_touched"] == 2
    assert effect["max_family_fraction_removed"] == 0.5


def test_result_dataset_and_existing_file_check(tmp_path):
    from rnaft.data import check_existing_result, result_dataset

    assert result_dataset({"config": {"model": "x"}, "results": {"val": {}, "test_ood": {}}}) == "bprna"
    assert result_dataset({"config": {"dataset": "chanrg"}, "results": {}}) == "chanrg"
    vienna_chanrg = {"config": {"arm": "vienna"},
                     "results": {s: {} for s in ("val", "test_id", "test_genA", "test_genC", "test_genF")}}
    assert result_dataset(vienna_chanrg) == "chanrg"  # no dataset key: inferred from the split names
    path = tmp_path / "run.json"
    path.write_text(json.dumps(vienna_chanrg))
    check_existing_result(path, "chanrg")
    with pytest.raises(ValueError, match="holds a 'chanrg' run, not 'bprna'"):
        check_existing_result(path, "bprna")
