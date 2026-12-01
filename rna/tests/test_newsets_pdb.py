"""Tests for rnaft.newsets.pdb: sequence mapping, metadata rules, base-pair filtering, conflict resolution, SEQRES
mapping, dedup and output format. Small hand-made fixtures; no network."""

import json

import numpy as np
import pytest

from rnaft import data
from rnaft.metrics import pair_scores
from rnaft.newsets import pdb


def make_entity(entry="1ABC", entity="1", seq="GGGAAACCC", methods=("X-RAY DIFFRACTION",), resolution=2.0,
                release="2024-01-10"):
    return pdb.Entity(entry=entry, entity=entity, seq=seq, comps=list(seq), n_modified=0, release_date=release,
                      deposit_date="2023-01-01", methods=list(methods), resolution=resolution, title="t",
                      description="d", organisms=[], n_protein_entities=0, instances=[("A", "A", 0.0)])


# ---------------------------------------------------------------------------------------------- sequences


def test_tokenize_one_letter():
    assert pdb.tokenize_one_letter("AC(PSU)G\n(5MC)U") == ["A", "C", "PSU", "G", "5MC", "U"]
    assert pdb.tokenize_one_letter("") == []


PARENTS = {"PSU": ["U"], "5MC": ["C"], "HSX": ["RIB"], "XXA": ["PSU"], "AMB": ["A", "G"], "DT": None, "N": None}


def test_parent_base_mapping():
    assert pdb.parent_base("PSU", PARENTS) == "U"
    assert pdb.parent_base("5MC", PARENTS) == "C"
    assert pdb.parent_base("XXA", PARENTS) == "U"  # parent of a parent
    assert pdb.parent_base("HSX", PARENTS) == "N"  # parent is a sugar, not a base
    assert pdb.parent_base("AMB", PARENTS) == "N"  # two different parents
    assert pdb.parent_base("UNKNOWN", PARENTS) == "N"
    assert pdb.parent_base("DT", PARENTS) == "U"
    assert pdb.parent_base("N", PARENTS) == "N"


def test_map_entity_sequence():
    seq, comps, n_mod = pdb.map_entity_sequence("GG(PSU)AX(HSX)C", PARENTS)
    assert seq == "GGUANNC"
    assert comps == ["G", "G", "PSU", "A", "X", "HSX", "C"]
    assert n_mod == 2


def test_sequence_filter():
    assert pdb.sequence_filter("A" * 29) == "too_short"
    assert pdb.sequence_filter("A" * 30) is None
    assert pdb.sequence_filter("A" * 1024) is None
    assert pdb.sequence_filter("A" * 1025) == "too_long"
    assert pdb.sequence_filter("A" * 90 + "N" * 10) is None  # exactly 10% N is kept
    assert pdb.sequence_filter("A" * 89 + "N" * 11) == "too_many_N"


# ---------------------------------------------------------------------------------------------- metadata


def test_source_kind():
    assert pdb.source_kind([{"ncbi_taxonomy_id": 32630, "ncbi_scientific_name": "synthetic construct"}]) == "synthetic"
    assert pdb.source_kind([{"ncbi_taxonomy_id": 256318, "ncbi_scientific_name": "metagenome"}]) == "metagenomic"
    assert pdb.source_kind([{"ncbi_taxonomy_id": 9606, "ncbi_scientific_name": "Homo sapiens",
                             "source_type": "synthetic"}]) == "natural"
    assert pdb.source_kind([]) == "unknown"
    assert pdb.source_kind(None) == "unknown"


def test_rna_class():
    assert pdb.rna_class("tRNA(Tyr)", "70S ribosome") == "tRNA"
    assert pdb.rna_class("5S ribosomal RNA", "") == "rRNA"
    assert pdb.rna_class("16S rRNA", "") == "rRNA"
    assert pdb.rna_class("mRNA", "70S ribosome with tRNA") == "other"  # title is not used for tRNA / rRNA
    assert pdb.rna_class("RNA (71-MER)", "SAM-I riboswitch bound to SAM") == "riboswitch"
    assert pdb.rna_class("Twister ribozyme", "") == "ribozyme"
    assert pdb.rna_class("Designed RNA origami", "") == "designed"
    assert pdb.rna_class("tmRNA", "") == "other"


def test_quality_tier():
    assert pdb.quality_tier(["X-RAY DIFFRACTION"], 3.9) == ("primary", "resolution_ok")
    assert pdb.quality_tier(["ELECTRON MICROSCOPY"], 4.0) == ("primary", "resolution_ok")
    assert pdb.quality_tier(["ELECTRON MICROSCOPY"], 4.1) == ("flagged", "resolution_gt_4")
    assert pdb.quality_tier(["SOLUTION NMR"], None) == ("primary", "nmr")
    assert pdb.quality_tier(["X-RAY DIFFRACTION"], None) == ("flagged", "no_resolution")
    assert pdb.quality_tier(["ELECTRON CRYSTALLOGRAPHY"], 2.0) == ("flagged", "other_method")


def test_parse_entity_minimal():
    raw = {
        "rcsb_id": "9XYZ_2",
        "entity_poly": {"pdbx_seq_one_letter_code": "GG(PSU)CC", "pdbx_seq_one_letter_code_can": "GGUCC",
                        "rcsb_entity_polymer_type": "RNA", "rcsb_sample_sequence_length": 5},
        "rcsb_polymer_entity": {"pdbx_description": "tRNA-Phe"},
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 562, "ncbi_scientific_name": "Escherichia coli"}],
        "rcsb_polymer_entity_container_identifiers": {"entry_id": "9XYZ", "entity_id": "2"},
        "chem_comp_monomers": [{"chem_comp": {"id": "PSU", "mon_nstd_parent_comp_id": ["U"]}}],
        "entry": {"rcsb_accession_info": {"initial_release_date": "2024-02-07T00:00:00Z"},
                  "exptl": [{"method": "X-RAY DIFFRACTION"}],
                  "rcsb_entry_info": {"resolution_combined": [2.5], "polymer_entity_count_protein": 1},
                  "struct": {"title": "x"}},
        "polymer_entity_instances": [
            {"rcsb_polymer_entity_instance_container_identifiers": {"asym_id": "B", "auth_asym_id": "Y"},
             "rcsb_polymer_instance_feature_summary": [{"type": "UNOBSERVED_RESIDUE_XYZ", "coverage": 0.2}]},
            {"rcsb_polymer_entity_instance_container_identifiers": {"asym_id": "C", "auth_asym_id": "Z"},
             "rcsb_polymer_instance_feature_summary": []},
        ],
    }
    ent, reason = pdb.parse_entity(raw)
    assert reason is None
    assert ent.seq == "GGUCC" and ent.n_modified == 1 and ent.can_mismatch == 0
    assert ent.release_date == "2024-02-07" and ent.resolution == 2.5
    assert ent.instances[0][:2] == ("C", "Z")  # fewest unobserved residues first
    raw["entity_poly"]["rcsb_sample_sequence_length"] = 6
    assert pdb.parse_entity(raw) == (None, "seqres_parse_mismatch")
    raw["entity_poly"]["rcsb_entity_polymer_type"] = "NA-hybrid"
    assert pdb.parse_entity(raw) == (None, "not_rna")


# ---------------------------------------------------------------------------------------------- dedup


def test_group_identical_ranking():
    a = make_entity("1AAA", resolution=3.0, release="2023-01-01")
    b = make_entity("1BBB", resolution=2.0, release="2024-01-01")
    c = make_entity("1CCC", resolution=2.0, release="2023-06-01")
    low = make_entity("1DDD", methods=("ELECTRON MICROSCOPY",), resolution=1.5)  # pretend: flagged below
    low.methods = ["FIBER DIFFRACTION"]
    nmr = make_entity("1EEE", methods=("SOLUTION NMR",), resolution=None)
    other = make_entity("1FFF", seq="GGGAAAUCC")
    groups = pdb.group_identical([a, b, c, low, nmr, other])
    assert len(groups) == 2
    same = next(g for g in groups if len(g) == 5)
    # primary first; best resolution (NMR after every X-ray / EM), then earliest release; flagged last
    assert [e.entry for e in same] == ["1CCC", "1BBB", "1AAA", "1EEE", "1DDD"]


def test_assign_clusters_uses_rank():
    mm = {"x": "x", "y": "x", "z": "z"}
    rank = {"x": (True, 3.0), "y": (False, 2.0), "z": (False, 1.0)}
    assert pdb.assign_clusters(mm, rank) == {"x": "y", "y": "y", "z": "z"}


# ---------------------------------------------------------------------------------------------- base pairs


def residues_fixture():
    """Chain A, author numbering 10.. with an insertion code, SEQRES positions 0..8, position 4 unobserved."""
    rows = []
    auth = [(10, ""), (11, ""), (12, ""), (13, ""), None, (14, "A"), (15, ""), (16, ""), (17, "")]
    comps = list("GGGAAACCC")
    for pos, key in enumerate(auth):
        if key is None:
            continue
        for model in ("1", "2"):  # model 2 must be ignored
            rows.append({"model": model, "auth_asym_id": "A", "auth_seq_id": str(key[0]), "ins_code": key[1] or "?",
                         "label_seq_id": str(pos + 1), "label_comp_id": comps[pos]})
    rows.append({"model": "1", "auth_asym_id": "A", "auth_seq_id": "101", "ins_code": "?", "label_seq_id": ".",
                 "label_comp_id": "MG"})
    return pdb.chain_residues_from_rows(rows)


def test_chain_residues_seqres_mapping():
    res = residues_fixture()
    assert res.model == "1"
    assert res.index[("A", "14", "A")] == 5
    assert res.index[("A", "10", "")] == 0
    assert res.observed == {0, 1, 2, 3, 5, 6, 7, 8}
    assert 4 not in res.comp_at


def uid(chain, comp, num, model="1", ins="", sym=""):
    tail = f"|||{ins}|{sym}" if ins or sym else ""
    return f"1ABC|{model}|{chain}|{comp}|{num}{tail}"


def test_candidate_pairs_filters():
    res = residues_fixture()
    seq = "GGGAAACCC"
    rows = [
        (uid("A", "G", 10), "cWW", uid("A", "C", 17)),  # G-C -> (0, 8)
        (uid("A", "C", 17), "cWW", uid("A", "G", 10)),  # reverse direction, same pair
        (uid("A", "G", 11), "cWW", uid("A", "C", 16)),  # (1, 7)
        (uid("A", "G", 12), "cWW", uid("A", "A", 14, ins="A")),  # G-A cWW: non-canonical (2, 5)
        (uid("A", "A", 13), "tHS", uid("A", "C", 15)),  # other family: non-canonical (3, 6)
        (uid("A", "G", 12), "ncWW", uid("A", "C", 15)),  # near interaction: ignored
        (uid("A", "G", 12), "cWW", uid("A", "C", 15, model="2")),  # other model: ignored
        (uid("A", "G", 12), "cWW", uid("A", "C", 15, sym="2_555")),  # symmetry mate: ignored
        (uid("A", "G", 12), "cWW", uid("B", "C", 15)),  # other chain: unmapped
    ]
    pairs, counts = pdb.candidate_pairs(rows, res, seq)
    assert pairs == [(0, 8), (1, 7)]
    assert counts == {"n_noncanonical": 2, "n_short_span_dropped": 0, "n_unmapped_annotations": 1}


def test_candidate_pairs_min_span():
    res = residues_fixture()
    seq = "GGGAAACCC"
    rows = [(uid("A", "G", 12), "cWW", uid("A", "C", 15)), (uid("A", "G", 11), "cWW", uid("A", "C", 15))]
    pairs, counts = pdb.candidate_pairs(rows, res, seq)  # spans 4 and 5: kept (conflicts are resolved later)
    assert pairs == [(1, 6), (2, 6)]
    rows = [(uid("A", "G", 12), "cWW", uid("A", "C", 14, ins="A")), (uid("A", "G", 10), "cWW", uid("A", "C", 13))]
    pairs, counts = pdb.candidate_pairs(rows, res, "GGGCACCCC")  # spans 3 and 3
    assert pairs == [] and counts["n_short_span_dropped"] == 2 and counts["n_noncanonical"] == 0


def test_candidate_pairs_modified_base_uses_mapped_sequence():
    res = residues_fixture()
    seq = "GGGAAACCU"  # position 8 is a pseudouridine mapped to U in SEQRES
    rows = [(uid("A", "A", 13), "cWW", uid("A", "PSU", 17)), (uid("A", "G", 10), "cWW", uid("A", "N", 16))]
    seq2 = seq[:7] + "N" + seq[8:]
    pairs, _ = pdb.candidate_pairs(rows, res, seq2)
    assert pairs == [(3, 8)]  # A-PSU kept as A-U; the base mapped to N never pairs


def test_resolve_conflicts_rule():
    seq = "GGGAAAUCCUC"
    # helix (0,8),(1,7) plus a lone pair (1,10) competing for base 1, and a G-U (2,6) vs a stacked G-C? none
    kept, dropped = pdb.resolve_conflicts([(0, 8), (1, 7), (1, 10)], seq)
    assert kept == [(0, 8), (1, 7)] and dropped == 1  # stacked pair beats the lone pair
    # neither stacked: G-C beats G-U
    seq2 = "GAAAACAAAU"
    kept, dropped = pdb.resolve_conflicts([(0, 9), (0, 5)], seq2)
    assert kept == [(0, 5)] and dropped == 1
    # same type, not stacked: shorter span wins, then smaller i
    seq3 = "GAAACAAAAC"
    assert pdb.resolve_conflicts([(0, 9), (0, 4)], seq3)[0] == [(0, 4)]
    # input order and orientation do not matter
    assert pdb.resolve_conflicts([(8, 0), (7, 1)], seq)[0] == [(0, 8), (1, 7)]
    assert pdb.resolve_conflicts([], seq) == ([], 0)


def test_pairs_satisfy_metric_contract():
    seq = "GGGAAACCC"
    kept, _ = pdb.resolve_conflicts([(1, 7), (0, 8), (2, 6)], seq)
    arr = pdb.pairs_array(kept)
    assert arr.dtype == np.int32 and arr.shape == (3, 2)
    assert (arr[:, 0] < arr[:, 1]).all() and len(set(arr.ravel().tolist())) == arr.size
    assert pair_scores(arr, arr)[2] == 1.0
    mat = data.pair_matrix(data.Example("x", seq, arr))
    assert mat.sum() == 6 and (mat.sum(axis=1) <= 1).all()


# ---------------------------------------------------------------------------------------------- output


def test_output_round_trip(tmp_path):
    seq = "GGGAAACCC"
    meta = {"pdb_id": "1ABC", "quality": "primary", "post_rinalmo": True}
    ex = data.Example("1ABC_1_A", seq, pdb.pairs_array([(0, 8), (1, 7)]), meta)
    pdb.write_outputs(tmp_path, [ex], {"1ABC_1_A": ["1ABC_1", "2DEF_1"]}, {"counts": {}})
    row = json.loads((tmp_path / "test.jsonl").read_text())
    assert list(row)[:3] == ["id", "seq", "pairs"] and row["pairs"] == [[0, 8], [1, 7]]
    back = pdb.load_set(tmp_path / "test.jsonl")[0]
    assert back.seq == seq and back.meta == meta and back.pairs.tolist() == [[0, 8], [1, 7]]
    # rnaft.data.load_split reads the same file (under a split name) and ignores the meta key
    (tmp_path / "test_id.jsonl").write_text((tmp_path / "test.jsonl").read_text())
    loaded = data.load_split("test_id", tmp_path)[0]
    assert loaded.id == "1ABC_1_A" and loaded.meta is None and loaded.pairs.tolist() == [[0, 8], [1, 7]]
    assert (tmp_path / "meta.csv").read_text().splitlines()[0] == "id,pdb_id,quality,post_rinalmo"
    assert (tmp_path / "sequences.fasta").read_text() == ">1ABC_1_A\nGGGAAACCC\n"


def test_exact_match_index(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "train.jsonl").write_text(json.dumps({"id": "x", "seq": "ACGU", "pairs": []}) + "\n")
    (tmp_path / "b" / "val.jsonl").write_text(json.dumps({"id": "y", "seq": "ACGU", "pairs": []}) + "\n")
    index = pdb.exact_match_index({"bprna": tmp_path / "b"})
    assert index == {"ACGU": ["bprna:train", "bprna:val"]}


def test_fix_chem_comp_types():
    gemmi = pytest.importorskip("gemmi")
    text = ("data_X\nloop_\n_chem_comp.id\n_chem_comp.type\nA 'rna linking'\nHSX 'd-saccharide, alpha linking'\n"
            "DT 'dna linking'\n")
    doc = gemmi.cif.read_string(text)
    assert pdb.fix_chem_comp_types(doc) == 2
    types = [gemmi.cif.as_string(v) for v in doc.sole_block().find_values("_chem_comp.type")]
    assert types == ["RNA linking", "d-saccharide, alpha linking", "DNA linking"]


def test_prior_release_index():
    def raw(code, date, kind="RNA"):
        return {"entity_poly": {"pdbx_seq_one_letter_code": code, "rcsb_entity_polymer_type": kind},
                "chem_comp_monomers": [{"chem_comp": {"id": "PSU", "mon_nstd_parent_comp_id": ["U"]}}],
                "entry": {"rcsb_accession_info": {"initial_release_date": date + "T00:00:00Z"}}}

    index = pdb.prior_release_index([raw("GG(PSU)CC", "2020-05-01"), raw("GGUCC", "2018-01-03"),
                                     raw("AAAA", "2021-01-01", "DNA")])
    assert index == {"GGUCC": "2018-01-03"}  # modified base mapped like the set; earliest date; RNA only
