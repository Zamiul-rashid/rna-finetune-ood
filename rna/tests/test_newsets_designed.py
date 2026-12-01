"""Tests for rnaft.newsets.designed: RDAT parsing, mapping scores, the label rule, flanks / barcodes, dedup (offline)."""

import math

import numpy as np
import pytest

from rnaft.data import parse_dot_bracket
from rnaft.newsets import designed as d

RDAT = """RDAT_VERSION\t0.34
NAME\tOpenKnot-test
SEQUENCE\tXXXXXXXX
OFFSET\t0

SEQPOS\tX2\tX3\tX4\tX5

ANNOTATION\tmodifier:2A3

ANNOTATION_DATA:1\tsequence:GGGAAACC\tstructure:((....))\treads:310\tsignal_to_noise:medium:4.800\tEterna:id:13713373\tEterna:design_name:Nano:bracelet 7\tEterna:author:afavor\tEterna:score:target_openknot_score:94.691984
ANNOTATION_DATA:2\tsequence:GGGAAACC\tsignal_to_noise:N/A:0.000\twarning:badQuality
REACTIVITY:1\t0.1\t1.2\tNaN\t0.05
REACTIVITY:2\t0.2\t0.3\t0.4\t0.5
"""


def test_parse_rdat():
    rdat = d.parse_rdat(RDAT.splitlines(keepends=True))
    assert rdat["name"] == "OpenKnot-test"
    assert rdat["seqpos"] == [2, 3, 4, 5]
    assert len(rdat["entries"]) == 2
    a = rdat["entries"][0]["annotations"]
    assert a["sequence"] == "GGGAAACC" and a["structure"] == "((....))"
    assert a["signal_to_noise"] == "4.800"
    assert a["Eterna:design_name"] == "Nano:bracelet 7"  # colons inside the value survive
    assert float(a["Eterna:score:target_openknot_score"]) == pytest.approx(94.691984)
    r = rdat["entries"][0]["reactivity"]
    assert r.shape == (4,) and np.isnan(r[2])
    assert rdat["entries"][1]["annotations"]["warning"] == "badQuality"
    assert d.parse_rdat(RDAT.splitlines(), reactivity=False)["entries"][0]["reactivity"] is None


def test_mapping_scores_classic_and_lee():
    #            0    1    2    3    4    5
    structure = "((..))"
    pairs = parse_dot_bracket(structure)
    react = np.array([0.1, 0.6, 0.2, 0.1, 0.4, np.nan])
    s = d.mapping_scores(react, pairs, 0, 6)
    # probed 0-4; mismatches: 1 (paired, 0.6 > 0.5), 3 (unpaired, 0.1 < 0.125) -> 3/5 good
    assert s["probed"] == 5 and s["probed_frac"] == pytest.approx(5 / 6)
    assert s["ecs"] == pytest.approx(60.0)
    # Lee 2014: paired < 0.5 good (0: yes, 1: no, 4: yes), unpaired > 0.25 good (2: no, 3: no) -> 2/5
    assert s["ecs_lee2014"] == pytest.approx(40.0)
    assert math.isnan(s["cpq"]) and math.isnan(s["openknot"])  # no crossed pairs
    # restricting the region drops residues
    assert d.mapping_scores(react, pairs, 2, 4)["ecs"] == pytest.approx(50.0)


def test_crossed_pair_quality():
    structure = "((..[[..))..]]"
    pairs = parse_dot_bracket(structure)
    crossed = d.crossed_residues(pairs, len(structure))
    assert crossed.sum() == 8  # every paired residue is in a crossing pair
    react = np.full(len(structure), 0.05)
    react[0] = 0.3  # one crossed residue above 0.25
    s = d.mapping_scores(react, pairs, 0, len(structure))
    assert s["cpq"] == pytest.approx(100 * 7 / 8)
    assert s["openknot"] == pytest.approx((s["ecs"] + s["cpq"]) / 2)


def test_normalization_scale():
    profiles = [np.arange(1, 11, dtype=float), np.array([np.nan, 5.0])]
    assert d.normalization_scale(profiles, 50) == pytest.approx(5.0)


def ok_info(**kw):
    info = {"method": "Eterna", "seqid": 0.4, "SN_filter": 1, "n_pairs_design": 10, "design_len": 100,
            "openknot_score": 93.0, "cryoem_pdb": None}
    info.update(kw)
    return info


def test_openknot_rule():
    assert d.openknot_rule(ok_info()) == []
    assert d.openknot_rule(ok_info(method="Starting sequence", seqid=1.0)) == ["starting_sequence", "seqid_ge_0.8"]
    assert d.openknot_rule(ok_info(seqid=0.8)) == ["seqid_ge_0.8"]  # strict
    assert d.openknot_rule(ok_info(seqid=float("nan"))) == ["seqid_ge_0.8"]
    assert d.openknot_rule(ok_info(SN_filter=0)) == ["sn_filter"]
    assert d.openknot_rule(ok_info(bad_structure=True, n_pairs_design=0)) == ["bad_structure", "no_pairs"]
    assert d.openknot_rule(ok_info(openknot_score=90.0)) == ["openknot_score_le_90"]  # strict
    info = ok_info(openknot_score=85.0, cryoem_pdb="10ZT")
    assert d.openknot_rule(info) == [] and info["strong_by"] == "cryo-EM"
    # cryo-EM does not rescue a starting sequence or a near-copy of it
    assert d.openknot_rule(ok_info(openknot_score=85.0, cryoem_pdb="10ZT", seqid=0.9)) == ["seqid_ge_0.8"]


def eb_info(**kw):
    info = {"natural_name": False, "signal_to_noise": 3.0, "pairs_cross_region": False, "n_pairs_design": 8,
            "design_len": 80, "probed_frac": 0.9, "ecs": 95.0}
    info.update(kw)
    return info


def test_eternabench_rule():
    assert d.eternabench_rule(eb_info()) == []
    assert d.eternabench_rule(eb_info(ecs=90.0)) == ["ecs_le_90"]
    assert d.eternabench_rule(eb_info(ecs=float("nan"))) == ["ecs_le_90"]
    assert d.eternabench_rule(eb_info(signal_to_noise=1.0)) == ["sn"]
    assert d.eternabench_rule(eb_info(probed_frac=0.4)) == ["probed_lt_0.5"]
    assert d.eternabench_rule(eb_info(n_pairs_design=0)) == ["no_pairs"]
    assert d.eternabench_rule(eb_info(design_len=19)) == ["length"]
    assert d.eternabench_rule(eb_info(natural_name=True, pairs_cross_region=True)) == [
        "natural_name", "pairs_cross_region"]


@pytest.mark.parametrize("name, natural", [
    ("RF01310;sR7;BA000002.3/509234-509293;SCRAMBLED", True),
    ("16ssc;E.coli:576-639", True),
    ("CP001504.2_1883695-1883616", True),
    ("ncRNA_3082631_1", True),
    ("Tetraloops again 3", False),
    ("Var103", False),
    ("NUPACK design 8", False),
    ("jandersonlee 70.1", False),
])
def test_natural_name(name, natural):
    assert bool(d.NATURAL_NAME.search(name)) is natural


def test_barcode_from_pairs():
    seq = "GGAAA" + "GGGGAAAACCCC" + "A" + "GUCAGUUCGCUGAC" + "A" + d.TAIL3
    struct = "....." + "((((....))))" + "." + "((((((..))))))" + "." + "." * 20
    pairs = parse_dot_bracket(struct)
    bc = d.barcode_from_pairs(pairs, len(seq))
    assert bc == (18, 32)
    assert struct[bc[0]:bc[1]] == "((((((..))))))"
    # a target whose last helix is far from the tail has no barcode
    far = "((((....))))" + "." * 30 + "." * 20
    assert d.barcode_from_pairs(parse_dot_bracket(far), len(far)) is None


def test_barcode_by_complementarity():
    hairpin = "GACUGCA" + "UUCG" + "UGCAGUC"
    seq = "AAAAAAAAAA" + hairpin + "A" + d.TAIL3
    end = len(seq) - len(d.TAIL3) - 1
    assert d.barcode_by_complementarity(seq, end) == (10, 7)
    assert d.barcode_by_complementarity(seq, end, floor=11) is None


def test_openknot_construct_flanks():
    design, dstruct = "GGGGAAAACCCC", "((((....))))"
    pad = "AAAAA"
    hairpin = "GACUGCA" + "UUCG" + "UGCAGUC"
    seq = d.OK_FLANK5 + pad + design + pad + hairpin + "A" + d.TAIL3
    s0 = len(d.OK_FLANK5) + len(pad)
    pairs, seg = d.openknot_construct_pairs(seq, s0, s0 + len(design), parse_dot_bracket(dstruct))
    assert seg["flank5"] == (0, 26)
    bstart = s0 + len(design) + len(pad)
    assert seg["barcode"] == (bstart, bstart + len(hairpin))
    assert seg["tail"] == (len(seq) - 21, len(seq))
    expected = (d.OK_FLANK5_STRUCTURE + "." * len(pad) + dstruct + "." * len(pad) + "(((((((....)))))))"
                + "." * 21)
    assert d.structure_of(pairs, len(seq)) == expected
    c = d.Candidate("x", "openknot", seq, pairs, s0, s0 + len(design))
    assert c.design == design
    assert c.design_pairs.tolist() == parse_dot_bracket(dstruct).tolist()


def test_structure_of_roundtrip_pseudoknot():
    s = "((..[[..))..]].{{..}}"
    assert d.structure_of(parse_dot_bracket(s), len(s)) == "((..[[..))..]].((..))"  # nested part joins layer 1
    p = parse_dot_bracket(s)
    assert parse_dot_bracket(d.structure_of(p, len(s))).tolist() == p.tolist()


def cand(cid, seq, struct, tier, score, sn=5.0, source="openknot", cryo=None):
    c = d.Candidate(cid, source, seq, parse_dot_bracket(struct), 0, len(seq),
                    {"openknot_score": score, "ecs": score, "signal_to_noise": sn, "cryoem_pdb": cryo})
    c.tier = tier
    return c


def test_dedup_keeps_best_supported():
    a = cand("a", "GGGAAACCC", "(((...)))", "secondary", 99.0, source="eternabench_cm")
    b = cand("b", "GGGAAACCC", "(((...)))", "strong", 91.0)
    c = cand("c", "GGGAAACCC", "((.....))", "strong", 95.0)
    e = cand("e", "AAAAAAAAA", ".........", "strong", 92.0)
    kept, stats = d.dedup([a, b, c, e])
    assert [k.id for k in kept] == ["c", "e"]  # strong beats secondary; higher score wins within a tier
    assert kept[0].info["dup_count"] == 2
    assert kept[0].info["dup_target_conflicts"] == 2  # both others differ from c's target
    assert stats == {"duplicates_removed": 2, "duplicates_with_other_target": 2}
    # cryo-EM support outranks a higher score
    x = cand("x", "GGGAAACCC", "(((...)))", "strong", 99.0)
    y = cand("y", "GGGAAACCC", "(((...)))", "strong", 91.0, cryo="10ZT")
    assert d.dedup([x, y])[0][0].id == "y"


def test_contains_split():
    five, three = "ACGUACGUACGGAUCCAGUA", "GGCCAAUUGGCAUGCAUGCC"  # 20 nt each
    target = "GGG" + five + "UUUUUUUUUUUU" + three + "CCC"
    assert d.contains_split(five, target)
    assert d.contains_split(five + three, target)  # split around a scaffold insertion
    assert d.contains_split(five + "AAA" + three, target)  # a 3-nt loop replaced by the insertion
    assert not d.contains_split(five + "AAAAA" + three, target)  # more than max_gap replaced
    assert not d.contains_split(three + five, target)  # wrong order
    assert not d.contains_split(five[:15] + three, target)  # 5' piece too short


def test_target_origins():
    targets = {"r12": [{"ID": "W01", "Source": "6XRZ SARS-CoV-2 FSE", "Starting sequence": "GGAA"},
                       {"ID": "W05", "Source": "2AE KL", "Starting sequence": "CCAA"},
                       {"ID": "W12", "Source": "Eterna S. aureus", "Starting sequence": "UUAA"}],
               "r3": [{"Title": "pfl switch", "Source": "4ZNP", "Sequence": "ACGU"},
                      {"Title": "UC2414", "Source": "ucad", "Sequence": "AGGU"},
                      {"Title": "SCARNA2", "Source": "URS00008E39F0_9606", "Sequence": "CCCU"}]}
    starts = {"W01": "GGAA", "W05": "CCAA", "W12": "UUAA", "P03": "ACGU", "P13": "AGGU", "Q10": "CCCU",
              "P99": "GGGGGGG"}
    o = d.target_origins(targets, starts)
    assert o["W01"]["origin"] == "natural"
    assert o["W05"]["origin"] == "synthetic"
    assert o["W12"]["origin"] == "natural"
    assert o["P03"]["origin"] == "natural" and o["P13"]["origin"] == "synthetic"
    assert o["Q10"]["origin"] == "natural"
    assert o["P99"]["origin"] == "unknown"


def test_wrong_target_check():
    # two designs of the same length with different targets; each profile matches its own target perfectly
    s1, s2 = "((((....))))", "....((..)).."
    cands = []
    for k, st in enumerate([s1, s2] * 5):
        pairs = parse_dot_bracket(st)
        prof = np.where(d.pair_table(pairs, len(st)) >= 0, 0.0, 1.0)
        c = d.Candidate(f"c{k}", "eternabench_cm", "G" * len(st), pairs, 0, len(st), profile=prof)
        c.info["ecs"] = d.mapping_scores(prof, pairs, 0, len(st))["ecs"]
        cands.append(c)
    res = d.wrong_target_check(cands, "ecs", "ecs", "ecs_le_90", lambda c: c.design_pairs.tobytes(), 90.0)
    assert res["n"] == 10
    assert res["pass_true_target"] == 1.0 and res["pass_wrong_target"] == 0.0
