"""Tests for rnaft.divergence (the pre-registered diverged-run rule) and its use in rnaft.report."""

import json

import pytest

from rnaft import divergence, report
from tests.test_report import fake_run


def with_curve(run, curve, stage_boundary=None):
    """The run with its val curve replaced (and results.val.f1 set to the kept stage's best)."""
    run = json.loads(json.dumps(run))
    run["curves"] = [{"epoch": k + 1, "val_f1": v} for k, v in enumerate(curve)]
    kept = curve[stage_boundary or 0:]
    run["results"]["val"]["f1"] = max(kept)
    if stage_boundary is not None:
        run["stage_boundary"] = stage_boundary
    return run


def flags_of(runs):
    return {(r["arm"], r["lr"], r["seed"]): (r["c1_never_learned"], r["c2_late_collapse"])
            for r in divergence.flag_rows(runs)}


def test_rule_c1_and_c2():
    runs = [
        with_curve(fake_run("ernierna", "random_init", 1e-5, 0, 0, 0.5, 0.4), [0.3, 0.5, 0.58, 0.59]),
        with_curve(fake_run("ernierna", "random_init", 3e-5, 0, 0, 0.5, 0.4), [0.3, 0.55, 0.61, 0.60]),
        with_curve(fake_run("ernierna", "random_init", 3e-5, 1, 0, 0.5, 0.4), [0.3, 0.55, 0.60, 0.60]),
        # C2: best 0.48 at epoch 3, last epoch 0.05 (the pilot's ERNIE-RNA random_init 1e-4)
        with_curve(fake_run("ernierna", "random_init", 1e-4, 0, 0, 0.5, 0.56), [0.1, 0.4, 0.48, 0.03, 0.05]),
        # C1: never learned, 0.06 < 0.5 x median(0.59, 0.61, 0.60, 0.48) = 0.2975
        with_curve(fake_run("ernierna", "random_init", 1e-3, 0, 0, 0.06, 0.05), [0.0, 0.03, 0.06, 0.05]),
        # a drop of exactly 0.10 is not "more than 0.10"
        with_curve(fake_run("ernierna", "lora", 1e-4, 0, 0, 0.5, 0.4), [0.5, 0.70, 0.60]),
        # lp_ft: the stage-1 dip is ignored, stage 2 (after the boundary) is judged
        with_curve(fake_run("ernierna", "lp_ft", 1e-5, 0, 0, 0.5, 0.4), [0.6, 0.2, 0.65, 0.70, 0.69],
                   stage_boundary=2),
        fake_run("none", "vienna", 0.0, 0, 0.49, 0.49, 0.6),  # not trained: never judged
    ]
    flags = flags_of(runs)
    assert flags[("random_init", 1e-4, 0)] == (False, True)
    assert flags[("random_init", 1e-3, 0)] == (True, False)
    assert flags[("random_init", 1e-5, 0)] == (False, False) and flags[("random_init", 3e-5, 1)] == (False, False)
    assert flags[("lora", 1e-4, 0)] == (False, False)  # alone in its cell: C1 cannot apply; drop 0.10 is not > 0.10
    assert flags[("lp_ft", 1e-5, 0)] == (False, False)
    assert ("vienna", 0.0, 0) not in flags
    assert divergence.flagged_keys(runs) == {("ernierna", "random_init", 1e-4, 0, None),
                                             ("ernierna", "random_init", 1e-3, 0, None)}
    row = next(r for r in divergence.flag_rows(runs) if r["lr"] == 1e-3)
    assert row["cell_median_val_f1_others"] == pytest.approx((0.59 + 0.60) / 2)


def test_apply_rule_selection_and_seed_means():
    runs = [
        # val-best seed-0 LR (0.75) collapsed late: flagged, so the report must select 1e-5
        with_curve(fake_run("ernierna", "full", 3e-5, 0, 0, 0.7, 0.3), [0.5, 0.75, 0.6]),
        with_curve(fake_run("ernierna", "full", 1e-5, 0, 0, 0.7, 0.5), [0.5, 0.70, 0.70]),
        with_curve(fake_run("ernierna", "full", 1e-5, 1, 0, 0.7, 0.5), [0.5, 0.71, 0.70]),
        with_curve(fake_run("ernierna", "full", 1e-5, 2, 0, 0.7, 0.9), [0.5, 0.72, 0.50]),  # flagged seed
        # a cell whose every seed-0 run is flagged is kept whole
        with_curve(fake_run("ernierna", "lora", 1e-4, 0, 0, 0.5, 0.4), [0.5, 0.6, 0.1]),
        with_curve(fake_run("ernierna", "lora", 3e-4, 0, 0, 0.5, 0.4), [0.5, 0.7, 0.2]),
    ]
    flagged = divergence.flagged_keys(runs)
    grouped = report.group_runs(runs)
    assert report.chosen_seeds(grouped[("ernierna", "full")])[0] == 3e-5  # without the rule
    ruled = divergence.apply_rule(grouped, flagged)
    lr, kept = report.chosen_seeds(ruled[("ernierna", "full")])
    assert lr == 1e-5 and [r["config"]["seed"] for r in kept] == [0, 1]
    assert divergence.cell_all_flagged(grouped[("ernierna", "lora")], flagged)
    assert ruled[("ernierna", "lora")] is grouped[("ernierna", "lora")]
    assert report.chosen_seeds(ruled[("ernierna", "lora")])[0] == 3e-4


def test_report_applies_the_rule_only_with_extended(tmp_path):
    """bpRNA: the plain report keeps the pilot's selection; --extended applies the rule to every output."""
    runs = [
        with_curve(fake_run("ernierna", "full", 3e-5, 0, 0, 0.7, 0.3), [0.5, 0.75, 0.6]),
        with_curve(fake_run("ernierna", "full", 1e-5, 0, 0, 0.6, 0.5), [0.5, 0.70, 0.70]),
        with_curve(fake_run("ernierna", "frozen_last", 1e-3, 0, 0, 0.6, 0.6), [0.5, 0.60, 0.60]),
    ]
    root = tmp_path / "runs"
    root.mkdir()
    for run in runs:
        c = run["config"]
        (root / f"{c['model']}__{c['arm']}__lr{c['lr']:g}__s{c['seed']}.json").write_text(json.dumps(run))
    plain = {r["arm"]: r for r in report.write_report(root, tmp_path / "plain", n_boot=50)}
    extended = {r["arm"]: r for r in report.write_report(root, tmp_path / "ext", n_boot=50, extended=True)}
    assert plain["full"]["lr"] == 3e-5 and extended["full"]["lr"] == 1e-5
    assert extended["full"]["test_ood_f1_mean"] == pytest.approx(0.5)
