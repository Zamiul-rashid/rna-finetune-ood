"""Tests for rnaft.analysis (per-LR table, OOD-oracle sensitivity, threshold-free table, accuracy on the line) and
for the equivalence (TOST) columns of rnaft.report."""

import csv
import json

import numpy as np
import pytest
from scipy.stats import norm

from rnaft import analysis, report
from rnaft.divergence import flagged_keys
from tests.test_diagnostics import examples, write_run
from tests.test_report import chanrg_dir, fake_run, write_chanrg_data  # noqa: F401  (fixture)
from tests.test_divergence import with_curve


def write_runs(root, runs):
    root.mkdir(parents=True, exist_ok=True)
    for run in runs:
        c = run["config"]
        (root / f"{c['model']}__{c['arm']}__lr{c['lr']:g}__s{c['seed']}.json").write_text(json.dumps(run))
    return root


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def sweep_runs():
    """ERNIE-RNA full screened at 3 LRs (1e-4 val-best; 1e-5 best OOD; 3e-5 diverged but best OOD of all), seeds 1-2
    at 1e-4; frozen_last at one LR; vienna."""
    return [
        fake_run("ernierna", "full", 1e-4, 0, 0.75, 0.75, 0.30),
        fake_run("ernierna", "full", 1e-4, 1, 0.75, 0.74, 0.32),
        fake_run("ernierna", "full", 1e-4, 2, 0.75, 0.76, 0.34),
        fake_run("ernierna", "full", 1e-5, 0, 0.70, 0.70, 0.50),
        with_curve(fake_run("ernierna", "full", 3e-5, 0, 0, 0.6, 0.90), [0.5, 0.72, 0.40]),
        fake_run("ernierna", "frozen_last", 1e-3, 0, 0.60, 0.60, 0.55),
        fake_run("none", "vienna", 0.0, 0, 0.49, 0.49, 0.60),
    ]


def test_lr_sweep_and_oracle():
    runs = sweep_runs()
    flagged = flagged_keys(runs)
    grouped = report.group_runs(runs)
    selected = analysis.selected_lrs(analysis.apply_rule(grouped, flagged))
    assert selected[("ernierna", "full")] == 1e-4
    sweep = {(r["arm"], r["lr"]): r for r in analysis.lr_sweep_rows(grouped, flagged, selected, ("test_ood",))}
    assert ("vienna", 0.0) not in sweep and len(sweep) == 4
    best = sweep[("full", 1e-4)]
    assert best["val_selected"] and best["grid_position"] == "high edge" and best["selected_lr_at_grid_edge"]
    assert best["n_runs"] == 3 and best["ood_f1_mean_unflagged"] == pytest.approx(0.32)
    assert best["seed0_test_ood_f1"] == pytest.approx(0.30) and best["seed0_ood_retention"] == pytest.approx(0.4)
    assert sweep[("full", 3e-5)]["seed0_flagged"] and sweep[("full", 3e-5)]["n_flagged"] == 1
    assert "ood_f1_mean_unflagged" not in sweep[("full", 3e-5)]
    assert sweep[("frozen_last", 1e-3)]["grid_position"] == "inside"
    oracle = {r["arm"]: r for r in analysis.oracle_rows(grouped, flagged, selected, ("test_ood",))}
    full = oracle["full"]
    assert full["analysis"] == analysis.ORACLE_LABEL and "USES TEST DATA" in full["analysis"]
    assert full["oracle_lr"] == 1e-5 and not full["same_lr"]  # 3e-5 has the best OOD but is diverged
    assert full["ood_f1_oracle_minus_selected"] == pytest.approx(0.20)
    assert full["test_id_f1_oracle_minus_selected"] == pytest.approx(-0.05)
    assert (full["rank_ood_val_selected"], full["rank_ood_oracle"]) == (2, 2)
    assert (oracle["frozen_last"]["rank_ood_val_selected"], oracle["frozen_last"]["rank_ood_oracle"]) == (1, 1)
    md = analysis.oracle_markdown(list(oracle.values()), ("test_ood",))
    assert "SENSITIVITY ANALYSIS THAT USES TEST DATA" in md and "| ernierna | full | 0.0001 | 0.300 | 1e-05 |" in md


def line_runs(offset_full=-0.3):
    """One model whose line arms lie exactly on probit(ood) = 0.1 + 0.5 probit(id); full lies `offset_full` probit
    units below the line; random_init has a diverged run that must not count."""
    runs = []
    line = lambda x: norm.cdf(0.1 + 0.5 * norm.ppf(x))  # noqa: E731
    for k, (arm, x) in enumerate([("frozen_last", 0.55), ("frozen_last", 0.6), ("frozen_mix", 0.62),
                                  ("lora", 0.7), ("lora", 0.72), ("lp_ft", 0.74)]):
        runs.append(fake_run("ernierna", arm, 1e-3 * (k + 1), 0, 0.6, x, float(line(x))))
    for k, x in enumerate([0.75, 0.78, 0.8]):
        y = float(norm.cdf(0.1 + 0.5 * norm.ppf(x) + offset_full))
        runs.append(fake_run("ernierna", "full", 1e-5 * (k + 1), 0, 0.7, x, y))
    runs.append(fake_run("ernierna", "random_init", 1e-5, 0, 0.6, 0.6, 0.3))
    runs.append(fake_run("ernierna", "random_init", 3e-5, 0, 0.6, 0.61, 0.31))
    runs.append(with_curve(fake_run("ernierna", "random_init", 1e-3, 0, 0, 0.02, 0.9), [0.1, 0.02]))
    runs.append(fake_run("none", "onehot", 1e-3, 0, 0.5, 0.5, 0.5))
    runs.append(fake_run("none", "vienna", 0.0, 0, 0.49, 0.49, 0.6))
    return runs


def test_accuracy_on_the_line_recovers_a_known_offset():
    runs = line_runs()
    flagged = flagged_keys(runs)
    assert ("ernierna", "random_init", 1e-3, 0, None) in flagged
    residuals, fits, panels = analysis.accuracy_on_line(runs, flagged, ("test_ood",), n_boot=300)
    [fit] = fits
    assert fit["intercept_probit"] == pytest.approx(0.1) and fit["slope_probit"] == pytest.approx(0.5)
    assert fit["n_line_runs"] == 6 and fit["line_arms"] == "frozen_last frozen_mix lora lp_ft"
    rows = {r["arm"]: r for r in residuals}
    assert rows["full"]["role"] == "tested against the line"
    assert rows["full"]["mean_residual_probit"] == pytest.approx(-0.3)
    # every resample of exact points refits the same line: the interval collapses onto the point
    full = rows["full"]
    assert full["ci_low_probit"] == pytest.approx(-0.3) and full["ci_high_probit"] == pytest.approx(-0.3)
    assert rows["full"]["mean_residual_f1"] < 0
    assert rows["lora"]["role"] == "line-defining"
    assert rows["lora"]["mean_residual_probit"] == pytest.approx(0, abs=1e-9)
    assert rows["random_init"]["n_runs"] == 2 and rows["random_init"]["n_flagged_excluded"] == 1
    assert "onehot" not in rows and "vienna" not in rows
    assert fit["vienna_residual_probit"] == pytest.approx(norm.ppf(0.6) - 0.1 - 0.5 * norm.ppf(0.49))
    assert set(panels["panels"]) == {"ernierna"}


def test_write_analysis_files(tmp_path):
    runs = line_runs()
    root = write_runs(tmp_path / "runs", runs)
    out = tmp_path / "report"
    report.write_report(root, out, n_boot=50, analysis=True, data_root=tmp_path / "no_data")
    assert {p.name for p in out.iterdir()} >= {"table.csv", "bootstrap_two_level.csv", "primary_contrasts.csv",
                                               "extended"}
    names = {p.name for p in (out / "extended").iterdir()}
    assert names == {"diverged_runs.csv", "lr_sweep.csv", "ood_oracle_sensitivity.csv", "ood_oracle_sensitivity.md",
                     "ood_vs_lr.png", "accuracy_on_the_line.csv", "accuracy_on_the_line_fit.csv",
                     "accuracy_on_the_line.png", "index.md"}  # no sidecars: no threshold-free table
    flags = [r for r in read(out / "extended" / "diverged_runs.csv") if r["flagged"] == "True"]
    assert [(r["arm"], r["lr"]) for r in flags] == [("random_init", "0.001")]
    assert "not eligible for LR selection" in flags[0]["consequence"]
    assert "Diverged-run rule (pre-registered)" in (out / "extended" / "index.md").read_text()


def test_threshold_free_rows_from_sidecars(tmp_path):
    """Sidecar candidates equal to the reference pairs: candidate-set AP 1 and recall ceiling 1; the per-run row
    carries F1 next to it; a full-map JSON in the sibling auprc/ directory is merged in."""
    data, runs_dir = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    runs_dir.mkdir()
    from rnaft.data import write_split

    splits = {split: examples(split, 4) for split in ("val", "test_id", "test_ood")}
    for split, exs in splits.items():
        write_split(exs, data / f"{split}.jsonl")
    write_run(runs_dir, "ernierna", "full", 0, splits)
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*.json"))]
    (tmp_path / "auprc").mkdir()
    (tmp_path / "auprc" / "ernierna__full__lr0.0001__s0.auprc.json").write_text(json.dumps({"splits": {
        split: {"auprc_fullmap": 0.5, "auprc_fullmap_seqmean": None, "f1_check": {"exact": True}}
        for split in splits}}))
    selected = {("ernierna", "full"): 1e-4}
    [row] = analysis.threshold_free_rows(runs, runs_dir, data, set(), selected, ("test_ood",))
    assert row["test_ood_cand_ap_partial"] == pytest.approx(1.0)
    assert row["test_ood_cand_recall_ceiling"] == pytest.approx(1.0)
    assert row["test_ood_f1"] == pytest.approx(0.75) and row["at_selected_lr"]
    assert row["val_auprc_fullmap"] == 0.5 and np.isnan(row["val_auprc_fullmap_seqmean"])
    assert row["fullmap_f1_check_exact"]
    [cell] = analysis.threshold_free_cell_rows([row])
    assert cell["n_runs"] == 1 and cell["test_ood_cand_ap_partial"] == pytest.approx(1.0)


# ---- equivalence (TOST) in rnaft.report ----------------------------------------------------------------------

def test_equivalence_from_resamples():
    rng = np.random.default_rng(0)
    inside = report.equivalence(rng.normal(0.002, 0.003, 5000), 0.01)
    assert inside["equivalent"] and -0.01 <= inside["ci90_low"] < inside["ci90_high"] <= 0.01
    assert inside["p_tost"] < 0.05
    outside = report.equivalence(rng.normal(0.02, 0.003, 5000), 0.01)
    assert not outside["equivalent"] and outside["p_tost"] > 0.5
    wide = report.equivalence(rng.normal(0.0, 0.02, 5000), 0.01)  # centred on 0 but too uncertain
    assert not wide["equivalent"]
    stats = report.summarize_diff(0.0, np.full(10, np.nan), margin=0.01)
    assert np.isnan(stats["ci90_low"]) and stats["equivalent"] is False
    assert "ci90_low" not in report.summarize_diff(0.0, np.zeros(10))  # without a margin: the old keys only


def test_primary_contrasts_carry_equivalence(chanrg_dir, tmp_path):  # noqa: F811
    out = tmp_path / "report"
    report.write_report(chanrg_dir, out, n_boot=200, train_subsample=30000,
                        data_root=write_chanrg_data(tmp_path / "data"))
    [primary] = read(out / "primary_contrasts.csv")
    assert primary["equivalence_margin"] == "0.01" and primary["equivalent"] == "False"
    assert float(primary["ci90_low"]) > 0.01  # frozen_last is 0.09 above full: clearly not equivalent
    assert "not shown" in primary["equivalence_verdict"]
    two = {r["metric"]: r for r in read(out / "bootstrap_two_level.csv")}
    assert two["ood_mean_f1"]["ci90_low_family"] != "" and two["ood_mean_retention"]["ci90_low"] == ""


def test_equivalent_arm_is_reported_equivalent(tmp_path):
    """bpRNA: an arm within 0.002 of full on every sequence, seeds that agree: equivalence shown."""
    rng = np.random.default_rng(1)
    pattern = rng.uniform(0.2, 0.8, 300)
    runs = []
    for arm, shift in (("full", 0.0), ("frozen_last", 0.002)):
        for seed in range(3):
            run = fake_run("ernierna", arm, 1e-4 if arm == "full" else 1e-3, seed, 0.6, 0.7, 0.5, n=300)
            run["results"]["test_ood"]["per_seq_f1"] = (pattern + shift).tolist()
            run["results"]["test_ood"]["f1"] = float(np.mean(pattern + shift))
            runs.append(run)
    out = tmp_path / "report"
    report.write_report(write_runs(tmp_path / "runs", runs), out, n_boot=500, extended=True)
    [primary] = read(out / "primary_contrasts.csv")
    assert primary["equivalent"] == "True" and "keeps / matches may be claimed" in primary["equivalence_verdict"]
