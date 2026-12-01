"""Tests for rnaft.report: LR choice, mean +- sd, retention, paired bootstrap and the written files."""

import csv
import json

import numpy as np
import pytest

from rnaft import report


def fake_run(model, arm, lr, seed, val, test_id, test_ood, n=40, offset=0.0):
    """Run file with constant per-sequence F1 equal to the split means (plus an optional offset)."""
    results = {}
    for split, f1 in (("val", val), ("test_id", test_id), ("test_ood", test_ood)):
        per_seq = np.full(n, f1)
        results[split] = {"n": n, "f1": f1, "f1_shift": f1 + offset, "ids": [f"{split}{k}" for k in range(n)],
                          "per_seq_f1": per_seq.tolist(), "per_seq_f1_shift": per_seq.tolist()}
    trained = arm != "vienna"
    return {"config": {"model": model, "arm": arm, "lr": lr, "seed": seed}, "results": results,
            "curves": [{"epoch": e, "val_f1": val * e / 3} for e in (1, 2, 3)] if trained else [],
            "best_epoch": 3 if trained else None, "epochs_run": 3 if trained else 0,
            "threshold": 0.5 if trained else None}


@pytest.fixture
def runs_dir(tmp_path):
    runs = [
        # full: screen picks 3e-5 (val 0.6); seeds 1, 2 at 3e-5
        fake_run("ernierna", "full", 1e-5, 0, 0.5, 0.5, 0.3),
        fake_run("ernierna", "full", 3e-5, 0, 0.6, 0.60, 0.40),
        fake_run("ernierna", "full", 3e-5, 1, 0.6, 0.62, 0.42),
        fake_run("ernierna", "full", 3e-5, 2, 0.6, 0.64, 0.44),
        fake_run("ernierna", "full", 1e-4, 0, 0.55, 0.7, 0.7),
        # frozen_last: one LR, one seed
        fake_run("ernierna", "frozen_last", 1e-3, 0, 0.55, 0.50, 0.50),
        fake_run("none", "onehot", 1e-3, 0, 0.3, 0.30, 0.20),
        fake_run("none", "vienna", 0.0, 0, 0.49, 0.49, 0.60),
    ]
    root = tmp_path / "runs"
    root.mkdir()
    for run in runs:
        c = run["config"]
        (root / f"{c['model']}__{c['arm']}__lr{c['lr']:g}__s{c['seed']}.json").write_text(json.dumps(run))
    (root / ".tmp.json").write_text("{ partial")  # an interrupted atomic write is ignored
    return root


def test_table_rows_use_val_best_lr_and_seed_stats(runs_dir):
    rows = {(r["model"], r["arm"]): r for r in report.table_rows(report.group_runs(report.load_runs(runs_dir)))}
    assert [k for k in rows] == [("none", "vienna"), ("none", "onehot"), ("ernierna", "frozen_last"),
                                 ("ernierna", "full")]
    full = rows[("ernierna", "full")]
    assert full["lr"] == 3e-5 and full["n_seeds"] == 3
    assert full["test_id_f1_mean"] == pytest.approx(0.62) and full["test_id_f1_sd"] == pytest.approx(0.02)
    assert full["retention_mean"] == pytest.approx(np.mean([0.40 / 0.60, 0.42 / 0.62, 0.44 / 0.64]))
    assert np.isnan(rows[("ernierna", "frozen_last")]["test_ood_f1_sd"])
    assert rows[("none", "vienna")]["epochs_run_mean"] == 0 and np.isnan(rows[("none", "vienna")]["best_epoch_mean"])


def test_paired_bootstrap_known_differences():
    rng = np.random.default_rng(1)
    ref_ood, ref_id = rng.uniform(0, 1, 200), rng.uniform(0.2, 1, 150)
    same = report.paired_bootstrap(ref_ood, ref_ood, ref_id, ref_id, n_boot=600)
    assert same["test_ood_f1"]["estimate"] == 0 and same["test_ood_f1"]["ci_low"] == same["test_ood_f1"]["ci_high"] == 0
    shifted = report.paired_bootstrap(ref_ood + 0.1, ref_ood, ref_id, ref_id, n_boot=600)
    assert shifted["test_ood_f1"]["estimate"] == pytest.approx(0.1)
    assert shifted["test_ood_f1"]["ci_low"] == pytest.approx(0.1) and shifted["test_ood_f1"]["p_two_sided"] == 0
    assert shifted["retention"]["estimate"] == pytest.approx(0.1 / ref_id.mean())
    assert shifted["retention"]["ci_low"] > 0


def test_write_report_files(runs_dir, tmp_path):
    out = tmp_path / "report"
    report.write_report(runs_dir, out, n_boot=200)
    assert {p.name for p in out.iterdir()} == {"table.csv", "table.md", "bootstrap.csv", "learning_curves.png"}
    with (out / "bootstrap.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    by = {(r["arm"], r["metric"]): r for r in rows}
    assert set(by) == {(arm, m) for arm in ("vienna", "onehot", "frozen_last") for m in ("test_ood_f1", "retention")}
    # seed-averaged full test_ood per-sequence F1 is 0.42, frozen_last's is 0.50
    assert float(by[("frozen_last", "test_ood_f1")]["estimate"]) == pytest.approx(0.08)
    assert by[("onehot", "test_ood_f1")]["n_seeds_reference"] == "3"
    table = (out / "table.md").read_text()
    assert "| ernierna | full | 3e-05 | 3 | 0.600 ± 0.000 | 0.620 ± 0.020 |" in table
    assert "| none | vienna | 0 | 1 |" in table and table.count("| - |") == 1  # vienna has no epochs
    assert "| 0.50 (0) |" in table and "| - | n/a |" in table  # threshold column; vienna has none


def test_threshold_edge_runs_counted(runs_dir):
    path = runs_dir / "ernierna__frozen_last__lr0.001__s0.json"
    run = json.loads(path.read_text())
    path.write_text(json.dumps({**run, "threshold": 0.95, "threshold_at_edge": True}))
    rows = {(r["model"], r["arm"]): r for r in report.table_rows(report.group_runs(report.load_runs(runs_dir)))}
    assert rows[("ernierna", "frozen_last")]["threshold_edge_runs"] == 1
    assert rows[("ernierna", "full")]["threshold_edge_runs"] == 0


def test_zero_test_id_f1_gives_nan_retention():
    run = fake_run("ernierna", "lora", 1e-4, 0, 0.1, 0.0, 0.0)
    assert np.isnan(report.retention(run))
    zeros = np.zeros(20)
    stats = report.paired_bootstrap(zeros, zeros + 0.1, zeros, zeros + 0.5, n_boot=50)
    assert np.isnan(stats["retention"]["estimate"]) and np.isnan(stats["retention"]["ci_low"])
    assert stats["test_ood_f1"]["estimate"] == pytest.approx(-0.1)



# ---- several OOD splits (CHANRG) -------------------------------------------------------------------------

GEN = ("test_genA", "test_genC", "test_genF")


def chanrg_run(model, arm, lr, seed, val, test_id, gens, n=30, train_subsample=30000):
    """Run file on CHANRG splits with constant per-sequence F1 (gens: F1 of GenA, GenC, GenF)."""
    results = {}
    for split, f1 in (("val", val), ("test_id", test_id), *zip(GEN, gens)):
        results[split] = {"n": n, "f1": f1, "f1_shift": f1, "ids": [f"{split}{k}" for k in range(n)],
                          "per_seq_f1": [f1] * n, "per_seq_f1_shift": [f1] * n}
    config = {"model": model, "arm": arm, "lr": lr, "seed": seed, "dataset": "chanrg",
              "train_subsample": train_subsample}
    return {"config": config, "results": results, "curves": [{"epoch": 1, "val_f1": val}],
            "best_epoch": 1, "epochs_run": 1, "threshold": 0.3, "threshold_at_edge": False}


def write_chanrg_data(root, n=30, empty=None):
    """Prepared CHANRG-layout files for test_id and the Gen splits: ids `{split}{k}` (as chanrg_run writes),
    family `{split}_F{k % 3}`, one true pair each, except the ids in `empty` (no true pair)."""
    from rnaft.data import Example, write_split

    root.mkdir(parents=True, exist_ok=True)
    empty = set(empty or ())
    for split in ("test_id", *GEN):
        examples = []
        for k in range(n):
            seq_id = f"{split}{k}"
            pairs = np.zeros((0, 2), np.int32) if seq_id in empty else np.array([[0, 9]], np.int32)
            meta = {"family": f"{split}_F{k % 3}", "clan": None, "architecture": None, "super_family": None}
            examples.append(Example(seq_id, "GGGGAAACCC", pairs, meta))
        write_split(examples, root / f"{split}.jsonl")
    return root


@pytest.fixture
def chanrg_dir(tmp_path):
    runs = [
        chanrg_run("rinalmo-mega", "full", 1e-5, 0, 0.70, 0.70, (0.20, 0.10, 0.30)),
        chanrg_run("rinalmo-mega", "full", 1e-5, 1, 0.70, 0.72, (0.22, 0.12, 0.32)),
        chanrg_run("rinalmo-mega", "frozen_last", 1e-3, 0, 0.60, 0.60, (0.30, 0.30, 0.30)),
        chanrg_run("rinalmo-mega", "frozen_last", 1e-3, 1, 0.60, 0.60, (0.30, 0.30, 0.30)),
        # trained on the full train split: excluded from the 30k report
        chanrg_run("rinalmo-mega", "frozen_last", 1e-3, 2, 0.9, 0.9, (0.9, 0.9, 0.9), train_subsample=None),
    ]
    root = tmp_path / "runs"
    root.mkdir()
    for k, run in enumerate(runs):
        (root / f"run{k}.json").write_text(json.dumps(run))
    return root


def test_run_dataset_inference():
    assert report.run_dataset(fake_run("none", "vienna", 0.0, 0, 0.5, 0.5, 0.5)) == "bprna"
    run = chanrg_run("ernierna", "lora", 1e-4, 0, 0.5, 0.5, (0.1, 0.2, 0.3))
    assert report.run_dataset(run) == "chanrg"
    del run["config"]["dataset"]
    assert report.run_dataset(run) == "chanrg"  # from the split names, as for a vienna file
    with pytest.raises(ValueError, match="several datasets"):
        report.ood_splits_of([run, fake_run("ernierna", "full", 1e-5, 0, 0.5, 0.5, 0.5)])


def test_chanrg_table_ood_mean_and_retention(chanrg_dir):
    runs = report.select_subsample(report.load_runs(chanrg_dir), 30000)
    assert len(runs) == 4 and report.ood_splits_of(runs) == GEN
    rows = {r["arm"]: r for r in report.table_rows(report.group_runs(runs), GEN)}
    full = rows["full"]
    assert set(full) == set(report.table_columns(GEN))
    assert full["test_genC_f1_mean"] == pytest.approx(0.11)
    assert full["ood_mean_f1_mean"] == pytest.approx(np.mean([0.2, 0.22]))  # mean of (0.2+0.1+0.3)/3 and next
    assert full["ood_mean_retention_mean"] == pytest.approx(np.mean([0.2 / 0.70, 0.22 / 0.72]))
    assert full["test_genA_retention_mean"] == pytest.approx(np.mean([0.20 / 0.70, 0.22 / 0.72]))
    assert rows["frozen_last"]["n_seeds"] == 2 and rows["frozen_last"]["ood_mean_f1_mean"] == pytest.approx(0.3)


def test_chanrg_report_files(chanrg_dir, tmp_path):
    out = tmp_path / "report"
    data = write_chanrg_data(tmp_path / "data")
    report.write_report(chanrg_dir, out, n_boot=200, train_subsample=30000, data_root=data)
    assert {p.name for p in out.iterdir()} == {"table.csv", "table.md", "bootstrap.csv", "learning_curves.png",
                                               "per_family_test_genA.csv", "per_family_test_genC.csv",
                                               "per_family_test_genF.csv", "bootstrap_two_level.csv",
                                               "primary_contrasts.csv", "pooled_family_tests.csv",
                                               "split_families.csv"}
    with (out / "primary_contrasts.csv").open() as handle:
        [primary] = list(csv.DictReader(handle))  # frozen_last - full of rinalmo-mega (no lp_ft runs here)
    assert primary["arm"] == "frozen_last" and primary["metric"] == "ood_mean_f1"
    assert float(primary["estimate"]) == pytest.approx(0.09) and primary["level"] == "seeds, then families"
    assert float(primary["p_holm"]) == pytest.approx(float(primary["p_two_level"]))  # one contrast: Holm = raw
    assert primary["pooled_family_n"] == "9" and float(primary["pooled_family_macro_diff"]) == pytest.approx(0.09)
    with (out / "bootstrap_two_level.csv").open() as handle:
        two = {r["metric"]: r for r in csv.DictReader(handle)}
    assert two["ood_mean_f1"]["role"] == "primary" and two["test_genF_f1"]["role"] == "descriptive"
    assert two["ood_mean_retention"]["role"] == "exploratory"
    assert float(two["test_genF_f1"]["kish_families_ood"]) == pytest.approx(3.0)
    assert float(two["ood_mean_f1"]["sd_seeds_arm"]) == pytest.approx(0.0)  # frozen_last seeds are identical
    assert float(two["ood_mean_f1"]["sd_seeds_reference"]) == pytest.approx(np.std([0.2, 0.22], ddof=1))
    with (out / "pooled_family_tests.csv").open() as handle:
        [pooled] = list(csv.DictReader(handle))
    # frozen_last 0.30 vs full GenA 0.21, GenC 0.11, GenF 0.31: it wins every GenA and GenC family, no GenF one
    assert pooled["n_families"] == "9" and pooled["n_arm_better"] == "6" and pooled["test_genF_arm_better"] == "0 of 3"
    assert "No ViennaRNA (vienna) run" in (out / "table.md").read_text()
    assert "OOD mean, family-macro" in (out / "table.md").read_text()
    with (out / "bootstrap.csv").open() as handle:
        assert next(csv.reader(handle)) == report.CLUSTER_BOOT_COLUMNS
    with (out / "bootstrap.csv").open() as handle:
        rows = {r["metric"]: r for r in csv.DictReader(handle)}
    assert rows["test_genA_f1"]["n_families_ood"] == "3" and rows["ood_mean_f1"]["n_families_ood"] == "9"
    assert rows["ood_mean_f1"]["n_families_id"] == "3" and rows["ood_mean_f1"]["ci_low_family"] != ""
    assert list(rows) == ["test_genA_f1", "test_genA_retention", "test_genC_f1", "test_genC_retention",
                          "test_genF_f1", "test_genF_retention", "ood_mean_f1", "ood_mean_retention"]
    # seed-averaged full: GenA 0.21, GenC 0.11, GenF 0.31 -> OOD mean 0.21; frozen_last 0.30 everywhere
    assert float(rows["ood_mean_f1"]["estimate"]) == pytest.approx(0.09)
    assert float(rows["test_genC_f1"]["estimate"]) == pytest.approx(0.19)
    assert float(rows["ood_mean_retention"]["estimate"]) == pytest.approx(0.3 / 0.6 - 0.21 / 0.71)
    assert rows["ood_mean_f1"]["n_ood"] == "90" and rows["test_genF_f1"]["n_ood"] == "30"
    table = (out / "table.md").read_text()
    assert ("| genA F1 | genC F1 | genF F1 | OOD mean (rnaft metric) | "
            "OOD mean, author convention: no-reference seqs excluded | OOD mean (rnaft metric) / id |") in table
    assert "no-pair seqs skipped" not in table
    assert "CHANRG-style" not in table and "Neither\ncolumn is comparable with CHANRG" in table
    assert "| rinalmo-mega | frozen_last | 0.001 | 2 |" in table
    with (out / "table.csv").open() as handle:
        assert next(csv.reader(handle)) == report.table_columns(GEN)
    with (out / "per_family_test_genF.csv").open() as handle:
        fam = [r for r in csv.DictReader(handle) if r["arm"] == "full"]
    assert [r["family"] for r in fam] == ["test_genF_F0", "test_genF_F1", "test_genF_F2"]
    assert all(r["n"] == "10" and float(r["f1_mean"]) == pytest.approx(0.31) for r in fam)  # seeds 0.30, 0.32
    with pytest.raises(SystemExit):
        report.write_report(chanrg_dir, tmp_path / "none", n_boot=10, train_subsample=1234, data_root=data)
    with pytest.raises(FileNotFoundError, match="--data-root"):
        report.write_report(chanrg_dir, tmp_path / "nodata", n_boot=10, train_subsample=30000,
                            data_root=tmp_path / "missing")


def test_single_split_bootstrap_is_the_pilots():
    rng = np.random.default_rng(3)
    arm_ood, ref_ood, arm_id, ref_id = (rng.uniform(0, 1, k) for k in (50, 50, 40, 40))
    single = report.paired_bootstrap(arm_ood, ref_ood, arm_id, ref_id, n_boot=300)
    split = report.paired_bootstrap_splits({"test_ood": arm_ood}, {"test_ood": ref_ood}, arm_id, ref_id, n_boot=300)
    assert single == {"test_ood_f1": split["test_ood_f1"], "retention": split["test_ood_retention"]}
    assert report.table_columns() == report.TABLE_COLUMNS


def test_no_ref_excluded_ood_mean_drops_every_sequence_without_reference_pairs(tmp_path):
    """The CHANRG author's convention: a sequence without reference pairs is excluded from the mean whatever was
    predicted (rnaft scores it 1 without predictions, 0 with some); sequences with reference pairs are all kept,
    including those scoring 0."""
    data = write_chanrg_data(tmp_path / "data", n=4, empty={"test_genA0", "test_genA1"})
    info = report.load_split_info(data, ("test_id", *GEN))
    run = chanrg_run("ernierna", "full", 1e-5, 0, 0.5, 0.5, (0.0, 0.4, 0.6), n=4)
    # GenA: seq 0 no reference, no prediction (F1 1, dropped); seq 1 no reference but a prediction (F1 0, dropped);
    # seq 2 F1 0.8; seq 3 has a reference but scores 0 (kept)
    run["results"]["test_genA"]["per_seq_f1"] = [1.0, 0.0, 0.8, 0.0]
    run["results"]["test_genA"]["f1"] = 0.45
    assert report.split_f1_no_ref_excluded(run["results"]["test_genA"], "test_genA", info["test_genA"]) == \
        pytest.approx(0.4)
    assert report.ood_mean(run, GEN) == pytest.approx((0.45 + 0.4 + 0.6) / 3)
    assert report.ood_mean_no_ref_excluded(run, GEN, info) == pytest.approx((0.4 + 0.4 + 0.6) / 3)
    row = report.table_rows(report.group_runs([run]), GEN, info)[0]
    assert row["ood_mean_f1_no_ref_excluded_mean"] == pytest.approx((0.4 + 0.4 + 0.6) / 3)
    assert np.isnan(report.table_rows(report.group_runs([run]), GEN)[0]["ood_mean_f1_no_ref_excluded_mean"])
    assert not any("skip_empty" in c for c in report.table_columns(GEN))
    run["results"]["test_genA"]["ids"][0] = "not_in_the_data"
    with pytest.raises(ValueError, match="not in the prepared split"):
        report.ood_mean_no_ref_excluded(run, GEN, info)


def test_family_cluster_interval_is_wider_when_families_differ():
    """4 families of 50 sequences, each family's arm-minus-reference difference constant within the family
    (+0.4, -0.2, +0.3, -0.3): sequences are not independent, so the family-cluster interval must be far wider
    than the sequence-level one, around the same point estimate."""
    family_diff = [0.4, -0.2, 0.3, -0.3]
    groups = np.repeat(np.arange(4), 50)
    ref = np.full(200, 0.3)
    arm = ref + np.repeat(family_diff, 50)
    ref_id = arm_id = np.full(100, 0.7)
    oods = {"test_genA": arm, "test_genC": arm.copy(), "test_genF": arm.copy()}
    refs = {split: ref.copy() for split in oods}
    seq = report.paired_bootstrap_splits(oods, refs, arm_id, ref_id, n_boot=2000)
    fam = report.paired_cluster_bootstrap_splits(oods, refs, arm_id, ref_id, {split: groups for split in oods},
                                                 np.zeros(100, int), n_boot=2000)
    for metric in ("test_genA_f1", "ood_mean_f1"):
        assert fam[metric]["estimate"] == seq[metric]["estimate"] == pytest.approx(0.05)
        seq_width = seq[metric]["ci_high"] - seq[metric]["ci_low"]
        fam_width = fam[metric]["ci_high"] - fam[metric]["ci_low"]
        assert fam_width > 3 * seq_width, metric
    assert seq["test_genA_f1"]["p_two_sided"] < 0.05 < fam["test_genA_f1"]["p_two_sided"]


def test_cluster_bootstrap_with_singleton_families_is_the_sequence_bootstrap():
    """With every sequence its own family the two-stage resample is an ordinary resample of sequences."""
    rng = np.random.default_rng(5)
    values = rng.uniform(0, 1, 300)
    cluster = report.cluster_bootstrap_means([values], np.arange(300), 3000, np.random.default_rng(1))[:, 0]
    plain = report.bootstrap_means([values], 300, 3000, np.random.default_rng(1))[:, 0]
    assert cluster.mean() == pytest.approx(values.mean(), abs=0.005)
    assert cluster.std() == pytest.approx(plain.std(), rel=0.1)
    same = report.cluster_bootstrap_means([np.full(10, 0.25)], np.repeat([0, 1], 5), 50, rng)
    assert np.allclose(same, 0.25)


def test_bprna_report_reads_no_data_and_writes_only_the_pilot_files(runs_dir, tmp_path):
    out = tmp_path / "report"
    report.write_report(runs_dir, out, n_boot=50, data_root=tmp_path / "does_not_exist")
    assert {p.name for p in out.iterdir()} == {"table.csv", "table.md", "bootstrap.csv", "learning_curves.png"}
    with (out / "bootstrap.csv").open() as handle:
        assert next(csv.reader(handle)) == report.BOOT_COLUMNS
    with (out / "table.csv").open() as handle:
        assert next(csv.reader(handle)) == report.TABLE_COLUMNS
    table = (out / "table.md").read_text()
    assert table.startswith("| model | arm | lr | seeds | val F1 | test_id F1 | test_ood F1 | retention (ood/id) |")
    assert "OOD mean" not in table and table.endswith("|\n")


def test_family_macro_weighs_every_family_the_same(tmp_path):
    data = write_chanrg_data(tmp_path / "data", n=4)  # families F0: seqs 0; F1: 1; F2: 2 (k % 3), and seq 3 in F0
    info = report.load_split_info(data, ("test_id", *GEN))
    result = {"ids": [f"test_genF{k}" for k in range(4)], "per_seq_f1": [1.0, 0.0, 0.0, 1.0]}
    assert report.family_macro_f1(result, "test_genF", info["test_genF"]) == pytest.approx((1.0 + 0.0 + 0.0) / 3)
    run = chanrg_run("ernierna", "full", 1e-5, 0, 0.5, 0.5, (0.5, 0.5, 0.5), n=4)
    run["results"]["test_genF"].update(result, f1=0.5)
    row = report.table_rows(report.group_runs([run]), GEN, info)[0]
    assert row["test_genF_f1_mean"] == 0.5 and row["test_genF_f1_family_macro_mean"] == pytest.approx(1 / 3)
    assert row["ood_mean_f1_family_macro_mean"] == pytest.approx((0.5 + 0.5 + 1 / 3) / 3)


def test_kish_and_holm():
    genf = [535, 529, 340, 199, 52, 51, 30, 25, 22, 14]  # CHANRG GenF family sizes (audit, 2026-11-20)
    assert report.kish_effective(genf) == pytest.approx(4.4, abs=0.05)
    assert report.kish_effective([10] * 7) == pytest.approx(7)
    assert report.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    adjusted = report.holm([0.2, float("nan"), 0.01])
    assert adjusted[0] == pytest.approx(0.2) and np.isnan(adjusted[1]) and adjusted[2] == pytest.approx(0.02)


def seed_runs(arm, offsets, n=200, base=0.5, rng=None):
    """bpRNA-layout runs whose per-sequence F1 is a shared pattern plus a per-seed offset."""
    rng = rng or np.random.default_rng(0)
    pattern = rng.uniform(-0.2, 0.2, n)
    runs = []
    for seed, off in enumerate(offsets):
        run = fake_run("ernierna", arm, 1e-4, seed, 0.6, 0.7, base + off, n=n)
        run["results"]["test_ood"]["per_seq_f1"] = (base + off + pattern).tolist()
        run["results"]["test_ood"]["f1"] = float(np.mean(run["results"]["test_ood"]["per_seq_f1"]))
        runs.append(run)
    return runs


def test_two_level_bootstrap_includes_seed_variance():
    """Same sequences, seeds that disagree: the seed-averaged (pilot) interval ignores the seed spread, the
    two-level interval does not. With identical seeds the two agree."""
    arm = seed_runs("frozen_last", [0.10, -0.06, 0.02])
    ref = seed_runs("full", [0.0, 0.0, 0.0])
    two = report.two_level_bootstrap(arm, ref, ("test_ood",), n_boot=2000)
    arm_avg = np.mean([r["results"]["test_ood"]["per_seq_f1"] for r in arm], axis=0)
    ref_avg = np.mean([r["results"]["test_ood"]["per_seq_f1"] for r in ref], axis=0)
    ids = np.full(40, 0.7)
    plain = report.paired_bootstrap(arm_avg, ref_avg, ids, ids, n_boot=2000)
    assert two["test_ood_f1"]["estimate"] == pytest.approx(plain["test_ood_f1"]["estimate"]) == pytest.approx(0.02)
    width = lambda d: d["ci_high"] - d["ci_low"]  # noqa: E731
    assert width(two["test_ood_f1"]) > 5 * width(plain["test_ood_f1"])
    same = report.two_level_bootstrap(seed_runs("frozen_last", [0.02] * 3), ref, ("test_ood",), n_boot=2000)
    assert width(same["test_ood_f1"]) == pytest.approx(width(plain["test_ood_f1"]), abs=1e-9)


def test_bprna_extended_is_opt_in(runs_dir, tmp_path):
    out = tmp_path / "report"
    report.write_report(runs_dir, out, n_boot=50, extended=True)
    assert {p.name for p in out.iterdir()} == {"table.csv", "table.md", "bootstrap.csv", "learning_curves.png",
                                               "bootstrap_two_level.csv", "primary_contrasts.csv"}
    with (out / "primary_contrasts.csv").open() as handle:
        [primary] = list(csv.DictReader(handle))
    assert (primary["arm"], primary["metric"], primary["level"]) == ("frozen_last", "test_ood_f1",
                                                                     "seeds, then sequences")
    with (out / "bootstrap_two_level.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["metric"] for r in rows} == {"test_ood_f1", "retention"}
    plain = tmp_path / "plain"
    report.write_report(runs_dir, plain, n_boot=50)
    for name in ("table.csv", "table.md", "bootstrap.csv"):
        assert (plain / name).read_bytes() == (out / name).read_bytes()


def test_pooled_family_test_counts_and_signs(tmp_path):
    data = write_chanrg_data(tmp_path / "data", n=30)
    info = report.load_split_info(data, ("test_id", *GEN))
    arm = [chanrg_run("ernierna", "lp_ft", 1e-5, 0, 0.5, 0.5, (0.4, 0.4, 0.4))]
    ref = [chanrg_run("ernierna", "full", 1e-5, 0, 0.5, 0.5, (0.3, 0.3, 0.3))]
    # GenF family F2 (k % 3 == 2): the arm loses there
    per_seq = [0.4 if k % 3 != 2 else 0.1 for k in range(30)]
    arm[0]["results"]["test_genF"]["per_seq_f1"] = per_seq
    out = report.pooled_family_test(arm, ref, GEN, info, n_boot=500)
    assert out["n_families"] == 9 and out["n_arm_better"] == 8 and out["n_reference_better"] == 1
    assert out["test_genF_arm_better"] == "2 of 3" and out["test_genA_arm_better"] == "3 of 3"
    assert out["macro_diff"] == pytest.approx((8 * 0.1 - 0.2) / 9)
    assert 0 <= out["p_wilcoxon"] <= 1 and out["ci_low"] <= out["macro_diff"] <= out["ci_high"]


def _primary_two_level_row(model, arm, p):
    """A bpRNA-layout bootstrap_two_level row with the keys primary_rows reads."""
    return {"model": model, "arm": arm, "reference": f"{model}:full", "metric": "test_ood_f1", "role": "primary",
            "estimate": 0.01, "ci_low": -0.01, "ci_high": 0.03, "p_two_sided": p, "n_seeds_arm": 3,
            "n_seeds_reference": 3, "sd_seeds_arm": 0.0, "sd_seeds_reference": 0.0, "ci90_low": -0.005,
            "ci90_high": 0.025, "p_tost": 0.5, "equivalent": False}


def test_late_model_is_its_own_holm_family():
    """RNA-FM (grid.LATE_MODELS) never changes the registered models' p_holm: they keep the Holm family they had
    without it, RNA-FM's rows are adjusted among themselves, and the sensitivity rows adjust everything at once."""
    registered = [_primary_two_level_row(m, a, p) for m, a, p in (
        ("ernierna", "frozen_last", 0.01), ("ernierna", "lp_ft", 0.04), ("rinalmo-mega", "frozen_last", 0.03),
        ("rinalmo-mega", "lp_ft", 0.2), ("rinalmo-micro", "frozen_last", 0.02), ("rinalmo-micro", "lp_ft", 0.5))]
    late = [_primary_two_level_row("rnafm", "frozen_last", 0.01), _primary_two_level_row("rnafm", "lp_ft", 0.03)]
    alone = report.primary_rows(registered, None, report.SINGLE_OOD)
    together = report.primary_rows(registered + late, None, report.SINGLE_OOD)
    assert [r["p_holm"] for r in together[:6]] == [r["p_holm"] for r in alone]
    assert [r["p_holm"] for r in together[6:]] == pytest.approx(report.holm([0.01, 0.03]))
    assert report.holm_families(together) == ["registered", "rnafm"]
    sensitivity = report.holm_sensitivity_rows(together)
    assert [r["p_holm"] for r in sensitivity] == pytest.approx(report.holm([r["p_two_level"] for r in together]))
    assert [r["p_holm"] for r in together[:6]] == [r["p_holm"] for r in alone]  # the input rows are not modified


def test_structrfm_is_its_own_holm_family():
    """structRFM (a late model) is a Holm family of its own: neither the registered models' nor RNA-FM's p_holm
    change when its rows arrive."""
    registered = [_primary_two_level_row(m, a, p) for m, a, p in (
        ("ernierna", "frozen_last", 0.01), ("ernierna", "lp_ft", 0.04), ("rinalmo-mega", "lp_ft", 0.2))]
    rnafm = [_primary_two_level_row("rnafm", "frozen_last", 0.01), _primary_two_level_row("rnafm", "lp_ft", 0.03)]
    structrfm = [_primary_two_level_row("structrfm", "frozen_last", 0.02),
                 _primary_two_level_row("structrfm", "lp_ft", 0.04)]
    before = report.primary_rows(registered + rnafm, None, report.SINGLE_OOD)
    after = report.primary_rows(registered + rnafm + structrfm, None, report.SINGLE_OOD)
    assert [r["p_holm"] for r in after[:5]] == [r["p_holm"] for r in before]
    assert [r["p_holm"] for r in after[5:]] == pytest.approx(report.holm([0.02, 0.04]))
    assert report.holm_families(after) == ["registered", "rnafm", "structrfm"]


def test_rnaernie_is_its_own_holm_family():
    """RNAErnie (a late model) is a Holm family of its own: neither the registered models', RNA-FM's nor structRFM's
    p_holm change when its rows arrive."""
    rows = [_primary_two_level_row(m, a, p) for m, a, p in (
        ("ernierna", "frozen_last", 0.01), ("ernierna", "lp_ft", 0.04), ("rinalmo-mega", "lp_ft", 0.2),
        ("rnafm", "frozen_last", 0.01), ("rnafm", "lp_ft", 0.03),
        ("structrfm", "frozen_last", 0.02), ("structrfm", "lp_ft", 0.04))]
    rnaernie = [_primary_two_level_row("rnaernie", "frozen_last", 0.03),
                _primary_two_level_row("rnaernie", "lp_ft", 0.01)]
    before = report.primary_rows(rows, None, report.SINGLE_OOD)
    after = report.primary_rows(rows + rnaernie, None, report.SINGLE_OOD)
    assert [r["p_holm"] for r in after[:7]] == [r["p_holm"] for r in before]
    assert [r["p_holm"] for r in after[7:]] == pytest.approx(report.holm([0.03, 0.01]))
    assert report.holm_families(after) == ["registered", "rnafm", "structrfm", "rnaernie"]
