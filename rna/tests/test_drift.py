"""Tests for rnaft.drift: linear CKA (properties and reference values), the mutual kNN overlap, probes, weight
change, one run, the random-model baselines, analysis."""

import copy
import json

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from rnaft import drift, models
from rnaft.drift import (
    CKAAccumulator,
    analyze,
    bootstrap_spearman,
    knn_overlap,
    knn_token_index,
    layer_cka,
    layer_group,
    linear_cka,
    paired_hidden_states,
    probe_examples,
    spearman_rows,
    weight_change,
)
from rnaft.train import run_one
from tests.test_models import TINY, tiny_backbone
from tests.test_train import DEVICE, chanrg_root, data_root, synthetic_examples  # noqa: F401  (pytest fixtures)


def gram_cka(x, y, debiased):
    """Reference: CKA from Gram matrices (Kornblith et al. 2019, eq. 3; debiased with Song et al.'s unbiased HSIC)."""
    x, y = x - x.mean(0), y - y.mean(0)
    k, l = x @ x.T, y @ y.T
    n = len(x)

    def hsic(a, b):
        if not debiased:
            h = np.eye(n) - 1.0 / n
            return np.trace(a @ h @ b @ h)
        a, b = a.copy(), b.copy()
        np.fill_diagonal(a, 0)
        np.fill_diagonal(b, 0)
        return (np.trace(a @ b) + a.sum() * b.sum() / ((n - 1) * (n - 2)) - 2 / (n - 2) * a.sum(0) @ b.sum(0)) \
            / (n * (n - 3))

    return hsic(k, l) / np.sqrt(hsic(k, k) * hsic(l, l))


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12))
    y = x @ rng.normal(size=(12, 9)) + 0.5 * rng.normal(size=(300, 9))
    return x, y


@pytest.mark.parametrize("debiased", [False, True])
def test_cka_matches_gram_definition(xy, debiased):
    x, y = xy
    assert linear_cka(x, y, debiased) == pytest.approx(gram_cka(x, y, debiased), rel=1e-9)


@pytest.mark.parametrize("debiased", [False, True])
def test_cka_invariances(xy, debiased):
    x, y = xy
    rng = np.random.default_rng(1)
    base = linear_cka(x, y, debiased)
    assert linear_cka(x, x, debiased) == pytest.approx(1.0, abs=1e-12)
    q1, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    q2, _ = np.linalg.qr(rng.normal(size=(9, 9)))
    assert linear_cka(x, x @ q1, debiased) == pytest.approx(1.0, abs=1e-10)
    assert linear_cka(x @ q1, y @ q2, debiased) == pytest.approx(base, abs=1e-10)  # orthogonal transforms
    assert linear_cka(3.7 * x, 0.01 * y, debiased) == pytest.approx(base, abs=1e-10)  # isotropic scaling
    assert linear_cka(x + 5.0, y - 2.0, debiased) == pytest.approx(base, abs=1e-10)  # translation
    assert 0.0 < base < 1.0


def test_debiased_cka_is_near_zero_for_independent_gaussians():
    """The standard estimator is inflated at d / n = 0.25; the debiased one stays near 0 (why it is the default)."""
    rng = np.random.default_rng(2)
    standard, debiased = [], []
    for _ in range(5):
        x, y = rng.normal(size=(200, 50)), rng.normal(size=(200, 50))
        standard.append(linear_cka(x, y, debiased=False))
        debiased.append(linear_cka(x, y, debiased=True))
    assert np.mean(standard) > 0.15
    assert abs(np.mean(debiased)) < 0.02 and max(abs(v) for v in debiased) < 0.05


def test_batched_accumulation_equals_one_shot(xy):
    x, y = (torch.from_numpy(a) for a in xy)
    acc = CKAAccumulator(x.mean(0), y.mean(0))
    for start in range(0, len(x), 37):
        acc.update(x[start:start + 37].float(), y[start:start + 37].float())
    assert acc.n == len(x)
    for debiased in (False, True):
        assert acc.cka(debiased) == pytest.approx(linear_cka(xy[0], xy[1], debiased), abs=1e-6)  # float32 batches
    with pytest.raises(ValueError, match="rows"):
        acc.update(x[:3], y[:2])


def test_probe_examples_are_deterministic():
    examples = synthetic_examples(40, 0)
    a, b = probe_examples(examples, 10), probe_examples(examples, 10)
    assert [e.id for e in a] == [e.id for e in b] and len(a) == 10
    assert [e.id for e in a] == sorted((e.id for e in a), key=lambda i: int(i.split("_")[1]))  # split order kept
    assert len(probe_examples(examples, 500)) == 40
    assert drift.ids_hash(a) == drift.ids_hash(b) != drift.ids_hash(probe_examples(examples, 11))


def test_layer_groups():
    assert layer_group("encoder.layer.11.attention.self.query.weight") == "layer.11"
    assert layer_group("embeddings.word_embeddings.weight") == "embeddings"
    assert layer_group("encoder.emb_layer_norm_after.weight") == "other"
    assert sorted(["other", "layer.10", "layer.2", "embeddings"], key=drift.group_order) == \
        ["embeddings", "layer.2", "layer.10", "other"]


@pytest.mark.parametrize("name", ["ernierna", "rinalmo-mega"])
def test_identical_backbones_have_no_drift(name):
    model = tiny_backbone(name).eval()
    examples = synthetic_examples(6, 3)
    result = layer_cka(model, tiny_backbone(name).eval(), examples, 2048, torch.device("cpu"))
    assert len(result["debiased"]) == TINY["num_hidden_layers"] + 1  # embedding output + every layer
    assert result["n_tokens"] == sum(len(e.seq) for e in examples)
    assert all(c == pytest.approx(1.0, abs=1e-9) for c in result["debiased"] + result["standard"])
    assert result["knn"] == [1.0] * (TINY["num_hidden_layers"] + 1) and result["knn_n_tokens"] == result["n_tokens"]
    change = weight_change(model, {n: p.detach() for n, p in model.named_parameters()})
    assert change["total"] == 0.0 and change["groups"][0] == "embeddings"
    summary = drift.summaries(result["debiased"])
    assert summary["drift_mean"] == pytest.approx(0.0, abs=1e-9) and summary["last_quarter_layers"] == 1


def tiny_backbone_untrained_differs(name, pretrained=True):
    """tiny_backbone, but a random (pretrained=False) model gets other weights than the "pretrained" one, so the
    untrained baseline is not trivially identical."""
    cls = models.model_class(name)
    torch.manual_seed(0 if pretrained else 1)
    return cls(cls.config_class(**TINY), add_pooling_layer=False)


@pytest.fixture
def tiny_models(monkeypatch):
    monkeypatch.setattr(models, "load_backbone", tiny_backbone_untrained_differs)


@pytest.mark.parametrize("arm", ["full", "lp_ft", "lora", "lora_r4"])
def test_drift_run(tiny_models, chanrg_root, tmp_path, arm):
    path = run_one("rinalmo-mega", arm, 1e-2, 0, chanrg_root, tmp_path / "runs", max_epochs=2, device=DEVICE,
                   dataset="chanrg", train_subsample=12)
    out_path = drift.drift_run(path, n_probe=4, device=DEVICE)
    assert out_path == tmp_path / "drift" / f"{path.stem}.drift.json"
    out = json.loads(out_path.read_text())
    assert list(out["cka"]) == ["val", "test_genA", "test_genC", "test_genF"]
    assert out["hidden_states"] == ["embeddings", "layer.0", "layer.1"]
    for split, cka in out["cka"].items():
        assert len(cka["debiased"]) == len(cka["standard"]) == 3 and out["probes"][split]["n_seqs"] == 4
        assert all(c <= 1.0 + 1e-9 for c in cka["standard"])
    weights = out["weight_change"]
    assert weights["total"] > 0 and weights["groups"][:3] == ["embeddings", "layer.0", "layer.1"]
    if arm in models.LORA_ARMS:  # adapters sit on attention and FFN linears only: the embeddings do not move
        assert weights["rel_change"][0] == 0.0 and all(c > 0 for c in weights["rel_change"][1:3])
    else:
        assert all(c > 0 for c in weights["rel_change"][:3])
    assert out["schema"] == drift.SCHEMA and out["knn_config"]["k"] == 10
    assert out["knn_config"]["max_tokens"] == 4096
    for split, knn in out["knn"].items():
        assert len(knn) == 3 and all(0.0 <= v <= 1.0 for v in knn)
        assert out["probes"][split]["knn_n_tokens"] == out["probes"][split]["n_tokens"]  # fewer than 4,096
        summary = out["summaries"][split]
        assert summary["knn_drift_mean"] == pytest.approx(1 - np.mean(knn[1:]))
        assert summary["knn_drift_last_quarter"] == pytest.approx(1 - knn[-1])
    untrained = out["baselines"]["random_untrained"]
    assert untrained["kind"] == "random_untrained" and untrained["seed"] == drift.BASELINE_SEED
    assert untrained["probes"] == out["probes"] and untrained["summaries"]["val"]["drift_mean"] > 0
    assert (tmp_path / "drift" / "rinalmo-mega__random_untrained__seed0__n4.baseline.json").exists()
    assert out["baselines"]["random_trained"] is None  # no random_init run in this runs directory
    assert "no random_init run" in out["baselines"]["errors"]["random_trained"]
    payload = json.loads(path.read_text())
    assert out["run_scores"]["test_genF"] == payload["results"]["test_genF"]["f1"]
    assert out["run_scores"]["ood"] == pytest.approx(np.mean([payload["results"][s]["f1"]
                                                              for s in ("test_genA", "test_genC", "test_genF")]))
    with pytest.raises(ValueError, match="drift is measured for"):
        frozen = run_one("rinalmo-mega", "frozen_last", 1e-3, 0, chanrg_root, tmp_path / "runs", max_epochs=1,
                         device=DEVICE, dataset="chanrg", train_subsample=12)
        drift.drift_run(frozen, n_probe=4, device=DEVICE)


# ---- mutual kNN overlap -----------------------------------------------------------------------------------------

def test_knn_overlap_identity_rotation_and_invariances():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 24))
    assert knn_overlap(x, x) == 1.0
    q, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    assert knn_overlap(x, x @ q) == pytest.approx(1.0)  # an orthogonal rotation keeps every neighbourhood
    assert knn_overlap(x, 2.5 * x + 3.0) == pytest.approx(1.0)  # isotropic scaling; translation (centred)
    assert knn_overlap(x, x, k=1) == knn_overlap(x, x, k=50) == 1.0
    assert knn_overlap(torch.from_numpy(x).float(), torch.from_numpy(x @ q).float()) == pytest.approx(1.0)
    ties = np.repeat(rng.normal(size=(5, 8)), 40, axis=0)  # identical rows (like RiNALMo's embedding output)
    assert knn_overlap(ties, ties.copy()) == 1.0  # ties broken by index, so the same space gives 1
    assert np.isnan(knn_overlap(x[:10], x[:10], k=10))
    with pytest.raises(ValueError, match="rows"):
        knn_overlap(x[:20], x[:19])


@pytest.mark.parametrize("k", [5, 10])
def test_knn_overlap_of_independent_spaces_is_near_chance(k):
    """Unrelated spaces share about k / (m - 1) of each token's neighbours."""
    rng = np.random.default_rng(4)
    m = 800
    values = [knn_overlap(rng.normal(size=(m, 32)), rng.normal(size=(m, 32)), k=k) for _ in range(3)]
    assert abs(np.mean(values) - k / (m - 1)) < 0.006


def test_knn_overlap_decreases_with_noise():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(800, 16))
    noise = rng.normal(size=x.shape)
    values = [knn_overlap(x, x + s * noise) for s in (0.0, 0.05, 0.2, 0.5, 1.0, 3.0)]
    assert values[0] == 1.0 and all(a > b for a, b in zip(values, values[1:])), values
    assert values[-1] < 0.1


def test_knn_overlap_chunking_does_not_matter():
    rng = np.random.default_rng(6)
    x, y = rng.normal(size=(300, 12)), rng.normal(size=(300, 12))
    y[:150] = x[:150] + 0.3 * y[:150]
    assert knn_overlap(x, y, chunk=37) == knn_overlap(x, y, chunk=1024)


def test_knn_token_index():
    assert knn_token_index(50, 100).tolist() == list(range(50))
    idx = knn_token_index(10_000)
    assert len(idx) == 4096 and len(set(idx.tolist())) == 4096 and list(idx) == sorted(idx)
    assert np.array_equal(idx, knn_token_index(10_000)) and idx.max() < 10_000  # deterministic


def test_layer_cka_knn_uses_the_fixed_token_subsample():
    """kNN from the second pass equals kNN computed directly on the same (sub-sampled) tokens, across batches."""
    a = tiny_backbone("ernierna").eval()
    b = copy.deepcopy(a)
    with torch.no_grad():
        for p in b.parameters():
            p.add_(0.2 * torch.randn_like(p))
    examples = synthetic_examples(8, 7)
    result = layer_cka(a, b, examples, 64, torch.device("cpu"), knn_k=3, knn_max_tokens=40)
    xs, ys = zip(*paired_hidden_states(a, b, examples, 64, torch.device("cpu")))
    assert len(xs) > 1  # several batches
    idx = torch.as_tensor(knn_token_index(result["n_tokens"], 40))
    expected = [knn_overlap(torch.cat([x[k] for x in xs])[idx], torch.cat([y[k] for y in ys])[idx], 3)
                for k in range(len(xs[0]))]
    assert result["knn_n_tokens"] == 40 and result["knn"] == pytest.approx(expected)
    assert all(0 <= v < 1 for v in result["knn"][1:])
    assert "knn" not in layer_cka(a, b, examples, 64, torch.device("cpu"), knn_k=0)


# ---- baselines, cache and the schema upgrade --------------------------------------------------------------------

def test_baselines_cache_and_schema_upgrade(tiny_models, chanrg_root, tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs"
    kwargs = dict(max_epochs=1, device=DEVICE, dataset="chanrg", train_subsample=12)
    rnd = run_one("rinalmo-mega", "random_init", 1e-2, 0, chanrg_root, runs, **kwargs)
    full = run_one("rinalmo-mega", "full", 1e-2, 0, chanrg_root, runs, **kwargs)
    lora = run_one("rinalmo-mega", "lora", 1e-2, 0, chanrg_root, runs, **kwargs)
    out = json.loads(drift.drift_run(full, n_probe=4, device=DEVICE).read_text())
    trained = out["baselines"]["random_trained"]
    assert trained["kind"] == "random_trained" and trained["run"] == rnd.stem and trained["train_subsample"] == 12
    assert trained["probes"] == out["probes"] and out["baselines"]["errors"] == {}
    assert (tmp_path / "drift" / f"{rnd.stem}__n4.baseline.json").exists()
    assert trained["summaries"]["val"]["drift_mean"] > 0  # a trained random model is not the pretrained one

    calls = []
    original = drift.compare_backbones
    monkeypatch.setattr(drift, "compare_backbones", lambda *a, **k: calls.append(a[-1]) or original(*a, **k))
    second = json.loads(drift.drift_run(lora, n_probe=4, device=DEVICE).read_text())
    assert calls == [lora.stem]  # both baselines came from their cache files
    assert second["baselines"]["random_trained"] == trained
    assert drift.baselines_batch(runs, n_probe=4, device=DEVICE) == [] and calls == [lora.stem]

    # a schema-1 drift file (the launch commit's tails) is recomputed; a current one is skipped
    path = drift.output_path(full)
    old = {k: v for k, v in out.items() if k not in ("schema", "knn", "knn_config", "knn_estimator", "baselines")}
    for summary in old["summaries"].values():
        summary.pop("knn_drift_mean")
        summary.pop("knn_drift_last_quarter")
    path.write_text(json.dumps(old))
    capsys.readouterr()
    drift.drift_run(full, n_probe=4, device=DEVICE)
    assert "upgrade" in capsys.readouterr().out
    upgraded = json.loads(path.read_text())
    assert upgraded["schema"] == drift.SCHEMA and "knn" in upgraded
    assert upgraded["cka"]["val"]["debiased"] == pytest.approx(out["cka"]["val"]["debiased"], abs=1e-9)
    mtime = path.stat().st_mtime_ns
    drift.drift_run(full, n_probe=4, device=DEVICE)
    assert "skip" in capsys.readouterr().out and path.stat().st_mtime_ns == mtime


def test_spearman_helpers():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(50, 8)), rng.normal(size=(50, 8))
    y[:, 0] = y[:, 1]  # a tie
    rows = spearman_rows(x, y)
    assert np.allclose(rows, [spearmanr(a, b).statistic for a, b in zip(x, y)])
    assert np.isnan(spearman_rows(np.ones((1, 5)), y[:1, :5])[0])
    out = bootstrap_spearman(np.arange(10.0), np.arange(10.0) ** 2, n_boot=200)
    assert out["spearman"] == pytest.approx(1.0) and out["ci_low"] == pytest.approx(1.0)


def write_drift(drift_dir, model, arm, lr, seed, val_drift, ood_scores, probe_hash="h", test_id=0.72,
                knn_drift=None, baselines=None):
    """A synthetic drift file; schema 1 (CKA only) unless `knn_drift` is given."""
    payload = {
        "hidden_states": ["embeddings", "layer.0", "layer.1"],
        "cka": {s: {"debiased": [1.0, 1 - val_drift, 1 - 2 * val_drift], "standard": [1.0, 1.0, 1.0]}
                for s in ("val", "test_ood")},
        "run_name": f"{model}__{arm}__lr{lr:g}__s{seed}", "probes": {s: {"ids_sha256": probe_hash}
                                                                      for s in ("val", "test_ood")},
        "config": {"model": model, "arm": arm, "lr": lr, "seed": seed, "dataset": "bprna", "train_subsample": None},
        "summaries": {s: {"drift_mean": val_drift * (1.5 if s != "val" else 1.0), "drift_last_quarter": 2 * val_drift}
                      for s in ("val", "test_ood")},
        "weight_change": {"total": val_drift / 10},
        "run_scores": {"val": 0.7, "test_id": test_id, "test_ood": ood_scores, "ood": ood_scores},
    }
    if knn_drift is not None:
        payload["schema"] = drift.SCHEMA
        payload["knn"] = {s: [1.0, 1 - knn_drift, 1 - 2 * knn_drift] for s in ("val", "test_ood")}
        for s, summary in payload["summaries"].items():
            summary["knn_drift_mean"] = knn_drift * (1.5 if s != "val" else 1.0)
            summary["knn_drift_last_quarter"] = 2 * knn_drift
        payload["baselines"] = baselines
    (drift_dir / f"{payload['run_name']}.drift.json").write_text(json.dumps(payload))


def baseline_record(model, kind, cka, knn, probe_hash="h", seed=0, train_subsample=None, run=None):
    return {"name": f"{model}__{kind}", "kind": kind, "model": model, "seed": seed, "run": run,
            "train_subsample": train_subsample,
            "probes": {s: {"ids_sha256": probe_hash} for s in ("val", "test_ood")},
            "cka": {s: {"debiased": [1.0, cka, cka / 2]} for s in ("val", "test_ood")},
            "knn": {s: [1.0, knn, knn / 2] for s in ("val", "test_ood")},
            "summaries": {s: {"drift_mean": 1 - 0.75 * cka, "drift_last_quarter": 1 - cka / 2,
                              "knn_drift_mean": 1 - 0.75 * knn, "knn_drift_last_quarter": 1 - knn / 2}
                          for s in ("val", "test_ood")}}


def write_frozen(runs_dir, model, ood, lr=1e-3):
    for seed in (0, 1):
        payload = {"name": f"{model}__frozen_last__lr{lr:g}__s{seed}",
                   "config": {"model": model, "arm": "frozen_last", "lr": lr, "seed": seed},
                   "results": {"val": {"f1": 0.6}, "test_id": {"f1": 0.6}, "test_ood": {"f1": ood + seed / 100}}}
        (runs_dir / f"{payload['name']}.json").write_text(json.dumps(payload))


def test_analyze(tmp_path):
    """More drift, more OOD loss in this synthetic set: rho = +1 pooled; val rows are the warning signal."""
    drift_dir, runs_dir = tmp_path / "drift", tmp_path / "runs"
    drift_dir.mkdir()
    runs_dir.mkdir()
    write_frozen(runs_dir, "ernierna", 0.64)
    write_frozen(runs_dir, "rinalmo-mega", 0.48)
    for k, (arm, lr) in enumerate([("full", 1e-5), ("full", 1e-4), ("lp_ft", 1e-5), ("lora", 3e-4)]):
        write_drift(drift_dir, "ernierna", arm, lr, 0, 0.01 * (k + 1), 0.64 - 0.02 * (k + 1))
        write_drift(drift_dir, "rinalmo-mega", arm, lr, 0, 0.02 * (k + 1), 0.48 - 0.03 * (k + 1))
    result = analyze(drift_dir, runs_dir, n_boot=300)
    run = next(r for r in result["runs"] if r["run"] == "ernierna__full__lr1e-05__s0")
    assert run["ref_ood_f1"] == pytest.approx(0.645) and run["ood_loss_vs_frozen"] == pytest.approx(0.645 - 0.62)
    assert not any(c["summary"].startswith("knn") for c in result["correlations"])  # schema-1 files: no kNN rows
    per_model = [c for c in result["correlations"] if c["scope"] == "ernierna" and c["probe"] == "val"]
    assert per_model and all(c["spearman"] == pytest.approx(1.0) and c["n_runs"] == 4 for c in per_model)
    assert all(c["warning_signal"] == (c["probe"] == "val") for c in result["correlations"])
    assert {c["probe"] for c in result["correlations"]} == {"val", "test_ood", "ood", "weights"}
    assert "not causal" in result["note"].lower() or "correlational" in result["note"].lower()
    assert all(c["role"] == "exploratory" for c in result["correlations"])
    # constant ID gain here: the partial correlation is undefined, the retention companion is not
    [primary] = [p for p in result["primary"] if p["model"] == "ernierna"]
    assert primary["role"] == "primary" and primary["measure"] == "val:drift_mean" and primary["n_runs"] == 4
    assert np.isnan(primary["rho_partial"]) and primary["rho_retention"] == pytest.approx(-1.0)
    profile = [r for r in result["cka_profiles"] if (r["model"], r["arm"], r["probe"]) == ("ernierna", "full", "val")]
    assert [r["hidden_state"] for r in profile] == ["embeddings", "layer.0", "layer.1"]
    assert profile[1]["cka_mean"] == pytest.approx(1 - 0.015) and profile[1]["n_runs"] == 2
    assert {(w["model"], w["arm"]) for w in result["within_arm"]} >= {("ernierna", "full"), ("ernierna", "lora")}
    assert all(w["role"] == "exploratory" for w in result["within_arm"])
    drift.write_analysis(result, drift_dir)
    assert (drift_dir / "analysis_correlations.csv").exists() and (drift_dir / "analysis.json").exists()
    assert (drift_dir / "analysis_primary.csv").exists() and (drift_dir / "analysis_cka_profiles.csv").exists()
    # files from different probe sets cannot be mixed
    write_drift(drift_dir, "ernierna", "full", 3e-5, 1, 0.05, 0.5, probe_hash="other")
    with pytest.raises(ValueError, match="different probe sets"):
        analyze(drift_dir, runs_dir, n_boot=10)


def test_partial_spearman_matches_the_formula():
    """Residual form == the textbook partial correlation of the ranks."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=30)
    x, y = z + rng.normal(size=30), z + rng.normal(size=30)
    r = lambda a, b: spearmanr(a, b).statistic  # noqa: E731
    rxy, rxz, ryz = r(x, y), r(x, z), r(y, z)
    expected = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    assert drift.partial_spearman(x, y, z) == pytest.approx(expected)
    assert np.isnan(drift.partial_spearman(x[:3], y[:3], z[:3]))


def test_permutation_test_controls_for_the_confounder():
    """x and y both follow z only: the plain correlation is strong, the partial one is not; a direct x -> y link
    survives the control with a small permutation p-value."""
    rng = np.random.default_rng(2)
    z = np.linspace(0, 1, 14)
    x = z + 0.05 * rng.normal(size=14)
    y = z + 0.05 * rng.normal(size=14)
    plain = drift.permutation_test(x, y, None, n_perm=2000)
    assert plain["rho"] > 0.8 and plain["p_perm"] < 0.01
    partial = drift.permutation_test(x, y, z, n_perm=2000)
    assert abs(partial["rho"]) < plain["rho"] and partial["p_perm"] > 0.01
    w = rng.normal(size=14)
    direct = drift.permutation_test(w, w + 0.1 * rng.normal(size=14), z, n_perm=2000)
    assert direct["rho"] > 0.8 and direct["p_perm"] < 0.01
    assert 1 / 2001 <= direct["p_perm"] <= 1


def test_primary_test_with_varying_id_gain(tmp_path):
    drift_dir, runs_dir = tmp_path / "drift", tmp_path / "runs"
    drift_dir.mkdir()
    runs_dir.mkdir()
    write_frozen(runs_dir, "ernierna", 0.64)
    for k in range(6):
        write_drift(drift_dir, "ernierna", "full" if k % 2 else "lp_ft", [1e-5, 3e-5, 1e-4][k % 3], k // 3,
                    0.01 * (k + 1), 0.64 - 0.02 * (k + 1), test_id=0.70 + 0.01 * [3, 0, 4, 1, 5, 2][k])
    result = analyze(drift_dir, runs_dir, n_boot=100, n_perm=500)
    [primary] = result["primary"]
    assert primary["n_runs"] == 6 and np.isfinite(primary["rho_partial"]) and primary["rho_partial"] > 0
    assert 0 < primary["p_perm"] <= 1 and primary["n_perm"] == 500


def test_analyze_knn_robustness_and_baselines(tmp_path):
    """The primary test keeps CKA on the pre-registered arms; the kNN version is a labelled robustness check (runs
    without kNN left out and counted); the LoRA rank arms stay out of both and of the pooled correlations; both
    baselines reach the profile, layer and baseline tables."""
    drift_dir, runs_dir = tmp_path / "drift", tmp_path / "runs"
    drift_dir.mkdir()
    runs_dir.mkdir()
    write_frozen(runs_dir, "ernierna", 0.64)
    trained = baseline_record("ernierna", "random_trained", 0.3, 0.2, seed=0, run="ernierna__random_init__lr3e-05__s0")
    for k in range(6):
        write_drift(drift_dir, "ernierna", "full" if k % 2 else "lp_ft", [1e-5, 3e-5, 1e-4][k % 3], k // 3,
                    0.01 * (k + 1), 0.64 - 0.02 * (k + 1), test_id=0.70 + 0.01 * [3, 0, 4, 1, 5, 2][k],
                    knn_drift=0.05 * (k + 1), baselines={"random_untrained": None, "random_trained": trained,
                                                        "errors": {}} if k == 0 else None)
    write_drift(drift_dir, "ernierna", "lp_ft", 1e-4, 2, 0.08, 0.5, test_id=0.71)  # schema 1: no kNN
    for seed in (0, 1):
        write_drift(drift_dir, "ernierna", "lora_r4", 3e-4, seed, 0.2, 0.3, knn_drift=0.9)
    untrained = baseline_record("ernierna", "random_untrained", 0.1, 0.02)
    (drift_dir / "ernierna__random_untrained__seed0__n500.baseline.json").write_text(json.dumps(untrained))
    other = baseline_record("ernierna", "random_untrained", 0.9, 0.9, probe_hash="other")
    (drift_dir / "x__n100.baseline.json").write_text(json.dumps({**other, "name": "x"}))
    result = analyze(drift_dir, runs_dir, n_boot=100, n_perm=500)

    [primary] = result["primary"]
    assert primary["role"] == "primary" and primary["measure"] == "val:drift_mean"
    assert primary["n_runs"] == 7 and primary["arms"] == "full,lp_ft"  # lora_r4 is not in the primary set
    assert "n_runs_without_measure" not in primary
    [robust] = result["primary_robustness"]
    assert robust["role"] == drift.ROBUSTNESS_ROLE and "not pre-registered" in robust["role"]
    assert robust["measure"] == "val:knn_drift_mean" and "knn_drift_mean" in robust["test"]
    assert robust["n_runs"] == 6 and robust["n_runs_without_measure"] == 1
    assert np.isfinite(robust["rho_partial"]) and robust["rho_partial"] > 0 and 0 < robust["p_perm"] <= 1
    expected = drift.permutation_test(0.05 * np.arange(1, 7), [0.645 - (0.64 - 0.02 * (k + 1)) for k in range(6)],
                                      [0.70 + 0.01 * [3, 0, 4, 1, 5, 2][k] - 0.6 for k in range(6)], 500)
    assert robust["rho_partial"] == pytest.approx(expected["rho"])

    pooled = {(c["probe"], c["summary"]): c for c in result["correlations"] if c["scope"] == "all"}
    assert pooled[("val", "drift_mean")]["n_runs"] == 7 and pooled[("val", "knn_drift_mean")]["n_runs"] == 6
    assert all(c["role"] == "exploratory" for c in result["correlations"])
    assert ("ernierna", "lora_r4") in {(w["model"], w["arm"]) for w in result["within_arm"]}
    runs = {r["run"]: r for r in result["runs"]}
    assert runs["ernierna__lora_r4__lr0.0003__s0"]["in_primary_set"] is False
    assert runs["ernierna__lp_ft__lr0.0001__s2"]["has_knn"] is False
    assert np.isnan(runs["ernierna__lp_ft__lr0.0001__s2"]["val:knn_drift_mean"])

    assert {(b["baseline"], b["probe"]) for b in result["baselines"]} == \
        {(k, s) for k in ("random_untrained", "random_trained") for s in ("val", "test_ood")}
    val_untrained = next(b for b in result["baselines"] if (b["baseline"], b["probe"]) == ("random_untrained", "val"))
    assert val_untrained["drift_mean"] == pytest.approx(1 - 0.075)
    assert any("other probe sets" in n for n in result["baseline_notes"])
    layers = result["layers"]
    assert len(layers) == 9 * 2 * 3
    row = next(r for r in layers if r["run"] == "ernierna__full__lr3e-05__s0" and r["probe"] == "val"
               and r["layer"] == 1)
    assert row["cka"] == pytest.approx(1 - 0.02) and row["knn"] == pytest.approx(1 - 0.1)
    assert (row["cka_random_untrained"], row["knn_random_untrained"]) == (0.1, 0.02)
    assert (row["cka_random_trained"], row["knn_random_trained"]) == (0.3, 0.2)
    old = next(r for r in layers if r["run"] == "ernierna__lp_ft__lr0.0001__s2")
    assert np.isnan(old["knn"]) and np.isfinite(old["cka"])
    profile = next(r for r in result["cka_profiles"]
                   if (r["model"], r["arm"], r["probe"], r["layer"]) == ("ernierna", "lp_ft", "val", 1))
    assert profile["n_runs"] == 4 and profile["n_runs_knn"] == 3 and profile["cka_random_untrained"] == 0.1
    drift.write_analysis(result, drift_dir)
    for name in ("analysis_primary_knn.csv", "analysis_layers.csv", "analysis_baselines.csv"):
        assert (drift_dir / name).exists()
    assert "robustness" in (drift_dir / "analysis_primary_knn.csv").read_text()


def test_analyze_without_baselines_notes_them(tmp_path):
    drift_dir, runs_dir = tmp_path / "drift", tmp_path / "runs"
    drift_dir.mkdir()
    runs_dir.mkdir()
    write_frozen(runs_dir, "ernierna", 0.64)
    for k in range(4):
        write_drift(drift_dir, "ernierna", "full", [1e-5, 3e-5, 1e-4, 1e-4][k], k // 3, 0.01 * (k + 1), 0.6,
                    knn_drift=0.02 * (k + 1))
    result = analyze(drift_dir, runs_dir, n_boot=50, n_perm=50)
    assert result["baselines"] == [] and len(result["baseline_notes"]) == 2
    assert all(np.isnan(r["cka_random_untrained"]) for r in result["layers"])


def test_late_model_gets_its_own_primary_test_and_leaves_the_pooled_rows_alone(tmp_path):
    """RNA-FM (grid.LATE_MODELS) gets its own primary test, like every model; the registered models' primary test
    and the pooled `all` correlations are exactly what they were without it; `all_with_late` pools everything."""
    def build(root, with_late):
        drift_dir, runs_dir = root / "drift", root / "runs"
        drift_dir.mkdir(parents=True)
        runs_dir.mkdir()
        models_ = ("ernierna", "rnafm") if with_late else ("ernierna",)
        for model in models_:
            write_frozen(runs_dir, model, 0.64)
            shift = 0.003 if model == "rnafm" else 0.0
            for k in range(6):
                write_drift(drift_dir, model, "full" if k % 2 else "lp_ft", [1e-5, 3e-5, 1e-4][k % 3], k // 3,
                            0.01 * (k + 1) + shift, 0.64 - 0.02 * (k + 1) * (1 if model == "ernierna" else -1),
                            test_id=0.70 + 0.01 * [3, 0, 4, 1, 5, 2][k])
        return analyze(drift_dir, runs_dir, n_boot=100, n_perm=500)

    alone, together = build(tmp_path / "a", False), build(tmp_path / "b", True)
    assert [r["model"] for r in together["primary"]] == ["ernierna", "rnafm"]
    assert together["primary"][0] == alone["primary"][0]
    assert together["primary"][1]["role"] == "primary"
    scoped = lambda result, scope: [r for r in result["correlations"] if r["scope"] == scope]
    assert scoped(together, "all") == scoped(alone, "all") and scoped(alone, "all")
    assert not scoped(alone, "all_with_late")
    assert {r["n_runs"] for r in scoped(together, "all_with_late")} == {12}
    assert [r["scope"] for r in together["correlations"]][:len(alone["correlations"])] == \
        [r["scope"] for r in alone["correlations"]]


def test_structure_supervised_model_is_never_pooled(tmp_path):
    """structRFM (grid.STRUCTURE_SUPERVISED_MODELS) gets its own primary test and its own scope; `all` and
    `all_with_late` are exactly what they were without its runs."""
    def build(root, models_):
        drift_dir, runs_dir = root / "drift", root / "runs"
        drift_dir.mkdir(parents=True)
        runs_dir.mkdir()
        for m, model in enumerate(models_):
            write_frozen(runs_dir, model, 0.64)
            for k in range(6):
                write_drift(drift_dir, model, "full" if k % 2 else "lp_ft", [1e-5, 3e-5, 1e-4][k % 3], k // 3,
                            0.01 * (k + 1) + 0.003 * m, 0.64 - 0.02 * (k + 1) * (1 if m % 2 == 0 else -1),
                            test_id=0.70 + 0.01 * [3, 0, 4, 1, 5, 2][k])
        return analyze(drift_dir, runs_dir, n_boot=100, n_perm=500)

    without = build(tmp_path / "a", ("ernierna", "rnafm"))
    with_s = build(tmp_path / "b", ("ernierna", "rnafm", "structrfm"))
    assert [r["model"] for r in with_s["primary"]] == ["ernierna", "rnafm", "structrfm"]
    scoped = lambda result, scope: [r for r in result["correlations"] if r["scope"] == scope]
    for scope in ("all", "all_with_late", "ernierna", "rnafm"):
        assert scoped(with_s, scope) == scoped(without, scope) and scoped(without, scope)
    assert scoped(with_s, "structrfm")
    alone = build(tmp_path / "c", ("ernierna", "structrfm"))
    assert not scoped(alone, "all_with_late")  # structRFM alone opens no pooled late scope


def test_rnaernie_is_pooled_like_rnafm(tmp_path):
    """RNAErnie (a late, sequence-only model) gets its own primary test and scope; `all` is unchanged by its runs and
    `all_with_late` pools it with RNA-FM, as RNA-FM is pooled; structRFM stays out of both pooled scopes."""
    def build(root, models_):
        drift_dir, runs_dir = root / "drift", root / "runs"
        drift_dir.mkdir(parents=True)
        runs_dir.mkdir()
        for m, model in enumerate(models_):
            write_frozen(runs_dir, model, 0.64)
            for k in range(6):
                write_drift(drift_dir, model, "full" if k % 2 else "lp_ft", [1e-5, 3e-5, 1e-4][k % 3], k // 3,
                            0.01 * (k + 1) + 0.003 * m, 0.64 - 0.02 * (k + 1) * (1 if m % 2 == 0 else -1),
                            test_id=0.70 + 0.01 * [3, 0, 4, 1, 5, 2][k])
        return analyze(drift_dir, runs_dir, n_boot=100, n_perm=500)

    without = build(tmp_path / "a", ("ernierna", "rnafm", "structrfm"))
    with_e = build(tmp_path / "b", ("ernierna", "rnafm", "structrfm", "rnaernie"))
    assert [r["model"] for r in with_e["primary"]] == ["ernierna", "rnaernie", "rnafm", "structrfm"]
    scoped = lambda result, scope: [r for r in result["correlations"] if r["scope"] == scope]
    for scope in ("all", "ernierna", "rnafm", "structrfm"):
        assert scoped(with_e, scope) == scoped(without, scope) and scoped(without, scope)
    assert scoped(with_e, "rnaernie")
    assert {r["n_runs"] for r in scoped(without, "all_with_late")} == {12}  # ernierna + rnafm
    assert {r["n_runs"] for r in scoped(with_e, "all_with_late")} == {18}  # + rnaernie, never structrfm
    alone = build(tmp_path / "c", ("ernierna", "rnaernie"))
    assert {r["n_runs"] for r in scoped(alone, "all_with_late")} == {12}  # RNAErnie alone opens it, as RNA-FM does


def test_rnaernie_drift_probe_has_no_eos():
    """rnaft.drift's direct backbone calls feed RNAErnie the no-<eos> input (models.backbone_inputs), and its tokens
    are the extractor's: the last hidden state of each nucleotide equals BackboneFeatures' feature; a 512-nt probe
    sequence runs."""
    backbone = tiny_backbone("rnaernie").eval()
    seen = []
    backbone.register_forward_pre_hook(lambda module, args, kwargs: seen.append(kwargs["input_ids"]), with_kwargs=True)
    examples = synthetic_examples(6, 3)
    examples[0] = type(examples[0])(id="long", seq="ACGU" * 128, pairs=examples[0].pairs)
    xs, ys = zip(*paired_hidden_states(backbone, backbone, examples, 4096, torch.device("cpu")))
    assert seen and not any((ids == models.EOS_ID).any() for ids in seen)
    assert sum(x[-1].shape[0] for x in xs) == sum(len(e.seq) for e in examples)
    assert all(torch.equal(a, b) for x, y in zip(xs, ys) for a, b in zip(x, y))
    feats = []
    extractor = models.BackboneFeatures(backbone, mix=False, frozen=True)
    for idx in drift.make_batches([len(e.seq) for e in examples], 4096):
        ids, mask = models.encode_batch([examples[i].seq for i in idx])
        with torch.no_grad():
            out = extractor(ids, mask)
        feats += [out[row, :len(examples[i].seq)] for row, i in enumerate(idx)]
    assert torch.allclose(torch.cat([x[-1] for x in xs]), torch.cat(feats), atol=1e-6)
