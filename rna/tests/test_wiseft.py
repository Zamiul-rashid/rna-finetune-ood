"""Tests for rnaft.wiseft: interpolation, the alpha = 1 reproduction, the lp_ft head variant, output and batch."""

import json

import pytest
import torch

from rnaft import models, wiseft
from rnaft.train import run_one
from rnaft.wiseft import interpolate, run_batch, run_wiseft
from tests.test_models import tiny_backbone
from tests.test_train import DEVICE, chanrg_root, data_root  # noqa: F401  (pytest fixtures)


@pytest.fixture
def tiny_models(monkeypatch):
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)


def test_interpolate_endpoints_and_midpoint():
    pre = {"w": torch.tensor([1.0, 2.0]), "ids": torch.tensor([0, 1])}
    ft = {"w": torch.tensor([3.0, 6.0]), "ids": torch.tensor([0, 1])}
    assert interpolate(pre, ft, 1.0)["w"] is ft["w"]  # the endpoint itself, bit-exact
    assert torch.equal(interpolate(pre, ft, 0.0)["w"], pre["w"])
    assert torch.allclose(interpolate(pre, ft, 0.25)["w"], torch.tensor([1.5, 3.0]))
    assert interpolate(pre, ft, 0.5)["ids"] is ft["ids"]  # integer buffers are not interpolated
    with pytest.raises(ValueError, match="names differ"):
        interpolate({"w": pre["w"]}, ft, 0.5)
    with pytest.raises(ValueError, match="shape"):
        interpolate({"w": torch.zeros(3), "ids": pre["ids"]}, ft, 0.5)
    assert wiseft.DEFAULT_ALPHAS == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def check_curve(out, payload, alphas, ood_splits):
    assert out["alphas"] == list(alphas)
    assert out["ids"] == {s: r["ids"] for s, r in payload["results"].items()}
    for variant, curve in out["variants"].items():
        assert [p["alpha"] for p in curve] == list(alphas)
        for point in curve:
            assert set(point["results"]) == set(payload["results"])
            for split, res in point["results"].items():
                assert len(res["per_seq_f1"]) == len(res["per_seq_f1_shift"]) == len(payload["results"][split]["ids"])
            by_t = point["val_f1_by_threshold"]
            assert by_t[f"{point['threshold']:g}"] == max(by_t.values()) == point["results"]["val"]["f1"]
            assert set(point["retention"]) == set(ood_splits)
        # alpha = 1 is the run as trained, exactly
        assert out["alpha1_check"][variant]["exact"], out["alpha1_check"][variant]
        last = curve[-1]
        assert last["threshold"] == payload["threshold"]
        for split, res in payload["results"].items():
            assert last["results"][split]["per_seq_f1"] == res["per_seq_f1"]
        assert out["val_selected"][variant]["alpha"] in alphas
        summary = out["summary"][variant]
        assert summary["curve_role"] == "descriptive"
        assert summary["primary_fixed_alpha"]["alpha"] == 0.5 == out["preregistration"]["primary_alpha"]
        assert summary["secondary_val_tolerance"]["alpha"] in alphas
        assert summary["role"] == ("primary" if (payload["config"]["arm"], variant) == ("lp_ft", "backbone+head")
                                   else "secondary")
        if variant == "backbone":
            assert "NOT pretrained performance" in summary["alpha0_meaning"]


def test_full_run_curve(tiny_models, data_root, tmp_path):
    runs = tmp_path / "pilot" / "runs"
    path = run_one("ernierna", "full", 1e-3, 0, data_root, runs, max_epochs=2, device=DEVICE, checkpoint_arms="all")
    alphas = (0.0, 0.5, 1.0)
    out_path = run_wiseft(path, alphas, device=DEVICE)
    assert out_path == tmp_path / "pilot" / "wiseft" / "ernierna__full__lr0.001__s0.wiseft.json"
    out = json.loads(out_path.read_text())
    payload = json.loads(path.read_text())
    assert list(out["variants"]) == ["backbone"] and out["config"]["dataset"] == "bprna"
    check_curve(out, payload, alphas, ("test_ood",))
    assert "ood_mean_f1" not in out["variants"]["backbone"][0]
    assert "OOD" in out["selection"] and out["checkpoint_sha256"] == payload["checkpoint"]["sha256"]
    mtime = out_path.stat().st_mtime_ns
    assert run_wiseft(path, alphas, device=DEVICE) == out_path and out_path.stat().st_mtime_ns == mtime  # skip


def test_alpha_zero_is_the_pretrained_backbone(tiny_models, data_root, tmp_path, monkeypatch):
    """At alpha = 0 the evaluated backbone holds exactly the pretrained weights, with the fine-tuned head."""
    path = run_one("ernierna", "full", 1e-3, 0, data_root, tmp_path / "runs", max_epochs=1, device=DEVICE,
                   checkpoint_arms="all")
    pretrained = tiny_backbone("ernierna").state_dict()
    head_final = {n: t.clone() for n, t in json_free_head(path).items()}
    seen = []
    real_evaluate = wiseft.evaluate

    def spy(net, *args, **kwargs):
        state = net.extractor.backbone.state_dict()
        head = net.head.state_dict()
        seen.append((all(torch.equal(state[n].cpu(), pretrained[n].cpu()) for n in pretrained),
                     all(torch.equal(head[n].cpu(), head_final[n].cpu()) for n in head_final)))
        return real_evaluate(net, *args, **kwargs)

    monkeypatch.setattr(wiseft, "evaluate", spy)
    run_wiseft(path, (0.0, 1.0), device=DEVICE)
    assert seen == [(True, True), (False, True)]


def json_free_head(run_json):
    """The fine-tuned head tensors of a run's checkpoint."""
    from rnaft.checkpoint import read_checkpoint

    _, tensors = read_checkpoint(run_json)
    return {n[len("head."):]: t for n, t in tensors.items() if n.startswith("head.")}


def test_lp_ft_head_variant_starts_at_stage_one(tiny_models, chanrg_root, tmp_path):
    """lp_ft gets both variants; at alpha = 0 the head variant is LP-FT's stage-1 model, so its val sweep equals the
    stage-1 record in the run file. CHANRG: retention per Gen split and the OOD mean are reported."""
    path = run_one("rinalmo-mega", "lp_ft", 1e-3, 0, chanrg_root, tmp_path / "runs", max_epochs=2, device=DEVICE,
                   dataset="chanrg", train_subsample=12)  # CHANRG: checkpoints by default
    alphas = (0.0, 0.5, 1.0)
    out = json.loads(run_wiseft(path, alphas, device=DEVICE).read_text())
    payload = json.loads(path.read_text())
    assert list(out["variants"]) == ["backbone", "backbone+head"] and out["config"]["train_subsample"] == 12
    check_curve(out, payload, alphas, ("test_genA", "test_genC", "test_genF"))
    start = out["variants"]["backbone+head"][0]
    assert start["val_f1_by_threshold"] == payload["stage1"]["val_f1_by_threshold"]
    assert start["threshold"] == payload["stage1"]["threshold"]
    point = out["variants"]["backbone"][1]
    assert point["ood_mean_f1"] == pytest.approx(
        sum(point["results"][s]["f1"] for s in ("test_genA", "test_genC", "test_genF")) / 3)


def test_other_arms_are_refused(tiny_models, data_root, tmp_path):
    path = run_one("ernierna", "lora", 1e-3, 0, data_root, tmp_path, max_epochs=1, device=DEVICE,
                   checkpoint_arms="all")
    with pytest.raises(ValueError, match="WiSE-FT applies to"):
        run_wiseft(path, (0.0, 1.0), device=DEVICE)


def test_batch_takes_full_and_lp_ft_at_the_val_best_lr(tiny_models, data_root, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for arm, lr in [("full", 1e-3), ("full", 1e-4), ("frozen_last", 1e-3)]:
        run_one("ernierna", arm, lr, 0, data_root, runs, max_epochs=1, device=DEVICE, checkpoint_arms="all")
    done = []
    monkeypatch.setattr(wiseft, "run_wiseft", lambda path, *a, **k: done.append(path.name))
    assert run_batch(runs, device=DEVICE) == []
    vals = {lr: json.loads((runs / f"ernierna__full__lr{lr:g}__s0.json").read_text())["results"]["val"]["f1"]
            for lr in (1e-3, 1e-4)}
    best = max(sorted(vals), key=lambda lr: (vals[lr], -lr))
    assert done == [f"ernierna__full__lr{best:g}__s0.json"]
    done.clear()
    run_batch(runs, device=DEVICE, all_lrs=True)
    assert sorted(done) == ["ernierna__full__lr0.0001__s0.json", "ernierna__full__lr0.001__s0.json"]


def fake_point(alpha, val, test_id, ood):
    return {"alpha": alpha, "threshold": 0.5, "results": {"val": {"f1": val}, "test_id": {"f1": test_id},
                                                          "test_ood": {"f1": ood}}}


def test_preregistered_summary_rules():
    """Primary: alpha = 0.5 whatever val says; secondary: the smallest alpha within 0.005 of alpha = 1's val F1;
    the val argmax (descriptive) sits near alpha = 1."""
    curve = [fake_point(0.0, 0.60, 0.60, 0.50), fake_point(0.5, 0.695, 0.68, 0.48),
             fake_point(0.8, 0.704, 0.70, 0.45), fake_point(1.0, 0.702, 0.71, 0.44)]
    tol = wiseft.val_tolerance_selected(curve)
    assert tol["alpha"] == 0.8  # 0.695 < 0.702 - 0.005 = 0.697; 0.704 >= 0.697
    assert wiseft.val_selected(curve, ("test_ood",))["alpha"] == 0.8
    summary = wiseft.preregistered_summary(curve, "lp_ft", "backbone+head", ("test_ood",))
    assert summary["role"] == "primary" and "stage-1 probe" in summary["alpha0_meaning"]
    fixed = summary["primary_fixed_alpha"]
    assert fixed["alpha"] == 0.5 and fixed["ood_f1"] == 0.48
    assert fixed["ood_f1_minus_alpha1"] == pytest.approx(0.04)
    assert fixed["test_id_f1_minus_alpha1"] == pytest.approx(-0.03)
    assert summary["secondary_val_tolerance"]["alpha"] == 0.8
    full = wiseft.preregistered_summary(curve, "full", "backbone", ("test_ood",))
    assert full["role"] == "secondary" and "NOT pretrained performance" in full["alpha0_meaning"]
    assert wiseft.preregistered_summary(curve[:1], "full", "backbone", ("test_ood",))["primary_fixed_alpha"] is None
    loose = [fake_point(0.3, 0.70, 0.6, 0.5), fake_point(1.0, 0.702, 0.7, 0.4)]
    assert wiseft.val_tolerance_selected(loose)["alpha"] == 0.3
