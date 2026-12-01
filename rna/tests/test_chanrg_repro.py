"""Tests for rnaft.chanrg_repro: data handling, MultiMolecule-equivalence of loss, gradients and metric, and a tiny
end-to-end run on a synthetic CHANRG snapshot. Models are tiny random RiNALMo backbones saved to a temp dir, so
nothing is downloaded."""

import json
import math
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from rnaft import chanrg_repro as cr
from rnaft.chanrg_repro import Limits, Record

NUC = {"A": 6, "C": 7, "G": 8, "U": 9, "N": 10}


def fake_tokenizer(seq: str) -> dict:
    """<cls> x_1..x_L <eos>, the layout of MultiMolecule's RnaTokenizer."""
    return {"input_ids": [1] + [NUC.get(c, 10) for c in seq.upper().replace("T", "U")] + [2]}


@pytest.fixture(scope="module")
def tiny_backbone(tmp_path_factory):
    """A two-layer random RiNALMo saved as a local HF repo (config + weights)."""
    from multimolecule import RiNALMoConfig, RiNALMoModel

    path = tmp_path_factory.mktemp("tiny_rinalmo")
    torch.manual_seed(0)
    config = RiNALMoConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
    RiNALMoModel(config).save_pretrained(path)
    return str(path)


def hairpin(n_stem: int, loop: int) -> tuple[str, str]:
    """A G/C stem around an A loop, and its dot-bracket."""
    return "G" * n_stem + "A" * loop + "C" * n_stem, "(" * n_stem + "." * loop + ")" * n_stem


def record(i: int, length_stem: int = 6, loop: int = 6, split: str = "Train", family: str = "RF00001") -> Record:
    seq, ss = hairpin(length_stem, loop)
    return Record(f"r{i}", seq, ss, family, "CL1", split)


# ------------------------------------------------------------------------------------------------ data


def test_select_records_drops_or_crops_long_sequences():
    recs = [record(0, 4, 4), record(1, 10, 10), record(2, 3, 5)]  # lengths 12, 30, 11
    kept, st = cr.select_records(recs, 20, crop=False)
    assert [r.id for r in kept] == ["r0", "r2"] and st == {"n_in": 3, "n_kept": 2, "n_dropped_long": 1,
                                                           "n_cropped": 0}
    kept, st = cr.select_records(recs, 20, crop=True)
    assert len(kept) == 3 and st["n_cropped"] == 1 and st["n_dropped_long"] == 0


def test_contact_map_parses_pseudoknots_and_crops_like_the_runner():
    rec = Record("x", "GGAACCAAGGUUCCAA", "((..[[..))..]]..", "", "", "Test")
    cmap = cr.contact_map(rec)
    assert cmap.shape == (16, 16) and (cmap == cmap.T).all()
    assert cr.true_pairs(cmap).tolist() == [[0, 9], [1, 8], [4, 13], [5, 12]]
    cropped = cr.contact_map(rec, max_length=10)
    assert cropped.shape == (10, 10) and cr.true_pairs(cropped).tolist() == [[0, 9], [1, 8]]


def test_encode_builds_nested_batches_and_checks_special_tokens():
    recs = [record(0, 4, 4), record(1, 5, 6)]
    ids, labels, cmaps = cr.encode(recs, fake_tokenizer, None, torch.device("cpu"))
    assert [len(t) for t in ids.unbind()] == [14, 18]
    assert [tuple(t.shape) for t in labels.unbind()] == [(12, 12), (16, 16)]
    with pytest.raises(ValueError, match="tokens"):
        cr.encode(recs, lambda s: {"input_ids": [1] + [6] * len(s)}, None, torch.device("cpu"))


def test_optimizer_batches_drop_the_last_short_batch_like_the_runner():
    """DanLing's runner trains with drop_last=True and counts floor(n / batch) scheduler steps per epoch."""
    batches = cr.optimizer_batches(70, 32, np.random.default_rng(0))
    assert [len(b) for b in batches] == [32, 32] == [32] * cr.train_steps_per_epoch(70, 32)
    used = np.concatenate(batches).tolist()
    assert len(set(used)) == 64 and set(used) <= set(range(70))  # each index at most once
    assert [len(b) for b in cr.optimizer_batches(64, 32, np.random.default_rng(0))] == [32, 32]
    assert cr.optimizer_batches(31, 32, np.random.default_rng(0)) == [] and cr.train_steps_per_epoch(31, 32) == 0
    # evaluation and the eval-pass timing still see every sequence
    assert cr.simulate_seconds((1.0, 0.0, 0.0), [10] * 70, 10 ** 6) == 1.0
    assert cr.simulate_seconds((1.0, 0.0, 0.0), [10] * 70, 10 ** 6, batch_size=32) == 2.0  # two kept batches


def test_overrides_rename_the_recipe_so_variants_never_share_a_file(tmp_path):
    base = cr.RECIPES["runner_default"]
    assert cr.with_overrides(base) == base and cr.with_overrides(base, "fp32", 1024) == base  # recipe values
    bf16 = cr.with_overrides(base, precision="bf16")
    assert bf16.name == "runner_default_bf16" and bf16.precision == "bf16"
    both = cr.with_overrides(base, precision="bf16", max_train_length=768)
    assert both.name == "runner_default_crop768_bf16" and both.max_train_length == 768
    names = {cr.result_path(tmp_path, "rinalmo-mega", r, False).name
             for r in (base, bf16, both, cr.with_overrides(base, max_train_length=768))}
    assert names == {"rinalmo-mega__runner_default__s1016.json", "rinalmo-mega__runner_default_bf16__s1016.json",
                     "rinalmo-mega__runner_default_crop768_bf16__s1016.json",
                     "rinalmo-mega__runner_default_crop768__s1016.json"}
    # a programmatic bf16 recipe without the suffix still gets its own file
    raw = replace(base, precision="bf16")
    assert (cr.result_path(tmp_path, "rinalmo-mega", raw, True).name
            == "rinalmo-mega__runner_default_bf16__s1016__smoke.json")


def test_micro_batches_respect_the_area_budget_and_keep_every_index():
    lengths = [10, 50, 20, 20, 100, 5, 30]
    groups = cr.micro_batches(range(len(lengths)), lengths, max_area=60 * 60)
    assert sorted(i for g in groups for i in g) == list(range(len(lengths)))
    for g in groups:
        assert len(g) == 1 or len(g) * max(lengths[i] for i in g) ** 2 <= 3600
    assert [4] in groups  # longer than the budget: alone


# ------------------------------------------------------------------------------- equivalence with MultiMolecule


def test_build_model_is_a_polymodel_with_the_unet_head(tiny_backbone):
    from multimolecule.modules import PolyModel
    from multimolecule.modules.heads import ContactPredictionUNetHead

    model = cr.build_model(tiny_backbone)
    assert isinstance(model, PolyModel)
    assert isinstance(model.heads[cr.TASK], ContactPredictionUNetHead)


def test_bce_sum_over_cells_equals_the_multimolecule_criterion(tiny_backbone):
    model = cr.build_model(tiny_backbone).eval()
    ids, labels, _ = cr.encode([record(0, 4, 8), record(1, 7, 9)], fake_tokenizer, None, torch.device("cpu"))
    with torch.no_grad():
        theirs = model(ids, **{cr.TASK: labels})[cr.TASK].loss
        logits = cr.contact_logits(model, ids)
    n_cells = sum(t.numel() for t in labels.unbind())
    assert torch.allclose(cr.bce_sum(logits, labels.unbind()) / n_cells, theirs, atol=1e-6)


def test_micro_batch_accumulation_reproduces_the_full_batch_gradient(tiny_backbone):
    model = cr.build_model(tiny_backbone).eval()  # eval: no dropout, so both passes see the same function
    recs = [record(0, 4, 8), record(1, 7, 9), record(2, 5, 4), record(3, 9, 6)]
    ids, labels, _ = cr.encode(recs, fake_tokenizer, None, torch.device("cpu"))
    model(ids, **{cr.TASK: labels})[cr.TASK].loss.backward()
    full = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    lengths = [len(r.seq) for r in recs]
    n_cells = float(sum(L ** 2 for L in lengths))
    groups = cr.micro_batches(range(4), lengths, max_area=2 * 24 ** 2)
    assert len(groups) > 1
    for g in groups:
        gi, gl, _ = cr.encode([recs[i] for i in g], fake_tokenizer, None, torch.device("cpu"))
        (cr.bce_sum(cr.contact_logits(model, gi), gl.unbind()) / n_cells).backward()
    for name, grad in full.items():
        assert torch.allclose(model.get_parameter(name).grad, grad, rtol=1e-4, atol=1e-6), name


def test_their_pair_scores_match_rna_secondary_structure_metrics():
    from multimolecule.metrics.rna.secondary_structure import RnaSecondaryStructureMetrics

    torch.manual_seed(0)
    meters = RnaSecondaryStructureMetrics(threshold=0.5)
    rows = []
    for length in (20, 31, 47):
        logit = torch.randn(length, length) * 3 - 2
        logit = (logit + logit.T) / 2
        target = torch.zeros(length, length, dtype=torch.long)
        for k in range(length // 4):
            target[k, length - 1 - k] = target[length - 1 - k, k] = 1
        seq = "".join(np.random.default_rng(length).choice(list("ACGU"), length))
        meters.update(logit.sigmoid(), target, sequences=seq)
        rows.append(cr.their_pair_scores(logit, target))
    for key in ("f1", "precision", "recall", "mcc"):
        assert math.isclose(np.mean([r[key] for r in rows]), meters[f"binary_{key}"].avg, rel_tol=1e-6), key


def test_their_pair_scores_are_nan_without_true_or_predicted_pairs():
    s = cr.their_pair_scores(torch.full((12, 12), -5.0), torch.zeros(12, 12, dtype=torch.long))
    assert math.isnan(s["f1"]) and s["n_pred"] == 0 and s["n_true"] == 0
    assert cr.nan_to_none(s["f1"]) is None


def test_their_metric_counts_every_cell_above_threshold_but_ours_decodes_one_partner():
    target = torch.zeros(10, 10, dtype=torch.long)
    target[0, 9] = target[9, 0] = 1
    logit = torch.full((10, 10), -5.0)
    logit[0, 9] = logit[9, 0] = 4.0
    logit[0, 8] = logit[8, 0] = 2.0  # a second partner for base 0
    theirs = cr.their_pair_scores(logit, target)
    assert theirs["n_pred"] == 2 and math.isclose(theirs["f1"], 2 / 3, rel_tol=1e-6)
    ours = cr.our_pair_scores(logit, cr.true_pairs(target.numpy().astype(bool)))
    assert ours["f1_ours"] == 1.0


def test_summarize_skips_undefined_f1_and_ood_mean_needs_all_three():
    rows = [{"f1": 0.5, "precision": 1.0, "recall": 0.25, "mcc": 0.4, "f1_ours": 0.5, "f1_ours_shift": 0.6},
            {"f1": None, "precision": None, "recall": None, "mcc": None, "f1_ours": 1.0, "f1_ours_shift": 1.0}]
    s = cr.summarize(rows)
    assert s["f1"] == 0.5 and s["n_f1_undefined"] == 1 and s["f1_ours"] == 0.75
    assert cr.ood_mean({"GenA": {"f1": 0.1}, "GenC": {"f1": 0.2}}, "f1") is None
    assert math.isclose(cr.ood_mean({"GenA": {"f1": 0.1}, "GenC": {"f1": 0.2}, "GenF": {"f1": 0.3}}, "f1"), 0.2)
    assert math.isclose(cr.ood_mean({s: {"f1_author": v} for s, v in zip(cr.OOD_SPLITS, (0.1, 0.2, 0.6))}), 0.3)


def test_optimizer_groups_follow_pretrained_ratio(tiny_backbone):
    model = cr.build_model(tiny_backbone)
    opt = cr.make_optimizer(model, cr.RECIPES["runner_default"])
    assert {g["lr"] for g in opt.param_groups} == {1e-3}
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(model.parameters()))
    opt = cr.make_optimizer(model, cr.RECIPES["runner_readme"])
    assert sorted(g["lr"] for g in opt.param_groups) == pytest.approx([1e-6, 1e-6, 1e-4, 1e-4])


def test_scheduler_warms_up_then_decays_to_zero(tiny_backbone):
    model = cr.build_model(tiny_backbone)
    recipe = cr.RECIPES["runner_default"]
    opt = cr.make_optimizer(model, recipe)
    sched = cr.make_scheduler(opt, 100, recipe)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < 1e-3 / 4 and max(lrs) > 0.95e-3 and lrs[-1] < 1e-4
    assert int(np.argmax(lrs)) <= 6  # 5% warmup


# ------------------------------------------------------------------------------------ timing and overlap


def test_micro_batch_cost_fit_recovers_known_coefficients():
    cells = [(32, 1), (32, 8), (64, 4), (128, 1), (128, 2), (256, 1)]
    true = (0.05, 0.01, 2e-6)
    secs = [true[0] + true[1] * n + true[2] * n * L * L for L, n in cells]
    fit = cr.fit_micro_batch_cost(cells, secs)
    assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12) for a, b in zip(fit, true))


def test_gpu_hour_estimate_follows_the_run_grouping():
    coef = (0.1, 0.0, 0.0)  # every micro-batch costs 0.1 s
    lengths = [100] * 64
    # area 2 * 100^2: two sequences per micro-batch -> 16 micro-batches per 32-sequence batch, 2 batches
    assert math.isclose(cr.simulate_seconds(coef, lengths, 2 * 100 ** 2, 32, opt_step_s=0.5), 2 * (16 * 0.1 + 0.5))
    assert math.isclose(cr.simulate_seconds(coef, lengths, 4 * 100 ** 2), 16 * 0.1)  # eval: one sorted pass
    est = cr.estimate_gpu_hours(coef, coef, 0.5, lengths, [100] * 8, [100] * 16, 3, 32, 2 * 100 ** 2)
    expected = 3 * (2 * (16 * 0.1 + 0.5) + 4 * 0.1) + (8 * 0.1 + 4 * 0.1)
    assert math.isclose(est["total_h"] * 3600, expected)


def test_exact_overlap_normalises_case_and_t():
    splits = {"GenA": [Record("a", "acgt", "....", "RF1", "", "GenA"), Record("b", "GGGG", "....", "RF2", "", "GenA")]}
    out = cr.exact_overlap(splits, ["ACGU", "CCCC"])
    assert out["GenA"]["n_exact_in_reference"] == 1 and out["GenA"]["families_hit"] == ["RF1"]


# ---------------------------------------------------------------------------------------------- end to end


def write_snapshot(path, rng):
    """A synthetic CHANRG snapshot: train.parquet, validation.parquet, test.parquet (Test/GenA/GenC/GenF)."""
    def rows(split, n, start):
        out = {k: [] for k in ("id", "sequence", "secondary_structure", "family", "clan", "split")}
        for i in range(n):
            stem, loop = int(rng.integers(3, 7)), int(rng.integers(4, 9))
            seq, ss = hairpin(stem, loop)
            out["id"].append(f"{split}{start + i}")
            out["sequence"].append(seq)
            out["secondary_structure"].append(ss)
            out["family"].append(f"RF{i % 3:05d}")
            out["clan"].append("None")
            out["split"].append(split)
        return out

    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows("Train", 40, 0)), path / "train.parquet")
    pq.write_table(pa.table(rows("Validation", 8, 0)), path / "validation.parquet")
    test = {k: [] for k in ("id", "sequence", "secondary_structure", "family", "clan", "split")}
    for split in cr.EVAL_SPLITS:
        for k, v in rows(split, 6, 0).items():
            test[k].extend(v)
    pq.write_table(pa.table(test), path / "test.parquet")


def test_run_reproduction_end_to_end_writes_one_complete_json(tmp_path, tiny_backbone):
    snap = tmp_path / "snap"
    write_snapshot(snap, np.random.default_rng(0))
    recipe = cr.Recipe("tiny", lr=1e-3, weight_decay=1e-2, pretrained_ratio=None, epochs=2, batch_size=8,
                       max_train_length=16, max_eval_length=1024)
    out = tmp_path / "out"
    path = cr.run_reproduction("rinalmo-mega", recipe, snapshot=snap, out_dir=out, smoke=True,
                               limits=Limits(), max_area=3 * 16 ** 2, device=torch.device("cpu"),
                               backbone=tiny_backbone, tokenizer=fake_tokenizer, full_metrics=True)
    data = json.loads(path.read_text())
    assert path.name == "rinalmo-mega__tiny__s1016__smoke.json"
    assert data["recipe"]["lr"] == 1e-3 and data["data"]["Train"]["n_cropped"] > 0
    assert len(data["history"]) == 2 and data["history"][0]["optimizer_steps"] == 5
    assert data["best_epoch"] in (0, 1) and data["published_f1"]["Test"] == 0.7122
    for split in cr.EVAL_SPLITS:
        assert data["splits"][split]["n"] == 6 and len(data["per_sequence"][split]) == 6
        row = data["per_sequence"][split][0]
        assert {"id", "family", "length", "f1", "precision", "recall", "mcc", "f1_ours", "f1_ours_shift"} <= set(row)
        assert "topology_f1" in data["full_metrics"][split]
    assert set(data["ood_mean"]) == {"f1_author", "f1", "f1_ours"}
    assert data["max_area"] == 3 * 16 ** 2 and data["head"]["dropout"] == 0.0 and "num_layers" not in data["head"]
    assert not list(out.glob("*.tmp*"))
    mtime = path.stat().st_mtime_ns
    cr.run_reproduction("rinalmo-mega", recipe, snapshot=snap, out_dir=out, smoke=True, device=torch.device("cpu"),
                        backbone=tiny_backbone, tokenizer=fake_tokenizer)
    assert path.stat().st_mtime_ns == mtime  # skipped: the file exists
    with pytest.raises(ValueError, match="less than one batch"):
        cr.run_reproduction("rinalmo-mega", replace(recipe, name="big", batch_size=64), snapshot=snap,
                            out_dir=out, smoke=True, device=torch.device("cpu"), backbone=tiny_backbone,
                            tokenizer=fake_tokenizer)


def test_trial_takes_the_longest_batch_first_and_writes_no_run_file(tmp_path, tiny_backbone):
    snap = tmp_path / "snap"
    write_snapshot(snap, np.random.default_rng(1))
    recipe = cr.Recipe("tiny", lr=1e-3, weight_decay=1e-2, pretrained_ratio=None, epochs=2, batch_size=8,
                       max_train_length=16)
    out = tmp_path / "out"
    path = cr.run_trial("rinalmo-mega", recipe, 3, snapshot=snap, out_dir=out, max_area=2 * 16 ** 2,
                        device=torch.device("cpu"), backbone=tiny_backbone, tokenizer=fake_tokenizer)
    assert path.name == "trial__rinalmo-mega__tiny__ma512__3steps.json"
    assert [p.name for p in out.iterdir()] == [path.name]
    data = json.loads(path.read_text())
    assert [r["step"] for r in data["steps"]] == [0, 1, 2] and data["fits"] is True
    assert data["steps"][0]["lengths"][0] == 16  # the longest (cropped) sequences come first
    assert data["median_seconds_per_step"] > 0 and data["peak_gb"] is None  # CPU


# ----------------------------------------------------------------- the CHANRG author's recipe (the authors of CHANRG)


def test_chanrg_author_recipe_is_the_default_and_matches_the_statement():
    r = cr.RECIPES["chanrg_author"]
    assert cr.DEFAULT_RECIPE == "chanrg_author"
    assert (r.lr, r.weight_decay, r.pretrained_ratio, r.epochs, r.seed) == (1e-5, 0.01, None, 20, 1016)
    assert (r.warmup_ratio, r.cooldown_ratio, r.final_lr, r.precision) == (0.05, 0.2, 0.0, "bf16")
    assert (r.max_train_length, r.train_long, r.max_eval_length) == (1000, "drop", None)
    assert (r.head_type, r.unet_layers, r.head_dropout, r.selection) == ("contact.logits.unet", 8, 0.0, "val_loss")
    assert "authors of CHANRG" in r.source
    sizes = {m: cr.for_model(r, m).batch_size for m in cr.MODEL_REPOS}
    assert sizes == {"rinalmo-giga": 2, "rinalmo-mega": 4, "rinalmo-micro": 8, "ernierna": 8, "rnafm": 8}
    assert dict(r.batch_size_by_model)["aido.rna"] == 2
    with pytest.raises(ValueError, match="no batch size"):
        cr.for_model(r, "some-other-backbone")
    for old in ("runner_default", "runner_readme"):  # kept for the record, marked superseded
        assert cr.RECIPES[old].source.startswith("SUPERSEDED")
        assert cr.for_model(cr.RECIPES[old], "rinalmo-mega") == cr.RECIPES[old]


def test_author_recipe_file_names(tmp_path):
    r = cr.RECIPES["chanrg_author"]
    assert cr.result_path(tmp_path, "rinalmo-mega", r, False).name == "rinalmo-mega__chanrg_author__s1016.json"
    fp32 = cr.with_overrides(r, precision="fp32")
    assert fp32.name == "chanrg_author_fp32"
    assert cr.result_path(tmp_path, "rinalmo-mega", replace(r, precision="fp32"), False).name == \
        "rinalmo-mega__chanrg_author_fp32__s1016.json"
    short = cr.with_overrides(r, max_train_length=900)
    assert short.name == "chanrg_author_max900" and short.train_long == "drop"
    assert (cr.result_path(tmp_path, "rinalmo-mega", short, False).name
            == "rinalmo-mega__chanrg_author_max900__s1016.json")
    assert cr.with_overrides(r, "bf16", 1000) == r


def test_author_head_is_an_eight_layer_product_unet_without_dropout(tiny_backbone):
    """Pair features = h_i * h_j of the final hidden states (special tokens removed), then UNet(num_layers=8)
    (4 down + 4 up), one binary output channel, dropout 0."""
    model = cr.build_recipe_model(tiny_backbone, cr.RECIPES["chanrg_author"]).eval()
    head = model.heads[cr.TASK]
    assert len(head.decoder.encoder.layers) == 4 and len(head.decoder.decoder.layers) == 4
    assert head.dropout.p == 0.0 and head.num_labels == 1 and head.decoder.prediction.out_features == 1
    assert cr.head_config("contact.logits.unet", 8, 0.0) == {"type": "contact.logits.unet", "num_labels": 1,
                                                             "problem_type": "binary", "dropout": 0.0,
                                                             "num_layers": 8}
    seen = {}
    def grab_hidden(module, args, kwargs):
        seen.setdefault("hidden", (args[0] if args else kwargs["outputs"])["last_hidden_state"])

    head.register_forward_pre_hook(grab_hidden, with_kwargs=True)
    head.decoder.register_forward_pre_hook(lambda m, args: seen.setdefault("pair", args[0]))
    ids, _, _ = cr.encode([record(0, 6, 8)], fake_tokenizer, None, torch.device("cpu"))
    with torch.no_grad():
        logits = cr.contact_logits(model, ids)
    hidden = seen["hidden"]
    hidden = (hidden.tensor if hasattr(hidden, "tensor") else hidden)[0, 1:-1]  # drop <cls>, <eos>
    pair = seen["pair"]
    pair = (pair.tensor if hasattr(pair, "tensor") else pair)[0]
    assert pair.shape == (20, 20, 32) and logits[0].shape == (20, 20)
    assert torch.allclose(pair, hidden[:, None, :] * hidden[None, :, :], atol=1e-6)


def test_author_schedule_has_5_percent_warmup_and_20_percent_cooldown(tiny_backbone):
    recipe = cr.RECIPES["chanrg_author"]
    opt = cr.make_optimizer(cr.build_model(tiny_backbone), recipe)
    assert {g["lr"] for g in opt.param_groups} == {1e-5} and {g["weight_decay"] for g in opt.param_groups} == {0.01}
    sched = cr.make_scheduler(opt, 1000, recipe)
    assert (sched.warmup_steps, sched.cooldown_steps) == (50, 200)
    lrs = []
    for _ in range(1000):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert int(np.argmax(lrs)) in (49, 50) and max(lrs) == pytest.approx(1e-5, rel=0.01) and lrs[-1] < 1e-7


def test_author_data_drops_long_training_sequences_and_keeps_every_eval_row():
    recs = {"Train": [record(0, 4, 4), record(1, 10, 10), record(2, 3, 5), record(3, 12, 4)],  # 12, 30, 11, 28
            "Validation": [record(4, 4, 4, "Validation"), record(5, 10, 10, "Validation")]}
    for split in cr.EVAL_SPLITS:
        recs[split] = [record(10, 4, 4, split), record(11, 30, 40, split)]  # 12 and 100 nt
    recipe = replace(cr.RECIPES["chanrg_author"], max_train_length=20, max_val_length=20)
    data, stats = cr.prepare_data(recs, recipe, Limits())
    assert [r.id for r in data["Train"]] == ["r0", "r2"]
    assert stats["Train"] == {"n_in": 4, "n_kept": 2, "n_dropped_long": 2, "n_cropped": 0, "n_used": 2}
    assert cr.train_lengths_of(data["Train"], recipe) == [12, 11]  # nothing cropped
    assert [r.id for r in data["Validation"]] == ["r4"]
    for split in cr.EVAL_SPLITS:  # full length: no cap
        assert len(data[split]) == 2 and stats[split]["n_dropped_long"] == 0


def test_author_f1_excludes_no_reference_sequences_and_scores_missing_predictions_zero():
    assert cr.author_f1(float("nan"), 0, 0) is None  # no reference, no prediction: excluded
    assert cr.author_f1(0.0, 0, 3) is None  # no reference but predictions: excluded too (MultiMolecule: F1 0)
    assert cr.author_f1(0.0, 4, 0) == 0.0 and cr.author_f1(0.5, 4, 2) == 0.5
    target = torch.zeros(10, 10, dtype=torch.long)
    target[0, 9] = target[9, 0] = 1
    silent = cr.their_pair_scores(torch.full((10, 10), -5.0), target)  # reference pairs, nothing predicted
    assert silent["n_pred"] == 0 and silent["f1"] == 0.0 and silent["f1_author"] == 0.0
    noisy = torch.full((10, 10), -5.0)
    noisy[2, 7] = noisy[7, 2] = 3.0
    no_ref = cr.their_pair_scores(noisy, torch.zeros(10, 10, dtype=torch.long))  # predictions, no reference
    assert no_ref["f1"] == 0.0 and no_ref["f1_author"] is None
    rows = [{"f1": 0.8, "f1_author": 0.8, "n_true": 3}, {"f1": 0.0, "f1_author": 0.0, "n_true": 2},
            {"f1": 0.0, "f1_author": None, "n_true": 0}, {"f1": None, "f1_author": None, "n_true": 0}]
    s = cr.summarize(rows, {"n_excluded_oom": 1, "excluded_oom_ids": ["x"], "n_excluded_too_long": 0,
                            "excluded_too_long_ids": []})
    assert s["f1_author"] == pytest.approx(0.4) and s["n_f1_author"] == 2 and s["n_no_reference"] == 2
    assert s["f1"] == pytest.approx(0.8 / 3)  # MultiMolecule 0.2.3 meters: only the NaN row is skipped
    assert s["n_excluded_oom"] == 1 and "excluded_oom_ids" not in s


def oom_forward(limit: int, calls: list):
    """contact_logits, except that any forward holding a sequence longer than `limit` nt raises CUDA OOM."""
    def forward(model, ids):
        lengths = [len(t) - 2 for t in ids.unbind()]
        calls.append(lengths)
        if max(lengths) > limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (mocked)")
        return cr.contact_logits(model, ids)
    return forward


def test_evaluate_excludes_out_of_memory_sequences_and_keeps_the_rest(tiny_backbone):
    model = cr.build_model(tiny_backbone)
    recs = [record(0, 4, 8, "GenA"), record(1, 20, 20, "GenA"), record(2, 5, 4, "GenA"), record(3, 7, 9, "GenA")]
    calls = []
    loss, rows, excl = cr.evaluate(model, recs, fake_tokenizer, 10 ** 6, torch.device("cpu"), "fp32",
                                   cr.make_score_test(None), forward=oom_forward(40, calls))
    assert calls[0] == [60, 23, 16, 14]  # one group first (longest first) ...
    assert sorted(calls[1:]) == [[14], [16], [23], [60]]  # ... then one sequence at a time
    assert excl == {"n_excluded_oom": 1, "excluded_oom_ids": ["r1"], "n_excluded_too_long": 0,
                    "excluded_too_long_ids": []}
    assert [r["id"] for r in rows] == ["r0", "r2", "r3"]  # input order, the OOM sequence has no row
    ref_loss, ref_rows, _ = cr.evaluate(model, [recs[i] for i in (0, 2, 3)], fake_tokenizer, 1,
                                        torch.device("cpu"), "fp32", cr.make_score_test(None))
    assert [r["f1"] for r in rows] == [r["f1"] for r in ref_rows]
    assert loss == pytest.approx(ref_loss)  # the loss covers the scored sequences only
    # a sequence past a learned position table is not run at all
    calls.clear()
    _, rows, excl = cr.evaluate(model, recs, fake_tokenizer, 10 ** 6, torch.device("cpu"), "fp32",
                                cr.make_score_test(None), forward=oom_forward(10 ** 6, calls), max_length=30)
    assert excl["excluded_too_long_ids"] == ["r1"] and excl["n_excluded_oom"] == 0 and len(rows) == 3
    assert all(max(c) <= 30 for c in calls)


def test_metric_suite_counts_a_retried_sequence_once(tiny_backbone):
    """An out-of-memory error while scoring the second sequence of a group: the group is retried one sequence at
    a time, and the queued MultiMolecule suite updates of the failed attempt are dropped."""
    model = cr.build_model(tiny_backbone)
    recs = [record(0, 4, 8, "GenA"), record(2, 5, 4, "GenA"), record(3, 7, 9, "GenA")]
    suites = cr.full_metric_suites(["GenA"])
    inner = cr.make_score_test(suites)
    calls = {"n": 0}

    def flaky(rec, logit, label, cmap):
        row = inner(rec, logit, label, cmap)
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (mocked)")
        return row

    flaky.flush, flaky.drop = inner.flush, inner.drop
    _, rows, excl = cr.evaluate(model, recs, fake_tokenizer, 10 ** 6, torch.device("cpu"), "fp32", flaky)
    assert len(rows) == 3 and excl["n_excluded_oom"] == 0 and calls["n"] == 5  # 2 in the failed group, then 3
    assert suites["GenA"]["binary_f1"].count == 3


def test_model_max_length_follows_the_position_embedding(tiny_backbone):
    from types import SimpleNamespace

    def fake(kind):
        module = torch.nn.Module()
        module.config = SimpleNamespace(position_embedding_type=kind, max_position_embeddings=1026)
        return module

    assert cr.model_max_length(fake("absolute")) == 1024  # RNA-FM
    assert cr.model_max_length(fake("sinusoidal")) is None  # ERNIE-RNA: extended on the fly
    assert cr.model_max_length(fake("rotary")) is None
    assert cr.model_max_length(cr.build_model(tiny_backbone)) is None  # RiNALMo: rotary


def write_author_snapshot(path, rng):
    """A synthetic CHANRG snapshot for the author recipe: every sequence >= 16 nt (an 8-layer U-Net halves the map
    four times), Train lengths 16-40 (cap 30 in the test), one Test row without pairs, one 80-nt GenA row."""
    cols = ("id", "sequence", "secondary_structure", "family", "clan", "split")

    def rows(split, n):
        out = {k: [] for k in cols}
        for i in range(n):
            stem, loop = int(rng.integers(4, 13)), int(rng.integers(8, 15))
            seq, ss = hairpin(stem, loop)
            for k, v in zip(cols, (f"{split}{i}", seq, ss, f"RF{i % 3:05d}", "None", split)):
                out[k].append(v)
        return out

    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows("Train", 40)), path / "train.parquet")
    pq.write_table(pa.table(rows("Validation", 8)), path / "validation.parquet")
    test = {k: [] for k in cols}
    for split in cr.EVAL_SPLITS:
        for k, v in rows(split, 5).items():
            test[k].extend(v)
    extra = [("Test_nopair", "A" * 20, "." * 20, "Test"), ("GenA_long", *hairpin(30, 20), "GenA")]
    for rid, seq, ss, split in extra:
        for k, v in zip(cols, (rid, seq, ss, "RF00009", "None", split)):
            test[k].append(v)
    pq.write_table(pa.table(test), path / "test.parquet")


def test_author_recipe_end_to_end_drops_long_training_rows_and_logs_oom_exclusions(tmp_path, tiny_backbone,
                                                                                    monkeypatch):
    snap = tmp_path / "snap"
    write_author_snapshot(snap, np.random.default_rng(0))
    real = cr.contact_logits

    def contact_logits(model, ids):  # evaluation OOMs on the 80-nt GenA row; training never sees it
        if not model.training and max(len(t) for t in ids.unbind()) > 62:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (mocked)")
        return real(model, ids)

    monkeypatch.setattr(cr, "contact_logits", contact_logits)
    recipe = replace(cr.RECIPES["chanrg_author"], epochs=2, max_train_length=30, max_val_length=30)
    out = tmp_path / "out"
    path = cr.run_reproduction("rinalmo-mega", recipe, snapshot=snap, out_dir=out, smoke=True,
                               device=torch.device("cpu"), backbone=tiny_backbone, tokenizer=fake_tokenizer)
    data = json.loads(path.read_text())
    assert path.name == "rinalmo-mega__chanrg_author__s1016__smoke.json"
    assert data["recipe"]["batch_size"] == 4 and data["recipe"]["precision"] == "bf16" and data["max_area"] is None
    assert data["head"] == {"type": "contact.logits.unet", "num_labels": 1, "problem_type": "binary",
                            "dropout": 0.0, "num_layers": 8}
    train = data["data"]["Train"]
    assert train["n_dropped_long"] > 0 and train["n_cropped"] == 0
    assert train["n_used"] == 40 - train["n_dropped_long"]
    n_used = train["n_used"]
    assert data["history"][0]["optimizer_steps"] == n_used // 4 == data["history"][0]["micro_batches"]
    assert data["data"]["GenA"]["n_used"] == 6 and data["data"]["Test"]["n_used"] == 6  # full length: no row dropped
    assert data["excluded"]["GenA"]["excluded_oom_ids"] == ["GenA_long"]
    assert data["splits"]["GenA"]["n_excluded_oom"] == 1 and data["splits"]["GenA"]["n"] == 5
    assert data["splits"]["Test"]["n"] == 6 and data["splits"]["Test"]["n_no_reference"] == 1
    assert data["splits"]["Test"]["n_f1_author"] == 5
    nopair = next(r for r in data["per_sequence"]["Test"] if r["id"] == "Test_nopair")
    assert nopair["n_true"] == 0 and nopair["f1_author"] is None
    assert set(data["ood_mean"]) == {"f1_author", "f1", "f1_ours"}
    assert "val_f1_author" in data["history"][0] and data["best_epoch_by_val_f1_author"] in (0, 1)


def test_trial_uses_the_author_batch_of_the_longest_kept_sequences(tmp_path, tiny_backbone):
    snap = tmp_path / "snap"
    write_author_snapshot(snap, np.random.default_rng(2))
    recipe = replace(cr.RECIPES["chanrg_author"], max_train_length=30)
    out = tmp_path / "out"
    path = cr.run_trial("rinalmo-mega", recipe, 2, snapshot=snap, out_dir=out, device=torch.device("cpu"),
                        backbone=tiny_backbone, tokenizer=fake_tokenizer)
    assert path.name == "trial__rinalmo-mega__chanrg_author__2steps.json"
    data = json.loads(path.read_text())
    kept = sorted((len(r.seq) for r in cr.load_chanrg(snap)["Train"] if len(r.seq) <= 30), reverse=True)
    assert data["steps"][0]["lengths"] == kept[:4]  # the 4 longest kept sequences, one forward
    assert data["steps"][0]["micro_batches"] == 1 and data["recipe"]["batch_size"] == 4 and data["fits"]
    assert data["data"]["Train"]["n_dropped_long"] == sum(len(r.seq) > 30 for r in cr.load_chanrg(snap)["Train"])


def test_trial_records_an_out_of_memory_step_and_stops(tmp_path, tiny_backbone, monkeypatch):
    snap = tmp_path / "snap"
    write_author_snapshot(snap, np.random.default_rng(3))

    def contact_logits(model, ids):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (mocked)")

    monkeypatch.setattr(cr, "contact_logits", contact_logits)
    path = cr.run_trial("rinalmo-mega", replace(cr.RECIPES["chanrg_author"], max_train_length=30), 5,
                        snapshot=snap, out_dir=tmp_path, device=torch.device("cpu"), backbone=tiny_backbone,
                        tokenizer=fake_tokenizer, gradient_checkpoint=False)
    data = json.loads(path.read_text())
    assert data["fits"] is False and len(data["steps"]) == 1 and data["steps"][0]["oom"] is True
    assert data["median_seconds_per_step"] is None


# ------------------------------------------------------- fast path (--fast): the dense U-Net head is the same maths

FAST_LENGTHS = (16, 17, 23, 31, 40, 33)  # 16 = the shortest an 8-layer U-Net runs; odd, even and mixed lengths


def random_record(i: int, length: int, rng: np.random.Generator, split: str = "Train") -> Record:
    """A random sequence whose structure is a hairpin at a random offset inside an outer [ ] pair."""
    seq = "".join(rng.choice(list("ACGU"), length))
    stem = int(rng.integers(2, max(3, length // 5)))
    start = int(rng.integers(1, length - 2 * stem - 4))
    loop = int(rng.integers(3, length - start - 2 * stem))
    ss = list("." * start + "(" * stem + "." * loop + ")" * stem)
    ss += ["."] * (length - len(ss))
    ss[0] = "["
    ss[-1] = "]"
    return Record(f"f{i}", seq, "".join(ss), f"RF{i % 3:05d}", "None", split)


@pytest.fixture(scope="module")
def author_model(tiny_backbone):
    """chanrg_author's model (8-layer U-Net) on the tiny backbone, with every head parameter perturbed so that no
    zero-initialised weight (BottleneckBlock.norm3) hides a difference."""
    torch.manual_seed(0)  # the head's initial weights come from the global generator
    model = cr.build_recipe_model(tiny_backbone, cr.RECIPES["chanrg_author"])
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in model.heads.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen))
    return model


def fast_records(lengths=FAST_LENGTHS, seed: int = 0) -> list[Record]:
    rng = np.random.default_rng(seed)
    return [random_record(i, n, rng) for i, n in enumerate(lengths)]


def grads_of(model) -> dict:
    out = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out


def both_paths(model, recs, precision: str, overhead_cells: float = 300.0):
    """Logits, loss and gradients of one forward/backward, default path then fast path, same dropout seed."""
    device = torch.device("cpu")
    lengths = [len(r.seq) for r in recs]
    n_cells = float(sum(n * n for n in lengths))
    ids, labels, _ = cr.encode(recs, fake_tokenizer, None, device)
    torch.manual_seed(11)
    with cr.autocast(device, precision):
        old = cr.contact_logits(model, ids)
    old_loss = cr.bce_sum(old, labels.unbind()) / n_cells
    old_loss.backward()
    old_grads = grads_of(model)
    cache = cr.EncodeCache(fake_tokenizer, None, model.heads[cr.TASK])
    fids, flabels, flengths = cr.encode_fast(recs, cache, device)
    torch.manual_seed(11)
    with cr.autocast(device, precision):
        new = cr.contact_logits_fast(model, fids, flengths, overhead_cells=overhead_cells)
    new_loss = cr.bce_sum(new, flabels) / n_cells
    new_loss.backward()
    return old, new, old_loss, new_loss, old_grads, grads_of(model)


def max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| / max |a| (the absolute difference when a is 0)."""
    scale = float(a.abs().max())
    return float((a - b).abs().max()) / scale if scale else float((a - b).abs().max())


def test_encode_fast_gives_the_backbone_input_and_labels_of_encode(author_model):
    recs = fast_records()
    ids, labels, _ = cr.encode(recs, fake_tokenizer, 30, torch.device("cpu"))
    cache = cr.EncodeCache(fake_tokenizer, 30, author_model.heads[cr.TASK])
    (tokens, mask), flabels, lengths = cr.encode_fast(recs, cache, torch.device("cpu"))
    assert torch.equal(tokens, ids.tensor) and torch.equal(mask, ids.mask) and mask.dtype == ids.mask.dtype
    assert lengths == [min(len(r.seq), 30) for r in recs]
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(labels.unbind(), flabels))
    assert any(int(t.sum()) > 0 for t in flabels)
    assert cache.get(recs[0]) is cache.get(recs[0])  # tokenised once
    with torch.no_grad():  # the same backbone call PolyModel makes from the NestedTensor
        nested, _ = author_model.eval().backbone(ids, None, None)
        dense, _ = author_model.backbone(tokens, attention_mask=mask)
    assert torch.equal(nested["last_hidden_state"], dense["last_hidden_state"])


def test_dense_head_equals_the_nested_tensor_head_in_float64(author_model):
    """In float64 rounding vanishes: the dense masked head computes the same function and gradient."""
    import copy

    from rnaft.dense_unet import dense_head_logits, head_groups

    model = copy.deepcopy(author_model).double().train()
    recs = fast_records()
    lengths = [len(r.seq) for r in recs]
    ids, labels, _ = cr.encode(recs, fake_tokenizer, None, torch.device("cpu"))

    def loss_of(logits):
        return sum(torch.nn.functional.binary_cross_entropy_with_logits(x, y.double(), reduction="sum")
                   for x, y in zip(logits, labels.unbind())) / sum(n * n for n in lengths)

    torch.manual_seed(3)
    old = [t.squeeze(-1) for t in model(ids, **{cr.TASK: None})[cr.TASK].logits.unbind()]
    loss_of(old).backward()
    old_grads = grads_of(model)
    torch.manual_seed(3)
    hidden = model.backbone(ids, None, None)[0]["last_hidden_state"]
    new = [t.squeeze(-1) for t in dense_head_logits(model.heads[cr.TASK], hidden, lengths, head_groups(lengths, 300))]
    loss_of(new).backward()
    new_grads = grads_of(model)
    assert max(float((a - b).abs().max()) for a, b in zip(old, new)) < 1e-12
    assert set(old_grads) == set(new_grads) and len(old_grads) > 100
    assert max(max_rel(old_grads[n], new_grads[n]) for n in old_grads) < 1e-10


def test_fast_path_matches_the_default_path_in_fp32(author_model):
    """Odd / even / minimum lengths in one micro-batch: logits and loss to 1e-5 / 1e-6 relative, every gradient
    to 1e-5 of the largest gradient entry (the scale of the update) and to 1e-4 of its own largest entry.

    Eval mode: with backbone dropout on (seed 11) one ReLU input of this tiny model lands within 3 float32 ulps
    of zero (0.5517482 - 0.5517481 in float64), the two paths round it to opposite sides, and the gradient through
    that one cell differs (up to 1e-3 of the embedding gradient). Both are valid float32 results; float64 (above)
    shows the dropout-on computations are identical."""
    old, new, old_loss, new_loss, old_grads, new_grads = both_paths(author_model.eval(), fast_records(), "fp32")
    scale = max(float(t.abs().max()) for t in old)
    assert [t.shape for t in old] == [t.shape for t in new]
    assert max(float((a - b).abs().max()) for a, b in zip(old, new)) <= 1e-5 * scale
    assert math.isclose(float(old_loss), float(new_loss), rel_tol=1e-6)
    assert set(old_grads) == set(new_grads)
    grad_scale = max(float(g.abs().max()) for g in old_grads.values())
    for name, g in old_grads.items():  # fp32 rounding only (float64 above is exact)
        assert float((g - new_grads[name]).abs().max()) <= 1e-5 * grad_scale, name
        assert max_rel(g, new_grads[name]) <= 1e-4, name


def float64_reference(model, recs):
    """Logits and gradients of the default path in float64 (eval mode), the yardstick for rounding error."""
    import copy

    exact = copy.deepcopy(model).double().eval()
    ids, labels, _ = cr.encode(recs, fake_tokenizer, None, torch.device("cpu"))
    ref = [t.squeeze(-1) for t in exact(ids, **{cr.TASK: None})[cr.TASK].logits.unbind()]
    (sum(torch.nn.functional.binary_cross_entropy_with_logits(x, y.double(), reduction="sum")
         for x, y in zip(ref, labels.unbind())) / sum(len(r.seq) ** 2 for r in recs)).backward()
    return [t.detach() for t in ref], grads_of(exact)


def rounding_errors(logits, grads, ref, ref_grads) -> tuple[float, float]:
    """Max |logit - exact| and the global gradient error norm against the float64 reference."""
    logit_err = max(float((a.double() - r).abs().max()) for a, r in zip(logits, ref))
    grad_err = math.sqrt(sum(float((grads[n].double() - r).norm()) ** 2 for n, r in ref_grads.items()))
    return logit_err, grad_err


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_fast_path_is_as_accurate_as_the_default_path(author_model, precision):
    """Against a float64 run of the default path (eval mode: no dropout, so every run computes the same
    function), the fast path's logits and gradients are no further from the exact values than the default
    path's own, in fp32 and under bf16 autocast."""
    recs = fast_records()
    old, new, old_loss, new_loss, old_grads, new_grads = both_paths(author_model.eval(), recs, precision)
    ref, ref_grads = float64_reference(author_model, recs)
    old_logit_err, old_grad_err = rounding_errors(old, old_grads, ref, ref_grads)
    new_logit_err, new_grad_err = rounding_errors(new, new_grads, ref, ref_grads)
    assert new_logit_err <= 2 * old_logit_err + 1e-6
    assert new_grad_err <= 2 * old_grad_err + 1e-9
    if precision == "bf16":
        assert math.isclose(float(old_loss), float(new_loss), rel_tol=1e-3)
        assert new_grad_err <= 0.05 * math.sqrt(sum(float(g.norm()) ** 2 for g in ref_grads.values()))


def test_head_sub_batching_never_changes_a_logit(author_model):
    from rnaft.dense_unet import head_groups

    assert head_groups([40, 16, 33, 17], 1e9) == [[0, 2, 3, 1]]  # one call, longest first
    assert head_groups([40, 16, 33, 17], 0) == [[0], [2], [3], [1]]
    # cost sum(600 + n * S^2): {40, 33} and {17, 16} (4,978) beat every other contiguous split, e.g. 5,067 for
    # {40}, {33}, {17, 16} and 7,000 for one call
    assert head_groups([40, 16, 33, 17], 600) == [[0, 2], [3, 1]]
    recs = fast_records()
    cache = cr.EncodeCache(fake_tokenizer, None)
    ids, _, lengths = cr.encode_fast(recs, cache, torch.device("cpu"))
    model = author_model.eval()
    with torch.no_grad():
        one = cr.contact_logits_fast(model, ids, lengths, overhead_cells=1e12)
        each = cr.contact_logits_fast(model, ids, lengths, overhead_cells=0)
        alone = [cr.contact_logits_fast(model, cr.encode_fast([r], cache, torch.device("cpu"))[0])[0] for r in recs]
    for a, b, c in zip(one, each, alone):
        assert torch.allclose(a, b, atol=1e-5) and torch.allclose(a, c, atol=1e-5)


def test_masked_group_norm_gradient_is_the_analytic_one():
    from rnaft.dense_unet import _Grid, _MaskedGroupNorm

    torch.manual_seed(0)
    grid = _Grid(torch.tensor([5, 3, 6]), 6)
    x = torch.randn(3, 4, 6, 6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, dtype=torch.float64, requires_grad=True)
    n = grid.cells.double() * 4
    assert torch.autograd.gradcheck(lambda x, w, b: _MaskedGroupNorm.apply(x, grid.invalid, n, w, b, 1e-5), (x, w, b))
    y = _MaskedGroupNorm.apply(x, grid.invalid, n, w, b, 1e-5)
    for k, s in enumerate((5, 3, 6)):  # each sample: native GroupNorm of its own square, zeros elsewhere
        ref = torch.nn.functional.group_norm(x[k:k + 1, :, :s, :s], 1, w, b, 1e-5)[0]
        assert torch.allclose(y[k, :, :s, :s], ref, atol=1e-12)
        assert float(y[k].abs().sum()) == pytest.approx(float(ref.abs().sum()))


def test_fast_path_refuses_what_it_cannot_reproduce(tiny_backbone, author_model):
    with pytest.raises(ValueError, match="dropout"):
        cr.check_fast_path(cr.build_model(tiny_backbone, unet_layers=8, head_dropout=0.1), fake_tokenizer)
    with pytest.raises(ValueError, match="eos"):
        cr.check_fast_path(author_model, lambda s: {"input_ids": [1] + [6] * len(s) + [3]})
    cache = cr.EncodeCache(fake_tokenizer, None)
    ids, _, lengths = cr.encode_fast([record(0, 4, 7)], cache, torch.device("cpu"))  # 15 nt
    with pytest.raises(ValueError, match="shorter than 16"):
        cr.contact_logits_fast(author_model, ids, lengths)


STEP_RECORD_LENGTHS = (16, 17, 23, 31, 40, 33, 19, 26, 37, 21, 28, 35)
STEP_MAX_AREA = 2 * 32 ** 2  # splits every batch of train_steps into micro-batches


def train_steps(tiny_backbone, recs, fast: bool, steps: int = 3, dropout: bool = True, double: bool = False,
                fused: bool = False):
    """`steps` chanrg_author optimizer steps (fp32, lr 1e-3 so the weights move, batch 4, micro-batched) from
    fixed initial weights and seed; returns the final parameters, the per-step losses and the initial
    parameters. dropout False: eval mode (no backbone dropout); double: in float64 (default path only)."""
    recipe = replace(cr.RECIPES["chanrg_author"], lr=1e-3, precision="fp32")
    lengths = [len(r.seq) for r in recs]
    torch.manual_seed(5)
    model = cr.build_recipe_model(tiny_backbone, recipe)
    model = (model.double() if double else model).train(dropout)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = cr.make_optimizer(model, recipe, fused=fused)
    sched = cr.make_scheduler(opt, 100, recipe)
    cache = cr.EncodeCache(fake_tokenizer, recipe.max_train_length, model.heads[cr.TASK]) if fast else None
    cr.seed_everything(recipe.seed)
    losses = []
    for k in range(steps):
        loss, _ = cr.train_step(model, list(range(k, len(recs), steps)), recs, lengths, fake_tokenizer, opt, sched,
                                recipe, STEP_MAX_AREA, torch.device("cpu"), cache)
        losses.append(float(loss))
    return {n: p.detach().clone() for n, p in model.named_parameters()}, losses, start


def test_fast_training_steps_reproduce_the_default_parameters(tiny_backbone):
    """Three AdamW steps (lr 1e-3), micro-batched, backbone dropout on: the same losses, and parameters that
    agree to fp32 rounding as amplified by Adam's normalisation (a step moves a weight by up to ~lr = 1e-3)."""
    recs = fast_records(STEP_RECORD_LENGTHS)
    lengths = [len(r.seq) for r in recs]
    assert all(len(cr.micro_batches(range(k, 12, 3), lengths, STEP_MAX_AREA)) > 1 for k in range(3))
    old, old_losses, start = train_steps(tiny_backbone, recs, fast=False)
    new, new_losses, _ = train_steps(tiny_backbone, recs, fast=True)
    assert np.allclose(old_losses, new_losses, rtol=1e-6)
    assert max(float((p - start[n]).abs().max()) for n, p in old.items()) > 1e-3  # the weights moved
    for name, p in old.items():
        assert float((p - new[name]).abs().max()) <= 5e-5, name


def test_fast_training_steps_are_as_accurate_as_the_default_ones(tiny_backbone):
    """Without dropout, against the default path's float64 trajectory: after three steps the fast path's fp32
    parameters are no further from it than the default path's fp32 parameters."""
    recs = fast_records(STEP_RECORD_LENGTHS)
    exact, _, _ = train_steps(tiny_backbone, recs, fast=False, dropout=False, double=True)
    errors = {}
    for fast in (False, True):
        params, _, _ = train_steps(tiny_backbone, recs, fast=fast, dropout=False)
        errors[fast] = math.sqrt(sum(float((params[n].double() - p).norm()) ** 2 for n, p in exact.items()))
    assert errors[True] <= 2 * errors[False] + 1e-9


def test_run_reproduction_fast_records_the_switch_and_reproduces_the_history(tmp_path, tiny_backbone):
    snap = tmp_path / "snap"
    write_author_snapshot(snap, np.random.default_rng(4))
    recipe = replace(cr.RECIPES["chanrg_author"], epochs=2, max_train_length=30, max_val_length=30, precision="fp32")
    runs = {}
    for fast in (False, True):
        path = cr.run_reproduction("rinalmo-mega", recipe, snapshot=snap, out_dir=tmp_path / f"out{fast}",
                                   smoke=True, max_area=2 * 30 ** 2, device=torch.device("cpu"),
                                   backbone=tiny_backbone, tokenizer=fake_tokenizer, fast=fast)
        runs[fast] = json.loads(path.read_text())
    assert runs[True]["fast"] is True and runs[False]["fast"] is False and runs[True]["fused_adamw"] is False
    for a, b in zip(runs[False]["history"], runs[True]["history"]):
        assert a["optimizer_steps"] == b["optimizer_steps"] and a["micro_batches"] == b["micro_batches"]
        assert math.isclose(a["train_loss"], b["train_loss"], rel_tol=1e-5)
        assert math.isclose(a["val_loss"], b["val_loss"], rel_tol=1e-5)
    assert runs[False]["best_epoch"] == runs[True]["best_epoch"]
    path = cr.run_trial("rinalmo-mega", recipe, 2, snapshot=snap, out_dir=tmp_path, device=torch.device("cpu"),
                        backbone=tiny_backbone, tokenizer=fake_tokenizer, fast=True)
    assert path.name == "trial__rinalmo-mega__chanrg_author__fast__2steps.json"
    assert json.loads(path.read_text())["fast"] is True


def test_fused_adamw_is_opt_in_and_tracks_the_default_optimizer(tiny_backbone):
    recs = fast_records(STEP_RECORD_LENGTHS)
    plain, _, _ = train_steps(tiny_backbone, recs, fast=True, dropout=False)
    fused, _, _ = train_steps(tiny_backbone, recs, fast=True, dropout=False, fused=True)
    assert max(float((plain[n] - p).abs().max()) for n, p in fused.items()) <= 5e-5
    assert cr.make_optimizer(cr.build_model(tiny_backbone), cr.RECIPES["chanrg_author"]).defaults["fused"] is None


# CUDA only (skipped on CPU-only machines, e.g. the suite run with CUDA_VISIBLE_DEVICES="")
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture
def no_tf32():
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


@cuda_only
def test_on_cuda_the_fast_path_gives_the_exact_gradient(author_model, no_tf32):
    """Mixed lengths in one micro-batch, fp32 on the GPU, against the default path in float64 on the CPU."""
    import copy

    recs = fast_records((40, 33, 17, 23))
    ref, ref_grads = float64_reference(author_model, recs)
    model = copy.deepcopy(author_model).cuda().eval()
    device = torch.device("cuda", torch.cuda.current_device())
    ids, labels, lengths = cr.encode_fast(recs, cr.EncodeCache(fake_tokenizer, None), device)
    logits = cr.contact_logits_fast(model, ids, lengths)
    (cr.bce_sum(logits, labels) / sum(n * n for n in lengths)).backward()
    grads = {n: g.cpu() for n, g in grads_of(model).items()}
    logit_err, grad_err = rounding_errors([t.cpu() for t in logits], grads, ref, ref_grads)
    total = math.sqrt(sum(float(g.norm()) ** 2 for g in ref_grads.values()))
    assert logit_err <= 1e-5 * max(float(t.abs().max()) for t in ref) and grad_err <= 1e-5 * total


@cuda_only
@pytest.mark.xfail(reason="DanLing 0.4.11: NestedTensor conv_transpose2d has a wrong CUDA backward when the "
                          "elements differ in size (forward exact); the reason --fast exists besides speed",
                   strict=False)
def test_danling_nested_conv_transpose2d_backward_on_cuda_with_mixed_sizes():
    from danling import NestedTensor
    from multimolecule.modules.layers import SymmetricConvTranspose2d

    torch.manual_seed(0)
    conv = SymmetricConvTranspose2d(16, 8, 2, stride=2).cuda().double()
    xs = [torch.randn(16, s, s, dtype=torch.float64, device="cuda") for s in (9, 7, 5)]
    gs = [torch.randn(8, 2 * s, 2 * s, dtype=torch.float64, device="cuda") for s in (9, 7, 5)]
    ref = []
    for x, g in zip(xs, gs):
        x = x.clone().requires_grad_()
        (conv(x[None])[0] * g).sum().backward()
        ref.append(x.grad)
    ref_weight = conv.weight.grad.clone()
    conv.zero_grad()
    leaves = [x.clone().requires_grad_() for x in xs]
    out = conv(NestedTensor(leaves))
    sum((y * g).sum() for y, g in zip(out.unbind(), gs)).backward()
    assert all(torch.allclose(a.grad, b, atol=1e-10) for a, b in zip(leaves, ref))
    assert torch.allclose(conv.weight.grad, ref_weight, atol=1e-10)
