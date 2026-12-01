"""Tests for rnaft.train: batching, loss masking, schedule, optimizer groups and two short end-to-end runs."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rnaft import models, train
from rnaft.data import Example, load_split, write_split
from rnaft.head import raw_threshold
from rnaft.metrics import mean_f1
from rnaft.train import (
    PairModel,
    load_candidates,
    make_batches,
    make_optimizer,
    pair_loss,
    result_name,
    run_one,
    select_threshold,
    threshold_pairs,
    warmup_cosine,
    write_candidates_atomic,
)
from tests.test_models import tiny_backbone

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def synthetic_examples(n: int, seed: int) -> list[Example]:
    """Random sequences of 20-40 nt, each with one hairpin stem of 4-6 pairs."""
    rng = np.random.default_rng(seed)
    examples = []
    for k in range(n):
        length = int(rng.integers(20, 41))
        seq = "".join(rng.choice(list("ACGU"), length))
        stem = int(rng.integers(4, 7))
        pairs = np.array([[i, length - 1 - i] for i in range(stem)], dtype=np.int32)
        examples.append(Example(id=f"s{seed}_{k}", seq=seq, pairs=pairs))
    return examples


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for offset, split in enumerate(["train", "val", "test_id", "test_ood"]):
        write_split(synthetic_examples(20 if split == "train" else 8, offset), root / f"{split}.jsonl")
    return root


def test_make_batches_respects_budget_and_covers_all():
    lengths = [5, 50, 12, 12, 40, 7, 33, 50, 3]
    for rng in (None, np.random.default_rng(0)):
        batches = make_batches(lengths, 100, rng)
        assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
        assert all(len(b) * max(lengths[i] for i in b) <= 100 for b in batches)
    assert make_batches(lengths, 100) == make_batches(lengths, 100)
    assert make_batches(lengths, 100, np.random.default_rng(3)) == make_batches(lengths, 100, np.random.default_rng(3))
    assert make_batches([600], 100) == [[0]]  # a sequence longer than the budget still gets a batch


def test_loss_ignores_masked_entries():
    torch.manual_seed(0)
    lengths = torch.tensor([10, 6])
    logits = torch.randn(2, 10, 10)
    target = torch.zeros(2, 10, 10)
    target[0, 1, 8] = target[0, 8, 1] = 1
    base = pair_loss(logits, target, lengths)
    changed = logits.clone()
    changed[0, 2, 3] += 5  # |i - j| < 4
    changed[0, 8, 1] += 5  # lower triangle
    changed[1, 0, 8] += 5  # padding of the 6-nt sequence
    assert torch.allclose(pair_loss(changed, target, lengths), base)
    changed[0, 1, 8] += 5  # a valid upper-triangle entry
    assert not torch.allclose(pair_loss(changed, target, lengths), base)


def test_warmup_cosine_schedule():
    factor = warmup_cosine(100)
    assert factor(0) == pytest.approx(0.2) and factor(4) == pytest.approx(1.0)
    assert factor(52) == pytest.approx(0.5, abs=0.02)
    assert factor(100) == pytest.approx(0.0, abs=1e-9)


def test_optimizer_learning_rates(monkeypatch):
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)
    head_only = make_optimizer(PairModel(models.build_extractor("ernierna", "frozen_mix")), "frozen_mix", 3e-3)
    assert [g["lr"] for g in head_only.param_groups] == [3e-3, 3e-3]
    lora = make_optimizer(PairModel(models.build_extractor("ernierna", "lora")), "lora", 1e-4)
    assert [g["lr"] for g in lora.param_groups] == [train.HEAD_LR, 1e-4]
    frozen = make_optimizer(PairModel(models.build_extractor("ernierna", "frozen_last")), "frozen_last", 3e-4)
    assert [g["lr"] for g in frozen.param_groups] == [3e-4]  # no trainable extractor tensors


def check_result(path, arm, n_val=8, n_test=8):
    payload = json.loads(path.read_text())
    assert payload["config"]["arm"] == arm and payload["epochs_run"] == len(payload["curves"]) == 2
    assert payload["threshold"] in train.THRESHOLDS and 1 <= payload["best_epoch"] <= 2
    # calibrated threshold bookkeeping: raw equivalent, edge flag, val F1 over the whole grid at the kept state
    threshold = payload["threshold"]
    assert payload["threshold_raw"] == pytest.approx(raw_threshold(threshold, train.POS_WEIGHT))
    assert payload["threshold_at_edge"] == (threshold in (0.05, 0.95))
    by_t = payload["val_f1_by_threshold"]
    assert list(by_t) == [f"{t:g}" for t in train.THRESHOLDS] and len(by_t) == 19
    assert by_t == payload["curves"][payload["best_epoch"] - 1]["val_f1_by_threshold"]
    assert by_t[f"{threshold:g}"] == max(by_t.values())
    assert all(c["val_f1"] == max(c["val_f1_by_threshold"].values()) for c in payload["curves"])
    check_sidecar(path, payload)
    for split, n in [("val", n_val), ("test_id", n_test), ("test_ood", n_test)]:
        res = payload["results"][split]
        assert len(res["ids"]) == len(res["per_seq_f1"]) == len(res["per_seq_f1_shift"]) == n
        assert res["f1"] == pytest.approx(np.mean(res["per_seq_f1"]))
        assert 0.0 <= res["f1"] <= res["f1_shift"] <= 1.0
    for key in ("git_commit", "host", "gpu_name", "peak_mem_gb", "params", "wall_time_s"):
        assert key in payload
    return payload


def check_sidecar(path, payload):
    """The candidate sidecar holds every eval sequence and re-scores to the stored F1 at the chosen threshold."""
    cand_path = train.candidates_path(path)
    assert cand_path.name == f"{path.stem}.cand.npz" == payload["candidates_file"] and cand_path.exists()
    cands = load_candidates(cand_path)
    assert set(cands) == set(train.EVAL_SPLITS)
    data_root = Path(payload["config"]["data_root"])
    for split, seqs in cands.items():
        res = payload["results"][split]
        assert [seq_id for seq_id, _, _ in seqs] == res["ids"]
        examples = {ex.id: ex for ex in load_split(split, data_root)}
        trues = [examples[seq_id].pairs for seq_id in res["ids"]]
        preds = threshold_pairs([(pairs, logits) for _, pairs, logits in seqs], payload["threshold"])
        f1, per_seq = mean_f1(trues, preds)
        # logits are stored as float16, so a candidate within float16 rounding of the cut could flip
        assert f1 == pytest.approx(res["f1"], abs=1e-6)
        assert np.allclose(per_seq, res["per_seq_f1"], atol=1e-6)


def test_run_one_writes_json_and_skips_rerun(data_root, tmp_path, capsys):
    out = tmp_path / "runs"
    path = run_one("ernierna", "onehot", 3e-3, 0, data_root, out, max_epochs=2, device=DEVICE, git_commit="abc")
    assert path.name == result_name("ernierna", "onehot", 3e-3, 0) == "none__onehot__lr0.003__s0.json"
    payload = check_result(path, "onehot")
    assert payload["git_commit"] == "abc" and payload["config"]["model"] == "none"
    assert sorted(out.iterdir()) == [train.candidates_path(path), path]  # no temporary file left behind
    mtime = path.stat().st_mtime_ns
    capsys.readouterr()
    assert run_one("ernierna", "onehot", 3e-3, 0, data_root, out, max_epochs=2, device=DEVICE) == path
    assert "skip" in capsys.readouterr().out and path.stat().st_mtime_ns == mtime


def test_run_one_lora_on_tiny_backbone(data_root, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)
    path = run_one("rinalmo-mega", "lora", 1e-3, 1, data_root, tmp_path, max_epochs=2, subset=8, device=DEVICE)
    payload = check_result(path, "lora")
    assert payload["config"]["head_lr"] == train.HEAD_LR and payload["n_train"] == 8
    assert 0 < payload["params"]["trainable"] < payload["params"]["total"]


def test_threshold_grid_is_calibrated():
    assert train.THRESHOLDS == (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7,
                                0.75, 0.8, 0.85, 0.9, 0.95)
    assert select_threshold({0.05: 0.3, 0.25: 0.6, 0.3: 0.6, 0.95: 0.1}) == 0.25  # ties -> smaller
    # a candidate with logit ln(300) has calibrated probability 0.5
    cands = [(np.array([[0, 9], [1, 8]], dtype=np.int32), np.array([np.log(300) + 0.01, np.log(300) - 0.01]))]
    assert threshold_pairs(cands, 0.5)[0].tolist() == [[0, 9]]
    assert threshold_pairs(cands, 0.45)[0].tolist() == [[0, 9], [1, 8]]
    assert threshold_pairs(cands, 0.5, pos_weight=1.0)[0].tolist() == [[0, 9], [1, 8]]


def test_candidates_sidecar_round_trip(tmp_path):
    no_pairs = np.zeros((0, 2), np.int32)
    examples = [Example("a", "ACGU" * 3, no_pairs), Example("b", "GGGAAACCC", no_pairs), Example("c", "ACGUACGU", no_pairs)]
    cands = [
        (np.array([[0, 11], [2, 9]], dtype=np.int32), np.array([3.25, -1.5], dtype=np.float32)),
        (np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32)),  # no candidates
        (np.array([[1, 7]], dtype=np.int32), np.array([12.0], dtype=np.float32)),
    ]
    path = tmp_path / "x__y__lr0.001__s0.cand.npz"
    write_candidates_atomic(path, {"val": (examples, cands), "test_id": ([], [])}, threshold=0.25)
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]  # the temporary file was renamed
    loaded = load_candidates(path)
    assert set(loaded) == {"val", "test_id"} and loaded["test_id"] == []
    assert [seq_id for seq_id, _, _ in loaded["val"]] == ["a", "b", "c"]
    for (_, pairs, logits), (ref_pairs, ref_logits) in zip(loaded["val"], cands):
        assert pairs.dtype == np.int32 and pairs.tolist() == ref_pairs.tolist()
        assert np.allclose(logits, ref_logits)
    with np.load(path) as data:
        assert data["val_i"].dtype == np.int16 and data["val_logit"].dtype == np.float16
        assert data["val_offsets"].tolist() == [0, 2, 2, 3] and float(data["threshold"]) == 0.25
        assert float(data["pos_weight"]) == train.POS_WEIGHT


def test_git_commit_read_at_run_start(data_root, tmp_path, monkeypatch):
    """A code sync that rewrites rna/.git_commit while a run trains must not relabel the run."""
    commit_file = tmp_path / ".git_commit"
    commit_file.write_text("aaa111\n")
    monkeypatch.setattr(train, "GIT_COMMIT_FILE", commit_file)
    real_train_epoch = train.train_epoch

    def train_epoch_then_resync(*args, **kwargs):
        loss = real_train_epoch(*args, **kwargs)
        commit_file.write_text("bbb222\n")
        return loss

    monkeypatch.setattr(train, "train_epoch", train_epoch_then_resync)
    path = run_one("ernierna", "onehot", 1e-3, 0, data_root, tmp_path / "runs", max_epochs=1, device=DEVICE)
    assert json.loads(path.read_text())["git_commit"] == "aaa111"


# ---- CHANRG: several OOD splits, a train subsample, dataset in config and name ----------------------------

CHANRG_SPLITS = ("train", "val", "test_id", "test_genA", "test_genC", "test_genF")


@pytest.fixture
def chanrg_root(tmp_path):
    """Synthetic CHANRG-layout data: 30 train sequences over 3 families, 6 per eval split."""
    root = tmp_path / "chanrg"
    root.mkdir()
    for offset, split in enumerate(CHANRG_SPLITS):
        examples = synthetic_examples(30 if split == "train" else 6, 10 + offset)
        for k, ex in enumerate(examples):
            ex.meta = {"family": f"RF{k % 3}" if split == "train" else f"{split}_fam", "clan": None,
                       "architecture": None, "super_family": None}
        write_split(examples, root / f"{split}.jsonl")
    return root


def test_load_splits_subsample_then_subset(chanrg_root):
    splits = train.load_splits(chanrg_root, subset=None, dataset="chanrg", train_subsample=12)
    assert list(splits) == list(CHANRG_SPLITS)
    assert len(splits["train"]) == 12 and len(splits["test_genF"]) == 6
    assert {ex.meta["family"] for ex in splits["train"]} == {"RF0", "RF1", "RF2"}
    small = train.load_splits(chanrg_root, subset=5, eval_subset=2, dataset="chanrg", train_subsample=12)
    assert [ex.id for ex in small["train"]] == [ex.id for ex in splits["train"][:5]]
    assert all(len(small[name]) == 2 for name in CHANRG_SPLITS[1:])


def test_result_name_and_runs_dir():
    assert result_name("ernierna", "lora", 1e-4, 1) == "ernierna__lora__lr0.0001__s1.json"
    assert result_name("ernierna", "lora", 1e-4, 1, 30000) == "ernierna__lora__lr0.0001__s1__tr30000.json"
    assert train.default_runs_dir() == train.DEFAULT_OUT_DIR
    assert train.default_runs_dir("chanrg") == train.RNA_ROOT / "results" / "chanrg" / "runs"
    assert train.dataset_config("bprna", None) == {}


def test_run_one_chanrg(chanrg_root, tmp_path):
    out = tmp_path / "runs"
    path = run_one("ernierna", "onehot", 3e-3, 0, chanrg_root, out, max_epochs=2, device=DEVICE,
                   git_commit="abc", dataset="chanrg", train_subsample=12)
    assert path.name == "none__onehot__lr0.003__s0__tr12.json"
    payload = json.loads(path.read_text())
    config = payload["config"]
    assert config["dataset"] == "chanrg" and config["train_subsample"] == 12 and config["train_subsample_seed"] == 0
    assert config["ood_splits"] == ["test_genA", "test_genC", "test_genF"]
    assert config["eval_splits"] == list(CHANRG_SPLITS[1:]) and payload["n_train"] == 12
    assert list(payload["results"]) == list(CHANRG_SPLITS[1:])
    cands = load_candidates(train.candidates_path(path))
    assert set(cands) == set(CHANRG_SPLITS[1:])
    for split in CHANRG_SPLITS[1:]:
        res = payload["results"][split]
        assert res["n"] == 6 and [seq_id for seq_id, _, _ in cands[split]] == res["ids"]
        examples = {ex.id: ex for ex in load_split(split, chanrg_root)}
        preds = threshold_pairs([(p, s) for _, p, s in cands[split]], payload["threshold"])
        assert mean_f1([examples[i].pairs for i in res["ids"]], preds)[0] == pytest.approx(res["f1"], abs=1e-6)


def test_bprna_run_config_has_only_the_pilot_keys(data_root, tmp_path):
    """bpRNA run files keep the pilot's exact config keys (no dataset fields)."""
    path = run_one("ernierna", "onehot", 1e-3, 0, data_root, tmp_path, max_epochs=1, device=DEVICE)
    config = json.loads(path.read_text())["config"]
    assert set(config) == {"model", "arm", "lr", "head_lr", "seed", "max_epochs", "patience", "token_budget",
                           "subset", "eval_subset", "pos_weight", "weight_decay", "warmup_fraction", "grad_clip",
                           "thresholds", "threshold_space", "autocast", "lora", "data_root"}


def test_run_one_refuses_an_existing_file_of_another_dataset(data_root, chanrg_root, tmp_path):
    """An existing result file is skipped only if it holds a run of the same dataset (config.dataset; absent
    means bpRNA), so a CHANRG run pointed at a bpRNA runs directory can never silently succeed."""
    out = tmp_path / "runs"
    bprna = run_one("ernierna", "onehot", 1e-3, 0, data_root, out, max_epochs=1, device=DEVICE)
    assert "dataset" not in json.loads(bprna.read_text())["config"]
    with pytest.raises(ValueError, match="holds a 'bprna' run, not 'chanrg'"):
        run_one("ernierna", "onehot", 1e-3, 0, chanrg_root, out, max_epochs=1, device=DEVICE, dataset="chanrg")
    assert run_one("ernierna", "onehot", 1e-3, 0, data_root, out, max_epochs=1, device=DEVICE) == bprna  # skip
    # and the other way round: a bpRNA run must not skip on a CHANRG file of the same name
    chanrg = run_one("ernierna", "onehot", 1e-3, 1, chanrg_root, out, max_epochs=1, device=DEVICE, dataset="chanrg")
    with pytest.raises(ValueError, match="holds a 'chanrg' run, not 'bprna'"):
        run_one("ernierna", "onehot", 1e-3, 1, data_root, out, max_epochs=1, device=DEVICE)
    assert run_one("ernierna", "onehot", 1e-3, 1, chanrg_root, out, max_epochs=1, device=DEVICE,
                   dataset="chanrg") == chanrg


# ---- LP-FT: stage 1 = frozen_last, stage 2 = full from the stage-1 head ------------------------------------

def test_lp_ft_limits():
    assert train.lp_ft_limits() == ((30, 5), (30, 5))  # frozen_last's, then full's
    assert train.lp_ft_limits(2, None) == ((2, 5), (2, 5))
    assert train.LP_FT_HEAD_LR == 1e-3 and train.HEAD_LR == 1e-3


def test_lp_ft_stages(data_root, tmp_path, monkeypatch):
    """Stage 1 trains the head only and leaves the backbone unchanged; stage 2 starts from stage 1's best head
    and updates the backbone; the run file has both stages' curves, the boundary and stage 1's best val."""
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)
    stages = []
    real_fit = train.fit_stage
    real_make_optimizer = train.make_optimizer
    optimizers = []

    def spy_fit(net, *args, **kwargs):
        before = {n: p.detach().clone() for n, p in net.named_parameters()}
        trainable = {n for n, p in net.named_parameters() if p.requires_grad}
        out = real_fit(net, *args, **kwargs)
        stages.append((before, {n: p.detach().clone() for n, p in net.named_parameters()}, trainable, out))
        return out

    def spy_optimizer(net, arm, lr):
        opt = real_make_optimizer(net, arm, lr)
        optimizers.append((arm, [g["lr"] for g in opt.param_groups]))
        return opt

    monkeypatch.setattr(train, "fit_stage", spy_fit)
    monkeypatch.setattr(train, "make_optimizer", spy_optimizer)
    path = run_one("ernierna", "lp_ft", 1e-4, 0, data_root, tmp_path, max_epochs=2, device=DEVICE, git_commit="abc")
    assert path.name == "ernierna__lp_ft__lr0.0001__s0.json"
    (b1, a1, t1, s1), (b2, a2, t2, s2) = stages
    backbone = [n for n in b1 if n.startswith("extractor.backbone.")]
    head = [n for n in b1 if n.startswith("head.")]
    assert backbone and head and set(b1) == set(backbone) | set(head)
    # stage 1: only the head trains (head LR LP_FT_HEAD_LR, the frozen_last recipe); the backbone does not move
    assert t1 == set(head) and optimizers[0] == ("frozen_last", [train.LP_FT_HEAD_LR])
    assert all(torch.equal(b1[n], a1[n]) for n in backbone)
    assert any(not torch.equal(b1[n], a1[n]) for n in head)
    # the head carried over: stage 2 starts from stage 1's best-val head, on the unchanged backbone
    assert set(s1["best_state"]) == set(head)
    assert all(torch.equal(b2[n].cpu(), s1["best_state"][n]) for n in head)
    assert all(torch.equal(b2[n], a1[n]) for n in backbone)
    # stage 2: every weight trains (backbone at lr, head at HEAD_LR, as in `full`) and the backbone moves
    assert t2 == set(b2) and optimizers[1] == ("full", [train.HEAD_LR, 1e-4])
    assert any(not torch.equal(b2[n], a2[n]) for n in backbone)

    payload = json.loads(path.read_text())
    curves = payload["curves"]
    assert [c["stage"] for c in curves] == [1, 1, 2, 2] and [c["epoch"] for c in curves] == [1, 2, 3, 4]
    assert payload["stage_boundary"] == 2 and payload["epochs_run"] == 4
    assert payload["best_epoch"] in (3, 4) and payload["best_epoch"] == s2["best_epoch"]
    assert payload["val_f1_by_threshold"] == curves[payload["best_epoch"] - 1]["val_f1_by_threshold"]
    stage1 = payload["stage1"]
    assert stage1["best_epoch"] == s1["best_epoch"] in (1, 2) and stage1["epochs_run"] == 2
    assert stage1["val_f1"] == max(c["val_f1"] for c in curves[:2]) == curves[stage1["best_epoch"] - 1]["val_f1"]
    assert stage1["threshold"] == curves[stage1["best_epoch"] - 1]["val_threshold"]
    assert stage1["params"]["trainable"] < stage1["params"]["total"] == payload["params"]["total"]
    assert payload["params"]["trainable"] == payload["params"]["total"]
    config = payload["config"]
    assert config["arm"] == "lp_ft" and config["lr"] == 1e-4 and config["head_lr"] == train.HEAD_LR
    assert config["max_epochs"] == 2 and config["patience"] == 5
    assert config["lp_ft"] == {"stage1_arm": "frozen_last", "stage1_head_lr": 1e-3, "stage1_max_epochs": 2,
                               "stage1_patience": 5, "stage2_arm": "full", "stage2_backbone_lr": 1e-4,
                               "stage2_head_lr": 1e-3, "stage2_max_epochs": 2, "stage2_patience": 5}
    check_sidecar(path, payload)


def test_lp_ft_schema_and_skip(data_root, tmp_path, monkeypatch, capsys):
    """Same keys as every other run file plus config.lp_ft, stage_boundary and stage1; an existing file is skipped."""
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)
    out = tmp_path / "runs"
    reference = json.loads(run_one("ernierna", "full", 1e-4, 0, data_root, out, max_epochs=1, device=DEVICE).read_text())
    path = run_one("ernierna", "lp_ft", 1e-4, 0, data_root, out, max_epochs=1, device=DEVICE)
    payload = json.loads(path.read_text())
    assert set(payload) == set(reference) | {"stage_boundary", "stage1"}
    assert set(payload["config"]) == set(reference["config"]) | {"lp_ft"}
    assert set(payload["results"]) == set(reference["results"]) == set(train.EVAL_SPLITS)
    assert {k for c in payload["curves"] for k in c} == {k for c in reference["curves"] for k in c} | {"stage"}
    assert "stage" not in reference["curves"][0]  # other arms keep the pilot's curve entries
    mtime = path.stat().st_mtime_ns
    capsys.readouterr()
    assert run_one("ernierna", "lp_ft", 1e-4, 0, data_root, out, max_epochs=1, device=DEVICE) == path
    assert "skip" in capsys.readouterr().out and path.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("arm,expected", [("lora", {"r": 16, "alpha": 32, "dropout": 0.05}),
                                          ("lora_r4", {"r": 4, "alpha": 8, "dropout": 0.05}),
                                          ("lora_r64", {"r": 64, "alpha": 128, "dropout": 0.05})])
def test_lora_arms_record_their_rank(data_root, tmp_path, monkeypatch, arm, expected):
    """config.lora of `lora` is exactly the pilot's; the rank arms record theirs, under their own file names, with
    the same recipe (head at HEAD_LR, bpRNA pilot config keys) and a checkpoint when asked for one."""
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)
    path = run_one("rinalmo-mega", arm, 1e-3, 0, data_root, tmp_path, max_epochs=2, subset=8, device=DEVICE,
                   checkpoint_arms="all")
    assert path.name == f"rinalmo-mega__{arm}__lr0.001__s0.json"
    payload = check_result(path, arm)
    assert payload["config"]["lora"] == expected and list(payload["config"]["lora"]) == ["r", "alpha", "dropout"]
    assert payload["config"]["head_lr"] == train.HEAD_LR and "dataset" not in payload["config"]
    assert payload["checkpoint"]["contents"] == "adapters+head"
    from rnaft.checkpoint import load_checkpoint

    net = load_checkpoint(path)
    ranks = {m.r["default"] for n, m in net.named_modules() if hasattr(m, "lora_A") and isinstance(m.r, dict)}
    assert ranks == {expected["r"]}
