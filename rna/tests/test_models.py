"""Tests for rnaft.models on tiny random backbones of the real classes (no downloads), plus a tokenizer check."""

import pytest
import torch

from rnaft import models
from rnaft.head import PairHead
from rnaft.models import (
    BackboneFeatures,
    OneHotFeatures,
    build_extractor,
    check_tokenizer,
    encode_batch,
    lora_module_names,
    strip_special,
)

TINY = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64}


def tiny_backbone(name: str, pretrained: bool = True) -> torch.nn.Module:
    """A two-layer random model of the real multimolecule class, standing in for `models.load_backbone`."""
    cls = models.model_class(name)
    torch.manual_seed(0)
    return cls(cls.config_class(**TINY), add_pooling_layer=False)


@pytest.fixture
def tiny_models(monkeypatch):
    monkeypatch.setattr(models, "load_backbone", tiny_backbone)


def head_loss(extractor: torch.nn.Module, head: PairHead) -> torch.Tensor:
    ids, mask = encode_batch(["ACGUACGUACGU", "GGGAAACCC"])
    lengths = torch.tensor([12, 9])
    return head(extractor(ids, mask), lengths).clamp(min=-50).sum()


def test_encode_batch_layout():
    ids, mask = encode_batch(["ACGUN", "GU"])
    assert ids.tolist() == [[1, 6, 7, 8, 9, 10, 2], [1, 8, 9, 2, 0, 0, 0]]
    assert mask.tolist() == [[1] * 7, [1, 1, 1, 1, 0, 0, 0]]


def test_strip_special_aligns_nucleotides():
    ids, _ = encode_batch(["ACGUN", "GU"])
    stripped = strip_special(ids[..., None])[..., 0]
    assert stripped.shape == (2, 5)
    assert stripped[0].tolist() == [6, 7, 8, 9, 10]
    assert stripped[1, :2].tolist() == [8, 9]


@pytest.mark.parametrize("repo", sorted(models.MODEL_REPOS.values()))
def test_real_tokenizer_matches_encode_batch(repo):
    from huggingface_hub import try_to_load_from_cache

    revision = models.revision_kwargs(repo).get("revision")  # micro: its pinned commit, cached either way
    if not isinstance(try_to_load_from_cache(repo, "tokenizer_config.json", revision=revision), str):
        pytest.skip(f"{repo} is not in the HF cache (never downloaded by the tests)")
    try:
        check_tokenizer(repo)
    except OSError as err:  # no network and no cached tokenizer
        pytest.skip(str(err))


def test_micro_loads_its_pinned_revision(monkeypatch):
    """RiNALMo-micro: tokenizer, config and weights are all requested at the pinned commit; the pilot's models are
    requested exactly as before (no revision argument, i.e. `main`)."""
    import multimolecule

    calls = []

    def record(kind):
        def from_pretrained(repo, *args, **kwargs):
            calls.append((kind, repo, kwargs.get("revision")))
            raise RuntimeError("stop")
        return staticmethod(from_pretrained)

    monkeypatch.setattr(multimolecule.RnaTokenizer, "from_pretrained", record("tokenizer"))
    with pytest.raises(RuntimeError, match="stop"):
        models.load_backbone("rinalmo-micro")
    assert calls == [("tokenizer", "multimolecule/rinalmo-micro", models.MICRO_REVISION)]
    monkeypatch.setattr(models, "check_tokenizer", lambda repo: None)
    monkeypatch.setattr(multimolecule.RiNALMoModel, "from_pretrained", record("model"))
    monkeypatch.setattr(multimolecule.RiNALMoConfig, "from_pretrained", record("config"))
    for name, pretrained in (("rinalmo-micro", True), ("rinalmo-micro", False), ("rinalmo-mega", True)):
        with pytest.raises(RuntimeError, match="stop"):
            models.load_backbone(name, pretrained)
    assert calls[1:] == [("model", "multimolecule/rinalmo-micro", models.MICRO_REVISION),
                         ("config", "multimolecule/rinalmo-micro", models.MICRO_REVISION),
                         ("model", "multimolecule/rinalmo-mega", None)]
    assert models.revision_kwargs("ernierna") == {} and models.revision_kwargs("multimolecule/rinalmo-mega") == {}


def test_onehot_features():
    ids, mask = encode_batch(["ACGUN", "A"])
    feats = OneHotFeatures(dim=8)(ids, mask)
    assert feats.shape == (2, 5, 8)
    assert torch.allclose(feats[0, 0], feats[1, 0])  # both are A
    assert not torch.allclose(feats[0, 0], feats[0, 1])


@pytest.mark.parametrize("name", ["ernierna", "rinalmo-mega"])
@pytest.mark.parametrize("arm", ["frozen_last", "frozen_mix"])
def test_frozen_arms_have_no_backbone_gradients(tiny_models, name, arm):
    extractor = build_extractor(name, arm)
    head = PairHead(extractor.out_dim)
    extractor.train()
    assert not extractor.backbone.training  # pinned to eval: no dropout
    head_loss(extractor, head).backward()
    assert all(p.grad is None and not p.requires_grad for p in extractor.backbone.parameters())
    assert head.proj.weight.grad is not None
    if arm == "frozen_mix":
        assert extractor.mix.weights.grad is not None and extractor.mix.gamma.grad is not None
        assert extractor.mix.weights.numel() == TINY["num_hidden_layers"] + 1


@pytest.mark.parametrize("name,per_layer", [("ernierna", 6), ("rinalmo-mega", 7)])
def test_lora_trains_only_adapters(tiny_models, name, per_layer):
    extractor = build_extractor(name, "lora")
    assert len(lora_module_names(extractor)) == per_layer * TINY["num_hidden_layers"]
    trainable = [n for n, p in extractor.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    head = PairHead(extractor.out_dim)
    extractor.train()
    head_loss(extractor, head).backward()
    for n, p in extractor.named_parameters():
        assert (p.grad is not None) == ("lora_B" in n or "lora_A" in n), n


@pytest.mark.parametrize("arm", ["full", "random_init"])
def test_full_arms_train_every_weight(tiny_models, arm):
    extractor = build_extractor("ernierna", arm)
    assert all(p.requires_grad for p in extractor.parameters())
    assert extractor.backbone.is_activation_checkpointing


def test_mix_uses_all_hidden_states(tiny_models):
    extractor = build_extractor("rinalmo-mega", "frozen_mix")
    assert isinstance(extractor, BackboneFeatures)
    ids, mask = encode_batch(["ACGUAC"])
    with torch.no_grad():
        extractor.mix.weights[:] = torch.tensor([-30.0, -30.0, 30.0])  # all weight on the last layer
        mixed = extractor(ids, mask)
        last = extractor.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
    normed = torch.nn.functional.layer_norm(last, last.shape[-1:])
    assert torch.allclose(mixed, strip_special(normed), atol=1e-5)


@pytest.mark.parametrize("name", ["ernierna", "rinalmo-mega"])
def test_lp_ft_builds_frozen_and_unfreezes(tiny_models, name):
    """lp_ft starts as frozen_last (stage 1); unfreeze() makes every weight train, with checkpointing (stage 2)."""
    extractor = build_extractor(name, "lp_ft")
    reference = build_extractor(name, "frozen_last")
    assert extractor.frozen and extractor.mix is None and not extractor.backbone.is_activation_checkpointing
    assert [n for n, p in extractor.named_parameters() if p.requires_grad] == \
        [n for n, p in reference.named_parameters() if p.requires_grad] == []
    extractor.train()
    assert not extractor.backbone.training
    assert extractor.unfreeze() is extractor
    assert not extractor.frozen and extractor.backbone.is_activation_checkpointing
    assert all(p.requires_grad for p in extractor.parameters())
    extractor.train()
    assert extractor.backbone.training  # follows the module's mode now (dropout as in `full`)
    head = PairHead(extractor.out_dim)
    head_loss(extractor, head).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in extractor.backbone.parameters())


# ---- RiNALMo-micro (no weights in the cache: offline checks only) -------------------------------------------------

@pytest.mark.parametrize("arm", ["frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft"])
def test_micro_builds_every_arm(tiny_models, arm):
    """rinalmo-micro uses RiNALMo-mega's class, LoRA targets (7 per layer) and the shared extractor code."""
    assert models.model_class("rinalmo-micro") is models.model_class("rinalmo-mega")
    extractor = build_extractor("rinalmo-micro", arm)
    if arm == "lora":
        assert len(lora_module_names(extractor)) == 7 * TINY["num_hidden_layers"]
    head = PairHead(extractor.out_dim)
    extractor.train()
    head_loss(extractor, head).backward()
    assert head.proj.weight.grad is not None


def test_micro_real_architecture_offline():
    """The real micro config (from its config.json) with random weights: 12 layers x 480, about 33.5M parameters,
    84 LoRA modules, and a forward pass with hidden states aligned to nucleotides."""
    cls = models.model_class("rinalmo-micro")
    torch.manual_seed(0)
    backbone = cls(cls.config_class(**models.MICRO_CONFIG), add_pooling_layer=False).eval()
    n_params = sum(p.numel() for p in backbone.parameters())
    assert 30e6 < n_params < 37e6, n_params
    extractor = BackboneFeatures(backbone, mix=True, frozen=True)
    ids, mask = encode_batch(["ACGUACGUAC", "GGGAAACCC"])
    with torch.no_grad():
        feats = extractor(ids, mask)
    assert feats.shape == (2, 10, 480) and extractor.mix.weights.numel() == 13
    lora = models.get_peft_model(cls(cls.config_class(**models.MICRO_CONFIG), add_pooling_layer=False),
                                 models.lora_config("rinalmo-micro"))
    assert len(lora_module_names(lora)) == 84


# ---- LoRA rank arms (rank sensitivity, README change 7) ------------------------------------------------------------

def test_lora_arm_config_is_unchanged():
    """The `lora` arm keeps the spec's r = 16, alpha 32, dropout 0.05 and its targets (rank arms changed nothing)."""
    for name in models.MODEL_REPOS:
        config = models.lora_config(name)
        assert (config.r, config.lora_alpha, config.lora_dropout) == (16, 32, 0.05)
        assert config.target_modules == models.LORA_TARGETS[name] and config.bias == "none"
        assert models.lora_config(name, "lora") == config
    assert models.lora_hparams() == models.lora_hparams("lora") == {"r": 16, "alpha": 32, "dropout": 0.05}
    assert models.ARMS[:7] == ("onehot", "frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft")


@pytest.mark.parametrize("arm,rank", [("lora_r4", 4), ("lora_r64", 64)])
def test_lora_rank_arms(tiny_models, arm, rank):
    """Same targets and dropout as `lora`, rank 4 / 64 with alpha = 2 x rank; only adapters train."""
    assert models.lora_hparams(arm) == {"r": rank, "alpha": 2 * rank, "dropout": 0.05}
    config = models.lora_config("rinalmo-mega", arm)
    assert (config.r, config.lora_alpha, config.lora_dropout) == (rank, 2 * rank, 0.05)
    assert config.target_modules == models.lora_config("rinalmo-mega").target_modules
    extractor = build_extractor("rinalmo-mega", arm)
    reference = build_extractor("rinalmo-mega", "lora")
    assert lora_module_names(extractor) == lora_module_names(reference)
    assert extractor.backbone.is_activation_checkpointing
    adapters = {n: p for n, p in extractor.named_parameters() if p.requires_grad}
    assert adapters and all("lora_" in n for n in adapters)
    a = next(p for n, p in adapters.items() if n.endswith("lora_A.default.weight"))
    assert a.shape[0] == rank
    n_adapter = sum(p.numel() for p in adapters.values())
    n_reference = sum(p.numel() for p in reference.parameters() if p.requires_grad)
    assert n_adapter * 16 == n_reference * rank  # adapter size is linear in the rank
    head = PairHead(extractor.out_dim)
    extractor.train()
    head_loss(extractor, head).backward()
    assert all((p.grad is not None) == ("lora_" in n) for n, p in extractor.named_parameters())


def test_lora_hparams_rejects_other_arms():
    with pytest.raises(ValueError, match="not a LoRA arm"):
        models.lora_hparams("full")
    assert models.LORA_ARMS == ("lora", "lora_r4", "lora_r64") and models.ARMS[-2:] == ("lora_r4", "lora_r64")


# ---- RNA-FM (fourth model, 2026-11-23; offline checks on its real config with random weights) ---------------------

def test_rnafm_real_architecture_offline():
    """The real RNA-FM config (config.json at RNAFM_REVISION) with random weights: 12 layers x 640, intermediate
    5120, 99.1M parameters, 13 hidden states with the last equal to last_hidden_state (pre-LN: the final LayerNorm's
    output), 72 LoRA modules named as ERNIE-RNA's."""
    cls = models.model_class("rnafm")
    assert cls.__name__ == "RnaFmModel"
    torch.manual_seed(0)
    backbone = cls(cls.config_class(**models.RNAFM_CONFIG), add_pooling_layer=False).eval()
    assert backbone.pooler is None and backbone.supports_gradient_checkpointing
    assert sum(p.numel() for p in backbone.parameters()) == 99_111_680
    ids, mask = encode_batch(["ACGUACGUAC", "GGGAAACCC"])
    with torch.no_grad():
        out = backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    assert len(out.hidden_states) == 13 and torch.equal(out.hidden_states[-1], out.last_hidden_state)
    extractor = BackboneFeatures(backbone, mix=True, frozen=True)
    with torch.no_grad():
        feats = extractor(ids, mask)
    assert feats.shape == (2, 10, 640) and extractor.mix.weights.numel() == 13
    lora = models.get_peft_model(cls(cls.config_class(**models.RNAFM_CONFIG), add_pooling_layer=False),
                                 models.lora_config("rnafm"))
    names = lora_module_names(lora)
    assert len(names) == 72
    assert {n.split("layer.0.")[-1] for n in names if "layer.0." in n} == {
        "attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense",
        "intermediate.dense", "output.dense"}


@pytest.mark.parametrize("arm", ["frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft"])
def test_rnafm_builds_every_arm(tiny_models, arm):
    extractor = build_extractor("rnafm", arm)
    if arm == "lora":
        assert len(lora_module_names(extractor)) == 6 * TINY["num_hidden_layers"]
    if arm in ("lora", "full", "random_init"):
        assert extractor.backbone.is_activation_checkpointing
    if arm == "lp_ft":
        extractor.unfreeze()
    head = PairHead(extractor.out_dim)
    extractor.train()
    head_loss(extractor, head).backward()
    assert head.proj.weight.grad is not None


def test_rnafm_length_guard():
    """A batch longer than RNA-FM's 1,024-token position table fails with a clear error; 1,024 tokens run; the
    other models have no limit (the guard is a no-op for them)."""
    cls = models.model_class("rnafm")
    config = cls.config_class(**{**models.RNAFM_CONFIG, **TINY})
    extractor = BackboneFeatures(cls(config, add_pooling_layer=False), mix=False, frozen=True)
    ids, mask = encode_batch(["A" * 1022])
    with torch.no_grad():
        assert extractor(ids, mask).shape == (1, 1022, TINY["hidden_size"])
    ids, mask = encode_batch(["A" * 1023])
    with pytest.raises(ValueError, match="1024-token position table"):
        extractor(ids, mask)
    for name in ("ernierna", "rinalmo-mega", "rinalmo-micro"):
        other = models.model_class(name)
        assert models.max_tokens(other.config_class(**TINY)) is None


def test_scalar_mix_refuses_a_wrong_layer_count():
    mix = models.ScalarMix(3)
    hidden = tuple(torch.randn(1, 4, 8) for _ in range(2))
    with pytest.raises(ValueError, match="3 layers got 2"):
        mix(hidden)


def test_rnafm_loads_its_pinned_revision(monkeypatch):
    import multimolecule

    calls = []

    def record(kind):
        def from_pretrained(repo, *args, **kwargs):
            calls.append((kind, repo, kwargs.get("revision")))
            raise RuntimeError("stop")
        return staticmethod(from_pretrained)

    monkeypatch.setattr(models, "check_tokenizer", lambda repo: calls.append(("tokenizer", repo,
                                                                               models.revision_kwargs(repo))))
    monkeypatch.setattr(multimolecule.RnaFmModel, "from_pretrained", record("model"))
    monkeypatch.setattr(multimolecule.RnaFmConfig, "from_pretrained", record("config"))
    for pretrained in (True, False):
        with pytest.raises(RuntimeError, match="stop"):
            models.load_backbone("rnafm", pretrained)
    rev = models.RNAFM_REVISION
    assert calls == [("tokenizer", "multimolecule/rnafm", {"revision": rev}), ("model", "multimolecule/rnafm", rev),
                     ("tokenizer", "multimolecule/rnafm", {"revision": rev}), ("config", "multimolecule/rnafm", rev)]


# ---- structRFM (fifth model, 2026-11-25; a plain BERT with its own vocabulary) --------------------------------------

def test_shared_encoding_of_the_other_models_is_unchanged():
    """encode_batch still emits the shared ids, and model_ids leaves them untouched (the same tensor) for every model
    but structRFM, so the registered models' inputs are byte-identical to before structRFM was added."""
    ids, mask = encode_batch(["ACGUN", "GU"])
    assert ids.tolist() == [[1, 6, 7, 8, 9, 10, 2], [1, 8, 9, 2, 0, 0, 0]]
    assert mask.tolist() == [[1] * 7, [1, 1, 1, 1, 0, 0, 0]]
    assert (models.PAD_ID, models.CLS_ID, models.EOS_ID) == (0, 1, 2)
    assert models.NUCLEOTIDE_IDS == {"A": 6, "C": 7, "G": 8, "U": 9, "N": 10}
    for name in ("ernierna", "rinalmo-mega", "rinalmo-micro", "rnafm"):
        config = models.model_class(name).config_class(**TINY)
        assert config.model_type not in models.ID_TABLES and models.model_ids(config, ids) is ids
    rnafm = models.model_class("rnafm").config_class(**models.RNAFM_CONFIG)
    assert models.model_ids(rnafm, ids) is ids and models.max_tokens(rnafm) == 1024


def test_structrfm_ids():
    """Shared ids -> structRFM's vocabulary ([UNK]=0 [CLS]=1 [SEP]=2 [PAD]=3 [MASK]=4 A=5 U=6 C=7 G=8 N=9); the mask
    is the shared one (pads at the same places)."""
    config = models.model_class("structrfm").config_class(**models.STRUCTRFM_CONFIG)
    assert config.model_type == "bert" and models.max_tokens(config) == 514
    ids, mask = encode_batch(["ACGUN", "GU"])
    assert models.model_ids(config, ids).tolist() == [[1, 5, 7, 8, 6, 9, 2], [1, 8, 6, 2, 3, 3, 3]]
    assert mask.tolist() == (models.model_ids(config, ids) != 3).long().tolist()


def test_structrfm_real_architecture_offline():
    """The real structRFM config (config.json at STRUCTRFM_REVISION) with random weights: BertModel, 12 x 768, FFN
    3072, 85,459,968 parameters without a pooler, 13 hidden states with the last equal to last_hidden_state, 72 LoRA
    modules named as ERNIE-RNA's; BackboneFeatures feeds it its own ids."""
    cls = models.model_class("structrfm")
    assert cls.__name__ == "BertModel"
    torch.manual_seed(0)
    backbone = cls(cls.config_class(**models.STRUCTRFM_CONFIG), add_pooling_layer=False).eval()
    assert backbone.pooler is None and backbone.supports_gradient_checkpointing
    assert sum(p.numel() for p in backbone.parameters()) == 85_459_968
    ids, mask = encode_batch(["ACGUACGUAC", "GGGAAACCC"])
    with torch.no_grad():
        out = backbone(input_ids=models.model_ids(backbone.config, ids), attention_mask=mask, output_hidden_states=True)
    assert len(out.hidden_states) == 13 and torch.equal(out.hidden_states[-1], out.last_hidden_state)
    extractor = BackboneFeatures(backbone, mix=True, frozen=True)
    with torch.no_grad():
        feats = extractor(ids, mask)
        last = BackboneFeatures(backbone, mix=False, frozen=True)(ids, mask)
    assert feats.shape == (2, 10, 768) and extractor.mix.weights.numel() == 13
    assert torch.equal(last, strip_special(out.last_hidden_state))  # translated ids, not the shared ones
    lora = models.get_peft_model(cls(cls.config_class(**models.STRUCTRFM_CONFIG), add_pooling_layer=False),
                                 models.lora_config("structrfm"))
    names = lora_module_names(lora)
    assert len(names) == 72
    assert {n.split("layer.0.")[-1] for n in names if "layer.0." in n} == {
        "attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense",
        "intermediate.dense", "output.dense"}


@pytest.mark.parametrize("arm", ["frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft"])
def test_structrfm_builds_every_arm(tiny_models, arm):
    extractor = build_extractor("structrfm", arm)
    if arm == "lora":
        assert len(lora_module_names(extractor)) == 6 * TINY["num_hidden_layers"]
    if arm in ("lora", "full", "random_init"):
        assert extractor.backbone.is_activation_checkpointing
    if arm == "lp_ft":
        extractor.unfreeze()
    head = PairHead(extractor.out_dim)
    extractor.train()
    head_loss(extractor, head).backward()
    assert head.proj.weight.grad is not None


def test_structrfm_length_guard():
    """512 nt (514 tokens with [CLS] and [SEP]) run; 513 nt fail with a clear error."""
    cls = models.model_class("structrfm")
    config = cls.config_class(**{**models.STRUCTRFM_CONFIG, **TINY})
    extractor = BackboneFeatures(cls(config, add_pooling_layer=False), mix=False, frozen=True)
    ids, mask = encode_batch(["A" * 512])
    with torch.no_grad():
        assert extractor(ids, mask).shape == (1, 512, TINY["hidden_size"])
    ids, mask = encode_batch(["A" * 513])
    with pytest.raises(ValueError, match="514-token position table"):
        extractor(ids, mask)


def test_structrfm_loads_its_pinned_revision(monkeypatch):
    import transformers

    calls = []

    def record(kind):
        def from_pretrained(repo, *args, **kwargs):
            calls.append((kind, repo, kwargs.get("revision")))
            raise RuntimeError("stop")
        return staticmethod(from_pretrained)

    monkeypatch.setattr(models, "check_tokenizer", lambda repo: calls.append(("tokenizer", repo,
                                                                               models.revision_kwargs(repo))))
    monkeypatch.setattr(transformers.BertModel, "from_pretrained", record("model"))
    monkeypatch.setattr(transformers.BertConfig, "from_pretrained", record("config"))
    for pretrained in (True, False):
        with pytest.raises(RuntimeError, match="stop"):
            models.load_backbone("structrfm", pretrained)
    rev, repo = models.STRUCTRFM_REVISION, "heqin-zhu/structRFM"
    assert calls == [("tokenizer", repo, {"revision": rev}), ("model", repo, rev),
                     ("tokenizer", repo, {"revision": rev}), ("config", repo, rev)]


def test_structrfm_masked_nucleotide_recovery():
    """Weights and tokenization are right: the pretrained masked-LM head recovers most of 15%-masked nucleotides of
    48 bpRNA val sequences (60-200 nt; A/C/G/U logits only; 0.846 when measured on 2026-11-25), far above the same
    sequences shuffled (0.285). Needs the cached weights and rna/data (or RNAFT_BPRNA_ROOT)."""
    import os
    from pathlib import Path

    from huggingface_hub import try_to_load_from_cache

    from rnaft.data import DEFAULT_DATA_ROOT, load_split

    root = Path(os.environ.get("RNAFT_BPRNA_ROOT", DEFAULT_DATA_ROOT))
    cached = try_to_load_from_cache("heqin-zhu/structRFM", "model.safetensors", revision=models.STRUCTRFM_REVISION)
    if not isinstance(cached, str) or not (root / "val.jsonl").exists():
        pytest.skip("structRFM weights not in the HF cache or bpRNA val not found")
    from transformers import BertForMaskedLM

    mlm = BertForMaskedLM.from_pretrained("heqin-zhu/structRFM", revision=models.STRUCTRFM_REVISION).eval()
    seqs = [ex.seq for ex in load_split("val", root) if 60 <= len(ex.seq) <= 200][:48]
    rng = torch.Generator().manual_seed(0)

    def recovery(batch: list[str]) -> float:
        ids, mask = encode_batch(batch)
        ids = models.model_ids(mlm.config, ids)
        inside = (ids >= 5) & (ids <= 8)  # A, U, C, G
        masked = inside & (torch.rand(ids.shape, generator=rng) < 0.15)
        with torch.no_grad():
            logits = mlm(input_ids=ids.masked_fill(masked, 4), attention_mask=mask).logits[..., 5:9]
        return (logits.argmax(-1) + 5)[masked].eq(ids[masked]).float().mean().item()

    shuffled = ["".join(s[i] for i in torch.randperm(len(s), generator=rng).tolist()) for s in seqs]
    assert len(seqs) == 48
    assert recovery(seqs) > 0.75 and recovery(shuffled) < 0.40


# ---- RNAErnie (sixth model, 2026-11-25; fed without <eos>: models.backbone_inputs / full_width) ---------------------

def rnaernie_tiny(**extra) -> torch.nn.Module:
    """A two-layer random RnaErnieModel with the real position table (513 rows), eval mode."""
    cls = models.model_class("rnaernie")
    torch.manual_seed(0)
    return cls(cls.config_class(**{**models.RNAERNIE_CONFIG, **TINY, **extra}), add_pooling_layer=False).eval()


def record_backbone_inputs(backbone: torch.nn.Module) -> list[dict]:
    calls = []
    backbone.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True)
    return calls


@pytest.mark.parametrize("name", ["ernierna", "rinalmo-mega", "rinalmo-micro", "rnafm", "structrfm"])
@pytest.mark.parametrize("mix", [False, True])
def test_other_models_backbone_inputs_are_unchanged(name, mix):
    """(c) The five other models: the backbone gets exactly what it got before RNAErnie was added, `model_ids(ids)`
    (the same tensor object except structRFM's translation) and the same mask object, and the features are the
    backbone's hidden states with <cls> stripped, untouched by `full_width`."""
    torch.manual_seed(0)
    if name == "structrfm":
        cls = models.model_class(name)
        backbone = cls(cls.config_class(**{**models.STRUCTRFM_CONFIG, **TINY}), add_pooling_layer=False)
    else:
        backbone = tiny_backbone(name)
    assert not models.no_eos(backbone.config)
    extractor = BackboneFeatures(backbone, mix=mix, frozen=True)
    calls = record_backbone_inputs(backbone)
    ids, mask = encode_batch(["ACGUACGUAC", "GGGAAACCC"])
    with torch.no_grad():
        feats = extractor(ids, mask)
        [kwargs] = calls
        if name == "structrfm":
            assert torch.equal(kwargs["input_ids"], models.model_ids(backbone.config, ids))
        else:
            assert kwargs["input_ids"] is ids
        assert kwargs["attention_mask"] is mask and kwargs["output_hidden_states"] is mix
        out = backbone(input_ids=models.model_ids(backbone.config, ids), attention_mask=mask,
                       output_hidden_states=mix)
    expected = extractor.mix(out.hidden_states) if mix else out.last_hidden_state
    assert torch.equal(feats, strip_special(expected))
    assert models.backbone_inputs(backbone.config, ids, mask)[1] is mask
    h = out.last_hidden_state
    assert models.full_width(backbone.config, h) is h
    models.check_length(backbone.config, ids)  # unchanged guard: no-op here, 1,024 / 514 tokens for rnafm / structRFM


def test_rnaernie_backbone_inputs_drop_eos():
    """<eos> becomes padding with mask 0 and the batch loses its last column (only padding by then); the ids are the
    shared ones (RnaTokenizer's)."""
    config = models.model_class("rnaernie").config_class(**models.RNAERNIE_CONFIG)
    assert config.model_type == "rnaernie" and models.no_eos(config) and models.max_tokens(config) == 513
    ids, mask = encode_batch(["ACGUN", "GU"])
    fed_ids, fed_mask = models.backbone_inputs(config, ids, mask)
    assert fed_ids.tolist() == [[1, 6, 7, 8, 9, 10], [1, 8, 9, 0, 0, 0]]
    assert fed_mask.tolist() == [[1] * 6, [1, 1, 1, 0, 0, 0]]
    assert ids.tolist() == [[1, 6, 7, 8, 9, 10, 2], [1, 8, 9, 2, 0, 0, 0]]  # the caller's tensors are not modified
    hidden = torch.randn(2, 6, 4)
    padded = models.full_width(config, hidden)
    assert padded.shape == (2, 7, 4) and torch.equal(padded[:, :6], hidden) and not padded[:, 6].any()


@pytest.mark.parametrize("mix", [False, True])
def test_rnaernie_batch_equals_each_sequence_alone(mix):
    """(a) + (d) In a mixed-length batch, every sequence's per-nucleotide features, and every layer's hidden state,
    equal those of that sequence run alone as `<cls> x_1 ... x_L` (no <eos>, no padding); the backbone never sees
    <eos>."""
    backbone = rnaernie_tiny()
    extractor = BackboneFeatures(backbone, mix=mix, frozen=True)
    if mix:
        with torch.no_grad():
            extractor.mix.weights[:] = torch.tensor([0.3, -0.2, 0.5])
    calls = record_backbone_inputs(backbone)
    seqs = ["ACGUACGUACGUNA", "GGGAAACCC", "UAG", "CCGGAUUAGC"]
    ids, mask = encode_batch(seqs)
    with torch.no_grad():
        feats = extractor(ids, mask)
        assert feats.shape == (4, 14, TINY["hidden_size"])
        [fed] = calls
        assert fed["input_ids"].shape == (4, 15) and not (fed["input_ids"] == models.EOS_ID).any()
        layers = [models.full_width(backbone.config, h) for h in
                  backbone(**{**fed, "output_hidden_states": True}).hidden_states]
        assert len(layers) == TINY["num_hidden_layers"] + 1 and all(h.shape == (4, 16, 32) for h in layers)
        for row, seq in enumerate(seqs):
            alone_ids = torch.tensor([[models.CLS_ID] + [models.NUCLEOTIDE_IDS[c] for c in seq]])
            alone = backbone(input_ids=alone_ids, attention_mask=torch.ones_like(alone_ids),
                             output_hidden_states=True)
            for h_batch, h_alone in zip(layers, alone.hidden_states):
                assert torch.allclose(h_batch[row, :len(seq) + 1], h_alone[0], atol=1e-5)
            want = extractor.mix(alone.hidden_states) if mix else alone.last_hidden_state
            assert torch.allclose(feats[row, :len(seq)], want[0, 1:], atol=1e-5)


def test_rnaernie_length_guard():
    """(b) 512 nt fit RNAErnie's 513 positions without <eos>, also beside shorter sequences; 513 nt fail with the
    check_length error."""
    extractor = BackboneFeatures(rnaernie_tiny(), mix=True, frozen=True)
    ids, mask = encode_batch(["A" * 512, "GC" * 100])
    assert ids.shape[1] == 514
    with torch.no_grad():
        assert extractor(ids, mask).shape == (2, 512, TINY["hidden_size"])
    ids, mask = encode_batch(["A" * 513])
    with pytest.raises(ValueError, match=r"batch of 514 tokens exceeds its 513-token position table \(512 nt\)"):
        extractor(ids, mask)


def test_rnaernie_real_architecture_offline(monkeypatch):
    """(e) The real RNAErnie config (config.json at RNAERNIE_REVISION) with random weights, built the way
    `random_init` builds it (load_backbone(pretrained=False), config served offline): RnaErnieModel, 12 x 768, FFN
    3072, ReLU, 85,473,024 parameters without a pooler, 13 hidden states with the last equal to last_hidden_state, 72
    LoRA modules named as ERNIE-RNA's."""
    cls = models.model_class("rnaernie")
    assert cls.__name__ == "RnaErnieModel"
    monkeypatch.setattr(models, "check_tokenizer", lambda repo: None)
    monkeypatch.setattr(cls.config_class, "from_pretrained",
                        staticmethod(lambda repo, **kw: cls.config_class(**models.RNAERNIE_CONFIG)))
    torch.manual_seed(0)
    backbone = models.load_backbone("rnaernie", pretrained=False).eval()
    assert type(backbone) is cls and backbone.pooler is None and backbone.supports_gradient_checkpointing
    assert sum(p.numel() for p in backbone.parameters()) == 85_473_024
    assert backbone.config.hidden_act == "relu" and backbone.config.max_position_embeddings == 513
    ids, mask = encode_batch(["ACGUACGUAC", "GGGAAACCC"])
    with torch.no_grad():
        out = backbone(*models.backbone_inputs(backbone.config, ids, mask), output_hidden_states=True)
        feats = BackboneFeatures(backbone, mix=True, frozen=True)(ids, mask)
    assert len(out.hidden_states) == 13 and torch.equal(out.hidden_states[-1], out.last_hidden_state)
    assert feats.shape == (2, 10, 768)
    lora = models.get_peft_model(cls(cls.config_class(**models.RNAERNIE_CONFIG), add_pooling_layer=False),
                                 models.lora_config("rnaernie"))
    names = lora_module_names(lora)
    assert len(names) == 72
    assert {n.split("layer.0.")[-1] for n in names if "layer.0." in n} == {
        "attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense",
        "intermediate.dense", "output.dense"}


@pytest.mark.parametrize("arm", ["frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft"])
def test_rnaernie_builds_every_arm(tiny_models, arm):
    extractor = build_extractor("rnaernie", arm)
    if arm == "lora":
        assert len(lora_module_names(extractor)) == 6 * TINY["num_hidden_layers"]
        assert models.no_eos(extractor.backbone.config)  # the PEFT wrapper still exposes the model_type
    if arm in ("lora", "full", "random_init"):
        assert extractor.backbone.is_activation_checkpointing
    if arm == "lp_ft":
        extractor.unfreeze()
    head = PairHead(extractor.out_dim)
    extractor.train()
    head_loss(extractor, head).backward()
    assert head.proj.weight.grad is not None


def test_rnaernie_loads_its_pinned_revision(monkeypatch):
    import multimolecule

    calls = []

    def record(kind):
        def from_pretrained(repo, *args, **kwargs):
            calls.append((kind, repo, kwargs.get("revision")))
            raise RuntimeError("stop")
        return staticmethod(from_pretrained)

    monkeypatch.setattr(models, "check_tokenizer", lambda repo: calls.append(("tokenizer", repo,
                                                                               models.revision_kwargs(repo))))
    monkeypatch.setattr(multimolecule.RnaErnieModel, "from_pretrained", record("model"))
    monkeypatch.setattr(multimolecule.RnaErnieConfig, "from_pretrained", record("config"))
    for pretrained in (True, False):
        with pytest.raises(RuntimeError, match="stop"):
            models.load_backbone("rnaernie", pretrained)
    rev, repo = models.RNAERNIE_REVISION, "multimolecule/rnaernie"
    assert calls == [("tokenizer", repo, {"revision": rev}), ("model", repo, rev),
                     ("tokenizer", repo, {"revision": rev}), ("config", repo, rev)]


def test_rnaernie_masked_nucleotide_recovery():
    """Weights, config and the no-<eos> input are right: the pretrained masked-LM head recovers most of 15%-masked
    nucleotides of 48 bpRNA val sequences (60-200 nt, no N; A/C/G/U logits only; 0.708 without <eos> and 0.70 with it
    when measured on 2026-11-25), far above chance (0.25) and the same sequences shuffled. Needs the cached weights and
    rna/data (or RNAFT_BPRNA_ROOT)."""
    import os
    from pathlib import Path

    from huggingface_hub import try_to_load_from_cache

    from rnaft.data import DEFAULT_DATA_ROOT, load_split

    root = Path(os.environ.get("RNAFT_BPRNA_ROOT", DEFAULT_DATA_ROOT))
    repo, rev = models.MODEL_REPOS["rnaernie"], models.RNAERNIE_REVISION
    cached = try_to_load_from_cache(repo, "model.safetensors", revision=rev)
    if not isinstance(cached, str) or not (root / "val.jsonl").exists():
        pytest.skip("RNAErnie weights not in the HF cache or bpRNA val not found")
    from multimolecule import RnaErnieForMaskedLM

    mlm = RnaErnieForMaskedLM.from_pretrained(repo, revision=rev).eval()
    real = mlm.config.to_dict()
    assert {k: real[k] for k in models.RNAERNIE_CONFIG} == models.RNAERNIE_CONFIG
    seqs = [ex.seq for ex in load_split("val", root) if 60 <= len(ex.seq) <= 200 and "N" not in ex.seq][:48]
    rng = torch.Generator().manual_seed(0)

    def recovery(batch: list[str]) -> float:
        ids, mask = models.backbone_inputs(mlm.config, *encode_batch(batch))
        inside = (ids >= 6) & (ids <= 9)  # A, C, G, U
        masked = inside & (torch.rand(ids.shape, generator=rng) < 0.15)
        with torch.no_grad():
            logits = mlm(input_ids=ids.masked_fill(masked, 4), attention_mask=mask).logits[..., 6:10]
        return (logits.argmax(-1) + 6)[masked].eq(ids[masked]).float().mean().item()

    shuffled = ["".join(s[i] for i in torch.randperm(len(s), generator=rng).tolist()) for s in seqs]
    assert len(seqs) == 48
    assert recovery(seqs) > 0.6 and recovery(shuffled) < 0.40
