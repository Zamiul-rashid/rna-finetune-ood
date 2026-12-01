"""Per-token feature extractors for every trained arm of the pilot (SPEC_pilot.md, "Arms").

Backbones (loaded through multimolecule 0.2.3, weights cached under HF_HOME):

    name           repo                         layers  hidden  heads  params (no pooler)
    ernierna       multimolecule/ernierna       12      768     12     85,079,136
    rinalmo-mega   multimolecule/rinalmo-mega   30      640     20     147,635,190
    rinalmo-micro  multimolecule/rinalmo-micro  12      480     20     see below (RiNALMo paper: 33.5M)
    rnafm          multimolecule/rnafm          12      640     20     99,111,680
    structrfm      heqin-zhu/structRFM          12      768     12     85,459,968   (transformers.BertModel)
    rnaernie       multimolecule/rnaernie       12      768     12     85,473,024   (input without <eos>)

RiNALMo-micro (added 2026-11-20 for the size trend) is the same `RiNALMoModel` class as RiNALMo-mega (config.json of
revision ad782877b5a334ebf7b6b9854a76837fabb25deb: hidden 480, 12 layers, 20 heads, intermediate 1920, rotary
positions, vocab 28, the same special-token ids), so it shares mega's tokenizer check and LoRA targets. Its weights
are not in the HF cache yet: the files needed are config.json, model.safetensors (134,009,168 bytes, sha256
3c3d0d2212c813b5759b98c4857e63e8278920ac54984c01967a68ed8b0b7aba), tokenizer_config.json and vocab.txt. The
offline tests build it from that config with random weights (`MICRO_CONFIG`).

RNA-FM (added 2026-11-23 as a fourth model with the primary models' full treatment; Chen et al. 2022) is
`RnaFmModel` (config.json of revision 7d6e73ad3b48e042b378f9a788a56ccb4d573a27, `RNAFM_REVISION`: hidden 640,
12 layers, 20 heads, intermediate 5120 (8 x hidden, against ERNIE-RNA's 4 x), GELU, learned absolute positions
with 1,026 rows, vocab 28, the same special-token ids). Weights: model.safetensors, 398,117,588 bytes, sha256
ec69333eb894dbefb580e690b0cbe1cbae9845fefd2bc78da914cd14226a2828 (checked on worker_a); loaded into `RnaFmModel` every
backbone tensor is used (only the LM and pre-training SS heads are left out), and the matching masked-LM model
recovers 62% of 15%-masked bpRNA VL0 nucleotides (4,439 masks; chance about 25%). Architecture as installed
(multimolecule 0.2.3, verified): pre-LN (an embedding LayerNorm, a LayerNorm before attention and before the
FFN in every layer, a final `encoder.layer_norm`), like RiNALMo; linear names as ERNIE-RNA's; supports gradient
checkpointing; the checkpoint (RnaFmForPreTraining) has no pooler, so `add_pooling_layer=False` as for the others.
Its position ids start at 2 (multimolecule reproduces an upstream off-by-one), so a batch may hold at most
1,024 tokens, i.e. 1,022 nt plus <cls> and <eos> (`MAX_TOKENS`, checked in `check_length`); our 512-nt cap is
far below it, and the check turns an uncapped evaluation into a clear error instead of a CUDA index fault.

structRFM (added 2026-11-25 as a fifth model with RNA-FM's full treatment; Zhu et al., Nature 2026, MIT licence)
is a plain BERT checkpoint (`model_type: bert`, config.json of revision 5fca714bd82815c65a83d12d008a7b217ae57224,
`STRUCTRFM_REVISION`: hidden 768, 12 layers, 12 heads, intermediate 3072, post-LN like ERNIE-RNA, learned absolute
positions with 514 rows, type_vocab_size 2, vocab 10), loaded with `transformers.BertModel`, not multimolecule.
Weights: model.safetensors, 344,231,992 bytes, sha256 f6fb2c0770e5d4f5b19bdc899572d36b0d0873776b720c973ca508de6b56adfb;
every tensor loads into BertForMaskedLM (no missing or unexpected keys), and into BertModel every backbone tensor
loads (only the five `cls.predictions.*` MLM-head tensors are left out); there is no pooler, so
`add_pooling_layer=False` as for the others. Gradient checkpointing is supported. Pretraining input (authors' src/structRFM/data/RNAdata.py):
`[CLS] x_1 ... x_L [SEP]`, upper case, T -> U, which is our layout; 512 nt -> 514 tokens fits exactly (`MAX_TOKENS`,
keyed on its model_type `bert`, checked in `check_length`). Its vocabulary differs from the shared one below:
[UNK]=0, [CLS]=1, [SEP]=2, [PAD]=3, [MASK]=4, A=5, U=6, C=7, G=8, N=9 (`STRUCTRFM_IDS`; config.pad_token_id is 0,
the [UNK] id, but padding is id 3 with the attention mask). `encode_batch` is unchanged and still emits the shared
ids; `model_ids` translates them to structRFM's at the backbone boundary (`BackboneFeatures.forward`, and
rnaft.drift's direct backbone calls), and is the identity for every other model. The published HF tokenizer adds no
special tokens, so `check_tokenizer` wraps its nucleotide ids in [CLS] / [SEP] itself and compares. Masked-nucleotide
recovery (15% masking, 48 bpRNA val sequences of 60-200 nt, A/C/G/U logits): 0.846 with [CLS]/[SEP], 0.823 without,
0.285 on shuffled sequences (tests/test_models.py, when the weights are cached).

RNAErnie (added 2026-11-25 as a sixth model with RNA-FM's full treatment; Wang et al., Nature Machine Intelligence
2024, doi 10.1038/s42256-024-00836-4; MultiMolecule's AGPL-3.0 port) is `RnaErnieModel` (config.json of revision
f4d04941a96f385a0e6d6116e83906398eca981c, `RNAERNIE_REVISION`: hidden 768, 12 layers, 12 heads, intermediate 3072,
ReLU, learned absolute positions with 513 rows and ids from 0, vocab 28, the shared special-token ids; RnaTokenizer
gives the shared ids, so `check_tokenizer` passes unchanged). Weights: model.safetensors, 346,647,040 bytes, sha256
7e060462d658575d31bf7c49b60eec93917c7a5a29f44966ac95783df8e2b612; loaded into `RnaErnieModel` every backbone tensor
is used (only the LM head and the pooler, `model.pooler.dense.*`, are left out); 13 hidden states, the last equal to
`last_hidden_state`; gradient checkpointing supported; linear names as ERNIE-RNA's (72 LoRA modules).
Its 513 positions hold `<cls>` + 511 nt + `<eos>`, but our cap is 512 nt and CHANRG has sequences of exactly 512 nt,
so RNAErnie's input carries no `<eos>`, for every sequence (one rule; `NO_EOS_MODEL_TYPES`): `<cls> x_1 ... x_L`,
at most 513 tokens. `encode_batch` is unchanged; `backbone_inputs` turns each row's `<eos>` into padding (mask 0) and
drops the batch's last column, which then holds only padding, and `full_width` gives every hidden state a zero column
back at the end, so downstream shapes are encode_batch's and `strip_special` removes that column. Both are the identity
(the same tensors) for every other model. `check_length` counts RNAErnie's batch without that column: 512 nt run,
513 nt fail. Masked-nucleotide recovery (15% masking, 48 bpRNA val sequences of 60-200 nt without N, A/C/G/U logits):
0.70 with `<eos>`, 0.708 without (tests/test_models.py repeats it when the weights are cached).

Tokenizer (verified on worker_a against `multimolecule.RnaTokenizer` for every repo, which share one vocabulary; RNA-FM's
vocab.txt is byte-identical to RiNALMo-micro's, and its encoding of the probe equals ERNIE-RNA's and RiNALMo-mega's):
- every sequence is wrapped as `<cls> x_1 ... x_L <eos>`, then right-padded with `<pad>`;
- ids: <pad>=0, <cls>=1, <eos>=2, A=6, C=7, G=8, U=9, N=10;
- the tokenizer itself maps T -> U and lower case to upper case (the data loader already did both).
`encode_batch` reproduces this encoding directly (the data only contains ACGUN), and `check_tokenizer`
asserts that it still matches the real tokenizer. Because <cls> sits at position 0, the hidden state of
nucleotide t is `hidden[:, 1 + t]`; `strip_special` drops <cls> and keeps the next L_max positions. For a
sequence shorter than the batch maximum, its <eos> and pads land inside that window; the 2D head masks them.

Hidden states: calling the backbone with `output_hidden_states=True` returns `num_hidden_layers + 1` tensors
(embedding output first, `hidden_states[-1] == last_hidden_state`): 13 for ERNIE-RNA, RNA-FM, structRFM and
RNAErnie, 31 for RiNALMo-mega (RNA-FM: the last entry is the final LayerNorm's output; tested on the real config).
`ScalarMix` refuses any other count, so a library change cannot silently drop layers from the mix.
ERNIE-RNA is post-LN, so every layer output is layer-normalised; RiNALMo and RNA-FM are pre-LN, so its intermediate
hidden states are the raw residual stream (mean token norms on worker_a range from about 21 to 123, against 24
after the final LayerNorm). `ScalarMix` therefore applies a parameter-free LayerNorm to each layer before
the softmax-weighted sum (the ELMo option "layer norm before weighting"), so the learned weights compare
layers on one scale.

LoRA targets (linear modules that exist in each model, printed on worker_a):

    ernierna      encoder.layer.N.attention.self.{query,key,value}, encoder.layer.N.attention.output.dense,
                  encoder.layer.N.intermediate.dense, encoder.layer.N.output.dense      (6 per layer, 72)
    rinalmo-mega  encoder.layer.N.attention.self.{query,key,value}, encoder.layer.N.attention.output.dense,
                  encoder.layer.N.intermediate.{linear,linear_gate} (SwiGLU), encoder.layer.N.output.dense
                                                                                         (7 per layer, 210)
    rnafm         the names of ernierna (6 per layer, 72)
    structrfm     the names of ernierna (standard BERT names; 6 per layer, 72)
    rnaernie      the names of ernierna (6 per layer, 72)

ERNIE-RNA also has `pairwise_bias_proj.dense1/dense2` (the base-pairing attention-bias MLP); it is neither an
attention projection nor an FFN linear, so LoRA leaves it frozen. The pooler is never built
(`add_pooling_layer=False`): it is unused here, and RiNALMo's checkpoint has no pooler weights.

Arms built by `build_extractor`:
    onehot       one-hot over ACGUN -> Linear(5, 64); no backbone
    frozen_last  pretrained backbone, frozen, eval mode, no_grad; last hidden state
    frozen_mix   pretrained backbone, frozen, eval mode, no_grad; learned ScalarMix over all hidden states
    lora         pretrained backbone + LoRA (r=16, alpha=32, dropout=0.05); only adapters train
    lora_r4      as lora at rank 4 (alpha 8); rank sensitivity (lit review change 7), bpRNA RiNALMo-mega only
    lora_r64     as lora at rank 64 (alpha 128); same targets, dropout and recipe; nothing about `lora` changes
    full         pretrained backbone, all weights train
    random_init  `Model(config)` with the pretrained config and no pretrained weights; all weights train
    lp_ft        LP-FT (Kumar et al., ICLR 2022): built exactly as frozen_last (stage 1, linear probing; here the
                 2D head on the frozen last layer); rnaft.train then calls `BackboneFeatures.unfreeze` for
                 stage 2, which fine-tunes every weight as in `full` (gradient checkpointing switched on then)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn

MODEL_REPOS = {
    "ernierna": "multimolecule/ernierna",
    "rinalmo-mega": "multimolecule/rinalmo-mega",
    "rinalmo-micro": "multimolecule/rinalmo-micro",
    "rnafm": "multimolecule/rnafm",
    "structrfm": "heqin-zhu/structRFM",
    "rnaernie": "multimolecule/rnaernie",
}
MICRO_REVISION = "ad782877b5a334ebf7b6b9854a76837fabb25deb"
RNAFM_REVISION = "7d6e73ad3b48e042b378f9a788a56ccb4d573a27"
STRUCTRFM_REVISION = "5fca714bd82815c65a83d12d008a7b217ae57224"
RNAERNIE_REVISION = "f4d04941a96f385a0e6d6116e83906398eca981c"
# Pinned revisions, passed to every from_pretrained of that model (tokenizer, config, weights). Loading by the commit
# hash works offline whether the cache was filled from `main` (refs/main -> this hash) or with `--revision <hash>`
# (no refs/main), and fails loudly if the cached snapshot is another commit. ERNIE-RNA and RiNALMo-mega load `main`
# as in the pilot (unchanged).
MODEL_REVISIONS = {"rinalmo-micro": MICRO_REVISION, "rnafm": RNAFM_REVISION, "structrfm": STRUCTRFM_REVISION,
                   "rnaernie": RNAERNIE_REVISION}


def revision_kwargs(name_or_repo: str) -> dict:
    """{"revision": hash} for a pinned model (by name or repo id), else {} (from_pretrained's default, `main`)."""
    name = next((n for n, r in MODEL_REPOS.items() if name_or_repo in (n, r)), name_or_repo)
    return {"revision": MODEL_REVISIONS[name]} if name in MODEL_REVISIONS else {}
# multimolecule/rinalmo-micro config.json (architecture fields), for offline checks without the weights.
MICRO_CONFIG = {"hidden_size": 480, "num_hidden_layers": 12, "num_attention_heads": 20, "intermediate_size": 1920,
                "vocab_size": 28, "max_position_embeddings": 1024, "position_embedding_type": "rotary",
                "hidden_act": "gelu", "hidden_dropout": 0.1, "attention_dropout": 0.1, "layer_norm_eps": 1e-5,
                "learnable_beta": True, "token_dropout": True, "pad_token_id": 0, "bos_token_id": 1,
                "eos_token_id": 2, "mask_token_id": 4, "null_token_id": 5, "unk_token_id": 3}
# multimolecule/rnafm config.json (architecture fields) at RNAFM_REVISION, for offline checks without the weights.
RNAFM_CONFIG = {"hidden_size": 640, "num_hidden_layers": 12, "num_attention_heads": 20, "intermediate_size": 5120,
                "vocab_size": 28, "max_position_embeddings": 1026, "position_embedding_type": "absolute",
                "hidden_act": "gelu", "hidden_dropout": 0.1, "attention_dropout": 0.1, "layer_norm_eps": 1e-5,
                "embed_norm": True, "token_dropout": False, "pad_token_id": 0, "bos_token_id": 1,
                "eos_token_id": 2, "mask_token_id": 4, "null_token_id": 5, "unk_token_id": 3}
# heqin-zhu/structRFM config.json (architecture fields) at STRUCTRFM_REVISION, for offline checks without the weights.
STRUCTRFM_CONFIG = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
                    "vocab_size": 10, "max_position_embeddings": 514, "type_vocab_size": 2,
                    "position_embedding_type": "absolute", "hidden_act": "gelu", "hidden_dropout_prob": 0.1,
                    "attention_probs_dropout_prob": 0.1, "layer_norm_eps": 1e-12, "pad_token_id": 0}
# multimolecule/rnaernie config.json (architecture fields) at RNAERNIE_REVISION, for offline checks without the weights.
RNAERNIE_CONFIG = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
                   "vocab_size": 28, "max_position_embeddings": 513, "type_vocab_size": 2,
                   "position_embedding_type": "absolute", "hidden_act": "relu", "hidden_dropout": 0.1,
                   "attention_dropout": 0.1, "layer_norm_eps": 1e-12, "pad_token_id": 0, "bos_token_id": 1,
                   "eos_token_id": 2, "mask_token_id": 4, "null_token_id": 5, "unk_token_id": 3}
# Longest batch (tokens, <cls> and <eos> included) a model can embed, keyed on config.model_type; None = no limit
# (rotary / sinusoidal). `bert` is structRFM, the only BERT backbone here (514 position rows, ids from 0).
# `rnaernie`: 513 position rows, ids from 0; its batches have no <eos> column (NO_EOS_MODEL_TYPES).
MAX_TOKENS = {"rnafm": 1024, "bert": 514, "rnaernie": 513}
# Backbones fed `<cls> x_1 ... x_L` without <eos> (`backbone_inputs`, `full_width`), keyed on config.model_type:
# RNAErnie, whose 513 positions cannot hold a 512-nt sequence with both special tokens.
NO_EOS_MODEL_TYPES = ("rnaernie",)
# LoRA rank sensitivity (lit/scope.md section 4, threat 14; README change 7): the `lora` arm's targets and dropout
# at ranks 4 and 64, alpha = 2 x rank as for r = 16 (alpha 32). Appended last, so every existing arm keeps its place.
LORA_RANK_ARMS = {"lora_r4": 4, "lora_r64": 64}
ARMS = ("onehot", "frozen_last", "frozen_mix", "lora", "full", "random_init", "lp_ft") + tuple(LORA_RANK_ARMS)
LORA_ARMS = ("lora",) + tuple(LORA_RANK_ARMS)
HEAD_ONLY_ARMS = ("onehot", "frozen_last", "frozen_mix")
FROZEN_ARMS = ("frozen_last", "frozen_mix")

PAD_ID, CLS_ID, EOS_ID = 0, 1, 2
NUCLEOTIDE_IDS = {"A": 6, "C": 7, "G": 8, "U": 9, "N": 10}
# structRFM's vocabulary (tokenizer.json at STRUCTRFM_REVISION), as {shared id: its id}; `model_ids` applies it.
STRUCTRFM_IDS = {PAD_ID: 3, CLS_ID: 1, EOS_ID: 2, NUCLEOTIDE_IDS["A"]: 5, NUCLEOTIDE_IDS["U"]: 6,
                 NUCLEOTIDE_IDS["C"]: 7, NUCLEOTIDE_IDS["G"]: 8, NUCLEOTIDE_IDS["N"]: 9}
# Shared id -> the backbone's own id, keyed on config.model_type; a model_type not listed uses the shared ids.
# Shared ids encode_batch never emits (3, 4, 5) map to structRFM's [UNK].
ID_TABLES = {"bert": torch.tensor([STRUCTRFM_IDS.get(i, 0) for i in range(max(NUCLEOTIDE_IDS.values()) + 1)])}
ONEHOT_DIM = 64

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
_ATTENTION = r"attention\.self\.(query|key|value)|attention\.output\.dense"
LORA_TARGETS = {
    "ernierna": rf".*encoder\.layer\.\d+\.({_ATTENTION}|intermediate\.dense|output\.dense)",
    "rinalmo-mega": rf".*encoder\.layer\.\d+\.({_ATTENTION}|intermediate\.(linear|linear_gate)|output\.dense)",
}
LORA_TARGETS["rinalmo-micro"] = LORA_TARGETS["rinalmo-mega"]  # same class, same module names
LORA_TARGETS["rnafm"] = LORA_TARGETS["ernierna"]  # same linear names (q/k/v, attention.output, intermediate, output)
LORA_TARGETS["structrfm"] = LORA_TARGETS["ernierna"]  # standard BERT names, the same as ERNIE-RNA's
LORA_TARGETS["rnaernie"] = LORA_TARGETS["ernierna"]  # the same names (q/k/v, attention.output, intermediate, output)


def lora_hparams(arm: str = "lora") -> dict:
    """{r, alpha, dropout} of a LoRA arm: `lora` is the spec's r=16 / alpha 32; the rank arms keep alpha = 2 x r."""
    if arm == "lora":
        return {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT}
    if arm not in LORA_RANK_ARMS:
        raise ValueError(f"{arm!r} is not a LoRA arm; expected one of {LORA_ARMS}")
    rank = LORA_RANK_ARMS[arm]
    return {"r": rank, "alpha": 2 * rank, "dropout": LORA_DROPOUT}


def encode_batch(seqs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids (B, L_max + 2) and attention mask for ACGUN sequences, exactly as RnaTokenizer encodes them."""
    width = max(len(s) for s in seqs) + 2
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    for row, seq in enumerate(seqs):
        ids[row, 0] = CLS_ID
        ids[row, 1 : len(seq) + 1] = torch.tensor([NUCLEOTIDE_IDS[c] for c in seq])
        ids[row, len(seq) + 1] = EOS_ID
    return ids, (ids != PAD_ID).long()


def model_ids(config, input_ids: torch.Tensor) -> torch.Tensor:
    """`encode_batch`'s shared ids as the backbone's own vocabulary (structRFM); unchanged for every other model."""
    table = ID_TABLES.get(getattr(config, "model_type", None))
    return input_ids if table is None else table.to(input_ids.device)[input_ids]


def no_eos(config) -> bool:
    """True for a backbone fed without <eos> (RNAErnie, NO_EOS_MODEL_TYPES)."""
    return getattr(config, "model_type", None) in NO_EOS_MODEL_TYPES


def backbone_inputs(config, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What the backbone is fed for `encode_batch`'s (ids, mask): `model_ids` and the mask, the same tensors for every
    model but RNAErnie, whose rows lose their <eos> (padding, mask 0) and the batch its last column (by then only
    padding), so each row is `<cls> x_1 ... x_L` and pads. `full_width` restores the width of its outputs."""
    ids = model_ids(config, input_ids)
    if not no_eos(config):
        return ids, attention_mask
    eos = input_ids == EOS_ID
    return ids.masked_fill(eos, PAD_ID)[:, :-1], attention_mask.masked_fill(eos, 0)[:, :-1]


def full_width(config, hidden: torch.Tensor) -> torch.Tensor:
    """A backbone output (B, T, d) at `encode_batch`'s width: RNAErnie's gets a zero column at the end, where
    `backbone_inputs` dropped one (`strip_special` removes it); any other model's is returned as is."""
    return F.pad(hidden, (0, 0, 0, 1)) if no_eos(config) else hidden


def strip_special(hidden: torch.Tensor) -> torch.Tensor:
    """Drop <cls> so that row t is nucleotide t; keeps L_max = width - 2 positions (pads/eos masked later)."""
    return hidden[:, 1:-1]


def check_tokenizer(repo: str) -> None:
    """Fail loudly if the real tokenizer no longer encodes ACGUN the way `encode_batch` (and, for structRFM,
    `model_ids`) assumes."""
    probe = ["ACGUNACGU", "GGC"]
    ids, mask = encode_batch(probe)
    if repo == MODEL_REPOS["structrfm"]:
        expected = _structrfm_encoding(repo, probe)
        ids = ID_TABLES["bert"][ids]
    else:
        from multimolecule import RnaTokenizer

        tokenizer = RnaTokenizer.from_pretrained(repo, **revision_kwargs(repo))
        expected = tokenizer(probe, padding=True, return_tensors="pt")
    if not (torch.equal(ids, expected["input_ids"]) and torch.equal(mask, expected["attention_mask"])):
        raise RuntimeError(f"{repo}: tokenizer encoding changed: {expected['input_ids'].tolist()}")


def _structrfm_encoding(repo: str, seqs: list[str]) -> dict[str, torch.Tensor]:
    """structRFM's real tokenizer on `seqs` in its pretraining layout: it adds no special tokens itself, so each
    sequence's nucleotide ids are wrapped in [CLS] ... [SEP] here and right-padded with [PAD]."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo, **revision_kwargs(repo))
    rows = [[tokenizer.cls_token_id, *tokenizer(s, add_special_tokens=False)["input_ids"], tokenizer.sep_token_id]
            for s in seqs]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [tokenizer.pad_token_id] * (width - len(r)) for r in rows])
    return {"input_ids": ids, "attention_mask": (ids != tokenizer.pad_token_id).long()}


def model_class(name: str) -> type:
    """The backbone class (no task head) for a model name: multimolecule's, transformers' BertModel for structRFM."""
    from multimolecule import ErnieRnaModel, RiNALMoModel, RnaErnieModel, RnaFmModel
    from transformers import BertModel

    return {"ernierna": ErnieRnaModel, "rinalmo-mega": RiNALMoModel, "rinalmo-micro": RiNALMoModel,
            "rnafm": RnaFmModel, "structrfm": BertModel, "rnaernie": RnaErnieModel}[name]


def max_tokens(config) -> int | None:
    """Longest batch a backbone of this config can embed (RNA-FM: 1,024 tokens; structRFM: 514; RNAErnie: 513,
    without <eos>), or None."""
    return MAX_TOKENS.get(getattr(config, "model_type", None))


def check_length(config, input_ids: torch.Tensor) -> None:
    """Raise if a batch of `encode_batch` ids is longer than the backbone's position table (RNA-FM, structRFM,
    RNAErnie, whose batch is counted without its <eos> column; a no-op for the others)."""
    limit, drop = max_tokens(config), int(no_eos(config))
    if limit is not None and input_ids.shape[1] - drop > limit:
        raise ValueError(f"{config.model_type}: batch of {input_ids.shape[1] - drop} tokens exceeds its {limit}-token "
                         f"position table ({limit - 2 + drop} nt); cap the sequences (rnaft.data.MAX_LEN)")


def load_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """Pretrained backbone, or the same architecture freshly initialised from the pretrained config."""
    check_tokenizer(MODEL_REPOS[name])
    cls = model_class(name)
    if pretrained:
        return cls.from_pretrained(MODEL_REPOS[name], add_pooling_layer=False, **revision_kwargs(name))
    config = cls.config_class.from_pretrained(MODEL_REPOS[name], **revision_kwargs(name))
    return cls(config, add_pooling_layer=False)


class OneHotFeatures(nn.Module):
    """One-hot over A, C, G, U, N followed by a linear embedding (the no-language-model baseline)."""

    def __init__(self, dim: int = ONEHOT_DIM):
        super().__init__()
        self.embed = nn.Linear(len(NUCLEOTIDE_IDS), dim)
        self.out_dim = dim

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, L_max, dim) features; special and pad positions get the bias only and are masked downstream."""
        ids = strip_special(input_ids) - NUCLEOTIDE_IDS["A"]
        is_base = (ids >= 0) & (ids < len(NUCLEOTIDE_IDS))
        onehot = F.one_hot(ids.clamp(0, len(NUCLEOTIDE_IDS) - 1), len(NUCLEOTIDE_IDS))
        return self.embed((onehot * is_base[..., None]).float())


class ScalarMix(nn.Module):
    """ELMo scalar mix: gamma * sum_k softmax(w)_k * LayerNorm(h_k), with parameter-free LayerNorm."""

    def __init__(self, n_layers: int):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(n_layers))
        self.gamma = nn.Parameter(torch.ones(()))

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Weighted sum over layers of (B, T, d) tensors."""
        if len(hidden_states) != self.weights.numel():  # zip below would silently drop layers
            raise ValueError(f"ScalarMix over {self.weights.numel()} layers got {len(hidden_states)} hidden states")
        probs = torch.softmax(self.weights, dim=0)
        normed = [F.layer_norm(h, h.shape[-1:]) for h in hidden_states]
        return self.gamma * sum(p * h for p, h in zip(probs, normed))


class BackboneFeatures(nn.Module):
    """Runs a transformer backbone and returns nucleotide-aligned features (last layer or a scalar mix).

    When `frozen` is true the backbone runs under `torch.no_grad()` and is pinned to eval mode (no dropout),
    whatever mode the surrounding module is put in; only the scalar mix (if any) can then train.
    """

    def __init__(self, backbone: nn.Module, mix: bool, frozen: bool):
        super().__init__()
        self.backbone = backbone
        self.frozen = frozen
        self.mix = ScalarMix(backbone.config.num_hidden_layers + 1) if mix else None
        self.out_dim = backbone.config.hidden_size
        if frozen:
            backbone.requires_grad_(False)
            backbone.eval()

    def train(self, mode: bool = True) -> "BackboneFeatures":
        """Switch train/eval mode, but keep a frozen backbone in eval mode."""
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def unfreeze(self, gradient_checkpointing: bool = True) -> "BackboneFeatures":
        """Make every backbone weight trainable and let it follow the module's train/eval mode (LP-FT stage 2).

        Gradient checkpointing is switched on (unless disabled), as `build_extractor` does for `full`, so the
        second stage has full fine-tuning's memory footprint. The caller sets the train/eval mode.
        """
        self.frozen = False
        self.backbone.requires_grad_(True)
        if gradient_checkpointing:
            self.backbone.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, L_max, hidden) features aligned to nucleotides."""
        config = self.backbone.config
        check_length(config, input_ids)
        ids, mask = backbone_inputs(config, input_ids, attention_mask)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            out = self.backbone(input_ids=ids, attention_mask=mask, output_hidden_states=self.mix is not None)
        if self.mix is not None:
            hidden = self.mix(tuple(full_width(config, h) for h in out.hidden_states))
        else:
            hidden = full_width(config, out.last_hidden_state)
        return strip_special(hidden)


def lora_config(name: str, arm: str = "lora") -> LoraConfig:
    """The LoRA config of a LoRA arm (default `lora`, the spec's r=16), targeting the attention q/k/v/o and FFN
    linears of one backbone."""
    hp = lora_hparams(arm)
    return LoraConfig(
        r=hp["r"], lora_alpha=hp["alpha"], lora_dropout=hp["dropout"], target_modules=LORA_TARGETS[name], bias="none"
    )


def build_extractor(name: str, arm: str, gradient_checkpointing: bool = True) -> nn.Module:
    """Per-token feature extractor for one arm; the result has an `out_dim` attribute.

    `name` is ignored for `onehot`. Gradient checkpointing is switched on (unless disabled) for every arm
    that backpropagates through the backbone: `full`, `random_init` and also the LoRA arms, because without it
    RiNALMo-mega + LoRA peaks at 13.1 GiB at L = 512 (token budget 2048), above worker_e's 12 GB.
    Checkpointing recomputes activations and does not change the result.
    `lp_ft` returns the frozen_last extractor (stage 1); stage 2 calls `BackboneFeatures.unfreeze`.
    """
    if arm == "onehot":
        return OneHotFeatures()
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    backbone = load_backbone(name, pretrained=arm != "random_init")
    if arm in LORA_ARMS + ("full", "random_init") and gradient_checkpointing:
        backbone.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    if arm in LORA_ARMS:
        backbone = get_peft_model(backbone, lora_config(name, arm))
    return BackboneFeatures(backbone, mix=arm == "frozen_mix", frozen=arm in FROZEN_ARMS + ("lp_ft",))


def count_params(module: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    params = list(module.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


def lora_module_names(module: nn.Module) -> list[str]:
    """Names of the modules that received LoRA adapters (for reports and tests)."""
    return sorted(n.rsplit(".lora_A", 1)[0] for n, _ in module.named_modules() if n.endswith(".lora_A"))


def main() -> None:
    """Print tokenizer check, sizes, LoRA targets and parameter counts for every model x arm (run on worker_a)."""
    from rnaft.head import PairHead

    for name in MODEL_REPOS:
        print(f"{name}:")  # load_backbone fails here if the tokenizer no longer matches encode_batch
        for arm in ARMS[1:]:
            extractor = build_extractor(name, arm)
            head = PairHead(extractor.out_dim)
            trainable, total = count_params(nn.ModuleList([extractor, head]))
            extra = ""
            if arm == "frozen_last":
                cfg = extractor.backbone.config
                extra = f" layers={cfg.num_hidden_layers} hidden={cfg.hidden_size}"
            if arm in LORA_ARMS:
                targets = lora_module_names(extractor)
                extra = f" lora_modules={len(targets)} e.g. {sorted({t.split('layer.0.')[-1] for t in targets if 'layer.0.' in t})}"
            print(f"  {arm:12s} trainable={trainable:>12,d} total={total:>12,d}{extra}")
    head = PairHead(ONEHOT_DIM)
    trainable, total = count_params(nn.ModuleList([OneHotFeatures(), head]))
    print(f"none: onehot trainable={trainable:,d} total={total:,d}")


if __name__ == "__main__":
    main()
