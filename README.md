# rna-finetune-ood

Code for a study of how adaptation methods for RNA foundation models (frozen probes, linear probing then fine-tuning,
LoRA, full fine-tuning, random initialisation) affect RNA secondary-structure prediction on new RNA families
(out-of-distribution test sets), on bpRNA and CHANRG, for six pretrained encoders.

This repository holds the code, the split manifests and the results of the study: the result file of every run,
the analysis outputs and the pretraining-exposure audit. Datasets, model weights and documents are not included.
The split manifests and the exposure tables list sequence identifiers only, without sequences or structures.

## Layout

| path | content |
|---|---|
| `rna/rnaft/` | the Python package (modules listed below) |
| `rna/tests/`, `rna/pytest.ini` | the test suite |
| `rna/requirements.lock.txt` | pinned environment |
| `rna/env_worker.sh` | builds that environment with `uv` and checks it |
| `rna/launch_pilot.sh`, `rna/launch_chanrg.sh` | the launchers that ran the grid on several GPU machines over ssh (kept for the record; machine names are placeholders `worker_a` to `worker_g`) |
| `rna/splits/` | split manifests: the identifiers of every split of bpRNA and CHANRG and of the 30,000-sequence CHANRG training subsample (`rna/splits/README.md`) |
| `rna/results/fleet/` | the result JSON of every training run, per GPU machine (`worker_a` to `worker_g`), and the exposure audit tables |
| `rna/results/analysis_2026-11-28/` | analysis outputs behind the tables and figures: contrasts, diagnostics, exposure strata, unexposed test sets, drift, near-tie check |

| module | role |
|---|---|
| `data.py` | dataset preparation: bpRNA (TR0, VL0, TS0, bpRNA-new) and CHANRG |
| `models.py` | per-token feature extractors for every arm and encoder (ERNIE-RNA, RiNALMo micro and mega, RNA-FM, RNAErnie, structRFM, one-hot) |
| `head.py` | the shared 2D pairing head and decoding rule, identical in every arm |
| `train.py` | one training run of one arm |
| `grid.py` | the learning-rate screen on seed 0, then the remaining seeds at each cell's validation-best rate |
| `metrics.py`, `auprc.py` | base-pair precision, recall, F1; average precision over pair scores |
| `report.py`, `analysis.py`, `diagnostics.py`, `divergence.py` | result tables, paired bootstraps, Holm-adjusted contrasts, diagnostics, the diverged-run rule |
| `wiseft.py`, `drift.py`, `checkpoint.py` | WiSE-FT weight interpolation, representation drift, checkpoints |
| `baselines.py` | ViennaRNA RNAfold baseline |
| `chanrg_repro.py`, `dense_unet.py` | reproduction of the CHANRG training and scoring protocol |
| `exposure*.py`, `newsets/` | pretraining-exposure audit of the test sets, and test sets built from sources released after the encoders' pretraining cutoffs |

Some docstrings and comments refer to design documents (`README` sections, `SPEC_pilot.md`, `docs/`) that are not part
of this repository.

## Install and test

```bash
cd rna
python3.12 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.lock.txt
HF_HOME=$PWD/cache/hf .venv/bin/python -m pytest -p no:warnings -o addopts="" -q
```

`env_worker.sh` builds the same environment with `uv` (CPython 3.12.13). The suite runs on CPU. Without a GPU the
two tests that start CUDA child processes (`test_real_child_processes`, `test_real_child_process_chanrg` in
`tests/test_grid.py`) fail, and tests that need cached model weights are skipped.

## Data and weights (obtain from the public sources)

| data | source | prepare with |
|---|---|---|
| bpRNA TR0, VL0, TS0 | Hugging Face `multimolecule/bprna-spot` | `python -m rnaft.data --prepare` |
| bpRNA-new | Hugging Face `multimolecule/bprna-new` | same command |
| CHANRG | Hugging Face `multimolecule/chanrg` (gated: request access, log in with a token) | `python -m rnaft.data --prepare --dataset chanrg` |
| pretrained encoders | Hugging Face `multimolecule/{ernierna,rinalmo-micro,rinalmo-mega,rnafm,rnaernie}`, `heqin-zhu/structRFM` (pinned revisions in `rnaft/models.py`) | downloaded on first use |
| post-cutoff PDB chains, designed RNAs | RCSB PDB, OpenKnot / EternaBench | `rnaft.newsets` |
| pretraining corpora for the exposure audit | RNAcentral and Rfam releases | `rnaft.exposure*` |

Prepared files go to `rna/data/`; runs write to `rna/results/`.

## License

The code is released under the MIT License (`LICENSE`). It depends on MultiMolecule, which is AGPL-3.0, and the
datasets and pretrained encoders keep the licenses of their sources.
