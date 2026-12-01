#!/usr/bin/env bash
# Build (or re-sync) the pilot's Python environment on a GPU worker, then check it.
#
# Run on the worker, from anywhere:   bash /path/to/rna/env_worker.sh [--check-only]
#
# Workers (all reached from worker_f through worker_a; see launch_pilot.sh):
#   worker_a   RTX 4090 24 GB        /workers/worker_a/rna   uv ~/.local/bin/uv
#   worker_e  RTX 3080 Ti 12 GB     /workers/worker_e/rna        uv ~/.local/bin/uv          (ssh user_e@worker_e from worker_a)
#   worker_c  RTX 4080 SUPER 16 GB  /workers/worker_c/rna    uv /workers/worker_c/rna/bin/uv  (ssh user_c@worker_c from worker_a;
#                                                   keep everything under /workers/worker_c, see its RUNBOOK.md)
#   worker_d  RTX 4080 SUPER 16 GB  /workers/worker_d/rna      uv /workers/worker_d/rna/bin/uv    (ssh worker_d from worker_a, or from worker_f
#                                                   with ProxyJump worker_a; the user's desktop)
# Data (rna/data/) and the two model repos of the HF cache (cache/hf/hub/models--multimolecule--{ernierna,
# rinalmo-mega} plus the weight blobs they link to in cache/hf/hub/blobs/) are rsynced from worker_a, never
# downloaded again; the HF token and the dataset repos are not copied.
#
# What it does, inside the rna/ directory that holds this script (ROOT):
#   1. finds uv: $UV, else ROOT/bin/uv, else ~/.local/bin/uv, else uv on PATH;
#   2. creates ROOT/.venv with uv-managed CPython 3.12.13 (the interpreter of worker_a's reference venv);
#   3. `uv pip sync` against ROOT/requirements.lock.txt, so the venv holds exactly the pinned packages
#      (torch 2.14.1+cu130 comes from the PyTorch cu130 index, everything else from PyPI);
#   4. checks: the installed set equals the lock file, the key packages import, and, when the HF model
#      cache (ROOT/cache/hf) has been copied over, one ERNIE-RNA forward pass + the 2D head run on the GPU.
#
# uv's cache, its Python downloads and temporary files go to $UV_CACHE_DIR, $UV_PYTHON_INSTALL_DIR and
# $TMPDIR when the caller sets them (worker_c must keep everything under /workers/worker_c), else under ROOT/cache/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_VERSION=3.12.13
TORCH_INDEX=https://download.pytorch.org/whl/cu130

export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/cache/uv-python}"
export TMPDIR="${TMPDIR:-$ROOT/cache/tmp}"
export UV_NO_MODIFY_PATH=1
export HF_HOME="$ROOT/cache/hf"
export HF_HUB_OFFLINE=1   # the check uses the copied cache only; nothing is downloaded from the Hub
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR"

find_uv() {
  for candidate in "${UV:-}" "$ROOT/bin/uv" "$HOME/.local/bin/uv" "$(command -v uv || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then echo "$candidate"; return; fi
  done
  echo "env_worker: no uv found (set UV=/path/to/uv or copy it to $ROOT/bin/uv)" >&2
  exit 1
}

build_venv() {
  local uv="$1"
  if [ ! -x "$ROOT/.venv/bin/python" ]; then
    "$uv" venv --python "$PYTHON_VERSION" --python-preference only-managed "$ROOT/.venv"
  fi
  "$uv" pip sync --python "$ROOT/.venv/bin/python" \
    --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match \
    "$ROOT/requirements.lock.txt"
}

check_lock() {
  local uv="$1"
  if diff <("$uv" pip freeze --python "$ROOT/.venv/bin/python" | sort) \
          <(grep -v '^#' "$ROOT/requirements.lock.txt" | sed '/^$/d' | sort) >/dev/null; then
    echo "check: installed packages == requirements.lock.txt"
  else
    echo "check: installed packages DIFFER from requirements.lock.txt:" >&2
    diff <("$uv" pip freeze --python "$ROOT/.venv/bin/python" | sort) \
         <(grep -v '^#' "$ROOT/requirements.lock.txt" | sed '/^$/d' | sort) >&2 || true
    exit 1
  fi
}

check_runtime() {
  cd "$ROOT"
  PYTHON_VERSION="$PYTHON_VERSION" .venv/bin/python -W ignore - <<'EOF'
import os
import sys
from importlib.metadata import version

import multimolecule, peft, RNA, torch, transformers  # noqa: F401  (import check)

if sys.version.split()[0] != os.environ["PYTHON_VERSION"]:
    print(f"check: WARNING python {sys.version.split()[0]} is not the reference {os.environ['PYTHON_VERSION']} "
          "(the venv was not built by this script with a uv-managed interpreter); packages are still checked")
print(f"check: python {sys.version.split()[0]} " + " ".join(
    f"{pkg} {version(pkg)}" for pkg in ("torch", "transformers", "peft", "multimolecule", "viennarna")))
print(f"check: RNA.fold('GGGGAAACCCC') = {RNA.fold('GGGGAAACCCC')[0]}")
assert torch.cuda.is_available(), "CUDA is not available"
print(f"check: GPU {torch.cuda.get_device_name()} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)")
if not os.path.isdir(os.path.join(os.environ["HF_HOME"], "hub", "models--multimolecule--ernierna")):
    print("check: no HF model cache in cache/hf yet; skipped the forward pass")
    sys.exit(0)
from rnaft.head import PairHead
from rnaft.models import build_extractor, encode_batch

extractor = build_extractor("ernierna", "frozen_last").cuda()
head = PairHead(extractor.out_dim).cuda()
ids, mask = encode_batch(["GGGGAAACCCCAUGCAUGC", "ACGUN"])
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    logits = head(extractor(ids.cuda(), mask.cuda()), torch.tensor([19, 5]).cuda())
assert logits.shape == (2, 19, 19) and torch.isfinite(logits).all()
print(f"check: ernierna frozen_last forward + head on GPU OK, logits {tuple(logits.shape)}")
EOF
}

main() {
  local uv
  uv="$(find_uv)"
  echo "env_worker: root $ROOT, uv $uv ($("$uv" --version)), cache $UV_CACHE_DIR"
  if [ "${1:-}" != "--check-only" ]; then
    build_venv "$uv"
  fi
  check_lock "$uv"
  check_runtime
}

main "$@"
