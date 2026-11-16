#!/usr/bin/env bash
# One-time setup on an NSCC login node (compute nodes have no internet). Run it from a copy of the repo
# on scratch, at <scratch>/mathlm/mathlm, so data/ and out/ land on scratch too:
#   module load python/3.11.7-gcc11 && cd <scratch>/mathlm/mathlm && bash scripts/nscc_setup.sh
# The venv and the HF cache go next to the repo, in <scratch>/mathlm, where the job scripts look for them.
# Pretraining needs nothing from the Hub (the tokenizer is in the repo). SFT / OPD / eval will need the
# teachers and the eval sets in $MATHLM_HOME/hf, downloaded here on the login node before submitting.
set -euo pipefail
cd "$(dirname "$0")/.."
MATHLM_HOME=${MATHLM_HOME:-$(dirname "$PWD")}
mkdir -p "$MATHLM_HOME"

python3 -m venv "$MATHLM_HOME/venv"
source "$MATHLM_HOME/venv/bin/activate"
pip install --upgrade pip
# The A100 nodes' driver supports CUDA up to 12.8 (seen 2026-11-05). The newest wheel on PyPI needs 13.2, and with it torch cannot
# see the GPU and training runs on the CPU. This is the torch version the tests pass on, in its build for that driver.
TORCH_VERSION=${TORCH_VERSION:-2.14.1}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
pip install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
pip install -r requirements.txt "transformers==5.20.2"
# The training kernel (precision: fla_fused in the configs).
pip install "flash-linear-attention==0.6.0" "fla-core[cuda]==0.6.0"
# A later install can replace torch with PyPI's wheel when a package asks for a newer version, so check what ended up installed.
python -c "
import sys, torch, transformers, mathlm.train.pretrain
want = '$TORCH_VERSION+${TORCH_INDEX##*/}'
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)
sys.exit(0 if torch.__version__ == want else f'expected torch {want}: a later pip install replaced it')"
echo "venv: $MATHLM_HOME/venv   (scripts/nscc_pretrain.pbs activates it)"
