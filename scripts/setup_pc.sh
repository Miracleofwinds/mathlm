#!/usr/bin/env bash
# One-time setup on the 5070 Ti machine (Linux or WSL). Blackwell (sm_120) needs CUDA 12.8+ wheels.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("bf16 ok:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
PY
echo "optional: pip install wandb vllm"
