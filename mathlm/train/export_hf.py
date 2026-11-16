"""Export a pretrain/midtrain checkpoint (ckpt.pt) to an HF directory loadable by transformers/vLLM.

    python -m mathlm.train.export_hf --ckpt out/midtrain_100m/ckpt.pt --out out/midtrain_100m/hf --tokenizer tokenizer/qwen38-math96k
"""
from __future__ import annotations

import argparse

from ..model import model_from_dict
from .common import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/qwen38-math96k", help="the tokenizer the model was trained with")
    args = ap.parse_args()
    ckpt = load_checkpoint(args.ckpt, "cpu")
    model = model_from_dict(ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    model.save_hf(args.out, args.tokenizer)
    print(f"exported step {ckpt['step']} ({ckpt['tokens']/1e9:.3f}B tokens) -> {args.out}")


if __name__ == "__main__":
    main()
