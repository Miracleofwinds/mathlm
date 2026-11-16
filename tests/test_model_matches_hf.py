"""Milestone 1: the from-scratch implementation reproduces transformers' logits for real Qwen weights.

    python -m tests.test_model_matches_hf                      # Qwen/Qwen3-0.6B (~1.2 GB download, fp32 on CPU)
    python -m tests.test_model_matches_hf Qwen/Qwen2.5-0.5B    # qwen2-style: attention bias, no QK-norm

Also checks save_hf -> AutoModelForCausalLM round trip, which is what vLLM / TRL rely on.

The student uses the Qwen3.5 / 3.8 vocab, but its architecture is Qwen3 dense, so parity is checked
against a Qwen3 checkpoint (Qwen3.5 and later are hybrid linear-attention models).
"""
import os
import sys
import tempfile

import torch

from mathlm.model import CausalLM

TEXTS = ["The derivative of x^2 is", "Question: What is 12 * 7?\nAnswer:", "Let V be a vector space over"]


def main(repo: str = "Qwen/Qwen3-0.6B", atol: float = 2e-3):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo)
    hf = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    ours = CausalLM.from_hf(repo, dtype=torch.float32).eval()
    print(f"{repo}: ours {ours.num_params()/1e6:.1f}M params ({ours.num_params(True)/1e6:.1f}M non-embedding), "
          f"hf {sum(p.numel() for p in hf.parameters())/1e6:.1f}M")

    worst = 0.0
    with torch.no_grad():
        for text in TEXTS:
            ids = tok(text, return_tensors="pt")["input_ids"]
            ref = hf(input_ids=ids).logits
            got = ours.forward_logits(ids)
            diff = (ref - got).abs().max().item()
            worst = max(worst, diff)
            same_argmax = (ref.argmax(-1) == got.argmax(-1)).float().mean().item()
            print(f"  max|Δlogit|={diff:.2e}  argmax agreement={same_argmax:.3f}  text={text[:32]!r}")
    assert worst < atol, f"logits differ by {worst:.3e} (> {atol})"

    # round trip through our exporter
    with tempfile.TemporaryDirectory() as d:
        ours.save_hf(d, repo)
        re = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        ids = tok(TEXTS[0], return_tensors="pt")["input_ids"]
        with torch.no_grad():
            diff = (re(input_ids=ids).logits - hf(input_ids=ids).logits).abs().max().item()
        print(f"  save_hf round trip through transformers: max|Δlogit|={diff:.2e}")
        assert diff < atol
        print("  files:", sorted(os.listdir(d)))
    print("model parity: PASS")


if __name__ == "__main__":
    main(*sys.argv[1:2])
