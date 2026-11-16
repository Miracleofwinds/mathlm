"""torch's F.linear_cross_entropy on a GPU, where it takes another path than on the CPU: mixed-precision matmuls, and the table's gradient summed straight
into bf16. Both gradients at the main run's sizes against fp32, with the plain chunked CE beside it to show what bf16 rounding costs anyway.

    python -m tests.test_fused_ce        seconds on an A100, skips without CUDA

Logits with the spread they have at the start of training, and with a trained model's. The targets come from the model's own probabilities, so in the second
case the softmax and the one-hot nearly cancel, which is where rounding hurts most.
"""
import sys

import torch

from mathlm.losses import chunked_cross_entropy
from tests.test_fla_kernel import cosine

VOCAB, WIDTH, TOKENS, CHUNK = 101_760, 1024, 10_240, 1024
TABLE_STD = 0.02
SPREADS = (0.64, 4.0)   # the standard deviation of the logits
FLOOR = 0.99            # the lowest cosine: the gradients of two batches disagree far more than this


def draw_targets(hidden: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.multinomial((h @ table.T).softmax(-1), 1).squeeze(1) for h in hidden.split(CHUNK)])


def run(hidden: torch.Tensor, table: torch.Tensor, targets: torch.Tensor, bf16: bool, fused: bool) -> tuple:
    """Mean loss, both gradients and the peak memory in GiB, of one CE on these tensors. TF32 as in training, and real fp32 for the reference."""
    h, w = hidden.clone().requires_grad_(), table.clone().requires_grad_()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = bf16
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        loss, n = chunked_cross_entropy(h, w, targets, chunk_size=CHUNK, fused=fused)
    (loss / n).backward()
    return (loss / n).item(), h.grad, w.grad, torch.cuda.max_memory_allocated() / 2**30


def main() -> int:
    if not torch.cuda.is_available():
        print("skipped: needs CUDA")
        return 0
    worst = 1.0
    for spread in SPREADS:
        torch.manual_seed(0)
        table = torch.randn(VOCAB, WIDTH, device="cuda") * TABLE_STD
        hidden = torch.randn(TOKENS, WIDTH, device="cuda") * spread / (TABLE_STD * WIDTH**0.5)
        targets = draw_targets(hidden, table)
        reference = run(hidden, table, targets, bf16=False, fused=False)
        for name, fused in (("plain", False), ("fused", True)):
            loss, g_h, g_w, peak = run(hidden, table, targets, bf16=True, fused=fused)
            cos_h, cos_w = cosine([reference[1]], [g_h]), cosine([reference[2]], [g_w])
            print(f"logit spread {spread}, {name} CE: loss {loss:.4f} against fp32 {reference[0]:.4f}, cosine with fp32 for hidden {cos_h:.6f} and table {cos_w:.6f}, "
                  f"peak {peak:.2f} GiB (fp32 {reference[3]:.2f})", flush=True)
            if fused:
                worst = min(worst, cos_h, cos_w)
    print(f"fused CE: {'PASS' if worst >= FLOOR else 'FAIL'}, worst gradient cosine {worst:.6f}, needs {FLOOR}", flush=True)
    return 0 if worst >= FLOOR else 1


def test_fused_ce():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
