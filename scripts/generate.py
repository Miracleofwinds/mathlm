"""Try an HF checkpoint by hand: a pretrained model continues the text you type, and with --chat a chat model answers it.

    python scripts/generate.py out/pretrain_545m/hf                        # interactive; an empty line quits
    python scripts/generate.py out/pretrain_545m/hf -p 'Question: What is 17 + 26?\\nAnswer:'
    python scripts/generate.py out/pretrain_545m/hf --temperature 0.7      # sample instead of greedy
    python scripts/generate.py out/sft_c_545m/hf --chat                    # an SFT model: each line is a user turn
    python scripts/generate.py out/sft_m_545m/hf --chat --boxed -p 'What is 17 + 26?'
    python scripts/generate.py Qwen/Qwen3.5-4B --chat --boxed              # a teacher, in its own chat template
    python scripts/generate.py Qwen/Qwen3.5-4B --chat --boxed --think      # the same with its thinking mode on

A pretrained model only continues text, so a prompt should look like the start of a document, for example
"Question: ...\\nAnswer:" or "Problem: ...\\nSolution:". Type \\n for a line break, or paste several lines between two
lines of three double quotes (\"\"\"). Generation stops at <|endoftext|>, at a new "Question:" or "Problem:" paragraph, at
two blank lines (the stops of mathlm/eval/run_eval.py's base mode; --no-stop turns these off), or after
--max-new-tokens; Ctrl-C stops it early. With --chat the prompt is one user turn and generation stops at the end of the
assistant's turn. Our exports (a directory with mathlm_config.json) get the SFT format of mathlm/chat.py; any other
model, such as a Qwen teacher, gets its own chat template with thinking off unless --think, as
mathlm/data/gen_teacher_solutions.py writes teacher prompts. --boxed adds the instruction both of those use. In chat,
/gsm8k or /math500 runs a random test problem (/gsm8k 12 runs number 12) and grades the answer as run_eval does.
Each prompt is a new conversation.

Needs only torch and transformers, so it also runs on the PC or NSCC. On a Mac it runs on MPS in bf16 (--dtype fp32 to
compare), with transformers' PyTorch fallback for the linear attention. On the M4 Pro (2026-11-09) our 545M student
decoded about 100 tokens/s (72 in fp32, under 1 on the CPU), Qwen3.5-0.8B about 80, and Qwen3.5-4B about 21 with a
9.6 GB peak memory footprint.
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)   # a macOS note on import

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

try:
    import readline  # noqa: F401  (arrow keys and history in input())
except ImportError:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mathlm.chat import MATH_INSTRUCTION, end_token_ids, format_prompt  # noqa: E402
from mathlm.data.problem_sets import extract_prediction, is_correct, load_problems  # noqa: E402

STOPS = ["\n\nQuestion:", "\n\nProblem:", "\n\n\n"]      # BASE_STOPS in mathlm/eval/run_eval.py


class TimedStreamer(TextStreamer):
    """Prints like TextStreamer and notes when the first new token arrives, which splits prefill from decoding."""
    first: float | None = None

    def put(self, value):
        if self.first is None and not self.next_tokens_are_prompt:
            self.first = time.time()
        super().put(value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="an HF directory or hub id, for example out/pretrain_545m/hf or Qwen/Qwen3.5-4B")
    ap.add_argument("-p", "--prompt", action="append", help="generate for this prompt and exit; can be given more than once")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="default 200, or 1024 with --chat and 8192 with --think")
    ap.add_argument("--temperature", type=float, default=0.0, help="0, the default, is greedy")
    ap.add_argument("--top-p", type=float, default=0.95, help="used when sampling")
    ap.add_argument("--seed", type=int, default=0, help="used when sampling")
    ap.add_argument("--no-stop", action="store_true", help="stop only at <|endoftext|> or --max-new-tokens")
    ap.add_argument("--chat", action="store_true", help="the prompt is a user turn for a chat model")
    ap.add_argument("--boxed", action="store_true", help="with --chat, ask for the final answer in \\boxed{} as run_eval does")
    ap.add_argument("--think", action="store_true", help="with --chat and a model's own template, turn its thinking mode on")
    ap.add_argument("--device", default="auto", help="auto (CUDA, else MPS, else CPU), cpu, mps or cuda")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"], help="auto is fp32 on the CPU, else bf16")
    args = ap.parse_args()
    max_new = args.max_new_tokens or (8192 if args.think else 1024 if args.chat else 200)

    hf_logging.set_verbosity_error()        # without fla installed, transformers notes its PyTorch fallback for every kernel
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if args.dtype == "fp32" or (args.dtype == "auto" and device == "cpu") else torch.bfloat16
    ours = os.path.isfile(os.path.join(args.model, "mathlm_config.json"))     # our exports; others use their own template
    t = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    ends = end_token_ids(tok)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{type(model).__name__}, {n_params / 1e6:.0f}M parameters, {str(dtype).split('.')[-1]}, "
          f"{sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9:.1f} GB, on {device}, "
          f"loaded in {time.time() - t:.1f} s")
    if args.chat:
        print("chat format: " + ("our SFT format (mathlm/chat.py)" if ours else
                                 f"the model's own template, thinking {'on' if args.think else 'off'}")
              + (", with the \\boxed{} instruction" if args.boxed else ""))

    def chat_text(prompt: str) -> str:
        if ours:
            return format_prompt(prompt, MATH_INSTRUCTION if args.boxed else None)
        user = f"{prompt.strip()}\n{MATH_INSTRUCTION}" if args.boxed else prompt.strip()
        return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=args.think)

    def run(prompt: str) -> str:
        prompt = prompt.replace("\\n", "\n")
        text = chat_text(prompt) if args.chat else prompt
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
        streamer = TimedStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, streamer=streamer)
        if args.temperature > 0:
            kw.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
        else:
            kw.update(do_sample=False)
        if args.chat:
            kw.update(eos_token_id=ends)
        elif not args.no_stop:
            kw.update(stop_strings=STOPS, tokenizer=tok)
        torch.manual_seed(args.seed)
        print(f"user: {prompt}\nassistant: " if args.chat else prompt, end="", flush=True)
        t0 = time.time()
        try:
            with torch.no_grad():
                out = model.generate(**enc, **kw)
        except KeyboardInterrupt:
            print("\n[stopped]\n")
            return ""
        t1, n = time.time(), out.shape[1] - enc.input_ids.shape[1]
        first = streamer.first or t1
        rate = f", then {(n - 1) / (t1 - first):.1f} tokens/s" if n > 1 and t1 > first else ""
        cut = "; stopped by --max-new-tokens" if n >= max_new and int(out[0, -1]) not in ends else ""
        print(f"{chr(10) if args.chat else ''}[{enc.input_ids.shape[1]} prompt tokens, first new token after "
              f"{first - t0:.2f} s; {n} new tokens{rate}{cut}]")
        return tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)

    if args.prompt:
        for p in args.prompt:
            run(p)
            print()
        return
    print("Type a question" if args.chat else "Type the start of a text", end="")
    print(', with \\n for a line break, or paste several lines between two lines of """.'
          + (" /gsm8k or /math500 runs a test problem." if args.chat else "") + " An empty line quits.\n")
    sets: dict[str, list[dict]] = {}
    while True:
        try:
            line = input("> ")
            if line.strip() == '"""':
                lines = []
                while (more := input()).strip() != '"""':
                    lines.append(more)
                line = "\n".join(lines)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            break
        cmd, _, arg = line.strip().partition(" ")
        if args.chat and cmd in ("/gsm8k", "/math500"):
            name = cmd[1:]
            if name not in sets:
                sets[name] = load_problems(name, "test")
            rows = sets[name]
            i = int(arg) % len(rows) if arg.strip().isdigit() else random.randrange(len(rows))
            print(f"[{name} test #{i}]")
            reply = run(rows[i]["problem"]).split("</think>")[-1]        # the answer, after any thinking
            pred = extract_prediction(reply)
            print(f"[gold {rows[i]['answer']}, answer {pred}: {'correct' if is_correct(pred, rows[i]['answer']) else 'wrong'}]")
        else:
            run(line)
        print()


if __name__ == "__main__":
    main()
