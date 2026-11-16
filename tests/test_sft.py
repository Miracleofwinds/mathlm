"""SFT on the CPU: the conversation format and where the loss falls, the batching, the GSM8K conversion, and a run that stops
and resumes ending exactly where a straight run ends.

    python -m pytest -q tests/test_sft.py        seconds, with a tiny Qwen3.5 model in the student's vocab
"""
import json
import os
import random
import tempfile

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mathlm.chat import format_conversation, format_example
from mathlm.data.build_sft_data import gsm8k_solution
from mathlm.model35 import CausalLM35, Model35Config
from mathlm.train.sft import Example, SFTConfig, encode_rows, micro_batches, train

TOKENIZER = "tokenizer/qwen38-math96k"
DIALOGUE = [{"role": "system", "content": "You are a tutor."}, {"role": "user", "content": "Is 7 prime?"},
            {"role": "assistant", "content": "Yes: its only divisors are 1 and 7."},
            {"role": "user", "content": "And 9?"}, {"role": "assistant", "content": "No, 9 = 3 x 3."}]


def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def test_one_turn_conversation_is_format_example():
    msgs = DIALOGUE[1:3]
    prompt, completion = format_example(msgs[0]["content"], msgs[1]["content"], None)
    assert "".join(text for text, _ in format_conversation(msgs)) == prompt + completion
    tok = tokenizer()
    (a,), _ = encode_rows([{"messages": msgs}], tok, "", 4096)
    (b,), _ = encode_rows([{"problem": msgs[0]["content"], "solution": msgs[1]["content"]}], tok, "", 4096)
    assert a.ids == b.ids and a.labels == b.labels


def test_loss_covers_only_the_assistant_turns():
    tok = tokenizer()
    (ex,), _ = encode_rows([{"messages": DIALOGUE}], tok, "Put the answer in a box.", 4096)
    text = "".join(piece for piece, _ in format_conversation(DIALOGUE))
    assert ex.ids == tok(text, add_special_tokens=False)["input_ids"], "pieces must tokenize as the whole text does"
    trained = [i for i, y in zip(ex.ids, ex.labels) if y != -100]
    assert tok.decode(trained) == "Yes: its only divisors are 1 and 7.<|im_end|>\nNo, 9 = 3 x 3.<|im_end|>\n"
    assert ex.n_trained == len(trained) and ex.labels[0] == -100
    assert "box" not in tok.decode(ex.ids), "a conversation gets no instruction"


def test_problem_rows_get_the_instruction():
    tok = tokenizer()
    (ex,), _ = encode_rows([{"problem": "1 + 1?", "solution": "2", "source": "s"}], tok, "Box it.", 4096)
    assert tok.decode(ex.ids) == "<|im_start|>user\n1 + 1?\nBox it.<|im_end|>\n<|im_start|>assistant\n2<|im_end|>\n"
    assert tok.decode([i for i, y in zip(ex.ids, ex.labels) if y != -100]) == "2<|im_end|>\n"
    assert ex.source == "s"


def test_a_prefix_is_context():
    tok = tokenizer()
    row = {"problem": "1 + 1?", "prefix": "Step 1: add.\n", "solution": "So \\boxed{2}."}
    (ex,), _ = encode_rows([row], tok, "Box it.", 4096)
    assert tok.decode(ex.ids) == ("<|im_start|>user\n1 + 1?\nBox it.<|im_end|>\n<|im_start|>assistant\nStep 1: add.\n"
                                  "So \\boxed{2}.<|im_end|>\n")
    assert tok.decode([i for i, y in zip(ex.ids, ex.labels) if y != -100]) == "So \\boxed{2}.<|im_end|>\n"


def test_rows_with_nothing_to_train_are_dropped():
    tok = tokenizer()
    rows = [{"problem": "word " * 50, "solution": "answer"}, {"problem": "short", "solution": "answer"}]
    kept, dropped = encode_rows(rows, tok, "", 20)
    assert dropped == 1 and len(kept) == 1


def test_micro_batches_cover_each_row_once_within_the_budget():
    rng = random.Random(0)
    examples = [Example([0] * rng.randint(1, 3000), [], "x", 1) for _ in range(200)]
    idx = list(range(200))
    for budget in (4096, 12288):
        batches = micro_batches(examples, idx, 3, budget)
        assert sorted(i for mb in batches for i in mb) == idx
        for mb in batches:
            assert len(mb) * max(len(examples[i].ids) for i in mb) <= budget
    by_rows = micro_batches(examples, idx, 3, 0)
    assert sorted(i for mb in by_rows for i in mb) == idx and all(len(mb) == 3 for mb in by_rows[:-1])


def test_gsm8k_solution():
    s = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nIn all she sold 48+24 = <<48+24=72>>72 clips.\n#### 72"
    assert gsm8k_solution(s, "72") == ("Natalia sold 48/2 = 24 clips in May.\nIn all she sold 48+24 = 72 clips.\n"
                                       "The answer is \\boxed{72}.")


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def test_resumed_run_ends_where_a_straight_run_does():
    torch.manual_seed(0)
    cfg = Model35Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                        linear_value_head_dim=8, max_position_embeddings=512, precision="fp32")
    with tempfile.TemporaryDirectory() as tmp:
        CausalLM35(cfg).save_hf(os.path.join(tmp, "start"), TOKENIZER)
        rows = [{"problem": f"What is {a} + {b}?", "solution": f"{a} + {b} = {a + b}.", "source": "sum"} for a, b in
                [(1, 2), (3, 4), (5, 6)]] + [{"messages": DIALOGUE, "source": "dialogue"}]
        write_jsonl(os.path.join(tmp, "train.jsonl"), rows)
        write_jsonl(os.path.join(tmp, "val.jsonl"), rows[:1] + rows[3:])
        common = dict(model=os.path.join(tmp, "start"), train_jsonl=os.path.join(tmp, "train.jsonl"),
                      val_jsonl=os.path.join(tmp, "val.jsonl"), epochs=3, rows_per_step=2, micro_batch_tokens=64, lr=1e-3,
                      warmup_frac=0.2, eval_interval=2, log_interval=1, device="cpu", precision="fp32")
        train(SFTConfig(out_dir=os.path.join(tmp, "straight"), **common))
        train(SFTConfig(out_dir=os.path.join(tmp, "resumed"), stop_after_steps=3, **common))
        assert not os.path.exists(os.path.join(tmp, "resumed", "hf")), "a stopped run does not export"
        train(SFTConfig(out_dir=os.path.join(tmp, "resumed"), auto_resume=True, **common))

        a = torch.load(os.path.join(tmp, "straight", "ckpt.pt"), weights_only=False)
        b = torch.load(os.path.join(tmp, "resumed", "ckpt.pt"), weights_only=False)
        assert a["step"] == b["step"] == 6 and a["tokens"] == b["tokens"]
        for k in a["model"]:
            assert torch.equal(a["model"][k], b["model"][k]), k
        start = load_file(os.path.join(tmp, "start", "model.safetensors"))
        end = load_file(os.path.join(tmp, "straight", "hf", "model.safetensors"))
        assert any(not torch.equal(start[k], end[k]) for k in start), "training changed nothing"

        tok = tokenizer()
        with open(os.path.join(tmp, "straight", "hf", "config.json")) as f:
            assert json.load(f)["eos_token_id"] == tok.convert_tokens_to_ids("<|im_end|>")
        with open(os.path.join(tmp, "straight", "hf", "generation_config.json")) as f:
            assert json.load(f)["eos_token_id"] == [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        with open(os.path.join(tmp, "straight", "log.jsonl")) as f:
            log = [json.loads(line) for line in f]
        assert {"val/loss", "val/sum", "val/dialogue"} <= set(log[0]) and log[0]["step"] == 0
        assert sum("train/loss" in r for r in log) == 6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
