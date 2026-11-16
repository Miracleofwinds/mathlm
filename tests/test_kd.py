"""Offline distillation (train/kd.py) on the CPU: rows scored by score_teacher, with a tiny random teacher in the real teacher's
vocab, train a tiny student with each loss. Every completion lines up with its targets, the log has all three losses for
the steps and the val set, the loss trained on falls, and a row that is not tokenized as the teacher scored it stops the run.

    python -m tests.test_kd

Seconds. Needs what tests/test_score_teacher.py needs (the Qwen3.5-4B tokenizer and the Qwen3.8 tokenizer.json in the HF
cache); without them it skips with a message.
"""
import gzip
import json
import os
import shutil
import tempfile

import numpy as np
import torch

from mathlm.data.score_teacher import fold_tensors, rows_sha, score_part, write_part
from mathlm.model35 import CausalLM35, Model35Config
from mathlm.train.kd import KDConfig, scored_examples, train
from tests.test_score_teacher import TOKENIZER, setup, tiny_teacher


def scored_dir(tmp: str) -> str | None:
    """A score_teacher directory with one part: a correct row, a wrong one, and a cut one (no <|im_end|>)."""
    s = setup()
    if s is None:
        return None
    a, rows = s
    rows = [{**rows[0], "correct": True, "finish": "stop"}, {**rows[2], "correct": False, "finish": "stop"},
            {**rows[1], "id": "x", "correct": False, "finish": "length"}]
    teacher = tiny_teacher()
    encs, _ = a.encode(rows)
    arrays, meta, stats = score_part(encs, teacher, teacher.lm_head.weight.detach().float(),
                                     fold_tensors(a.fold, a.vmap.new_to_old, "cpu"), "cpu", 1 << 20, 64, 20, 256,
                                     torch.Generator().manual_seed(0), a.teacher_tok.convert_tokens_to_ids("<|endoftext|>"))
    out = os.path.join(tmp, "scores")
    write_part(out, 0, encs, arrays, meta, stats, rows_sha(rows))
    return out


def tiny_student(path: str) -> None:
    torch.manual_seed(0)
    cfg = Model35Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                        linear_value_head_dim=8, max_position_embeddings=512, precision="fp32")
    CausalLM35(cfg).save_hf(path, TOKENIZER)


def test_each_loss_trains_and_logs_all_three():
    with tempfile.TemporaryDirectory() as tmp:
        scores = scored_dir(tmp)
        if scores is None:
            return
        tiny_student(os.path.join(tmp, "start"))
        common = dict(model=os.path.join(tmp, "start"), targets_dir=scores, val_targets=f"same={scores}", epochs=8,
                      rows_per_step=3, micro_batch_tokens=96, lr=3e-3, warmup_frac=0.0, min_lr_ratio=1.0, eval_interval=8,
                      log_interval=1, eval_rows=0, device="cpu", precision="fp32")
        for loss in ("fkl", "rkl", "ce"):
            out = os.path.join(tmp, loss)
            train(KDConfig(out_dir=out, loss=loss, **common))
            with open(os.path.join(out, "log.jsonl")) as f:
                log = [json.loads(line) for line in f]
            val = [r for r in log if f"val/same/{loss}" in r]
            steps = [r for r in log if "train/loss" in r]
            assert val[0]["step"] == 0 and len(steps) == 8 and os.path.exists(os.path.join(out, "hf", "model.safetensors"))
            for r in steps + val:
                assert all(np.isfinite(v) for k, v in r.items() if k.startswith(("train/", "val/"))), r
            assert all(r["train/loss"] == r[f"train/{loss}"] for r in steps)
            assert all(r["train/fkl"] >= 0 and r["train/rkl"] >= -1e-3 for r in steps)
            first, end = val[0][f"val/same/{loss}"], val[-1][f"val/same/{loss}"]
            assert end < first, (loss, first, end)
            print(f"{loss}: val {loss} {first:.3f} -> {end:.3f}; at the end ce {val[-1]['val/same/ce']:.3f}, "
                  f"fkl {val[-1]['val/same/fkl']:.3f}, rkl {val[-1]['val/same/rkl']:.3f}")


def test_rows_must_be_the_scored_tokens():
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        scores = scored_dir(tmp)
        if scores is None:
            return
        tok = AutoTokenizer.from_pretrained(TOKENIZER)
        examples, dropped = scored_examples(scores, tok, KDConfig.instruction, 4096)
        assert dropped == 0 and len(examples) == 3
        end = tok.convert_tokens_to_ids("<|im_end|>")
        assert [end in ex.ids[-3:] for ex in examples] == [True, True, False], "the cut row trains without <|im_end|>"
        for ex in examples:
            assert ex.n_trained == len(ex.ref[0].targets(ex.ref[1])["ids"])
        path = os.path.join(scores, "part_00000", "rows.jsonl.gz")
        with gzip.open(path, "rt") as f:
            rows = [json.loads(line) for line in f]
        rows[1]["solution"] += " And more."                                  # no longer what the teacher read
        with gzip.open(path, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        try:
            scored_examples(scores, tok, KDConfig.instruction, 4096)
            raise AssertionError("a changed row was not caught")
        except SystemExit as e:
            assert "not tokenized as the teacher scored it" in str(e)
        shutil.rmtree(scores)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
