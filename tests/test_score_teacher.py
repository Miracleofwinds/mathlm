"""score_teacher on the CPU: how student and teacher tokens line up, the folded distribution and its sparse targets against a
brute-force computation, and a part scored in one batch or row by row, written and read back.

    python -m pytest -q tests/test_score_teacher.py

Seconds, with a tiny random teacher in the real teacher's vocab. Needs the Qwen3.5-4B tokenizer and the Qwen3.8 tokenizer.json
in the HF cache (no weights); without them the tests skip with a message.
"""
import json
import os
import tempfile

import numpy as np
import torch

from mathlm.chat import MATH_INSTRUCTION, format_example
from mathlm.data.gen_teacher_solutions import build_chat_prompts
from mathlm.data.score_teacher import (Aligner, TeacherTargets, distill_targets, fold_tensors, rows_sha, score_part,
                                       select_rows, write_part)
from mathlm.model35 import CausalLM35, Model35Config
from mathlm.train.sft import encode_rows
from mathlm.vocab import VocabMap

TEACHER = "Qwen/Qwen3.5-4B"
TOKENIZER = "tokenizer/qwen38-math96k"
TEACHER_VOCAB = 248_320          # the teacher's embedding rows; its tokenizer has 248,077 tokens
_cache = {}


def setup():
    """(aligner, rows) or None. The rows include a solution with a teacher token the student spells in pieces, and one with
    characters split across byte-level tokens."""
    if "aligner" not in _cache:
        from transformers import AutoTokenizer

        try:
            teacher_tok = AutoTokenizer.from_pretrained(TEACHER, local_files_only=True)
        except Exception as e:  # not cached
            print(f"skip: {TEACHER} tokenizer not available offline ({e.__class__.__name__})")
            return None
        vmap = VocabMap(TOKENIZER)
        a = Aligner(teacher_tok, AutoTokenizer.from_pretrained(TOKENIZER), vmap, TEACHER_VOCAB)
        trimmed = None
        for old in np.flatnonzero(a.fold[:len(teacher_tok)] >= 0):
            if vmap.old_to_new[old] >= 0:
                continue
            text = teacher_tok.decode([int(old)])
            solution = f"First line.\n{text}\nSo the answer is \\boxed{{4}}."
            completion = format_example("q", solution)[1]
            if (text.isascii() and text.strip() and int(old) in teacher_tok(completion, add_special_tokens=False)["input_ids"]
                    and len(vmap.split(int(old))) >= 2):
                trimmed = (int(old), solution)
                break
        assert trimmed is not None, "no trimmed teacher token to test with"
        _cache["aligner"], _cache["trimmed"] = a, trimmed[0]
        _cache["rows"] = [
            {"id": "a", "problem": "What is 2 + 3?", "solution": "Step 1: 2 + 3 = 5.\n\n**Answer:** \\boxed{5}"},
            {"id": "b", "problem": "Name a trimmed token.", "solution": trimmed[1]},
            {"id": "c", "problem": "数一数：🙂🙂🙂 有几个？", "solution": "答案是 3 个 🙂，即 \\boxed{3}。"},
        ]
    return _cache["aligner"], _cache["rows"]


def test_alignment():
    s = setup()
    if s is None:
        return
    a, rows = s
    encs, dropped = a.encode(rows)
    assert dropped == 0 and len(encs) == len(rows)
    for e, r in zip(encs, rows):
        (ex,), _ = encode_rows([r], a.student_tok, MATH_INSTRUCTION, 4096)        # what SFT trains on
        assert e.ids.tolist() == [t for t, y in zip(ex.ids, ex.labels) if y != -100]
        prompt = a.teacher_tok(build_chat_prompts(a.teacher_tok, [r["problem"]])[0], add_special_tokens=False)["input_ids"]
        completion = a.teacher_tok(format_example(r["problem"], r["solution"])[1], add_special_tokens=False)["input_ids"]
        assert e.teacher_ids.tolist() == prompt + completion
        assert e.tpos[-1] == -1 and e.cross == 0                                  # the newline after <|im_end|>
        sc, tc = e.ids.tolist(), completion
        for j in np.flatnonzero(e.tpos >= 0):                                     # aligned: the same text before both tokens
            k = int(e.tpos[j]) - len(prompt) + 1
            assert a.student_tok.decode(sc[:j]) == a.teacher_tok.decode(tc[:k])
            assert a.teacher_tok.decode(tc[k:k + 1]).startswith(a.student_tok.decode(sc[j:j + 1])) or "�" in \
                a.student_tok.decode(sc[j:j + 1])
        assert (e.tpos < 0).sum() == e.inner + 1
    assert encs[0].inner == 0 and encs[1].inner >= 1, "the trimmed token should leave a later piece without a teacher position"
    print(f"alignment: hard labels {[int((e.tpos < 0).sum()) for e in encs]} of {[len(e.ids) for e in encs]} targets; "
          f"trimmed token {a.teacher_tok.decode([_cache['trimmed']])!r} splits into "
          f"{[a.student_tok.decode([i]) for i in a.vmap.split(_cache['trimmed'])]}")


def test_student_rows_wrong_and_cut():
    """--all-rows keeps a wrong and a cut solution. A cut one has no <|im_end|>, in SFT's tokens as in the teacher's, and its
    last token is predicted from the teacher (there is no newline after an end it never wrote)."""
    s = setup()
    if s is None:
        return
    a, rows = s
    gen = [{**rows[0], "correct": True, "finish": "stop"}, {**rows[0], "id": "w", "correct": False, "finish": "stop"},
           {**rows[1], "id": "x", "correct": False, "finish": "length"}]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shard_00000.jsonl")
        with open(path, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in gen))
        assert [r["id"] for r in select_rows([path])] == ["a"]
        assert [r["id"] for r in select_rows([path], all_rows=True)] == ["a", "w", "x"]
    encs, dropped = a.encode(gen)
    assert dropped == 0
    end = {"student": a.student_tok.convert_tokens_to_ids("<|im_end|>"), "teacher": a.teacher_tok.convert_tokens_to_ids("<|im_end|>")}
    for e, r in zip(encs, gen):
        (ex,), _ = encode_rows([r], a.student_tok, MATH_INSTRUCTION, 4096)
        assert e.ids.tolist() == [t for t, y in zip(ex.ids, ex.labels) if y != -100]
        prompt = a.teacher_tok(build_chat_prompts(a.teacher_tok, [r["problem"]])[0], add_special_tokens=False)["input_ids"]
        cut = r["finish"] == "length"
        assert (end["student"] in e.ids.tolist()) != cut and (end["teacher"] in e.teacher_ids[len(prompt):].tolist()) != cut
        assert (e.tpos < 0).sum() == e.inner + e.cross + (0 if cut else 1)
        assert (e.tpos[-1] >= 0) == cut
    assert encs[2].inner >= 1, "the cut row keeps the trimmed token's later piece as a hard label"
    print(f"student rows: cut row {len(encs[2].ids)} targets, its last predicted by the teacher; "
          f"hard labels {[int((e.tpos < 0).sum()) for e in encs]}")


def test_targets_match_brute_force():
    s = setup()
    if s is None:
        return
    a, _ = s
    maps = fold_tensors(a.fold, a.vmap.new_to_old, "cpu")
    g = torch.Generator().manual_seed(0)
    h = torch.randn(5, 16, generator=g)
    w = torch.randn(TEACHER_VOCAB, 16, generator=g) * 1.5
    w[a.fold < 0] += h[1] * 0.5                                    # some mass on ids that are left out
    w[maps["trim_src"][:50]] = h[0] * 2 + 0.1 * torch.randn(50, 16, generator=g)   # row 0: mass on tokens spelled in pieces
    actual = torch.tensor([0, 1, 2, 3, 4]) + 1000
    t = distill_targets(h, w, maps, actual, 20, 256, torch.Generator().manual_seed(1))
    logits = h.double().numpy() @ w.double().numpy().T
    logits[:, a.fold < 0] = -np.inf
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ps = np.zeros((5, len(a.vmap)))
    valid = np.flatnonzero(a.fold >= 0)
    for i in range(5):
        np.add.at(ps[i], a.fold[valid], p[i, valid])
    trimmed = np.ones(TEACHER_VOCAB, bool)
    trimmed[a.vmap.new_to_old] = False
    assert t["oov"][0] > 0.5, "row 0 should carry most of its mass on folded tokens"
    for i in range(5):
        top = np.argsort(-ps[i])[:20]
        assert t["top_ids"][i].tolist() == top.tolist(), (i, t["top_ids"][i].tolist(), top.tolist(), ps[i, top])
        # log-probabilities are stored in fp16: below e^-8 a step is 1/128, so a probability is within 0.4% (0.8% below e^-16)
        np.testing.assert_allclose(np.exp(t["top_logp"][i].astype(np.float64)), ps[i, top], rtol=1e-2, atol=1e-7)
        np.testing.assert_allclose(np.exp(t["log_rest"][i]), 1 - ps[i, top].sum(), rtol=1e-3, atol=1e-9)
        np.testing.assert_allclose(t["tgt_logp"][i], np.log(ps[i, actual[i]]), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(t["oov"][i], p[i, trimmed & (a.fold >= 0)].sum(), rtol=1e-4, atol=1e-7)
        nz = ps[i][ps[i] > 0]
        np.testing.assert_allclose(float(t["entropy"][i]), -(nz * np.log(nz)).sum(), rtol=5e-3)
    off = np.concatenate([[0], np.cumsum(t["n_draw"])])
    for i in range(5):
        ids, cnt = t["draw_ids"][off[i]:off[i + 1]], t["draw_cnt"][off[i]:off[i + 1]]
        assert cnt.sum() == 256 and (np.diff(ids) > 0).all() and (ps[i, ids] > 0).all()
        np.testing.assert_allclose(np.exp(t["draw_logp"][off[i]:off[i + 1]].astype(np.float64)), ps[i, ids], rtol=1e-2)
    assert t["excluded"].max() > 0 and t["excluded"].max() < 1
    many = distill_targets(h[3:4], w, maps, actual[3:4], 20, 100_000, torch.Generator().manual_seed(2))
    freq = np.zeros(len(a.vmap))
    freq[many["draw_ids"]] = many["draw_cnt"] / 100_000
    assert np.abs(freq - ps[3]).max() < 0.01
    print(f"targets: folded mass {t['oov'].round(3).tolist()}, distinct per 256 draws {t['n_draw'].tolist()}, "
          f"left-out mass {t['excluded'].max():.2e}")


def tiny_teacher() -> CausalLM35:
    torch.manual_seed(0)
    cfg = Model35Config(vocab_size=TEACHER_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2,
                        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                        max_position_embeddings=1024, tie_word_embeddings=False, precision="fp32")
    model = CausalLM35(cfg).eval()
    model.lm_head.weight.data.normal_(0.0, 1.0)                   # peaked distributions, as a trained teacher's are
    return model


def test_part_batched_like_unbatched_and_read_back():
    s = setup()
    if s is None:
        return
    a, rows = s
    model = tiny_teacher()
    w = model.lm_head.weight.detach().float()
    maps = fold_tensors(a.fold, a.vmap.new_to_old, "cpu")
    encs, _ = a.encode(rows)
    pad = a.teacher_tok.convert_tokens_to_ids("<|endoftext|>")
    run = lambda budget: score_part(encs, model, w, maps, "cpu", budget, 64, 20, 256, torch.Generator().manual_seed(0), pad)
    one, meta, stats = run(1 << 20)                               # all rows in one batch
    each, _, _ = run(1)                                           # one row per batch
    for k in ("ids", "hard", "top_ids"):
        assert (one[k] == each[k]).all(), k
    for k in ("top_logp", "log_rest", "tgt_logp"):
        np.testing.assert_allclose(one[k].astype(np.float64), each[k].astype(np.float64), atol=2e-3, err_msg=k)
    hard = one["hard"] == 1
    assert hard.sum() == sum(e.inner + 1 for e in encs) and stats["aligned"] == (~hard).sum()
    c = np.exp(one["top_logp"][~hard].astype(np.float64)).sum(1) + np.exp(one["log_rest"][~hard].astype(np.float64))
    np.testing.assert_allclose(c, 1.0, atol=3e-3)                 # top-20 and the rest make the whole distribution
    with tempfile.TemporaryDirectory() as tmp:
        write_part(tmp, 0, encs, one, meta, stats, rows_sha(rows))
        tt = TeacherTargets(tmp)
        assert len(tt) == len(rows) and [r["id"] for r in tt.rows] == [r["id"] for r in rows]
        for i, e in enumerate(encs):
            t = tt.targets(i)
            assert t["ids"].tolist() == e.ids.tolist() and t["draw_cnt"].sum() == 256 * len(e.ids)
            off = np.concatenate([[0], np.cumsum(t["n_draw"], dtype=np.int64)])
            for j in np.flatnonzero(t["hard"]):                   # a hard label is a one-hot target in both forms
                assert t["top_ids"][j, 0] == e.ids[j] and (t["top_ids"][j, 1:] == -1).all() and t["log_rest"][j] == -np.inf
                assert t["n_draw"][j] == 1 and t["draw_ids"][off[j]] == e.ids[j] and t["draw_cnt"][off[j]] == 256
    print(f"part: {stats['positions']} positions, {stats['aligned']} aligned, teacher NLL {stats['teacher_nll']:.2f}, "
          f"{stats['draws_distinct']['mean']:.1f} distinct per 256 draws")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
