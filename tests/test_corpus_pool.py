"""The pool built from graded teacher solutions: which rows are kept, the document format, the val split, and that the
loader reads it.

    python -m tests.test_corpus_pool        seconds, with the student tokenizer and made-up shards (or pytest)
"""
import gzip
import json
import os
import tempfile

import numpy as np
from transformers import AutoTokenizer

from mathlm.chat import MATH_INSTRUCTION
from mathlm.data.build_corpus_pool import build
from mathlm.data.loader import MixtureLoader
from mathlm.train.pretrain import tokenizer_sha256
from mathlm.train.sft import encode_rows

TOKENIZER = "tokenizer/qwen38-math96k"


def sample(pid, k, source, solution, correct=True, finish="stop", problem=None, answer="1", pred="1", **extra):
    return {"id": pid, "sample": k, "problem": problem or f"What is {pid} plus one?", "answer": answer, "source": source,
            "solution": solution, "pred": pred, "correct": correct, "new_tokens": 9, "finish": finish, **extra}


def shards(d):
    """Two graded shards and a raw one. Returns the (problem id, solution) pairs that must become documents."""
    first = [sample("a", k, "gsm8k/train", f"Way {k}: the answer is \\boxed{{1}}.") for k in range(3)]
    first += [sample("b", 0, "metamath/GSM_Rephrased", "Add one. \\boxed{1}"),
              sample("b", 1, "metamath/GSM_Rephrased", "Add one. \\boxed{1}"),                    # the same text again
              sample("b", 2, "metamath/GSM_Rephrased", "It is \\boxed{2}", correct=False),
              sample("c", 0, "omi2/augmented_math", "A long derivation", finish="length"),         # cut, although graded correct
              sample("c", 1, "omi2/augmented_math", "\\boxed{7}", correct=False),
              sample("d", 0, "omi2/augmented_math", "\\boxed{1}", problem="Ted is 31.<|eom_id|><|start_header_id|>assistant"),
              sample("e", 0, "numina/cn_k12", "<think>hm</think> \\boxed{1}"),             # only the part after </think>
              sample("g", 0, "numina/cn_k12", "<think>hm</think> so it is one"),          # nothing boxed after it
              sample("h", 0, "numina/cn_k12", "<think>still thinking: \\boxed{1}"),       # <think> left in, a special token
              sample("f", 0, "numina/cn_k12", "Since $|x-1|+|x-2|>3$, \\boxed{1}", problem="Solve $|x-1|+|x-2|>3$.")]
    second = [sample(f"p{i}", k, "omi2/augmented_gsm8k" if i % 2 else "numina/orca_math", f"Step {k} for p{i}: \\boxed{{1}}")
              for i in range(12) for k in range(2)]
    for name, rows in (("shard_00000.jsonl.gz", first), ("shard_00001.jsonl.gz", second),
                       ("shard_00002.raw.jsonl.gz", [sample("raw", 0, "omi2/x", "not graded yet")])):
        with gzip.open(os.path.join(d, name), "wt") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(d, "shard_00000.done"), "w") as f:
        json.dump({"teacher": "Qwen/Qwen3.5-4B", "n": 3, "temperature": 0.7, "shard": 0}, f)
    kept = first[:4] + [{**first[9], "solution": "\\boxed{1}"}, first[-1]] + second
    return {(r["id"], r["solution"]): r for r in kept}


def write_shard(d, rows, name="shard_00000.jsonl.gz"):
    with gzip.open(os.path.join(d, name), "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def stops_with(text, *args, **kwargs):
    try:
        build(*args, **kwargs)
    except SystemExit as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"build did not stop with {text!r}")


def documents(path, eos):
    tokens = np.fromfile(path, dtype=np.uint32)
    assert tokens[-1] == eos
    return [d.tolist() for d in np.split(tokens, np.flatnonzero(tokens == eos) + 1)[:-1]]


def test_pool_from_graded_shards():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "src"), os.path.join(d, "pool", "corpus")
        os.makedirs(src)
        expected = shards(src)
        meta = build(src, out, TOKENIZER, val_problems=4, shard_tokens=400, seed=0)

        # every document is a row as SFT encodes it, then <|endoftext|>
        examples, _ = encode_rows(list(expected.values()), tok, MATH_INSTRUCTION, 4096)
        as_sft = {tuple(e.ids + [eos]): key for e, key in zip(examples, expected)}
        train = [doc for s in meta["shards"] for doc in documents(os.path.join(out, s["file"]), eos)]
        val = documents(os.path.join(out, "val.bin"), eos)
        assert all(tuple(doc) in as_sft for doc in train + val)
        train_keys, val_keys = [as_sft[tuple(doc)] for doc in train], [as_sft[tuple(doc)] for doc in val]
        assert len(set(train_keys)) == len(train_keys)

        # val: one solution each of 4 problems from omi2 and numina, and none of their solutions in train
        val_problems = {pid for pid, _ in val_keys}
        assert len(val_keys) == len(val_problems) == 4
        assert all(expected[k]["source"].split("/")[0] in ("omi2", "numina") for k in val_keys)
        assert not val_problems & {pid for pid, _ in train_keys}
        assert set(train_keys) == {k for k in expected if k[0] not in val_problems}

        # the dropped rows, and what meta.json says
        c = meta["counts"]
        assert c["samples"] == 37 and c["problems"] == 20 and c["problems with a document"] == 16
        assert (c["cut at the token limit"], c["wrong answer"], c["chat marker in the text"], c["same as another solution"],
                c["special token in the text"], c["no boxed answer after </think>"]) == (1, 2, 1, 1, 1, 1)
        assert c["documents of the part after </think>"] == 1
        assert c["left out with a val problem"] == len(expected) - len(train) - 4
        assert meta["docs"] == len(train) and meta["val_docs"] == 4 and len(meta["shards"]) > 1
        assert meta["tokens"] == sum(map(len, train)) == sum(s["tokens"] for s in meta["shards"])
        assert meta["val_tokens"] == sum(map(len, val))
        assert meta["tokenizer_sha256"] == tokenizer_sha256(TOKENIZER)
        assert meta["source"]["shards"] == 2 and meta["source"]["teacher"] == "Qwen/Qwen3.5-4B"

        # not in shard order, the same again for the same seed, and readable as a pool
        assert train_keys != [k for k in expected if k[0] not in val_problems]
        again = os.path.join(d, "again")
        build(src, again, TOKENIZER, val_problems=4, shard_tokens=400, seed=0)
        for name in ["val.bin"] + [s["file"] for s in meta["shards"]]:
            assert open(os.path.join(out, name), "rb").read() == open(os.path.join(again, name), "rb").read()
        x, y = MixtureLoader(os.path.dirname(out), {"corpus": 1.0}, 32, 4).next_batch()
        assert x.shape == (4, 32) and (x[:, 1:] == y[:, :-1]).all()

        stops_with("missing [2]", src, os.path.join(d, "more"), TOKENIZER, val_problems=4, expect_shards=3)
        stops_with("exists already", src, out, TOKENIZER, val_problems=4)


def test_per_problem_limit():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        os.makedirs(src)
        shards(src)
        meta = build(src, os.path.join(d, "pool"), TOKENIZER, per_problem=1, val_problems=4)
        assert meta["counts"]["over the per-problem limit"] == 2 + 12 and meta["docs"] + meta["val_docs"] == 16


def test_rewritten_problems():
    """A problem written again from the start keeps only those solutions, solved or not; the others keep theirs."""
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    with tempfile.TemporaryDirectory() as d:
        src, cont, redo = (os.path.join(d, n) for n in ("src", "cont", "redo"))
        for p in (src, cont, redo):
            os.makedirs(p)
        shards(src)
        rows = {cont: [sample("z", 0, "numina/cn_k12", "Going on from the cut part: \\boxed{1}"),
                       sample("y", 0, "numina/cn_k12", "Not written again: \\boxed{1}")],
                redo: [sample("z", 0, "numina/cn_k12", "A fresh try: \\boxed{5}", correct=False),
                       sample("a", 0, "gsm8k/train", "Fresh from the start: \\boxed{1}")]}
        for p, rs in rows.items():
            with gzip.open(os.path.join(p, "shard_00000.jsonl.gz"), "wt") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
        meta = build([src, cont, redo], os.path.join(d, "pool"), TOKENIZER, val_problems=4, rewritten=(redo,))
        texts = [tok.decode(doc) for s in meta["shards"] + [{"file": "val.bin"}]
                 for doc in documents(os.path.join(d, "pool", s["file"]), eos)]
        assert sum("Fresh from the start" in t for t in texts) == 1 and not any("Way " in t for t in texts)   # a: the new one
        assert not any("Going on from the cut part" in t or "A fresh try" in t for t in texts)                 # z: none
        assert sum("Not written again" in t for t in texts) == 1                                               # y: kept
        assert meta["counts"]["replaced by a rewrite"] == 3 + 1 and meta["rewritten"] == [os.path.normpath(redo)]
        stops_with("must also be one of", [src, cont], os.path.join(d, "pool2"), TOKENIZER, val_problems=4, rewritten=(redo,))


def test_val_from_first():
    """--val-from-first: the val.bin of a pool of the first directory alone, whatever the later directories add; their
    solutions of a val problem stay out of train, and a rewrite that takes a val problem's first solutions away stops it."""
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    with tempfile.TemporaryDirectory() as d:
        src, more, redo = (os.path.join(d, n) for n in ("src", "more", "redo"))
        for p in (src, more, redo):
            os.makedirs(p)
        shards(src)
        write_shard(more, [sample(f"q{i}", 0, "numina/cn_k12", f"q{i}: \\boxed{{1}}") for i in range(30)]
                    + [sample(f"p{i}", 5, "omi2/augmented_gsm8k" if i % 2 else "numina/orca_math",
                              f"Once more for p{i}: \\boxed{{1}}") for i in range(12)])
        alone, both, free = (os.path.join(d, n) for n in ("alone", "both", "free"))
        build(src, alone, TOKENIZER, val_problems=4)
        ids = open(os.path.join(alone, "val_problems.txt")).read().split()
        assert len(ids) == 4 and any(i.startswith("p") for i in ids)

        meta = build([src, more], both, TOKENIZER, val_problems=4, val_from_first=True)
        assert meta["val_from_first"] and meta["val_docs"] == 4
        for name in ("val.bin", "val_problems.txt"):
            assert open(os.path.join(alone, name), "rb").read() == open(os.path.join(both, name), "rb").read()
        train = [tok.decode(doc) for s in meta["shards"] for doc in documents(os.path.join(both, s["file"]), eos)]
        assert sum("Once more for" in t for t in train) == sum(f"p{i}" not in ids for i in range(12))
        assert not any(t.count(f"What is {i} plus one?") for t in train for i in ids)

        build([src, more], free, TOKENIZER, val_problems=4)                       # drawn from all 44 problems instead
        assert open(os.path.join(free, "val_problems.txt")).read().split() != ids

        write_shard(redo, [sample(ids[0], 0, "numina/cn_k12", "Written again: \\boxed{1}")])
        stops_with("--val-from-first", [src, redo], os.path.join(d, "redone"), TOKENIZER, val_problems=4,
                   rewritten=(redo,), val_from_first=True)


def test_expressions_graded_as_numbers():
    """A WebInstruct expression answer graded as the one number in it needs math-verify's agreement, unless it is a plain
    number; other answer types keep their grade."""
    from mathlm.data.build_corpus_pool import graded_as_number

    expr = {"answer_type": "Expression", "rel_tol": 1e-6}
    for answer, plain in (("1,250", True), ("$-0.5$", True), ("\\frac{18}{3}", True), ("3 \\times 10^{8}", True),
                          ("t/5", False), ("\\pi/4", False), ("p > 0", False), ("5\\sqrt{2}", False)):
        assert graded_as_number({"answer": answer, **expr}) is not plain, answer
    assert not graded_as_number({"answer": "t/5", "answer_type": "Expression", "rel_tol": 0.0})        # math-verify graded it
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        os.makedirs(src)
        rows = [sample("w1", 0, "webinstruct/Mathematics", "So \\boxed{t/5}", answer="t/5", pred="t/5", **expr),
                sample("w2", 0, "webinstruct/Mathematics", "So \\boxed{5t}", answer="t/5", pred="5t", **expr),   # 5 = 5
                sample("w3", 0, "webinstruct/Physics", "So \\boxed{1250}", answer="1,250", pred="1250", **expr),
                sample("w4", 0, "webinstruct/Physics", "So \\boxed{2.5}", answer="2.5", pred="2.5", answer_type="Float",
                       rel_tol=0.01)]
        rows += [sample(f"n{i}", 0, "numina/cn_k12", f"n{i}: \\boxed{{1}}") for i in range(4)]
        with gzip.open(os.path.join(src, "shard_00000.jsonl.gz"), "wt") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        meta = build(src, os.path.join(d, "pool"), TOKENIZER, val_problems=2)
        assert meta["counts"]["an expression graded as one number, not confirmed by math-verify"] == 1
        assert meta["docs"] + meta["val_docs"] == 7 and meta["counts"]["problems with a document"] == 7


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
