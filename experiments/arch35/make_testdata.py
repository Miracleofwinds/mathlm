# Builds testdata.json.gz on the Mac, so the PC needs no dataset and no tokenizer. Same inputs on every machine.
# Run from the repo root: .venv/bin/python experiments/arch35/make_testdata.py
import gzip, json, re
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "mathlm_qwen_full_20261101"
tok = AutoTokenizer.from_pretrained(str(ROOT / "tokenizer" / "qwen38-full"))
THINK = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
id2tok = tok.convert_ids_to_tokens(list(range(248077)))
EOS = 248044


def klass(i):
    s = (id2tok[int(i)] or "").replace("Ġ", "").replace("Ċ", "\n")
    if not s.strip():
        return 0
    if s.isdigit():
        return 1
    if re.fullmatch(r"[A-Za-z]+", s):
        return 2
    return 3


CLS = [klass(i) for i in range(248077)] + [3] * 243


def enc(s):
    return tok.encode(s, add_special_tokens=False)


def math_rows(n, seed=5, lo=120, hi=600):
    rng = np.random.default_rng(seed)
    rows = []
    with open(REL / "sft" / "val.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if lo <= len(r["input_ids"]) <= hi:
                st = next(j for j, y in enumerate(r["labels"]) if y != -100)
                rows.append([r["input_ids"][:st] + THINK + r["input_ids"][st:], st + len(THINK)])
    rng.shuffle(rows)
    return rows[:n]


def windows(name, n, T, seed):
    rng = np.random.default_rng(seed)
    a = np.memmap(ROOT / "data" / "pretrain_fullvocab" / name / "val.bin", dtype=np.uint32, mode="r")
    return [[np.asarray(a[o:o + T]).astype(int).tolist(), 64] for o in rng.integers(0, len(a) - T - 1, n)]


rng = np.random.default_rng(0)
order = np.argsort(-np.bincount(np.memmap(ROOT / "data" / "pretrain_fullvocab" / "fineweb_edu" / "train_00000.bin", dtype=np.uint32, mode="r"), minlength=248320))
words = [int(i) for i in order[1000:9000] if re.fullmatch(r"Ġ[a-z]{3,}", id2tok[int(i)] or "")][:2500]
filler_src = np.memmap(ROOT / "data" / "pretrain_fullvocab" / "fineweb_edu" / "val.bin", dtype=np.uint32, mode="r")


def filler(n):
    if n == 0:
        return []
    o = int(rng.integers(0, len(filler_src) - n - 1))
    return [t for t in np.asarray(filler_src[o:o + n]).astype(int).tolist() if t != EOS]


def digit_targets(n_prefix, ans):
    return [[n_prefix + i, ans[i]] for i in range(len(ans)) if id2tok[ans[i]].isdigit()]


TASKS = {}
# 1. copy, an induction test
T = []
for _ in range(20):
    seq = rng.choice(words, 32, replace=False).tolist()
    toks = seq + seq
    T.append([toks, [[p, toks[p]] for p in range(33, 64)]])
TASKS["copy 32 random words"] = T
for gap in (256, 1024):
    T = []
    for _ in range(12):
        seq = rng.choice(words, 16, replace=False).tolist()
        toks = seq + filler(gap) + seq
        s = len(toks) - 16
        T.append([toks, [[p, toks[p]] for p in range(s + 1, len(toks))]])
    TASKS[f"copy 16 words after {gap} tokens"] = T
# 2. copy digit strings. A digit repeats often, so its key alone cannot say what comes next: this needs context in the address.
for nd in (16, 64):
    T = []
    for _ in range(20):
        s = "".join(str(d) for d in rng.integers(0, 10, nd))
        prefix = enc(f"Number: {s}\nRepeat: ")
        ans = enc(s)
        toks = prefix + ans
        T.append([toks, digit_targets(len(prefix), ans)[1:]])
    TASKS[f"copy a {nd}-digit number"] = T
# 3. binding
names = [f"x{i}" for i in range(1, 65)]
for nv in (3, 12, 48):
    T = []
    for _ in range(30):
        vals = rng.integers(100, 1000, nv)
        lines = "".join(f"{n} = {v}\n" for n, v in zip(names[:nv], vals))
        q = int(rng.integers(0, nv))
        prefix = enc(lines + f"\n{names[q]} =")
        ans = enc(f" {vals[q]}")
        T.append([prefix + ans, digit_targets(len(prefix), ans)])
    TASKS[f"binding, {nv} variables"] = T
T = []
for _ in range(30):
    vals = rng.integers(1000000, 10000000, 12)
    lines = "".join(f"{n} = {v}\n" for n, v in zip(names[:12], vals))
    q = int(rng.integers(0, 12))
    prefix = enc(lines + f"\n{names[q]} =")
    ans = enc(f" {vals[q]}")
    T.append([prefix + ans, digit_targets(len(prefix), ans)])
TASKS["binding, 12 variables, 7-digit values"] = T
for gap in (128, 1024):
    T = []
    for _ in range(20):
        vals = rng.integers(100, 1000, 4)
        lines = "".join(f"{n} = {v}\n" for n, v in zip(names[:4], vals))
        q = int(rng.integers(0, 4))
        prefix = enc(lines) + filler(gap) + enc(f"\n\nRecall the values above. {names[q]} =")
        ans = enc(f" {vals[q]}")
        T.append([prefix + ans, digit_targets(len(prefix), ans)])
    TASKS[f"binding, 4 variables, gap {gap}"] = T
# 4. overwrite
T = []
for _ in range(30):
    a, b, c = rng.integers(100, 1000, 3)
    prefix = enc(f"x = {a}\ny = {c}\nx = {b}\ny = {c}\n\nx =")
    ans = enc(f" {b}")
    T.append([prefix + ans, digit_targets(len(prefix), ans)])
TASKS["overwrite: latest value of x"] = T
# 5. arithmetic, teacher forced digit by digit
for d in (1, 2, 3, 5):
    T = []
    for _ in range(60):
        lo, hi = 10 ** (d - 1), 10 ** d
        a, b = int(rng.integers(lo, hi)), int(rng.integers(lo, hi))
        prefix = enc(f"Calculate: {a} + {b} =")
        ans = enc(f" {a + b}")
        T.append([prefix + ans, digit_targets(len(prefix), ans)])
    TASKS[f"addition, {d} digits"] = T
T = []
for _ in range(60):
    a, b = int(rng.integers(2, 10)), int(rng.integers(2, 100))
    prefix = enc(f"Calculate: {a} * {b} =")
    ans = enc(f" {a * b}")
    T.append([prefix + ans, digit_targets(len(prefix), ans)])
TASKS["multiplication, 1x2 digits"] = T
# 6. bracket matching
T = []
pairs = {"(": ")", "[": "]", "{": "}"}
for _ in range(30):
    st = []
    s = "Expression: "
    for _d in range(int(rng.integers(3, 6))):
        c = str(rng.choice(list(pairs)))
        st.append(c)
        s += c + " a + "
    s += "b"
    toks = enc(s)
    tg = []
    while st:
        for tk in enc(" " + pairs[st.pop()]):
            tg.append([len(toks), tk])
            toks = toks + [tk]
    T.append([toks, tg])
TASKS["close nested brackets"] = T

# carry probe: does the stream know the carry into the digit it is about to write, and from which layer on?
CARRY = []
for _ in range(1500):
    a, b = int(rng.integers(100, 1000)), int(rng.integers(100, 1000))
    prefix = enc(f"Calculate: {a} + {b} =")
    ans = enc(f" {a + b}")
    toks = prefix + ans
    digit_pos = [len(prefix) + i for i in range(len(ans)) if id2tok[ans[i]].isdigit()]
    s = str(a + b)
    assert len(digit_pos) == len(s)
    items = []
    for i, p in enumerate(digit_pos):
        place = len(s) - 1 - i
        if 1 <= place <= 2:
            carry = int((a % 10 ** place) + (b % 10 ** place) >= 10 ** place)
            items.append([p - 1, carry])
    CARRY.append([toks, items])

out = {
    "math": math_rows(120),
    "finemath": windows("finemath", 60, 400, 11),
    "fineweb": windows("fineweb_edu", 60, 400, 21),
    "finemath_long": windows("finemath", 8, 1024, 31),
    "fineweb_long": windows("fineweb_edu", 8, 1024, 41),
    "tasks": TASKS,
    "carry": CARRY,
    "cls": CLS,
}
dst = Path(__file__).resolve().parent / "testdata.json.gz"
with gzip.open(dst, "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump(out, f, separators=(",", ":"))
print({k: (len(v)) for k, v in out.items()})
print({k: sum(len(t[1]) for t in v) for k, v in TASKS.items()})
print(dst, dst.stat().st_size)
