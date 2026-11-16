"""Loaders for the math problem sets used for SFT prompts, OPD prompts and evaluation.

Every loader returns a list of dicts with at least {"problem", "answer"}; training splits
also carry a reference "solution" when the source provides one.

    gsm8k    train (7,473) / test (1,319)    openai/gsm8k, answer after '####'
    math     train (7,500) / test (5,000)    EleutherAI/hendrycks_math, answer = last \\boxed{}
    math500  test (500)                      HuggingFaceH4/MATH-500 (Lightman et al. subset)
"""
from __future__ import annotations

import json
import re

MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus")


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (brace-balanced) in `text`, or None."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth, start = 0, i
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j].strip()
    return None


def gsm8k_answer(solution: str) -> str:
    return solution.split("####")[-1].strip().replace(",", "")


def load_problems(name: str, split: str = "test", limit: int | None = None) -> list[dict]:
    from datasets import load_dataset

    name = name.lower()
    rows: list[dict] = []
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        for r in ds:
            rows.append({"problem": r["question"], "solution": r["answer"], "answer": gsm8k_answer(r["answer"]),
                         "source": f"gsm8k/{split}"})
    elif name == "math":
        for subj in MATH_SUBJECTS:
            ds = load_dataset("EleutherAI/hendrycks_math", subj, split=split)
            for r in ds:
                ans = last_boxed(r["solution"])
                if ans is None:
                    continue
                rows.append({"problem": r["problem"], "solution": r["solution"], "answer": ans,
                             "level": r.get("level"), "type": r.get("type"), "source": f"math/{split}"})
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for r in ds:
            rows.append({"problem": r["problem"], "solution": r["solution"], "answer": r["answer"],
                         "level": r.get("level"), "type": r.get("subject"), "source": "math500/test"})
    else:
        raise ValueError(f"unknown problem set {name!r}")
    if limit:
        rows = rows[:limit]
    return rows


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_prediction(text: str) -> str | None:
    """Final answer from a generation: last \\boxed{}, else 'answer is X', else last number."""
    b = last_boxed(text)
    if b is not None:
        return b
    m = re.findall(r"answer is[:\s]*\$?([^\n$]+?)\$?(?:\.|\n|$)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().rstrip(".")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_TEXT_CMD = re.compile(r"\\(?:text|textrm|mathrm|mbox|operatorname|mathit)\s*\{([^{}]*)\}")
_UNIT_POWER = re.compile(r"(?<=[A-Za-z)])\s*\^\s*(?:\{\s*[-+]?\d+\s*\}|[-+]?\d+)|\^\s*\{?\s*\\circ\s*\}?|\\circ")
_SCI = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+))\s*(?:\\times|\\cdot|×|\*|x)\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?")
_POW10 = re.compile(r"(?<![\d.])10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?")
_FRAC = re.compile(r"\\[dt]?frac\s*\{\s*([-+]?\d+\.?\d*)\s*\}\s*\{\s*(\d+\.?\d*)\s*\}")
_SLASH = re.compile(r"(?<![\w.])([-+]?\d+\.?\d*)\s*/\s*(\d+\.?\d*)(?![\w.])")
_PLAIN = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_number(text: str | None) -> tuple[float, bool] | None:
    """The one number in an answer such as '$109,475.64', '-10.0 m/s', '1.9 * 10^6 years', '43.93 million', '7.5%',
    '\\frac{3}{4}' or '22 \\text{ pF}', and whether it carried a percent sign; None unless exactly one number is left once
    units, thousands separators and scale words are read. Units are ignored, prefixes too: '22 pF' is 22."""
    if text is None:
        return None
    s = text.replace("−", "-").replace("\\%", "%").replace("{,}", "").replace("\\$", " ").replace("$", " ")
    for cmd in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "~"):
        s = s.replace(cmd, " ")
    s = _TEXT_CMD.sub(r" \1 ", s)
    s = _UNIT_POWER.sub(" ", s)                                  # m^2, s^{-1}, 30^\circ: not numbers of the answer
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)                  # 109,475.64
    percent = "%" in s
    scale = 1.0
    for word, factor in _SCALES.items():
        if re.search(rf"\b{word}\b", s, flags=re.IGNORECASE):
            scale *= factor
    values = []
    for pattern, value in ((_SCI, lambda m: float(m.group(1)) * 10.0 ** int(m.group(2))),
                           (_FRAC, lambda m: float(m.group(1)) / float(m.group(2))),
                           (_SLASH, lambda m: float(m.group(1)) / float(m.group(2))),
                           (_POW10, lambda m: 10.0 ** int(m.group(1)))):
        while (m := pattern.search(s)) is not None:
            try:
                values.append(value(m))
            except (ZeroDivisionError, OverflowError, ValueError):
                return None
            s = s[:m.start()] + " " + s[m.end():]
    values += [float(x) for x in _PLAIN.findall(s)]
    if len(values) != 1:
        return None
    return values[0] * scale, percent


def numbers_match(prediction: str, gold: str, rel_tol: float) -> bool | None:
    """Whether two answers that are each one number agree within rel_tol (None when either is not one number). A side
    with a percent sign may also be the other's hundredth: '7.5%' matches 7.5 and 0.075."""
    p, g = parse_number(prediction), parse_number(gold)
    if p is None or g is None:
        return None
    (pv, p_pct), (gv, g_pct) = p, g
    candidates = [pv] + ([pv * 100] if g_pct and not p_pct else []) + ([pv / 100] if p_pct and not g_pct else [])
    return any(abs(c - gv) <= max(rel_tol * abs(gv), 1e-9) for c in candidates)


_CONSTANT = re.compile(r"\s*\+\s*C\s*$")


def drop_constant(answer: str) -> str:
    """An antiderivative without its constant of integration ('+ C' at the end), which either side may leave out."""
    return _CONSTANT.sub("", answer)


def is_correct(prediction: str | None, gold: str, rel_tol: float = 0.0) -> bool:
    """Symbolic check via math_verify with a plain numeric fallback. With rel_tol > 0 (answers of WebInstruct, which carry
    units and are rounded), two answers that are each one number are compared as numbers, within that share. A '+ C' at
    the end of either side is left out, so an antiderivative matches with or without its constant of integration."""
    if prediction is None:
        return False
    prediction, gold = drop_constant(prediction), drop_constant(gold)
    if rel_tol > 0:
        same = numbers_match(prediction, gold, rel_tol)
        if same is not None:
            return same
    try:
        from math_verify import parse, verify

        g = parse(f"\\boxed{{{gold}}}")
        p = parse(f"\\boxed{{{prediction}}}")
        if g and p and verify(g, p):
            return True
    except Exception:
        pass
    try:
        return abs(float(prediction.replace(",", "")) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return prediction.strip() == gold.strip()
