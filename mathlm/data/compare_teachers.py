"""Two teachers on the same problems: the samples of a pilot run (build_pilot.py) against those that earlier runs wrote on
the same problems, counted as training data per GPU hour.

    python -m mathlm.data.compare_teachers --pilot data/corpus/qwen35_9b_pilot \\
        --refs data/corpus/qwen35_4b_new data/corpus/qwen35_4b_tail --out results/pilot9b_compare.json

Each directory is a run as scripts/colab_gen_pull.sh leaves it: graded shards in out/, the VM's logs as gen_*.log. Per
teacher, by the run a problem came from and over all: samples, new tokens per sample, and the shares that ended correct,
in a loop and with "</think>" (the teacher slipping into thinking although its prompt turns thinking off). Usable tokens
are what a corpus gets: student tokens of the documents build_corpus_pool makes of correct finished samples, with its
filters (document_text: a solution with "</think>" gives only the part after it, if that part has a boxed answer;
graded_as_number: an expression graded as one number needs math-verify's agreement).

Speed comes from the logs' "stream: N samples in vLLM; R tokens/s over the last 5 min; H h in" lines, those written while
vLLM was full. A reference run's speed is the median of its lines past the first 0.25 h, when the first prompts' short
solutions have ended. A pilot of under an hour has only the WINDOW 0.25-0.75 h in; with a shuffled problems file, as the
pilot's is, that window already runs at the steady rate: the 4B on WebInstruct (shuffled) made 9,528 tokens/s in it and
9,586 over its whole runs. (tail's file is sorted by source, MATH-like problems first, so its window was slower: 7,890
against 8,616.) The reference runs each did one kind of problem, so the reference's time for the pilot's problems adds up
kind by kind, at each kind's speed; the pilot ran them mixed. Usable tokens per hour, and per Colab unit (--units-per-hour;
a G4 costs about 9), compare the teachers on the pilot's problems. Paired: of the problems both wrote on, how many each
solved with its first sample.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import statistics
from collections import defaultdict

from ..chat import MATH_INSTRUCTION, format_example
from . import build_corpus_pool as bcp
from .problem_sets import is_correct

STREAM = re.compile(r"^stream: ([\d,]+) samples in vLLM; ([\d,]+) tokens/s over the last [\d.]+ min; ([\d.]+) h in")
WINDOW = (0.25, 0.75)
FULL_SLACK = 8                  # a line counts as full with at most this many slots between a sample's end and the next


def graded_rows(directory: str, ids: set[str] | None = None) -> list[dict]:
    """The rows of a run's graded shards (DIR/out), only those of these problems if given."""
    paths = bcp.graded_shards(os.path.join(directory, "out"))
    if not paths:
        raise SystemExit(f"no graded shards in {directory}/out")
    rows = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if ids is None or r["id"] in ids:
                    rows.append(r)
    return rows


def teacher_of(directory: str) -> str:
    for p in sorted(glob.glob(os.path.join(directory, "out", "shard_*.done"))):
        with open(p) as f:
            return json.load(f).get("teacher", "?")
    return "?"


def speeds(directory: str) -> tuple[float | None, float | None]:
    """The median tokens/s of a run's full stream lines in WINDOW, and past its start (WINDOW[0] on); None for none."""
    window, later = [], []
    for p in sorted(glob.glob(os.path.join(directory, "gen_*.log"))):
        lines = []
        with open(p, errors="replace") as f:
            for line in f:
                if m := STREAM.match(line):
                    lines.append((int(m[1].replace(",", "")), int(m[2].replace(",", "")), float(m[3])))
        if not lines:
            continue
        full = max(n for n, _, _ in lines)
        for n, rate, h in lines:
            if n >= full - FULL_SLACK and h >= WINDOW[0]:
                later.append(rate)
                if h <= WINDOW[1]:
                    window.append(rate)
    return (statistics.median(window) if window else None), (statistics.median(later) if later else None)


def usable_tokens(rows: list[dict], tok) -> list[int]:
    """The student tokens of the document each row gives a corpus, 0 for none (see the module docstring)."""
    out = [0] * len(rows)
    texts, where = [], []
    seen: dict[str, set[str]] = defaultdict(set)
    for i, r in enumerate(rows):
        if r["finish"] != "stop" or not r["correct"]:
            continue
        if bcp.graded_as_number(r) and not is_correct(r["pred"], r["answer"], 0.0):
            continue
        sol = bcp.document_text(r)
        if sol is None or bcp.MARKER.search(r["problem"]) or bcp.MARKER.search(sol) or sol in seen[r["id"]]:
            continue
        seen[r["id"]].add(sol)
        texts.append("".join(format_example(r["problem"], sol, MATH_INSTRUCTION)))
        where.append(i)
    added = set(tok.get_added_vocab().values())          # ChatML markers, <think>, ...: a document holds 4, its own
    for k in range(0, len(texts), 1024):
        for i, ids in zip(where[k:k + 1024], tok(texts[k:k + 1024], add_special_tokens=False)["input_ids"]):
            if sum(t in added for t in ids) == 4:
                out[i] = len(ids) + 1                  # and <|endoftext|>
    return out


def summary(rows: list[dict], use: list[int]) -> dict:
    n = len(rows)
    gen = [r.get("cont_tokens", r["new_tokens"]) for r in rows]
    think = [("</think>" in r["solution"]) for r in rows]
    return {"samples": n, "tokens_per_sample": sum(gen) / n,
            "correct": sum(r["finish"] == "stop" and bool(r["correct"]) for r in rows) / n,
            "loop": sum(r["finish"] == "loop" for r in rows) / n, "cut": sum(r["finish"] == "length" for r in rows) / n,
            "think": sum(think) / n, "think_tokens": sum(g for g, t in zip(gen, think) if t) / max(1, sum(gen)),
            "usable_per_sample": sum(use) / n, "usable_share": sum(use) / max(1, sum(gen))}


def compare(pilot: str, refs: list[str], tokenizer: str = "tokenizer/qwen38-math96k",
            units_per_hour: float = 9.0) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer)
    p_rows = graded_rows(pilot)
    ids = {r["id"] for r in p_rows}
    kind_of: dict[str, str] = {}
    r_rows: dict[str, list[dict]] = {}
    for d in refs:
        k = os.path.basename(os.path.normpath(d))
        r_rows[k] = graded_rows(d, ids)
        for r in r_rows[k]:
            kind_of.setdefault(r["id"], k)
    unmatched = len({r["id"] for r in p_rows} - set(kind_of))
    p_rows = [r for r in p_rows if r["id"] in kind_of]
    if not p_rows:
        raise SystemExit("none of the pilot's problems is in the reference runs")
    p_use, r_use = usable_tokens(p_rows, tok), {k: usable_tokens(v, tok) for k, v in r_rows.items()}

    out = {"pilot": {"dir": pilot, "teacher": teacher_of(pilot)},
           "reference": {"dirs": refs, "teacher": ", ".join(sorted({teacher_of(d) for d in refs}))},
           "unmatched_problems": unmatched, "window_h": list(WINDOW), "units_per_hour": units_per_hour, "kinds": {}}
    p_by: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(p_rows):
        p_by[kind_of[r["id"]]].append(i)
    ref_hours = ref_hours_window = ref_usable = 0.0
    for d in refs:
        k = os.path.basename(os.path.normpath(d))
        idx = p_by.get(k, [])
        if not idx or not r_rows[k]:
            continue
        p_sum = summary([p_rows[i] for i in idx], [p_use[i] for i in idx])
        r_sum = summary(r_rows[k], r_use[k])
        window, later = speeds(d)
        if window is None or later is None:
            raise SystemExit(f"{d}: no full stream lines past {WINDOW[0]} h in its gen_*.log")
        tokens = len(idx) * r_sum["tokens_per_sample"]           # what the reference would write for the pilot's samples
        ref_hours += tokens / later / 3600
        ref_hours_window += tokens / window / 3600
        ref_usable += len(idx) * r_sum["usable_per_sample"]
        out["kinds"][k] = {"pilot": p_sum, "reference": r_sum, "reference_speed": {"window": window, "long_run": later}}
    p_all = summary(p_rows, p_use)
    window, later = speeds(pilot)
    if window is None:
        raise SystemExit(f"{pilot}: no full stream lines in {WINDOW[0]}-{WINDOW[1]} h in its gen_*.log")
    p_tokens = sum(r.get("cont_tokens", r["new_tokens"]) for r in p_rows)
    p_hours = p_tokens / window / 3600
    ref_tokens = sum(len(p_by[k]) * out["kinds"][k]["reference"]["tokens_per_sample"] for k in out["kinds"])
    ref_speed = ref_tokens / ref_hours / 3600                      # the reference's rate on the pilot's mix
    out["all"] = {
        "pilot": {**p_all, "speed": window, "speed_all_full_lines": later, "hours": p_hours,
                  "usable_per_hour": sum(p_use) / p_hours, "usable_per_unit": sum(p_use) / p_hours / units_per_hour},
        "reference": {"samples": len(p_rows), "tokens": ref_tokens, "speed": ref_speed,
                      "speed_in_window": ref_tokens / ref_hours_window / 3600, "hours": ref_hours, "usable": ref_usable,
                      "usable_per_hour": ref_usable / ref_hours, "usable_per_unit": ref_usable / ref_hours / units_per_hour},
    }
    out["all"]["pilot_over_reference"] = {
        "speed": window / ref_speed,
        "usable_per_sample": p_all["usable_per_sample"] / (ref_usable / len(p_rows)),
        "usable_per_hour": out["all"]["pilot"]["usable_per_hour"] / out["all"]["reference"]["usable_per_hour"]}
    ref_first = first_solved([r for rows in r_rows.values() for r in rows])
    pair: dict[str, int] = defaultdict(int)
    for i, s in first_solved(p_rows).items():
        pair[("both" if ref_first[i] else "pilot only") if s else ("reference only" if ref_first[i] else "neither")] += 1
    out["paired_first_samples"] = dict(pair)
    return out


def first_solved(rows: list[dict]) -> dict[str, bool]:
    """Whether each problem's lowest-numbered sample ended correct."""
    out = {}
    for r in sorted(rows, key=lambda r: r["sample"], reverse=True):
        out[r["id"]] = r["finish"] == "stop" and bool(r["correct"])
    return out


def show(res: dict) -> None:
    a, b = res["reference"]["teacher"], res["pilot"]["teacher"]
    print(f"reference {a} against pilot {b}; {res['unmatched_problems']} pilot problems not in the reference runs")
    cols = ("samples", "tokens_per_sample", "correct", "loop", "think", "think_tokens", "usable_per_sample", "usable_share")
    fmt = {"samples": "{:,.0f}", "tokens_per_sample": "{:,.0f}", "usable_per_sample": "{:,.0f}"}
    print(f"{'':34}" + "".join(f"{c:>18}" for c in cols))
    for k, v in res["kinds"].items():
        for who in ("reference", "pilot"):
            print(f"{k + ' ' + who:34}" + "".join(f"{fmt.get(c, '{:.1%}').format(v[who][c]):>18}" for c in cols))
        s = v["reference_speed"]
        print(f"{'':34}reference speed: {s['window']:,.0f} tokens/s in the window, {s['long_run']:,.0f} past it")
    p, r, x = res["all"]["pilot"], res["all"]["reference"], res["all"]["pilot_over_reference"]
    print(f"{'all, pilot':34}" + "".join(f"{fmt.get(c, '{:.1%}').format(p[c]):>18}" for c in cols))
    print(f"speed: reference {r['speed']:,.0f} tokens/s on the pilot's mix (past 0.25 h; {r['speed_in_window']:,.0f} in the "
          f"window), pilot {p['speed']:,.0f} in the window {res['window_h'][0]}-{res['window_h'][1]} h (x{x['speed']:.2f})")
    print(f"the pilot's {p['samples']:,} samples: reference {r['hours']:.2f} h for {r['usable'] / 1e6:.2f}M usable, pilot "
          f"{p['hours']:.2f} h for {p['usable_per_sample'] * p['samples'] / 1e6:.2f}M")
    print(f"usable tokens per hour: reference {r['usable_per_hour'] / 1e6:.2f}M, pilot {p['usable_per_hour'] / 1e6:.2f}M "
          f"(x{x['usable_per_hour']:.2f}); per unit at {res['units_per_hour']:g} units/h: "
          f"{r['usable_per_unit'] / 1e6:.2f}M and {p['usable_per_unit'] / 1e6:.2f}M")
    print(f"paired, first samples: {res['paired_first_samples']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", required=True, help="the pilot run: DIR/out with graded shards, DIR/gen_*.log")
    ap.add_argument("--refs", nargs="+", required=True, help="the runs the pilot's problems came from, laid out the same way")
    ap.add_argument("--tokenizer", default="tokenizer/qwen38-math96k")
    ap.add_argument("--units-per-hour", type=float, default=9.0)
    ap.add_argument("--out", default="", help="write the numbers here as JSON")
    args = ap.parse_args()
    res = compare(args.pilot, args.refs, args.tokenizer, args.units_per_hour)
    show(res)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
