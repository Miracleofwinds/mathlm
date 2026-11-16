"""The fix set (README, "纠错集"): training rows made of the student's own greedy failures, for two SFT arms.

The student (B1's guided arm at step 500) answers problems it was never trained on greedily, as it is evaluated. A problem
it gets right gives its own answer (replay; a sample of them, to hold on to what it can do). A problem it gets wrong gives,
in this order, one of its own answers at temperature 1 that is right (self: it can write it, it just does not pick it), else
a right solution of the teacher's (teacher: it cannot). A greedy answer whose end repeats itself also gives the text up to
the end of the first copy of what it repeats, with a continuation of the student's own from there that is right (loop: the
loss covers the continuation only, so the decision trained is the one not to copy again). Arm "self" trains on the replay,
self and loop rows; arm "all" adds the teacher rows.

    python -m mathlm.data.fixset configs/fix_545m.yaml --stage slice     # then greedy, sample, loops, teacher, build
    python -m mathlm.data.fixset configs/fix_545m.yaml --stage all

Each stage writes its file in out_dir and is skipped when the file is there, so a pipeline started again goes on where it
stopped (and on a new VM, from the files the watch copied off the old one); progress.jsonl gets a line per stage. The GPU
stages run mathlm/data/gen_corpus.py (vLLM, sharded and resumable, with its loop guard) in work_dir and merge its shards:
  slice    stage2 in the RL runs' order (order_seed), positions start to end: the 6-hour run used 0-4,748, B1 5,000-21,859
           and B0 held out the last 1,200; prompts of at most max_prompt_tokens, as rl.py takes them -> problems.jsonl; and
           B0's held-out problems as a problem file for run_eval -> heldout_b0.jsonl
  greedy   the student, greedy, up to greedy_tokens new tokens -> greedy.jsonl.gz
  sample   each problem whose greedy answer is not right: `samples` answers at sample_temperature, up to sample_tokens
           -> samples.jsonl.gz
  loops    each greedy answer whose end repeats one block of text at least loop_repeats times (loop_cut): loop_tries
           continuations of it from the end of the block's first copy, at sample_temperature, the prefix counting toward
           greedy_tokens -> loops.jsonl.gz
  teacher  each problem with no right answer from the student (greedy or sampled): teacher_n solutions from the teacher
           (its chat template with thinking off, as the midtrain corpus was written), up to teacher_tokens -> teacher.jsonl.gz
  build    buckets and targets, both arms' training and validation rows, the probes for after training -> sft_self.jsonl,
           sft_all.jsonl, val_self.jsonl, val_all.jsonl, probe_a.jsonl, probe_b.jsonl, probe_c.jsonl, report.json, report.md

A greedy answer is right when gen_corpus grades it correct (run_eval's grading) and it ended by itself. A target (a sample,
a continuation or a teacher's solution) must end by itself, not enumerate (loop_guard.enumerating), have a \\boxed{} of its
own (a continuation's, not its prefix's) and be graded correct; of several, the shortest is kept. Validation rows are whole
problems, kept out of every source's training rows. The probes are training problems for a greedy check after training:
probe_a from replay (right before), probe_b from self and probe_c from teacher (wrong before); arm "self" never trains on
probe_c's problems, which makes them its untrained control.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..chat import MATH_INSTRUCTION, format_prompt
from .problem_sets import last_boxed, read_jsonl

STAGES = ("slice", "greedy", "sample", "loops", "teacher", "build")
OUTPUTS = {"slice": "problems.jsonl", "greedy": "greedy.jsonl.gz", "sample": "samples.jsonl.gz", "loops": "loops.jsonl.gz",
           "teacher": "teacher.jsonl.gz", "build": "report.json"}
PROBLEM_KEYS = ("id", "problem", "answer", "source", "rel_tol")
ANSWER_KEYS = ("sample", "solution", "pred", "correct", "new_tokens", "finish", "loop_at", "enum_at", "cont_tokens",
               "fix_prefix")


@dataclass
class FixConfig:
    out_dir: str = "out/fix_545m"
    work_dir: str = ""                      # gen_corpus's shards; out_dir/work when empty
    student: str = "out/rl_b1g_545m/hf"     # B1's guided arm, step 500
    student_config: str = "bf16_s16"        # gen_corpus.CONFIGS: the student in bf16, as the RL runs sampled it
    teacher: str = "Qwen/Qwen3.5-4B"        # the midtrain corpus's writer
    teacher_config: str = "fp8_s16"         # fp8 weights and KV cache: the user's rule for generation
    problems: str = "data/pool/stage2.jsonl"
    order_seed: int = 1                     # the RL runs' order (configs/rl_prm2_545m.yaml, rl_b1g_545m.yaml)
    start: int = 22_000                     # the RL runs used positions up to 21,859
    end: int = -1200                        # B0's held-out problems are the last 1,200
    heldout: int = 1200
    max_prompt_tokens: int = 512
    greedy_tokens: int = 3584               # the final evaluations' limit
    sample_tokens: int = 2048               # the RL runs' limit
    samples: int = 4
    sample_temperature: float = 1.0
    sample_top_p: float = 1.0
    loop_repeats: int = 3
    loop_tries: int = 8
    min_room: int = 256                     # a loop prefix leaving fewer new tokens than this gets no continuations
    teacher_n: int = 2
    teacher_temperature: float = 0.7        # as the midtrain corpus was sampled
    teacher_top_p: float = 0.95
    teacher_tokens: int = 2048
    max_model_len: int = 4096
    gpu_mem: float = 0.90
    shard_size: int = 20_000
    gen_args: str = ""                      # more gen_corpus arguments, e.g. "--max-num-seqs 512"
    replay: float = 1.0                     # replay rows per self row
    val_rows: int = 200                     # validation problems drawn from each source
    probe_rows: int = 1000                  # problems per probe file
    seed: int = 0


# --------------------------------------------------------------------------- files
def path(cfg: FixConfig, name: str) -> str:
    return os.path.join(cfg.out_dir, name)


def write_rows(p: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    opener = gzip.open if p.endswith(".gz") else open
    with opener(p + ".part", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(p + ".part", p)


def read_rows(p: str) -> list[dict]:
    opener = gzip.open if p.endswith(".gz") else open
    with opener(p, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def progress(cfg: FixConfig, stage: str, t0: float, **counts) -> None:
    rec = {"stage": stage, "seconds": round(time.time() - t0, 1), **counts}
    with open(path(cfg, "progress.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def problem_row(r: dict) -> dict:
    return {k: r[k] for k in PROBLEM_KEYS if k in r}


def answer_row(r: dict) -> dict:
    return {k: r[k] for k in (*PROBLEM_KEYS, *ANSWER_KEYS) if k in r}


def by_id(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r["id"]].append(r)
    return out


# --------------------------------------------------------------------------- grading and targets
def greedy_right(r: dict) -> bool:
    return bool(r.get("correct")) and r.get("finish") == "stop"


def answer_text(r: dict) -> str:
    """The text a row trains on: a continuation's own part (gen_corpus writes the prefix and what follows, stripped; none
    when nothing follows), a teacher's answer after any thinking, else the solution."""
    prefix = r.get("fix_prefix")
    if prefix is not None:
        return r["solution"][len(prefix):] if r["solution"].startswith(prefix) else ""
    return r["solution"].split("</think>")[-1].strip()


def target_ok(r: dict) -> bool:
    """A row fit to train on: it ended by itself, does not enumerate, has a \\boxed{} of its own and is correct. gen_corpus
    graded the whole solution by its last \\boxed{}, which is the part's own when the part has one."""
    return (r.get("finish") == "stop" and r.get("enum_at") is None and last_boxed(answer_text(r)) is not None
            and bool(r.get("correct")))


def target_tokens(r: dict) -> int:
    return int(r.get("cont_tokens", r.get("new_tokens", 0)))


def shortest(rows: list[dict]) -> dict:
    return min(rows, key=lambda r: (target_tokens(r), r.get("sample", 0)))


def loop_cut(text: str, repeats: int = 3, min_span: int = 300, max_period: int = 1200) -> int | None:
    """Where a text whose end repeats one block of text began to repeat it: the end of the block's first copy, taken where
    a line with text begins when the block has one (not inside a run of line breaks, which is one token), so text[:cut]
    is what the writer had written when it chose to write the block again. None unless the end is one block, of at least
    2 characters, written at least `repeats` times over at least min_span characters (a verbatim loop, not a long count)."""
    t = text.rstrip()
    n = len(t)
    for p in range(2, min(max_period, n // max(1, repeats)) + 1):
        if t[n - 1] != t[n - 1 - p] or t[n - p:] != t[n - 2 * p:n - p]:
            continue
        s = n - p                   # t[i] == t[i + p] for every i from s on
        while s > 0 and t[s - 1] == t[s - 1 + p]:
            s -= 1
        if n - s < max(repeats * p, min_span):
            continue
        start = next((j for j in range(max(s, 1), s + p) if t[j - 1] == "\n" and t[j] != "\n"), s)
        cut = start + p                             # the same place in the second copy
        return cut if cut < n else None
    return None


# --------------------------------------------------------------------------- generation
def gen_corpus_run(cfg: FixConfig, name: str, rows: list[dict], *, model: str, config: str, n: int, temperature: float,
                   top_p: float, max_new_tokens: int) -> list[dict]:
    """Run gen_corpus on `rows` in work_dir/name (a fresh start when the rows changed; else its finished shards are kept)
    and return its graded rows, in order."""
    work = os.path.join(cfg.work_dir or path(cfg, "work"), name)
    os.makedirs(work, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    digest = hashlib.sha256(data.encode()).hexdigest()
    stamp = os.path.join(work, "input.sha256")
    if not os.path.exists(stamp) or open(stamp).read().strip() != digest:
        for f in glob.glob(os.path.join(work, "shard_*")):
            os.remove(f)
        with open(os.path.join(work, "input.jsonl"), "w") as f:
            f.write(data)
        with open(stamp, "w") as f:
            f.write(digest + "\n")
    n_shards = (len(rows) + cfg.shard_size - 1) // cfg.shard_size
    cmd = [sys.executable, "-m", "mathlm.data.gen_corpus", "--problems", os.path.join(work, "input.jsonl"), "--out-dir", work,
           "--teacher", model, "--config", config, "--n", str(n), "--temperature", str(temperature), "--top-p", str(top_p),
           "--max-new-tokens", str(max_new_tokens), "--max-model-len", str(cfg.max_model_len), "--loop-guard",
           "--shard-size", str(cfg.shard_size), "--gpu-memory-utilization", str(cfg.gpu_mem), "--seed", str(cfg.seed),
           *shlex.split(cfg.gen_args)]
    print(f"{name}: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)
    missing = [s for s in range(n_shards) if not os.path.exists(os.path.join(work, f"shard_{s:05d}.done"))]
    if missing:
        raise SystemExit(f"{name}: shards {missing} of {n_shards} are not done")
    out = []
    for s in range(n_shards):
        with gzip.open(os.path.join(work, f"shard_{s:05d}.jsonl.gz"), "rt") as f:
            out += [json.loads(line) for line in f]
    return out


def student_tok(cfg: FixConfig):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.student)


# --------------------------------------------------------------------------- stages
def stage_slice(cfg: FixConfig, tok) -> None:
    t0 = time.time()
    rows = [r for r in read_jsonl(cfg.problems) if r.get("answer") not in (None, "")]      # as rl.py reads them
    order = list(range(len(rows)))
    random.Random(cfg.order_seed).shuffle(order)
    end = cfg.end if cfg.end > 0 else len(order) + cfg.end
    if not 0 <= cfg.start < end <= len(order) - cfg.heldout:
        raise SystemExit(f"positions {cfg.start}-{end} must lie before the last {cfg.heldout} of {len(order)}")

    def fitting(positions: list[int]) -> list[dict]:
        rs = [rows[i] for i in positions]
        if not rs:
            return []
        lens = tok([format_prompt(r["problem"], MATH_INSTRUCTION) for r in rs])["input_ids"]
        return [problem_row(r) for r, ids in zip(rs, lens) if len(ids) <= cfg.max_prompt_tokens]

    held = fitting(order[len(order) - cfg.heldout:])
    probs = fitting(order[cfg.start:end])
    write_rows(path(cfg, "heldout_b0.jsonl"), held)
    write_rows(path(cfg, "problems.jsonl"), probs)
    progress(cfg, "slice", t0, positions=f"{cfg.start}-{end}", problems=len(probs), dropped_long=end - cfg.start - len(probs),
             heldout=len(held))


def stage_greedy(cfg: FixConfig, gen) -> None:
    t0 = time.time()
    probs = read_rows(path(cfg, "problems.jsonl"))
    out = [answer_row(r) for r in gen(cfg, "greedy", probs, model=cfg.student, config=cfg.student_config, n=1,
                                      temperature=0.0, top_p=1.0, max_new_tokens=cfg.greedy_tokens)]
    write_rows(path(cfg, "greedy.jsonl.gz"), out)
    n = max(1, len(out))
    ends = Counter(r["finish"] for r in out)
    progress(cfg, "greedy", t0, problems=len(probs), answers=len(out), right=round(sum(map(greedy_right, out)) / n, 4),
             cut=round(ends.get("length", 0) / n, 4), loops=round(ends.get("loop", 0) / n, 4),
             enumerating=round(sum(r.get("enum_at") is not None for r in out) / n, 4),
             mean_tokens=round(sum(r["new_tokens"] for r in out) / n, 1))


def stage_sample(cfg: FixConfig, gen) -> None:
    t0 = time.time()
    wrong = [problem_row(r) for r in read_rows(path(cfg, "greedy.jsonl.gz")) if not greedy_right(r)]
    out = [answer_row(r) for r in gen(cfg, "sample", wrong, model=cfg.student, config=cfg.student_config, n=cfg.samples,
                                      temperature=cfg.sample_temperature, top_p=cfg.sample_top_p,
                                      max_new_tokens=cfg.sample_tokens)] if wrong else []
    write_rows(path(cfg, "samples.jsonl.gz"), out)
    groups = by_id(out)
    progress(cfg, "sample", t0, problems=len(wrong), answers=len(out),
             right=round(sum(map(target_ok, out)) / max(1, len(out)), 4),
             problems_with_a_target=sum(any(map(target_ok, rs)) for rs in groups.values()),
             mean_tokens=round(sum(r["new_tokens"] for r in out) / max(1, len(out)), 1))


def stage_loops(cfg: FixConfig, gen, tok) -> None:
    t0 = time.time()
    jobs, found, short = [], 0, 0
    for r in read_rows(path(cfg, "greedy.jsonl.gz")):
        if r.get("finish") not in ("loop", "length"):
            continue
        cut = loop_cut(r["solution"], cfg.loop_repeats)
        if cut is None:
            continue
        found += 1
        prefix = r["solution"][:cut]
        n_prefix = len(tok(prefix, add_special_tokens=False)["input_ids"])
        if cfg.greedy_tokens - n_prefix < cfg.min_room:
            short += 1
            continue
        for k in range(cfg.loop_tries):
            jobs.append({**problem_row(r), "prefix": prefix, "prefix_tokens": n_prefix, "sample": k, "fix_prefix": prefix})
    out = [answer_row(r) for r in gen(cfg, "loops", jobs, model=cfg.student, config=cfg.student_config, n=1,
                                      temperature=cfg.sample_temperature, top_p=cfg.sample_top_p,
                                      max_new_tokens=cfg.greedy_tokens)] if jobs else []
    write_rows(path(cfg, "loops.jsonl.gz"), out)
    groups = by_id(out)
    progress(cfg, "loops", t0, loops_found=found, too_long=short, prefixes=len(jobs) // max(1, cfg.loop_tries),
             continuations=len(out), right=round(sum(map(target_ok, out)) / max(1, len(out)), 4),
             looping_again=round(sum(r.get("finish") == "loop" for r in out) / max(1, len(out)), 4),
             prefixes_with_a_target=sum(any(map(target_ok, rs)) for rs in groups.values()))


def stage_teacher(cfg: FixConfig, gen) -> None:
    t0 = time.time()
    samples = by_id(read_rows(path(cfg, "samples.jsonl.gz")))
    need = [problem_row(r) for r in read_rows(path(cfg, "greedy.jsonl.gz"))
            if not greedy_right(r) and not any(map(target_ok, samples.get(r["id"], [])))]
    out = [answer_row(r) for r in gen(cfg, "teacher", need, model=cfg.teacher, config=cfg.teacher_config, n=cfg.teacher_n,
                                      temperature=cfg.teacher_temperature, top_p=cfg.teacher_top_p,
                                      max_new_tokens=cfg.teacher_tokens)] if need else []
    write_rows(path(cfg, "teacher.jsonl.gz"), out)
    groups = by_id(out)
    progress(cfg, "teacher", t0, problems=len(need), answers=len(out),
             right=round(sum(map(target_ok, out)) / max(1, len(out)), 4),
             problems_with_a_target=sum(any(map(target_ok, rs)) for rs in groups.values()),
             mean_tokens=round(sum(r["new_tokens"] for r in out) / max(1, len(out)), 1))


def stage_build(cfg: FixConfig) -> None:
    """Buckets, targets, the arms' rows and the probes. Validation takes val_rows problems from each source (a tenth of a
    source with fewer than ten times that, at least one), and every row of a validation problem leaves training."""
    t0 = time.time()
    greedy = read_rows(path(cfg, "greedy.jsonl.gz"))
    samples = by_id(read_rows(path(cfg, "samples.jsonl.gz")))
    loops = by_id(read_rows(path(cfg, "loops.jsonl.gz")))
    teacher = by_id(read_rows(path(cfg, "teacher.jsonl.gz")))
    rng = random.Random(cfg.seed)

    replay_pool, rows = [], {"replay": [], "self": [], "teacher": [], "loop": []}
    unsolved = 0
    for g in greedy:
        if greedy_right(g):
            replay_pool.append(g)
            continue
        own = [s for s in samples.get(g["id"], []) if target_ok(s)]
        if own:
            rows["self"].append(shortest(own))
            continue
        theirs = [t for t in teacher.get(g["id"], []) if target_ok(t)]
        if theirs:
            rows["teacher"].append(shortest(theirs))
        else:
            unsolved += 1
    for rs in loops.values():
        ok = [r for r in rs if target_ok(r)]
        if ok:
            rows["loop"].append(shortest(ok))
    rows["replay"] = rng.sample(replay_pool, min(len(replay_pool), round(cfg.replay * len(rows["self"]))))

    def sft_row(r: dict, source: str) -> dict:
        out = {"id": r["id"], "problem": r["problem"], "source": source}
        text = answer_text(r)
        if r.get("fix_prefix") is not None:     # the continuation's leading blanks go with the prefix, which is context
            lead = len(text) - len(text.lstrip())
            out["prefix"], text = r["fix_prefix"] + text[:lead], text[lead:]
        out["solution"] = text.strip()
        return out

    sft = {source: [sft_row(r, source) for r in rs] for source, rs in rows.items()}
    val_ids: set[str] = set()
    for source, rs in sft.items():             # val_rows problems of each source, but at most a tenth of a small one
        ids = sorted({r["id"] for r in rs})
        val_ids.update(rng.sample(ids, min(cfg.val_rows, max(1, len(ids) // 10))) if ids else [])
    train = {s: [r for r in rs if r["id"] not in val_ids] for s, rs in sft.items()}
    val = {s: [r for r in rs if r["id"] in val_ids] for s, rs in sft.items()}
    arms = {"self": ("replay", "self", "loop"), "all": ("replay", "self", "teacher", "loop")}
    for arm, sources in arms.items():
        t_rows = [r for s in sources for r in train[s]]
        rng.shuffle(t_rows)
        write_rows(path(cfg, f"sft_{arm}.jsonl"), t_rows)
        write_rows(path(cfg, f"val_{arm}.jsonl"), [r for s in sources for r in val[s]])

    problems = {g["id"]: problem_row(g) for g in greedy}
    for name, source in (("probe_a", "replay"), ("probe_b", "self"), ("probe_c", "teacher")):
        ids = sorted({r["id"] for r in train[source]})
        write_rows(path(cfg, f"{name}.jsonl"), [problems[i] for i in sorted(rng.sample(ids, min(len(ids), cfg.probe_rows)))])

    n_wrong = sum(not greedy_right(g) for g in greedy)
    ends = Counter(g["finish"] for g in greedy)
    report = {
        "greedy": {"problems": len(greedy), "right": len(replay_pool), "wrong": n_wrong, "cut": ends.get("length", 0),
                   "loops": ends.get("loop", 0), "enumerating": sum(g.get("enum_at") is not None for g in greedy)},
        "buckets": {"replay_pool": len(replay_pool), "self": len(rows["self"]), "teacher": len(rows["teacher"]),
                    "unsolved": unsolved, "loop": len(rows["loop"]),
                    "share_of_wrong": {"self": round(len(rows["self"]) / max(1, n_wrong), 4),
                                       "teacher": round(len(rows["teacher"]) / max(1, n_wrong), 4),
                                       "unsolved": round(unsolved / max(1, n_wrong), 4)}},
        "loops": {"prefixes": len(loops), "with_a_target": len(rows["loop"])},
        "rows": {s: {"train": len(train[s]), "val": len(val[s]),
                     "train_tokens": sum(target_tokens(r) for r, x in zip(rows[s], sft[s]) if x["id"] not in val_ids),
                     "mean_tokens": round(sum(map(target_tokens, rows[s])) / max(1, len(rows[s])), 1)}
                 for s in rows},
        "arms": {arm: {"train": sum(len(train[s]) for s in sources), "val": sum(len(val[s]) for s in sources)}
                 for arm, sources in arms.items()},
        "progress": [json.loads(line) for line in open(path(cfg, "progress.jsonl"))] if os.path.exists(
            path(cfg, "progress.jsonl")) else [],
    }
    with open(path(cfg, "report.md"), "w") as f:
        f.write(render(report))
    with open(path(cfg, "report.json") + ".part", "w") as f:
        json.dump(report, f, indent=1)
    os.replace(path(cfg, "report.json") + ".part", path(cfg, "report.json"))
    progress(cfg, "build", t0, **{f"{s}_train": len(train[s]) for s in rows}, unsolved=unsolved, val_problems=len(val_ids))


def render(r: dict) -> str:
    g, b = r["greedy"], r["buckets"]
    lines = ["# Fix set", "",
             f"Greedy: {g['problems']:,} problems, {g['right']:,} right ({g['right'] / max(1, g['problems']):.1%}); "
             f"{g['cut']:,} cut, {g['loops']:,} stopped as loops, {g['enumerating']:,} enumerating.", "",
             "| bucket | problems | share of the wrong ones |", "|---|---|---|",
             f"| self: a sample of its own is right | {b['self']:,} | {b['share_of_wrong']['self']:.1%} |",
             f"| teacher: only the teacher's is right | {b['teacher']:,} | {b['share_of_wrong']['teacher']:.1%} |",
             f"| unsolved | {b['unsolved']:,} | {b['share_of_wrong']['unsolved']:.1%} |",
             f"| loop: a continuation after the loop is right | {b['loop']:,} | of {r['loops']['prefixes']:,} loop prefixes |",
             "", "| source | train rows | val rows | train tokens | mean tokens |", "|---|---|---|---|---|"]
    for s, x in r["rows"].items():
        lines.append(f"| {s} | {x['train']:,} | {x['val']:,} | {x['train_tokens']:,} | {x['mean_tokens']:.0f} |")
    lines += ["", "| arm | train rows | val rows |", "|---|---|---|"]
    lines += [f"| {a} | {x['train']:,} | {x['val']:,} |" for a, x in r["arms"].items()]
    return "\n".join(lines) + "\n"


def run_stage(cfg: FixConfig, stage: str, gen=None, tok=None) -> None:
    if os.path.exists(path(cfg, OUTPUTS[stage])):
        print(f"{stage}: {OUTPUTS[stage]} is there already", flush=True)
        return
    os.makedirs(cfg.out_dir, exist_ok=True)
    gen = gen or gen_corpus_run
    if stage in ("slice", "loops") and tok is None:
        tok = student_tok(cfg)
    if stage == "slice":
        stage_slice(cfg, tok)
    elif stage == "greedy":
        stage_greedy(cfg, gen)
    elif stage == "sample":
        stage_sample(cfg, gen)
    elif stage == "loops":
        stage_loops(cfg, gen, tok)
    elif stage == "teacher":
        stage_teacher(cfg, gen)
    else:
        stage_build(cfg)


def main():
    from ..train.common import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(FixConfig, args.config, args.set)
    for stage in STAGES if args.stage == "all" else [args.stage]:
        run_stage(cfg, stage)


if __name__ == "__main__":
    main()
