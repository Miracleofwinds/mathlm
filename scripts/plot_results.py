#!/usr/bin/env python3
"""Figures of the distillation results so far, in the style of scripts/plot_loss.py.

    .venv/bin/python scripts/plot_results.py curves out/kd_fkl_545m --out docs/kd_fkl_curves.png
    .venv/bin/python scripts/plot_results.py overview --fit results/kd_fkl_545m/fit_check.json --out docs/results_overview.png
    .venv/bin/python scripts/plot_results.py compare --out docs/kd_compare.png

curves: one distillation run (mathlm/train/kd.py) from its log.jsonl. Top row, one panel per quantity kd.py logs: the
cross-entropy of the actual next token (not the C or E targets: "ce" in the log is -log q of the token in the text), the
forward KL and the reverse KL, each for the training batches (smoothed) and every validation set. Bottom: each validation
set's change against its value before training, and the learning rate.

overview: four panels. Benchmarks of every checkpoint so far; outcomes on the 5,000 dev problems for the teacher and the
student (correct, wrong, cut at the token limit); the teacher's NLL on its own solutions and on the student's samples; and,
with --fit (the JSON of the fit check, one entry per model), how step 1 moved the student against two versions of the
teacher: at temperature 1 (the target) and as sampled (temperature 0.7, top-p 0.95).

compare: step 2 (reverse KL on the student's samples) against step 1 (forward KL on the teacher's) and their start,
midtrain 2. Benchmarks with paired differences; how the outputs end (correct, wrong, cut at the token limit) and how long
they are; the fit on both dev sets from every results/kd_*/fit_check*.json; and how often the teacher would write "Wait"
on each text, against how often the text and each model's greedy outputs do.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
METRICS = [("ce", "Cross-entropy of the actual token", BLUE),     # the run's own loss gets ": trained"
           ("fkl", "Forward KL(teacher ‖ student)", ORANGE),
           ("rkl", "Reverse KL(student ‖ teacher)", AQUA)]
NAMES = {"ce": "cross-entropy", "fkl": "forward KL", "rkl": "reverse KL"}

# Base-model evals from NSCC (README, "midtrain" section): 4-shot base prompt, greedy, 512 new tokens; correct / n
BASE_EVALS = {"Pretrain": {"gsm8k": (73, 1319), "math500": (28, 500)},
              "Midtrain": {"gsm8k": (89, 1319), "math500": (35, 500)}}
CHAT_RUNS = [("SFT-M", "sft_m_545m"), ("SFT-C", "sft_c_545m"), ("Midtrain 2", "midtrain2_545m"),
             ("Step 1 FKL", "kd_fkl_545m")]


def style():
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                         "xtick.major.size": 3, "ytick.major.size": 3})


def frame(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def read_log(path: str) -> list[dict]:
    """The rows of a log.jsonl, without the ones a later restart ran again."""
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if rows and r["step"] < rows[-1]["step"]:
                    rows = [x for x in rows if x["step"] < r["step"]]
                rows.append(r)
    return rows


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    """Centered running mean over w points, shorter at the ends."""
    k = np.ones(w)
    return np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same")


def spread(ys: list[float], gap: float) -> list[float]:
    """ys (label centres, in points) moved apart in their order so that neighbours are at least gap apart; the group
    keeps its mean."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    moved = [ys[i] for i in order]
    for i in range(1, len(moved)):
        moved[i] = max(moved[i], moved[i - 1] + gap)
    shift = (sum(ys) - sum(moved)) / max(1, len(ys))
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = moved[k] + shift
    return out


def labels_apart(ax, items: list[tuple[float, float, str, float]], dx: float, ha: str, gap: float = 11, **kw):
    """Annotate (x, y, text, dy) points, each label dy points from its point, moved apart so none overlap. Call it once
    the axes' limits are final."""
    if not items:
        return
    ax.figure.canvas.draw_idle()
    to_pt = 72 / ax.figure.dpi
    ys = [ax.transData.transform((x, y))[1] * to_pt for x, y, _, _ in items]
    centres = spread([y + dy for y, (_, _, _, dy) in zip(ys, items)], gap)
    for (x, y, text, _), y_pt, c in zip(items, ys, centres):
        ax.annotate(text, (x, y), xytext=(dx, c - y_pt), textcoords="offset points", ha=ha, va="center", **kw)


# --------------------------------------------------------------------------- curves

def curves(run: str, out: str):
    rows = read_log(os.path.join(run, "log.jsonl"))
    train = [r for r in rows if "train/loss" in r]
    vals = [r for r in rows if any(k.startswith("val/") for k in r)]
    sets = sorted({k.split("/")[1] for r in vals for k in r if k.startswith("val/")})
    cfg = json.load(open(os.path.join(run, "config.json")))
    ts = np.array([r["step"] for r in train])

    style()
    fig = plt.figure(figsize=(12, 7.6))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1], hspace=0.55, wspace=0.26,
                  left=0.06, right=0.97, top=0.83, bottom=0.08)
    shades = [1.0, 0.55]                                     # val sets: the first full, a second lighter
    for j, (k, title, color) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, j])
        frame(ax)
        y = np.array([r[f"train/{k}"] for r in train])
        ax.plot(ts, smooth(y, 21), color=MUTED, linewidth=1.2, label="train batches, 200-step mean")
        starts, ends = [], []
        for i, s in enumerate(sets):
            v = [(r["step"], r[f"val/{s}/{k}"]) for r in vals if f"val/{s}/{k}" in r]
            x, yv = map(np.array, zip(*v))
            n_rows = cfg.get("eval_rows") or "all"
            ax.plot(x, yv, color=color, alpha=shades[min(i, 1)], linewidth=2, marker="o", markersize=3.5,
                    label=f"val: {s} dev rows ({n_rows:,})" if isinstance(n_rows, int) else f"val: {s} dev rows")
            below = len(yv) > 1 and yv[1] > yv[0]               # the start label goes where the line does not
            starts.append((x[0], yv[0], f"{yv[0]:.4f}", -10 if below else 10))
            ends.append((x[-1], yv[-1], f"{yv[-1]:.4f}", 10))
        ax.set_title(title + (": trained" if k == cfg.get("loss") else ""), loc="left", fontsize=10,
                     fontweight="bold", pad=8)
        ax.set_xlabel("step")
        if j == 0:
            ax.set_ylabel("nats per token")
        ax.margins(y=0.18)
        ax.autoscale_view()
        labels_apart(ax, starts, 4, "left", fontsize=8.5, color=INK)
        labels_apart(ax, ends, 0, "right", fontsize=8.5, color=INK)

    ax = fig.add_subplot(gs[1, :2])
    frame(ax)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ends = []
    for k, _, color in METRICS:
        for i, s in enumerate(sets):
            v = [(r["step"], r[f"val/{s}/{k}"]) for r in vals if f"val/{s}/{k}" in r]
            x, yv = map(np.array, zip(*v))
            rel = (yv / yv[0] - 1) * 100
            ax.plot(x, rel, color=color, alpha=shades[min(i, 1)], linewidth=2, marker="o", markersize=3.5)
            ends.append((x[-1], rel[-1], f"{rel[-1]:+.1f}%  {NAMES[k]}" + (f" ({s})" if len(sets) > 1 else ""), 0))
    ax.set_xlim(right=ax.get_xlim()[1] * (1.36 if len(sets) > 1 else 1.16))
    ax.autoscale_view()
    labels_apart(ax, ends, 6, "left", fontsize=9, color=INK)
    ax.set_title("Validation change against the start", loc="left", fontsize=10, fontweight="bold", pad=8)
    ax.set_ylabel("% of the value before training")
    ax.set_xlabel("step")

    ax = fig.add_subplot(gs[1, 2])
    frame(ax)
    lr = np.array([r["lr"] for r in train])
    ax.plot(ts, lr * 1e5, color=INK2, linewidth=1.6)
    ax.set_title("Learning rate", loc="left", fontsize=10, fontweight="bold", pad=8)
    ax.set_ylabel("× 1e-5")
    ax.set_xlabel("step")
    ax.set_ylim(0, lr.max() * 1e5 * 1.15)

    toks = train[-1]["tokens"]
    fig.text(0.06, 0.95, f"{os.path.basename(run.rstrip('/'))}: {NAMES.get(cfg.get('loss'), cfg.get('loss'))} "
             f"against the teacher's top-20 + rest (C targets)", fontsize=13, fontweight="bold")
    fig.text(0.06, 0.915, f"from {cfg['model']} · {len(train) and train[-1]['step'] + 1:,} steps, "
             f"{toks / 1e6:.1f}M tokens with prompts, lr {cfg['lr']:.0e} cosine to {cfg['lr'] * cfg['min_lr_ratio']:.0e} · "
             f"targets {cfg['targets_dir']}", fontsize=9, color=INK2)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.905), ncols=len(labels), frameon=False,
               fontsize=9)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- overview

def ci95(k: int, n: int) -> float:
    p = k / n
    return 1.96 * math.sqrt(p * (1 - p) / n)


def benchmarks() -> list[tuple[str, dict, bool]]:
    """(label, {task: (correct, n)}, chat mode) in pipeline order."""
    out = [(name, ev, False) for name, ev in BASE_EVALS.items()]
    for name, tag in CHAT_RUNS:
        ev = {}
        for task in ("gsm8k", "math500"):
            p = f"results/{tag}/{task}_chat.json"
            if os.path.exists(p):
                recs = json.load(open(p))["records"]
                ev[task] = (sum(r["correct"] for r in recs), len(recs))
        if ev:
            out.append((name, ev, True))
    return out


def dev_outcomes(cap_greedy: int = 1536) -> list[tuple[str, int, int, int]]:
    """(label, correct, wrong and finished, wrong and cut at the token limit) on the dev problems. A sample cut at the
    limit can still be correct: it wrote its boxed answer, then kept going (checks, other methods) until it ran out."""
    dev = {json.loads(line)["id"] for line in open("data/pool/dev.jsonl")}
    out = []
    c = w = k = 0
    for f in sorted(glob.glob("data/stage1/qwen35_4b/out/shard_*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            if r["id"] in dev:
                cut = r.get("finish") == "length"
                c, w, k = c + r["correct"], w + (not r["correct"] and not cut), k + (not r["correct"] and cut)
    out.append(("Teacher Qwen3.5-4B\nT 0.7, top-p 0.95, ≤1,024 tokens", c, w, k))
    p = "results/midtrain2_545m/dev_chat.json"
    if os.path.exists(p):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("out/midtrain2_545m/hf")
        recs = json.load(open(p))["records"]
        lens = [len(x) for x in tok([r["output"] for r in recs], add_special_tokens=False)["input_ids"]]
        cut = [n >= cap_greedy - 6 for n in lens]               # re-tokenizing the decoded text can shift a few tokens
        out.append((f"Midtrain 2, greedy\n≤{cap_greedy:,} tokens (eval)",
                    sum(r["correct"] for r in recs), sum(not r["correct"] and not k for r, k in zip(recs, cut)),
                    sum(not r["correct"] and k for r, k in zip(recs, cut))))
    rows = [json.loads(line) for line in gzip.open("data/stage2/midtrain2_545m/scores/dev/part_00000/rows.jsonl.gz", "rt")]
    cut = [r.get("finish") == "length" for r in rows]
    out.append(("Midtrain 2, T 1, ≤1,024 tokens\n(the samples of step 2)", sum(r["correct"] for r in rows),
                sum(not r["correct"] and not k for r, k in zip(rows, cut)),
                sum(not r["correct"] and k for r, k in zip(rows, cut))))
    return out


def teacher_nll() -> list[tuple[str, float, float]]:
    """(label, the teacher's mean NLL per token, share of the student's tokens) on its own and the student's text."""
    own = json.load(open("data/stage1/qwen35_4b/scores/dev/part_00000.done"))
    out = [("Teacher's own solutions\n(stage1 dev, kept)", own["teacher_nll"], float("nan"))]
    part = "data/stage2/midtrain2_545m/scores/dev/part_00000"
    tl = np.load(os.path.join(part, "tgt_logp.npy"), mmap_mode="r")
    rows = [json.loads(line) for line in gzip.open(os.path.join(part, "rows.jsonl.gz"), "rt")]
    groups: dict[str, list[float]] = {"finished, correct": [0.0, 0], "finished, wrong": [0.0, 0], "cut at 1,024": [0.0, 0]}
    for r in rows:
        v = np.asarray(tl[r["pos"]:r["pos"] + r["n"]], dtype=np.float64)
        v = v[~np.isnan(v)]
        g = "cut at 1,024" if r.get("finish") == "length" else ("finished, correct" if r["correct"] else "finished, wrong")
        groups[g][0] -= v.sum()
        groups[g][1] += len(v)
    total = sum(n for _, n in groups.values())
    for g, (s, n) in groups.items():
        out.append((f"Student samples:\n{g}", s / n, n / total))
    return out


def overview(fit_path: str, out: str):
    style()
    fig = plt.figure(figsize=(13, 10.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.55, left=0.15, right=0.97, top=0.9, bottom=0.135)

    # (a) benchmarks
    ax = fig.add_subplot(gs[0, 0])
    frame(ax, "x")
    bench = benchmarks()
    h = 0.36
    for i, (name, ev, chat) in enumerate(bench):
        y = len(bench) - 1 - i
        for j, (task, color, label) in enumerate((("gsm8k", BLUE, "GSM8K"), ("math500", ORANGE, "MATH-500"))):
            if task not in ev:
                continue
            k, n = ev[task]
            yy = y + (h / 2 if j == 0 else -h / 2)
            ax.barh(yy, k / n * 100, height=h - 0.04, color=color, label=label if i == len(bench) - 1 else None)
            ax.errorbar(k / n * 100, yy, xerr=ci95(k, n) * 100, color=INK2, linewidth=0.9, capsize=0)
            ax.text(k / n * 100 + ci95(k, n) * 100 + 0.8, yy, f"{k / n:.1%}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(bench)), [f"{n}*" if not chat else n for n, _, chat in reversed(bench)])
    ax.set_xlabel("accuracy (%), bars: 95% interval")
    ax.set_xlim(0, 48)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("(a) Benchmarks of each checkpoint", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax.text(0, -0.2, "* base model, 4-shot prompt, ≤512 tokens; the rest 0-shot chat, ≤1,536 tokens; all greedy",
            transform=ax.transAxes, fontsize=8, color=INK2)

    # (b) dev outcomes
    ax = fig.add_subplot(gs[0, 1])
    frame(ax, "x")
    dev = dev_outcomes()
    seg = (("correct", BLUE), ("wrong, finished", ORANGE), ("wrong, cut at the token limit", AXIS))
    for i, (name, c, w, k) in enumerate(dev):
        y = len(dev) - 1 - i
        n, left = c + w + k, 0.0
        for (label, color), v in zip(seg, (c, w, k)):
            pct = v / n * 100
            ax.barh(y, pct - 0.4, left=left + 0.2, height=0.56, color=color, label=label if i == 0 else None)
            if pct > 7:
                ax.text(left + pct / 2, y, f"{pct:.1f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if color != AXIS else INK)
            left += pct
        ax.text(101, y, f"n={n:,}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(dev)), [d[0] for d in reversed(dev)], fontsize=8.5)
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of the 5,000 dev problems (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncols=3, frameon=False, fontsize=8.5)
    ax.set_title("(b) Teacher and student on the same dev problems", loc="left", fontsize=10.5, fontweight="bold",
                 pad=8)

    # (c) teacher NLL
    ax = fig.add_subplot(gs[1, 0])
    frame(ax, "x")
    nll = teacher_nll()
    for i, (name, v, share) in enumerate(nll):
        y = len(nll) - 1 - i
        ax.barh(y, v, height=0.56, color=BLUE if i else INK2)
        ax.text(v + 0.02, y, f"{v:.3f}" + (f"  · {share:.0%} of tokens" if share == share else ""), va="center",
                fontsize=8.5)
    ax.set_yticks(range(len(nll)), [n for n, _, _ in reversed(nll)], fontsize=8.5)
    ax.set_xlim(0, 1.75)
    ax.set_xlabel("teacher NLL of the token in the text (nats per token)")
    ax.set_title("(c) How surprised the teacher is by each text", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    # (d) fit check
    ax = fig.add_subplot(gs[1, 1])
    frame(ax, "x")
    if fit_path and os.path.exists(fit_path):
        fit = json.load(open(fit_path))
        (a_name, a), (b_name, b) = list(fit.items())[:2]
        rows = [("H(Q)", "Student entropy"), ("fkl", "KL(teacher T=1 ‖ student)\ntrained in step 1"),
                ("KL(Pg||Q)", "KL(teacher as sampled ‖ student)\nT 0.7, top-p 0.95"),
                ("rkl", "KL(student ‖ teacher T=1)")]
        for i, (key, label) in enumerate(rows):
            y = len(rows) - 1 - i
            x0, x1 = a[key], b[key]
            ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=INK2, linewidth=1.2,
                                                             shrinkA=4, shrinkB=4, mutation_scale=10))
            ax.plot([x0], [y], "o", color=AXIS, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.plot([x1], [y], "o", color=ORANGE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            lo, hi = sorted((x0, x1))
            ax.text(hi + 0.012, y, f"{x0:.3f} → {x1:.3f} ({(x1 / x0 - 1):+.1%})", va="center", fontsize=8.5)
            if key == "H(Q)":
                for ref, rl, ha, dx in (("H(P1)", "teacher T=1", "left", 2), ("H(Pg)", "teacher as sampled", "right", -2)):
                    ax.plot([a[ref]], [y], "|", color=INK, markersize=12, markeredgewidth=1.6)
                    ax.annotate(f"{rl}\n{a[ref]:.3f}", (a[ref], y), xytext=(dx, -10), textcoords="offset points",
                                ha=ha, va="top", fontsize=8, color=INK2)
        ax.set_yticks(range(len(rows)), [r[1] for r in reversed(rows)], fontsize=8.5)
        ax.set_xlim(0, max(max(a[k], b[k]) for k, _ in rows) * 1.45)
        ax.set_xlabel(f"nats per token, {a['positions']:,} positions of the 1,000 teacher dev solutions")
        ax.plot([], [], "o", color=AXIS, label=os.path.basename(a_name.rstrip("/").removesuffix("/hf")) or a_name)
        ax.plot([], [], "o", color=ORANGE, label=os.path.basename(b_name.rstrip("/").removesuffix("/hf")) or b_name)
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), ncols=2, frameon=False, fontsize=8.5)
        ax.text(0, -0.22, f"student's most likely token = teacher's: {a['argmax agree']:.1%} → {b['argmax agree']:.1%}\n"
                f"student's probability of the teacher's top token: {a['q(top1)']:.3f} → {b['q(top1)']:.3f} "
                f"(teacher {a['p1(top1)']:.3f})", transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    else:
        ax.text(0.5, 0.5, "no fit check (--fit)", ha="center", transform=ax.transAxes, color=INK2)
    ax.set_title("(d) Where step 1 moved the student", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    fig.text(0.02, 0.955, "mathlm results so far: 564M student, Qwen3.5-4B teacher", fontsize=13.5, fontweight="bold")
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- compare

STEPS = [("Midtrain 2", "midtrain2_545m", MUTED), ("Step 1 FKL", "kd_fkl_545m", ORANGE),
         ("Step 2 RKL", "kd_rkl_545m", AQUA)]
TASKS = [("gsm8k", "GSM8K"), ("math500", "MATH-500")]
CAP = 1536                                                  # the chat eval's token limit (scripts/colab_sft.sh)


def chat_records(tag: str, task: str) -> list[dict]:
    return json.load(open(f"results/{tag}/{task}_chat.json"))["records"]


def paired(a: list[dict], b: list[dict]) -> tuple[float, float]:
    """b's accuracy minus a's on the same problems, and the 95% half-width of that difference."""
    n = len(a)
    lost = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    won = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    return (won - lost) / n, 1.96 * math.sqrt(max(won + lost - (won - lost) ** 2 / n, 0)) / n


def wait_rates(tok, word: str = "Wait") -> list[tuple[str, float, float | None]]:
    """(label, `word` per 1,000 tokens in the text, the teacher's expected count per 1,000: its probability of the word
    summed over the positions, None where there is no teacher)."""
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mathlm.train.kd import TeacherTargets

    ids = np.array(sorted(i for t, i in tok.get_vocab().items() if tok.convert_tokens_to_string([t]).strip() == word))
    out = []
    for label, d in (("Teacher's own solutions", "data/stage1/qwen35_4b/scores/dev"),
                     ("Midtrain 2's samples (T 1)", "data/stage2/midtrain2_545m/scores/dev")):
        tt = TeacherTargets(d)
        n = text = expect = 0.0
        for i in range(len(tt)):
            t = tt.targets(i)
            n += len(t["ids"])
            text += np.isin(t["ids"], ids).sum()
            expect += (np.exp(np.asarray(t["top_logp"], dtype=np.float64)) * np.isin(t["top_ids"], ids)).sum()
        out.append((label, text / n * 1000, expect / n * 1000))
    for name, tag, _ in STEPS:
        enc = tok([r["output"] for task, _ in TASKS for r in chat_records(tag, task)], add_special_tokens=False)["input_ids"]
        n = sum(len(x) for x in enc)
        out.append((f"{name}, greedy outputs", sum(np.isin(x, ids).sum() for x in enc) / n * 1000, None))
    return out


def compare(fits: list[str], out: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("out/midtrain2_545m/hf")
    style()
    fig = plt.figure(figsize=(13, 11.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.62, left=0.13, right=0.97, top=0.875, bottom=0.12)
    recs = {(tag, task): chat_records(tag, task) for _, tag, _ in STEPS for task, _ in TASKS}

    # (a) benchmarks
    ax = fig.add_subplot(gs[0, 0])
    frame(ax, "x")
    ticks = []
    for t, (task, tname) in enumerate(TASKS):
        top = (len(TASKS) - 1 - t) * 4.4 + 2
        ticks.append((top - 1, tname))
        for m, (name, tag, color) in enumerate(STEPS):
            r = recs[(tag, task)]
            k, n = sum(x["correct"] for x in r), len(r)
            ax.barh(top - m, k / n * 100, height=0.8, color=color, label=name if t == 0 else None)
            ax.errorbar(k / n * 100, top - m, xerr=ci95(k, n) * 100, color=INK2, linewidth=0.9, capsize=0)
            ax.text(k / n * 100 + ci95(k, n) * 100 + 0.8, top - m, f"{k / n:.1%}", va="center", fontsize=8.5)
    ax.set_yticks([y for y, _ in ticks], [n for _, n in ticks], fontsize=9.5)
    ax.set_xlim(0, 50)
    ax.set_xlabel(f"accuracy (%), bars: 95% interval · 0-shot chat, greedy, ≤{CAP:,} tokens")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    lines = []
    for task, tname in TASKS:
        base = recs[("midtrain2_545m", task)]
        parts = []
        for name, tag, _ in STEPS[1:]:
            d, hw = paired(base, recs[(tag, task)])
            parts.append(f"{name.split()[0].lower()} {name.split()[1]} {d * 100:+.1f} ({(d - hw) * 100:+.1f} to "
                         f"{(d + hw) * 100:+.1f})")
        lines.append(f"{tname}: " + ", ".join(parts))
    ax.text(0, -0.17, "points against Midtrain 2 on the same problems (95%):\n" + "\n".join(lines),
            transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    ax.set_title("(a) Benchmarks", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    # (b) how the outputs end
    ax = fig.add_subplot(gs[0, 1])
    frame(ax, "x")
    seg = (("correct", BLUE), ("wrong, finished", AXIS), (f"cut at {CAP:,} tokens (wrong)", INK2))
    yt = []
    for t, (task, tname) in enumerate(TASKS):
        top = (len(TASKS) - 1 - t) * 4.4 + 2
        ax.text(-1, top + 0.75, tname, fontsize=9.5, fontweight="bold", ha="left")
        for m, (name, tag, _) in enumerate(STEPS):
            r = recs[(tag, task)]
            lens = [len(x) for x in tok([x["output"] for x in r], add_special_tokens=False)["input_ids"]]
            cut = [n >= CAP - 6 for n in lens]                 # re-tokenizing the decoded text can shift a few tokens
            c = sum(x["correct"] for x in r)
            k = sum(not x["correct"] and q for x, q in zip(r, cut))
            vals, left, y = (c, len(r) - c - k, k), 0.0, top - m
            yt.append((y, name))
            for (label, color), v in zip(seg, vals):
                pct = v / len(r) * 100
                ax.barh(y, max(pct - 0.4, 0), left=left + 0.2, height=0.72, color=color,
                        label=label if t == 0 and m == 0 else None)
                if pct > 7:
                    ax.text(left + pct / 2, y, f"{pct:.0f}%", ha="center", va="center", fontsize=8.5,
                            color=INK if color == AXIS else "white")
                left += pct
            ax.text(101, y, f"{sum(lens) / len(lens):,.0f} tok", va="center", fontsize=8, color=INK2)
    ax.set_yticks([y for y, _ in yt], [n for _, n in yt], fontsize=8.5)
    ax.set_ylim(-0.6, 7.5)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of the problems (%) · right: mean output length")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncols=3, frameon=False, fontsize=8.5)
    ax.set_title("(b) How the outputs end", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    # (c) fit on the two dev sets
    ax = fig.add_subplot(gs[1, 0])
    frame(ax, "x")
    fit: dict[tuple[str, str], dict] = {}
    for p in fits:
        if not os.path.getsize(p):                          # a fit check still running
            continue
        for model, v in json.load(open(p)).items():
            which = "student" if "stage2" in v.get("dev", "") else "teacher"
            fit[(which, os.path.basename(model.rstrip("/").removesuffix("/hf")))] = v
    rows = [("fkl", "forward KL"), ("rkl", "reverse KL"), ("H(Q)", "student entropy")]
    yt = []
    for t, (which, title) in enumerate((("teacher", "Teacher's solutions (dev)"),
                                        ("student", "Midtrain 2's samples (dev)"))):
        top = (1 - t) * 4.4 + 2
        ax.text(0, top + 0.75, title, fontsize=9.5, fontweight="bold", ha="left")
        for i, (key, label) in enumerate(rows):
            y = top - i
            yt.append((y, label))
            have = [(fit[(which, tag)][key], color) for _, tag, color in STEPS if (which, tag) in fit]
            ax.plot([min(v for v, _ in have), max(v for v, _ in have)], [y, y], color=GRID, linewidth=2, zorder=1)
            for v, color in have:
                ax.plot([v], [y], "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
            ax.text(0.86, y, " · ".join(f"{v:.3f}" for v, _ in have), va="center", fontsize=8.5)
            if key == "H(Q)" and have:
                ref = next(fit[(which, tag)]["H(P1)"] for _, tag, _ in STEPS if (which, tag) in fit)
                ax.plot([ref], [y], "|", color=INK, markersize=12, markeredgewidth=1.6, zorder=2)
                ax.annotate(f"teacher {ref:.3f}", (ref, y), xytext=(0, -9), textcoords="offset points", ha="center",
                            va="top", fontsize=7.5, color=INK2)
    ax.set_yticks([y for y, _ in yt], [n for _, n in yt], fontsize=8.5)
    ax.set_ylim(-1.0, 7.5)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("nats per token, 1,000 rows of each set (fp32, kd_fit_check.py)")
    for name, _, color in STEPS:
        ax.plot([], [], "o", color=color, markersize=7, label=name)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.12), ncols=3, frameon=False, fontsize=8.5)
    agree = []
    for which, wname in (("teacher", "teacher's text"), ("student", "the samples")):
        vals = [f"{fit[(which, tag)]['argmax agree']:.1%}" for _, tag, _ in STEPS if (which, tag) in fit]
        agree.append(f"{wname} {' · '.join(vals)}")
    ax.text(0, -0.25, "student's top token = teacher's: " + "; ".join(agree), transform=ax.transAxes, fontsize=8,
            color=INK2, va="top")
    ax.set_title("(c) Fit to the teacher on its text and on the student's", loc="left", fontsize=10.5,
                 fontweight="bold", pad=8)

    # (d) the teacher's "Wait"
    ax = fig.add_subplot(gs[1, 1])
    frame(ax, "x")
    rates = wait_rates(tok)
    y, yt = 0.0, []
    model_color = {f"{n}, greedy outputs": c for n, _, c in STEPS}
    for label, text, expect in reversed(rates):
        if expect is None:
            ax.barh(y, text, height=0.7, color=model_color[label])
            ax.text(text + 0.15, y, f"{text:.2f}", va="center", fontsize=8.5)
            yt.append((y, label))
            y += 1
        else:
            ax.barh(y + 0.19, text, height=0.36, color=INK2, label="in the text" if not yt or yt[-1][0] < 3 else None)
            ax.barh(y - 0.19, expect, height=0.36, color=BLUE,
                    label="the teacher's expected count" if not yt or yt[-1][0] < 3 else None)
            ax.text(text + 0.15, y + 0.19, f"{text:.2f}", va="center", fontsize=8)
            ax.text(expect + 0.15, y - 0.19, f"{expect:.2f}", va="center", fontsize=8)
            yt.append((y, label))
            y += 1.2
    ax.set_yticks([v for v, _ in yt], [n for _, n in yt], fontsize=8.5)
    ax.set_xlim(0, max(max(r[1], r[2] or 0) for r in rates) * 1.18)
    ax.set_xlabel("“Wait” per 1,000 tokens (greedy outputs: GSM8K and MATH-500)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], loc="upper center", bbox_to_anchor=(0.42, -0.12), ncols=2, frameon=False,
              fontsize=8.5)
    ax.set_title("(d) The teacher's “Wait” on the student's text", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    fig.text(0.02, 0.955, "Step 2 against step 1: reverse KL on the student's samples, forward KL on the teacher's",
             fontsize=13.5, fontweight="bold")
    fig.text(0.02, 0.928, "both from Midtrain 2 with the same recipe (C targets, lr 4e-5, 1,433 steps of 63 rows); "
             "the teacher is Qwen3.5-4B at temperature 1", fontsize=9.5, color=INK2)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("run")
    c.add_argument("--out", required=True)
    o = sub.add_parser("overview")
    o.add_argument("--fit", default="")
    o.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--fit", nargs="*", default=sorted(glob.glob("results/kd_*/fit_check*.json")))
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "curves":
        curves(args.run, args.out)
    elif args.cmd == "compare":
        compare(args.fit, args.out)
    else:
        overview(args.fit, args.out)


if __name__ == "__main__":
    main()
