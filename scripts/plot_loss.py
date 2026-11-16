#!/usr/bin/env python3
"""Validation loss of consecutive training stages, one panel per stage, from each run's log.jsonl.

    python scripts/plot_loss.py out/pretrain_545m=Pretrain out/midtrain_545m=Midtrain out/midtrain2_545m='Midtrain 2' \\
        --same textbook=textbook_clean --out docs/loss_curves.png

--same OLD=NEW is for one validation set logged under two names: filter_pool.py copies val.bin unchanged, so the
pretrain's val/textbook and the midtrains' val/textbook_clean are the same tokens.

Every panel has its own token axis, since the stages differ in length by a factor of 40, and all share the loss axis, so
a validation set can be followed from stage to stage. Each stage is taken to start from the weights the one before
ended with, so its lines start at that stage's last validation, for the sets both have. Each set keeps one color. The
gray line is the training loss, smoothed; it is the loss on that stage's own mixture, so it does not compare between
panels. The strip below is the learning rate. The numbers at the right end of each line are the stage's last validation.

log.jsonl is append-only: a run that resumed from a checkpoint, or that was started again in the same directory, logs
steps a second time. Rows from before such a restart are dropped from the restart's first step on. The table printed at
the end has every stage's start, last and lowest validation.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# One color per validation set, the same in every panel. The order is fixed: neighbours stay apart for colorblind readers.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
KNOWN = ["fineweb_edu", "finemath", "textbook_clean", "corpus_4b", "textbook"]


def read_log(path: str) -> list[dict]:
    """The rows of a log.jsonl, without the ones a later restart ran again."""
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if rows and r["step"] < rows[-1]["step"]:
                rows = [x for x in rows if x["step"] < r["step"]]
            rows.append(r)
    return rows


def load_stage(spec: str, same: dict[str, str]) -> dict:
    path, _, label = spec.partition("=")
    rows = read_log(os.path.join(path, "log.jsonl"))
    train = [r for r in rows if "train/loss" in r]
    if not train:
        raise SystemExit(f"{path}/log.jsonl has no training rows")
    per_step = float(np.median([r["tokens"] / (r["step"] + 1) for r in train]))
    val: dict[str, tuple[list[float], list[float]]] = {}
    for r in rows:
        for k, v in r.items():
            if k.startswith("val/") and k != "val/mean":
                xs, ys = val.setdefault(same.get(k[4:], k[4:]), ([], []))
                xs.append((r["step"] + 1) * per_step)
                ys.append(v)
    return {"label": label or os.path.basename(os.path.normpath(path)), "tokens": train[-1]["tokens"],
            "x": np.array([r["tokens"] for r in train], dtype=float), "loss": np.array([r["train/loss"] for r in train]),
            "lr": np.array([r["lr"] for r in train]), "val": {k: (np.array(x), np.array(y)) for k, (x, y) in val.items()}}


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Centered running mean; the window shrinks at both ends."""
    window = max(1, min(window, len(y) // 10))
    kernel = np.ones(window)
    return np.convolve(y, kernel, "same") / np.convolve(np.ones_like(y), kernel, "same")


def spread(ys: list[float], gap: float) -> list[float]:
    """Label heights at least `gap` apart, moved as little as possible and kept in order."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)[order]
    for _ in range(50):
        moved = False
        for i in range(len(out) - 1):
            d = out[i + 1] - out[i]
            if d < gap - 1e-9:
                out[i] -= (gap - d) / 2
                out[i + 1] += (gap - d) / 2
                moved = True
        if not moved:
            break
    res = np.empty_like(out)
    res[order] = out
    return res.tolist()


def tokens_fmt(span: float) -> FuncFormatter:
    unit, suffix = (1e9, "B") if span >= 1e9 else (1e6, "M")
    return FuncFormatter(lambda v, _: f"{v / unit:g}{suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories in training order, each DIR or DIR=LABEL")
    ap.add_argument("--out", default="docs/loss_curves.png")
    ap.add_argument("--ymax", type=float, default=0, help="top of the loss axis; default: the highest validation after the "
                    "first 5%% of the first stage, so the first steep fall is cut off")
    ap.add_argument("--smooth", type=int, default=50, help="rows of training loss in the running mean")
    ap.add_argument("--same", action="append", default=[], metavar="OLD=NEW", help="OLD is the validation set NEW under another name")
    ap.add_argument("--title", default="Validation loss from pretraining through the midtraining stages")
    args = ap.parse_args()

    same = dict(pair.split("=", 1) for pair in args.same)
    stages = [load_stage(s, same) for s in args.runs]
    found = {k for s in stages for k in s["val"]}
    order = KNOWN + sorted(found - set(KNOWN))               # a set keeps its slot whichever stages are plotted
    if len(order) > len(SLOTS):
        raise SystemExit(f"{len(order)} validation sets, but only {len(SLOTS)} colors that stay apart; plot fewer stages")
    names = [k for k in order if k in found]
    color = {k: SLOTS[order.index(k)] for k in names}
    for before, s in zip(stages, stages[1:]):                # a stage starts where the one before ended
        for k, (x, y) in s["val"].items():
            if k in before["val"]:
                s["val"][k] = (np.concatenate([[0.0], x]), np.concatenate([before["val"][k][1][-1:], y]))

    late = [y[x >= (0.05 * s["tokens"] if i == 0 else 0)] for i, s in enumerate(stages) for x, y in s["val"].values()]
    late = np.concatenate([v for v in late if len(v)])
    lo, hi = float(late.min()), args.ymax or float(late.max())
    lo, hi = lo - 0.06 * (hi - lo), hi + 0.04 * (hi - lo)

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED, "axes.linewidth": 0.8})
    widths = [max(0.9, (s["tokens"] / 1e9) ** 0.4) for s in stages]
    fig = plt.figure(figsize=(11.5, 5.6), facecolor=SURFACE)
    grid = fig.add_gridspec(2, len(stages), width_ratios=widths, height_ratios=[4.2, 1], wspace=0.06, hspace=0.12,
                            left=0.055, right=0.85, top=0.80, bottom=0.10)
    px = (hi - lo) / (fig.get_figheight() * fig.dpi * 0.70 * 4.2 / 5.2)      # loss per pixel of the upper panels, roughly
    first_ax = first_lr = None
    for i, s in enumerate(stages):
        ax = fig.add_subplot(grid[0, i], sharey=first_ax)
        lr = fig.add_subplot(grid[1, i], sharex=ax, sharey=first_lr)
        first_ax, first_lr = first_ax or ax, first_lr or lr
        last = i == len(stages) - 1
        pad = 0.0 if last else 0.30 / widths[i]                              # room for the end values inside the panel
        for a in (ax, lr):
            a.set_facecolor(SURFACE)
            a.spines[["top", "right"]].set_visible(False)
            a.spines["left"].set_visible(i == 0)
            a.tick_params(length=0, labelleft=i == 0)
            a.grid(axis="y", color=GRID, linewidth=0.8)
            a.set_axisbelow(True)
            a.set_xlim(0, s["tokens"] * (1 + pad))
        ax.tick_params(labelbottom=False)
        ax.plot(s["x"], smooth(s["loss"], args.smooth), color=MUTED, linewidth=1.0, alpha=0.75, solid_capstyle="round")
        ends = []
        for k in names:
            if k not in s["val"]:
                continue
            x, y = s["val"][k]
            ax.plot(x, y, color=color[k], linewidth=2.0, solid_capstyle="round", solid_joinstyle="round")
            ax.plot(x[-1], y[-1], "o", color=color[k], markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.6,
                    clip_on=False, zorder=5)
            ends.append((k, float(x[-1]), float(y[-1])))
        heights = spread([y for _, _, y in ends], gap=13 * px)
        span = s["tokens"] * (1 + pad)
        for (k, x, y), h in zip(ends, heights):
            tx = x + 0.035 * span / (widths[i] / max(widths))
            if abs(h - y) > 2 * px:
                ax.plot([x, tx], [y, h], color=AXIS, linewidth=0.8, clip_on=False, zorder=4)
            ax.text(tx + 0.008 * span, h, f"{y:.3f}" + (f"  {k}" if last else ""), va="center", ha="left", fontsize=8.5,
                    color=INK, clip_on=False)
        ax.set_title(f"{s['label']}", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=18)
        ax.text(0, 1.025, f"{s['tokens'] / 1e9:.2f}B tokens", transform=ax.transAxes, fontsize=8.5, color=INK2)
        lr.plot(s["x"], s["lr"], color=INK2, linewidth=1.4, solid_capstyle="round")
        lr.set_yscale("log")
        lr.xaxis.set_major_locator(MaxNLocator(nbins=max(2, round(2.2 * widths[i])), steps=[1, 2, 2.5, 5, 10]))
        lr.xaxis.set_major_formatter(tokens_fmt(s["tokens"]))
        if i == 0:
            ax.set_ylabel("loss (nats per token)")
            lr.set_ylabel("learning rate")
    first_ax.set_ylim(lo, hi)
    first_lr.set_ylim(min(s["lr"][-1] for s in stages) / 1.6, max(s["lr"].max() for s in stages) * 1.6)   # cuts the warmup's first steps
    fig.text(0.055, 0.045, "tokens trained in the stage", fontsize=9, color=INK2)

    fig.text(0.055, 0.945, args.title, fontsize=13, fontweight="bold", color=INK)
    keys = [plt.Line2D([], [], color=color[k], linewidth=2.2, solid_capstyle="round", label=k) for k in names]
    keys.append(plt.Line2D([], [], color=MUTED, linewidth=1.0, label="training loss of the stage's mixture, smoothed"))
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.048, 0.925), ncols=len(keys), frameon=False, fontsize=9,
               labelcolor=INK2, handlelength=1.6, columnspacing=1.6, handletextpad=0.6)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    print(f"wrote {args.out}\n")

    print("validation loss: where the stage starts (the stage before's last, or its own first evaluation), its last and lowest")
    print(f"{'stage':14s} {'tokens':>8s} {'set':16s} {'start':>7s} {'last':>7s} {'lowest':>7s} {'change':>7s}")
    for s in stages:
        for k in names:
            if k in s["val"]:
                y = s["val"][k][1]
                print(f"{s['label'][:14]:14s} {s['tokens'] / 1e9:7.2f}B {k:16s} {y[0]:7.3f} {y[-1]:7.3f} {y.min():7.3f} {y[-1] - y[0]:+7.3f}")


if __name__ == "__main__":
    main()
