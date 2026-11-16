"""Build the problem pool for large-scale teacher generation: problems with a final answer, deduplicated, decontaminated
against GSM8K test and MATH-500, and split into disjoint parts.

    python -m mathlm.data.build_prompt_pool --out data/pool
    -> data/pool/{dev,stage2,stage1,corpus}.jsonl   rows {id, problem, answer, source}
       data/pool/meta.json                          counts per source and split, and what was dropped
    python -m mathlm.data.build_prompt_pool --out /tmp/pool --sources gsm8k math --stage1 2000 --stage2 1000 --dev 200   # offline test

Sources, in order of trust (a problem found in several keeps the first source's answer):
    gsm8k, math   the GSM8K and MATH training splits
    metamath      meta-math/MetaMathQA: rephrased and backward (FOBAR, SV) versions of GSM8K and MATH train problems
    numina        project-numina/NuminaMath-1.5: word problems with a checkable answer (no proofs, no multiple choice),
                  from the sources in NUMINA_SOURCES (not the olympiad-level ones)
    omi2          nvidia/OpenMathInstruct-2: about 600k unique problems, mostly new ones written from GSM8K and MATH train;
                  their answers are Llama-3.1-405B majority votes, so some are wrong

Only the needed columns of the hub's parquet files are read (OpenMathInstruct-2's 7.6 GB is mostly solutions). Problems are
deduplicated on normalized text across sources. Splits are drawn by group, so all rephrasings of one original problem
(MetaMathQA) land in the same split and a held-out problem has no rephrasing elsewhere. --dev, --stage2 and --stage1 give
the sizes in problems (stage1: the offline loss study; stage2: held-out problems for OPD against continued offline
distillation); the rest is the corpus for large-scale generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from .decontam import Decontaminator, normalize
from .problem_sets import load_problems, write_jsonl

SOURCES = ("gsm8k", "math", "metamath", "numina", "omi2")
# NuminaMath-1.5 sources near GSM8K and MATH in difficulty. Left out: olympiads (197k), olympiads_ref, aops_forum, cn_contest,
# inequalities and number_theory, which are olympiad-level, beyond a 0.5B student and often beyond the 4B teacher.
NUMINA_SOURCES = ("cn_k12", "orca_math", "synthetic_math", "amc_aime", "metamath")
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
_WORD = re.compile(r"[A-Za-z]{5,}")


def _read_columns(repo: str, name: str, columns: list[str]) -> dict:
    """Read `columns` of one parquet file of the hub's parquet conversion. The hub's API rate-limits unauthenticated calls
    (HTTP 429), so the file's CDN address is looked up once and the column chunks are then read from the CDN by range."""
    import fsspec
    import pyarrow.parquet as pq
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    for attempt in range(4):
        try:
            url = get_hf_file_metadata(hf_hub_url(repo, name, repo_type="dataset", revision="refs/convert/parquet")).location
            with fsspec.filesystem("http").open(url, "rb", block_size=16 << 20) as f:
                return pq.read_table(f, columns=columns).to_pydict()
        except Exception as e:                      # a rate limit or a dropped connection: wait and try again
            if attempt == 3:
                raise
            print(f"  {repo} {name}: {type(e).__name__}, retrying in 60 s", flush=True)
            time.sleep(60)


def _read_parquet(repo: str, columns: list[str], limit: int = 0):
    """Rows of a hub dataset's parquet conversion (train split), reading only `columns`, up to 4 files at a time (the
    reads wait on the network, not the CPU) and yielding them in file order."""
    from huggingface_hub import HfFileSystem

    paths = sorted(HfFileSystem().glob(f"datasets/{repo}@~parquet/default/train/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files found for {repo}")
    names = [p.split("@~parquet/", 1)[1] for p in paths]        # default/train/0000.parquet
    n = 0
    with ThreadPoolExecutor(4) as ex:
        window = deque(ex.submit(_read_columns, repo, name, columns) for name in names[:4])
        for i, name in enumerate(names):
            cols = window.popleft().result()
            if i + 4 < len(names):
                window.append(ex.submit(_read_columns, repo, names[i + 4], columns))
            for j in range(len(cols[columns[0]])):
                yield {c: cols[c][j] for c in columns}
                n += 1
                if limit and n >= limit:
                    for fut in window:
                        fut.cancel()
                    return
            print(f"  {repo}: {name.rsplit('/', 1)[-1]} read, {n:,} rows so far", flush=True)


def load_source(name: str, limit: int = 0):
    """Rows {problem, answer, source} and, for rephrasings, group_text (the original problem)."""
    if name in ("gsm8k", "math"):
        for r in load_problems(name, "train", limit or None):
            yield {"problem": r["problem"], "answer": r["answer"], "source": f"{name}/train"}
    elif name == "metamath":
        for r in _read_parquet("meta-math/MetaMathQA", ["type", "query", "original_question", "response"], limit):
            head, sep, tail = r["response"].rpartition("The answer is:")
            if sep:
                yield {"problem": r["query"], "answer": tail, "source": f"metamath/{r['type']}",
                       "group_text": r["original_question"]}
    elif name == "numina":
        cols = ["problem", "answer", "question_type", "problem_is_valid", "solution_is_valid", "source"]
        for r in _read_parquet("project-numina/NuminaMath-1.5", cols, limit):
            if (r["question_type"] == "math-word-problem" and r["problem_is_valid"] == "Yes"
                    and r["solution_is_valid"] == "Yes" and r["source"] in NUMINA_SOURCES):
                a = str(r["answer"] or "")
                if _WORD.search(_LATEX_CMD.sub("", a)) or ";" in a or a.startswith("\\in"):
                    a = ""                          # extracted prose ("KisthemidpointofsideAB") or a form we cannot grade
                yield {"problem": r["problem"], "answer": a, "source": f"numina/{r['source']}"}
    elif name == "omi2":
        seen = set()
        for r in _read_parquet("nvidia/OpenMathInstruct-2", ["problem", "expected_answer", "problem_source"], limit):
            if r["problem"] not in seen:            # about 23 solutions per problem
                seen.add(r["problem"])
                yield {"problem": r["problem"], "answer": r["expected_answer"], "source": f"omi2/{r['problem_source']}"}
    else:
        raise ValueError(f"unknown source {name!r}")


def clean_answer(answer) -> str | None:
    """The answer as a short string to grade against, or None when it is missing, a proof, or visibly garbled."""
    if answer is None:
        return None
    a = str(answer).strip()
    if len(a) > 1 and a[0] == "$" and a[-1] == "$":
        a = a.strip("$").strip()
    a = a.rstrip(".").strip()
    if not a or len(a) > 60 or a.lower() in {"proof", "notfound", "none", "n/a"}:
        return None
    if a.count("{") != a.count("}") or a.startswith("=") or a.endswith("=") or "(," in a or ",)" in a or ",," in a:
        return None
    return a


def key(text: str) -> str:
    return hashlib.sha1(" ".join(normalize(text)).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pool")
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    ap.add_argument("--dev", type=int, default=5_000)
    ap.add_argument("--stage2", type=int, default=100_000)
    ap.add_argument("--stage1", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--limit-per-source", type=int, default=0, help="read at most this many rows of each source (tests)")
    args = ap.parse_args()

    dec = Decontaminator(args.ngram, ("gsm8k", "math500"))
    stats: dict[str, Counter] = defaultdict(Counter)
    problems: dict[str, dict] = {}                   # dedup key -> row, the first (most trusted) source wins
    for name in sorted(args.sources, key=SOURCES.index):
        print(f"reading {name}", flush=True)
        for r in load_source(name, args.limit_per_source):
            s = stats[r["source"]]
            s["read"] += 1
            answer = clean_answer(r["answer"])
            if answer is None:
                s["no usable answer"] += 1
                continue
            k = key(r["problem"])
            if k in problems:
                s["duplicate"] += 1
                continue
            if dec.is_contaminated(r["problem"]):
                s["contaminated"] += 1
                continue
            problems[k] = {"id": k, "problem": r["problem"].strip(), "answer": answer, "source": r["source"],
                           "group": key(r["group_text"]) if r.get("group_text") else k}
            s["kept"] += 1

    groups: dict[str, list[str]] = defaultdict(list)
    for k, r in problems.items():
        groups[r["group"]].append(k)
    order = sorted(groups)
    random.Random(args.seed).shuffle(order)
    targets = [("dev", args.dev), ("stage2", args.stage2), ("stage1", args.stage1)]
    if sum(n for _, n in targets) > len(problems):
        raise SystemExit(f"only {len(problems):,} problems, fewer than dev + stage2 + stage1")
    splits: dict[str, list[dict]] = {name: [] for name, _ in targets + [("corpus", 0)]}
    for g in order:
        name = next((n for n, size in targets if len(splits[n]) < size), "corpus")
        for k in groups[g]:
            r = dict(problems[k])
            del r["group"]
            splits[name].append(r)

    os.makedirs(args.out, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(os.path.join(args.out, f"{name}.jsonl"), rows)
    meta = {"args": vars(args), "sources": {src: dict(c) for src, c in sorted(stats.items())},
            "splits": {name: {"problems": len(rows), "by_source": dict(Counter(r["source"].split("/")[0] for r in rows))}
                       for name, rows in splits.items()}}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for src, c in sorted(stats.items()):
        print(f"  {src:28} " + ", ".join(f"{k} {v:,}" for k, v in c.items()))
    print(f"{len(problems):,} problems in {len(groups):,} groups -> " +
          ", ".join(f"{name} {len(rows):,}" for name, rows in splits.items()) + f" in {args.out}")


if __name__ == "__main__":
    main()
