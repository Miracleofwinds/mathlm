"""build_continuations: the tiers, and --sources / --skip of the second round (which rows, in which order).

    python -m tests.test_continuations        a second, with made-up shards (or pytest)
"""
import gzip
import json
import os
import sys
import tempfile

from mathlm.data import build_continuations


def sample(pid, k, source, finish="length", correct=False):
    return {"id": pid, "sample": k, "problem": f"Problem {pid}", "answer": "1", "source": source,
            "solution": f"start of {pid}/{k}", "pred": None, "correct": correct, "new_tokens": 1024, "finish": finish}


def write_shard(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def corpus(d):
    """One graded shard of the 1,024-token corpus: unsolved problems of three sources, a solved one and one with no cut."""
    rows = []
    for pid, source in (("m1", "omi2/augmented_math"), ("c1", "numina/cn_k12"), ("t1", "math/train"),
                        ("c2", "numina/cn_k12"), ("t2", "metamath/MATH_SV"), ("m2", "omi2/augmented_math")):
        rows += [sample(pid, 0, source), sample(pid, 1, source)]
    rows += [sample("s", 0, "numina/cn_k12", finish="stop", correct=True), sample("s", 1, "numina/cn_k12")]   # tier 3
    rows += [sample("w", 0, "numina/cn_k12", finish="stop")]                                                  # no cut sample
    write_shard(os.path.join(d, "shard_00000.jsonl.gz"), rows)
    write_shard(os.path.join(d, "shard_00001.raw.jsonl.gz"), [sample("raw", 0, "numina/cn_k12")])         # not graded yet


def run(argv):
    old = sys.argv
    sys.argv = ["build_continuations", *argv, "--workers", "1"]
    try:
        build_continuations.main()
    finally:
        sys.argv = old


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_tier1_in_shard_order():
    with tempfile.TemporaryDirectory() as d:
        corpus(d)
        out = os.path.join(d, "cont.jsonl")
        run(["--shards", d, "--out", out])
        rows = read(out)
        assert [(r["id"], r["sample"]) for r in rows] == [("m1", 0), ("c1", 0), ("t1", 0), ("c2", 0), ("t2", 0), ("m2", 0)]
        assert all(r["tier"] == 1 and r["prefix"] == f"start of {r['id']}/0" and r["prefix_tokens"] == 1024 for r in rows)
        run(["--shards", d, "--out", out, "--tiers", "3,2"])
        assert [(r["id"], r["sample"], r["tier"]) for r in read(out)][:2] == [("s", 1, 3), ("m1", 1, 2)]


def test_sources_in_order_and_skip():
    with tempfile.TemporaryDirectory() as d:
        corpus(d)
        done = os.path.join(d, "done")
        os.makedirs(done)
        write_shard(os.path.join(done, "shard_00000.jsonl.gz"), [sample("c1", 0, "numina/cn_k12", finish="loop")])
        out = os.path.join(d, "good.jsonl")
        run(["--shards", d, "--out", out, "--skip", done, "--sources", "math/train", "metamath/MATH_", "numina/cn_k12"])
        assert [r["id"] for r in read(out)] == ["t1", "t2", "c2"]        # the prefixes' order; c1 was written on already
        assert not [p for p in os.listdir(d) if p.endswith(".tmp")]
        run(["--shards", d, "--out", out, "--skip", done, "--sources", "math/train", "metamath/MATH_", "numina/cn_k12",
             "--from-start"])
        rows = read(out)
        assert [r["id"] for r in rows] == ["t1", "t2", "c2"]
        assert all(sorted(r) == ["answer", "id", "problem", "source"] for r in rows)   # nothing of the cut sample
        try:
            run(["--shards", d, "--out", out, "--skip", os.path.join(d, "missing")])
        except SystemExit as e:
            assert "no graded shards" in str(e)
        else:
            raise AssertionError("--skip of a directory without shards did not stop")


if __name__ == "__main__":
    test_tier1_in_shard_order()
    test_sources_in_order_and_skip()
    print("ok")
