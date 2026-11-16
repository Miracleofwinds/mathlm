"""Stream, (optionally decontaminate), tokenize and shard pretraining / midtraining corpora.

Output layout (one directory per source, uint32 token ids, EOS-separated documents):
    data/pretrain/<source>/val.bin
    data/pretrain/<source>/train_00000.bin, train_00001.bin, ...
    data/pretrain/<source>/meta.json

Examples
    # 100M dev run: 1.5B tokens of FineWeb-Edu + 0.5B tokens of FineMath-4+
    python -m mathlm.data.prepare_pretrain --out data/pretrain --tokenizer tokenizer/qwen38-math96k \
        --source fineweb_edu=1.5e9 --source finemath=0.5e9 --decontam

    # your own synthetic midtrain corpus, one {"text": ...} per line
    python -m mathlm.data.prepare_pretrain --out data/pretrain --tokenizer tokenizer/qwen38-math96k \
        --jsonl math_synthetic=data/raw/math_synthetic.jsonl --decontam

Data that is already tokenized with the full Qwen3.8 tokenizer (the admitted release) does not
need this script: repack_shards.py converts its ids to the student vocab without re-tokenizing.

Throughput (M4 Pro, Qwen3 tokenizer, offline): 0.73M tokens/s per worker, 0.58M with --decontam,
3.7M with the default 11 workers + --decontam, so 2B tokens is about 9 minutes plus download time.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Iterable, Iterator

import numpy as np

SOURCES: dict[str, dict] = {
    "fineweb_edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", text="text"),
    "finemath": dict(path="HuggingFaceTB/finemath", name="finemath-4plus", split="train", text="text"),
    "finemath3": dict(path="HuggingFaceTB/finemath", name="finemath-3plus", split="train", text="text"),
    "infiwebmath": dict(path="HuggingFaceTB/finemath", name="infiwebmath-4plus", split="train", text="text"),
    "openwebmath": dict(path="open-web-math/open-web-math", name=None, split="train", text="text"),
}

DTYPE = np.uint32   # vocab > 65,535


# --------------------------------------------------------------------------- text streams
def stream_hf(spec: dict) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(spec["path"], name=spec["name"], split=spec["split"], streaming=True)
    field = spec["text"]
    for row in ds:
        t = row.get(field)
        if t:
            yield t


def stream_jsonl(path: str, field: str = "text") -> Iterator[str]:
    with open(path) as f:
        for line in f:
            if line.strip():
                t = json.loads(line).get(field)
                if t:
                    yield t


def batched(it: Iterable, size: int) -> Iterator[list]:
    buf: list = []
    for x in it:
        buf.append(x)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


# --------------------------------------------------------------------------- workers
_TOK = None
_DECON = None
_EOS = None


def _init_worker(tokenizer_name: str, decontam: bool, ngram: int):
    global _TOK, _DECON, _EOS
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tokenizer_name)
    _EOS = _TOK.convert_tokens_to_ids("<|endoftext|>")
    if decontam:
        from .decontam import Decontaminator

        _DECON = Decontaminator(n=ngram)


def _tokenize_batch(texts: list[str]) -> tuple[np.ndarray, int, int]:
    dropped = 0
    if _DECON is not None:
        kept = [t for t in texts if not _DECON.is_contaminated(t)]
        dropped = len(texts) - len(kept)
        texts = kept
    if not texts:
        return np.zeros(0, dtype=DTYPE), 0, dropped
    ids = _TOK(texts, add_special_tokens=False)["input_ids"]
    parts = [np.asarray(x + [_EOS], dtype=DTYPE) for x in ids]
    return np.concatenate(parts), len(texts), dropped


# --------------------------------------------------------------------------- shard writer
class ShardWriter:
    def __init__(self, out_dir: str, shard_tokens: int, val_tokens: int):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.shard_tokens, self.val_tokens = out_dir, shard_tokens, val_tokens
        self.buf: list[np.ndarray] = []
        self.buf_len = 0
        self.total = 0
        self.shards: list[dict] = []
        self.val_written = False

    def add(self, arr: np.ndarray):
        if arr.size == 0:
            return
        self.buf.append(arr)
        self.buf_len += arr.size
        self.total += arr.size
        target = self.val_tokens if not self.val_written else self.shard_tokens
        while self.buf_len >= target:
            self._flush(target)
            target = self.shard_tokens

    def _flush(self, n: int):
        data = np.concatenate(self.buf)
        chunk, rest = data[:n], data[n:]
        self.buf, self.buf_len = ([rest] if rest.size else []), int(rest.size)
        if not self.val_written:
            name = "val.bin"
            self.val_written = True
        else:
            name = f"train_{len(self.shards):05d}.bin"
            self.shards.append({"file": name, "tokens": int(chunk.size)})
        chunk.tofile(os.path.join(self.out_dir, name))

    def close(self, meta: dict):
        if self.buf_len > 0:
            self._flush(self.buf_len)
        meta = dict(meta, dtype="uint32", tokens=int(self.total), val_tokens=self.val_tokens, shards=self.shards)
        with open(os.path.join(self.out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)


# --------------------------------------------------------------------------- main
def process_source(name: str, texts: Iterable[str], target_tokens: int, args):
    """Tokenize `texts` with a worker pool until `target_tokens` have been written.

    The main thread is the only consumer of the (network-backed) text stream: it hands the
    pool one group of batches at a time via map_async and fetches the next group while the
    workers run. Letting Pool.imap iterate the stream from its own thread would prefetch the
    whole corpus and makes an early stop hang on the half-finished HTTP request.
    """
    from tqdm import tqdm

    out_dir = os.path.join(args.out, name)
    writer = ShardWriter(out_dir, int(args.shard_tokens), int(args.val_tokens))
    docs = dropped = 0
    t0 = time.time()
    group_size = 2 * args.workers

    def drain(result, bar):
        nonlocal docs, dropped
        for arr, n_docs, n_drop in result.get():
            writer.add(arr)
            docs += n_docs
            dropped += n_drop
            bar.update(int(arr.size))

    stream = iter(texts)
    groups = batched(batched(stream, args.batch_docs), group_size)
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(args.tokenizer, args.decontam, args.ngram)) as pool, \
            tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=name) as bar:
        pending = None
        for group in groups:
            if pending is not None:
                drain(pending, bar)
                pending = None
                if writer.total >= target_tokens:
                    break
            pending = pool.map_async(_tokenize_batch, group)
        if pending is not None and writer.total < target_tokens:
            drain(pending, bar)
        pool.close()
        pool.join()
    for g in (groups, stream):          # close the half-read network stream now, not at interpreter exit
        if hasattr(g, "close"):
            try:
                g.close()
            except Exception:
                pass
    writer.close(dict(source=name, tokenizer=args.tokenizer, docs=docs, dropped_contaminated=dropped,
                      decontam=args.decontam, ngram=args.ngram))
    rate = writer.total / max(1e-9, time.time() - t0)
    print(f"[{name}] {writer.total/1e6:.1f}M tokens, {docs} docs, {dropped} dropped as contaminated, "
          f"{rate/1e6:.2f}M tok/s -> {out_dir}")


def parse_kv(s: str) -> tuple[str, str]:
    k, _, v = s.partition("=")
    if not v:
        raise argparse.ArgumentTypeError(f"expected name=value, got {s!r}")
    return k, v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--tokenizer", default="tokenizer/qwen38-math96k",
                    help="the student tokenizer: a trimmed Qwen3.8 vocab (build_vocab.py) that OPD maps onto the teachers'")
    ap.add_argument("--source", action="append", default=[], type=parse_kv,
                    help=f"name=tokens, name in {sorted(SOURCES)}; e.g. fineweb_edu=1.5e9")
    ap.add_argument("--jsonl", action="append", default=[], type=parse_kv,
                    help="name=path[:tokens] for a local jsonl with a 'text' field")
    ap.add_argument("--shard-tokens", type=float, default=50e6)
    ap.add_argument("--val-tokens", type=float, default=5e6)
    ap.add_argument("--batch-docs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--decontam", action="store_true", help="drop docs sharing a 13-gram with GSM8K/MATH-500 test")
    ap.add_argument("--ngram", type=int, default=13)
    args = ap.parse_args()

    if not args.source and not args.jsonl:
        ap.error("give at least one --source or --jsonl")
    for name, tokens in args.source:
        if name not in SOURCES:
            ap.error(f"unknown source {name!r}; known: {sorted(SOURCES)}")
        process_source(name, stream_hf(SOURCES[name]), int(float(tokens)), args)
    for name, spec in args.jsonl:
        path, _, tokens = spec.partition(":")
        target = int(float(tokens)) if tokens else 10**12
        process_source(name, stream_jsonl(path), target, args)


if __name__ == "__main__":
    try:
        main()
    finally:
        # A streaming parquet read abandoned mid-file leaves an Arrow I/O thread stuck, and Arrow's
        # static thread-pool destructor then waits on it forever at interpreter exit (observed on
        # macOS). All shards and meta.json are already written and closed, so skip the destructors.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
