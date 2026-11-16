"""Copy a pool of uint32 shards without the documents that match a pattern. The val split is copied unchanged.

    python -m mathlm.data.filter_pool data/pretrain_full/textbook data/pretrain_full/textbook_clean

Written for the main student's midtrain (2026-11-08). In the textbook pool, 2.6% of documents carry a JSON escape left in
their text: a literal backslash-n where a line break belongs. Upsampling the pool would teach that, so the midtrain reads a
copy without them. The default pattern finds an escaped paragraph break, or an escaped line break followed by a capital, a
digit, a space, a backslash, $ or (. No LaTeX command that starts with \\n (\\nabla, \\neq, \\nu, ...) continues with one
of those. Documents end with <|endoftext|>, as repack_shards.py writes them. Run from the repo root, since meta.json names
the tokenizer by a relative path.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil

import numpy as np

ESCAPED_NEWLINE = r"\\n\\n|\\n(?=[A-Z0-9 \\$(])"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="a pool directory with meta.json, train_*.bin and val.bin")
    ap.add_argument("dst", help="the new pool directory, which must not exist yet")
    ap.add_argument("--pattern", default=ESCAPED_NEWLINE, help="drop the documents whose decoded text matches this regex")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    with open(os.path.join(args.src, "meta.json")) as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(meta["tokenizer"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    pattern = re.compile(args.pattern)
    os.makedirs(args.dst)
    shards, kept_docs, dropped_docs, dropped_tokens = [], 0, 0, 0
    for shard in meta["shards"]:
        tokens = np.fromfile(os.path.join(args.src, shard["file"]), dtype=np.uint32)
        ends = np.flatnonzero(tokens == eos)
        assert ends.size and ends[-1] == tokens.size - 1, f"{shard['file']} does not end on <|endoftext|>"
        keep, start = [], 0
        for end in ends:
            doc = tokens[start:end + 1]
            if pattern.search(tok.decode(doc[:-1].tolist())):
                dropped_docs += 1
                dropped_tokens += doc.size
            else:
                keep.append(doc)
                kept_docs += 1
            start = end + 1
        out = np.concatenate(keep) if keep else np.empty(0, dtype=np.uint32)
        out.tofile(os.path.join(args.dst, shard["file"]))
        shards.append({**shard, "tokens": int(out.size)})
    shutil.copyfile(os.path.join(args.src, "val.bin"), os.path.join(args.dst, "val.bin"))
    kept_tokens = sum(s["tokens"] for s in shards)
    meta.update(tokens=kept_tokens, docs=kept_docs, shards=shards,
                filtered={"from": os.path.normpath(args.src), "pattern": args.pattern, "dropped_docs": dropped_docs,
                          "dropped_tokens": int(dropped_tokens), "val": "copied unchanged"})
    with open(os.path.join(args.dst, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{args.dst}: kept {kept_docs:,} documents and {kept_tokens:,} tokens; dropped {dropped_docs:,} documents "
          f"and {dropped_tokens:,} tokens")


if __name__ == "__main__":
    main()
