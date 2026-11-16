"""Checks for the trimmed student vocab (tokenizer/qwen38-math96k) and repack_shards.

    python -m tests.test_vocab        (or pytest)

Needs the Qwen3.8 tokenizer in the HF cache (12 MB) and, for the repack test, the cached GSM8K /
MATH-500 test sets that the decontaminator reads. Missing files skip the test with a message.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from mathlm.vocab import VocabMap

VOCAB_DIR = "tokenizer/qwen38-math96k"
FULL_DIR = "tokenizer/qwen38-full"
TEXTS = [
    "The derivative of \\(x^2\\) is \\(2x\\), so the slope at x = 3 is **-6**... wait, **6**.",
    "Janet has 16 eggs. She eats 3 and sells the rest at $2 each: (16 - 3) * 2 = 26 dollars.",
    "def f(x):\n    return x ** 2  # square\n\n| n | f(n) |\n|---|------|\n| 2 | 4 |",
    "Let $G$ be a finite group and $H \\le G$. Then $|G| = [G:H]\\,|H|$ (Lagrange).",
    "混合文本：数学很有趣, नमस्ते, Привет, 🙂 and an emoji.",
]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def _tokenizers():
    from transformers import AutoTokenizer

    vmap = VocabMap(VOCAB_DIR)
    try:
        src = AutoTokenizer.from_pretrained(vmap.info["source"], revision=vmap.info["source_revision"],
                                            local_files_only=True)
    except Exception as e:  # not cached
        print(f"skip: source tokenizer not available offline ({e.__class__.__name__})")
        return None
    return src, AutoTokenizer.from_pretrained(VOCAB_DIR), vmap


def test_trimmed_tokenizer_matches_remap():
    loaded = _tokenizers()
    if loaded is None:
        return
    src, new, vmap = loaded
    assert len(new) == len(vmap) == vmap.info["size"]
    assert vmap.info["model_vocab_size"] >= len(vmap) and vmap.info["model_vocab_size"] % 128 == 0
    for t in SPECIALS:
        assert new.convert_tokens_to_ids(t) == vmap.old_to_new[src.convert_tokens_to_ids(t)], t
    # a class that rebuilds the pre-tokenizer (Qwen2Tokenizer) would split combining marks differently
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(hf_hub_download(vmap.info["source"], "tokenizer.json",
                                              revision=vmap.info["source_revision"], local_files_only=True))
    assert str(new.backend_tokenizer.pre_tokenizer) == str(raw.pre_tokenizer)
    for text in TEXTS:
        old = np.asarray(src(text, add_special_tokens=False)["input_ids"], dtype=np.uint32)
        remapped = vmap.remap(old).tolist()
        assert new.decode(remapped) == text, text                      # the text never changes
        if (vmap.old_to_new[old] >= 0).all():                           # same tokens -> same ids
            assert new(text, add_special_tokens=False)["input_ids"] == remapped, text


def test_remap_splits_trimmed_tokens():
    loaded = _tokenizers()
    if loaded is None:
        return
    src, new, vmap = loaded
    trimmed = [i for i in np.flatnonzero(vmap.old_to_new < 0)[:2000] if i < 248_044][::200]
    assert trimmed, "nothing was trimmed"
    for old_id in trimmed:
        pieces = vmap.remap(np.asarray([old_id], dtype=np.uint32)).tolist()
        assert len(pieces) >= 2 and all(0 <= p < len(vmap) for p in pieces)
        assert new.decode(pieces) == src.decode([int(old_id)])
    kept = np.asarray(vmap.new_to_old[:50], dtype=np.uint32)
    assert vmap.remap(kept).tolist() == list(range(50))


def test_full_vocab_copy_is_identity():
    """tokenizer/qwen38-full (the no-trimming scheme) must behave exactly like the source tokenizer."""
    loaded = _tokenizers()
    if loaded is None:
        return
    from transformers import AutoTokenizer

    src = loaded[0]
    full, vmap = AutoTokenizer.from_pretrained(FULL_DIR), VocabMap(FULL_DIR)
    assert len(full) == len(src) == len(vmap) and (vmap.new_to_old == np.arange(len(vmap))).all()
    assert vmap.info["model_vocab_size"] == 248_320          # same padded size as the teachers' lm_head
    for text in TEXTS:
        assert full(text, add_special_tokens=False)["input_ids"] == src(text, add_special_tokens=False)["input_ids"]


def test_repack_drops_contaminated_doc():
    loaded = _tokenizers()
    if loaded is None:
        return
    src, new, vmap = loaded
    try:
        from mathlm.data.problem_sets import load_problems

        gsm = load_problems("gsm8k", "test")[0]["problem"]
        load_problems("math500", "test")
    except Exception as e:
        print(f"skip: GSM8K / MATH-500 not cached ({e.__class__.__name__})")
        return
    eos = src.convert_tokens_to_ids("<|endoftext|>")
    docs = ["A clean document about prime numbers and their gaps.",
            "Copied from a worksheet: " + gsm + " The answer is 18.",
            "Mixed scripts: 数学很有趣 and नमस्ते stay intact."]

    def encode(texts):
        return np.asarray([i for t in texts for i in src(t, add_special_tokens=False)["input_ids"] + [eos]],
                          dtype=np.uint32)

    with tempfile.TemporaryDirectory() as root:
        src_dir, out_dir = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src_dir)
        train = encode(docs)
        train.tofile(os.path.join(src_dir, "train_00000.bin"))
        encode(["Validation text, one document."]).tofile(os.path.join(src_dir, "val.bin"))
        with open(os.path.join(src_dir, "meta.json"), "w") as f:
            json.dump({"tokenizer_sha256": vmap.info["source_tokenizer_sha256"],
                       "shards": [{"file": "train_00000.bin", "tokens": int(train.size)}]}, f)
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        subprocess.run([sys.executable, "-m", "mathlm.data.repack_shards", "--src", src_dir, "--out", out_dir,
                        "--vocab", VOCAB_DIR, "--decontam", "--workers", "1"], check=True, env=env,
                       stdout=subprocess.DEVNULL)
        with open(os.path.join(out_dir, "meta.json")) as f:
            meta = json.load(f)
        assert (meta["docs"], meta["dropped_contaminated"]) == (2, 1)
        assert meta["split_tokens"] > 0 and meta["tokenizer"] == VOCAB_DIR
        out = np.fromfile(os.path.join(out_dir, "train_00000.bin"), dtype=np.uint32)
        end = "<|endoftext|>"
        assert new.decode(out.tolist()) == docs[0] + end + docs[2] + end
        val = np.fromfile(os.path.join(out_dir, "val.bin"), dtype=np.uint32)
        assert new.decode(val.tolist()) == "Validation text, one document." + end


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
    print("vocab: all checks passed")
