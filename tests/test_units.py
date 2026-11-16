"""Fast deterministic checks with no downloads. Run: python -m tests.test_units (or pytest)."""
import json
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import torch

from mathlm.chat import IM_END, IM_START, format_example, format_prompt
from mathlm.data.decontam import Decontaminator
from mathlm.data.loader import MixtureLoader
from mathlm.data.gen_corpus import build_prompts, is_own_export, same_tokens
from mathlm.eval.compare_runs import compare
from mathlm.eval.run_eval import by_source, load_tasks
from mathlm.losses import chunked_cross_entropy
from mathlm.model import CausalLM, ModelConfig
from mathlm.train.common import load_config, lr_at
from mathlm.train.opd import completion_mask
from mathlm.train.pretrain import PretrainConfig, grad_accum_for


def test_lr_schedule():
    # warmup, stable, never decay
    assert abs(lr_at(0, 100, 1.0, 10, 1.0, 0.1) - 0.1) < 1e-9
    assert abs(lr_at(9, 100, 1.0, 10, 1.0, 0.1) - 1.0) < 1e-9
    assert lr_at(99, 100, 1.0, 10, 1.0, 0.1) == 1.0
    # decay from step 0 (midtrain) ends at min_lr_ratio for every shape
    for shape in ("linear", "1-sqrt", "cosine"):
        assert abs(lr_at(0, 100, 1.0, 0, 0.0, 0.1, shape) - 1.0) < 1e-9, shape
        assert abs(lr_at(100, 100, 1.0, 0, 0.0, 0.1, shape) - 0.1) < 1e-9, shape
        mid = lr_at(50, 100, 1.0, 0, 0.0, 0.1, shape)
        assert 0.1 < mid < 1.0, (shape, mid)
    # 1-sqrt decays faster early than linear
    assert lr_at(25, 100, 1.0, 0, 0.0, 0.0, "1-sqrt") < lr_at(25, 100, 1.0, 0, 0.0, 0.0, "linear")
    # decay_start_frac=0.8: stable until step 80
    assert lr_at(79, 100, 1.0, 0, 0.8, 0.1) == 1.0 and lr_at(81, 100, 1.0, 0, 0.8, 0.1) < 1.0


def test_completion_mask():
    END = [7, 9]
    comp = torch.tensor([[1, 2, 7, 3, 4],     # ends at index 2 (inclusive)
                         [1, 2, 3, 4, 5],     # never ends
                         [9, 9, 1, 7, 0]])    # first end token at 0
    m = completion_mask(comp, END)
    assert m.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]


def test_decontaminator():
    bank = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.",
            "short question"]
    d = Decontaminator(n=13, eval_sets=(), extra_texts=bank)
    assert d.is_contaminated("Solution: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May, so...")
    assert d.is_contaminated("SHORT   question!")
    assert not d.is_contaminated("Natalia sold clips to 48 of her friends in April.")   # fewer than 13 shared words
    assert not d.is_contaminated("A totally unrelated piece of text about linear algebra and eigenvalues of a matrix.")


def _write_source(root, name, n_tokens, seed, val_tokens=300):
    rng = np.random.default_rng(seed)
    d = os.path.join(root, name)
    os.makedirs(d)
    rng.integers(0, 1000, val_tokens, dtype=np.uint32).tofile(os.path.join(d, "val.bin"))
    shards = []
    for i in range(2):
        arr = rng.integers(0, 1000, n_tokens // 2, dtype=np.uint32)
        arr.tofile(os.path.join(d, f"train_{i:05d}.bin"))
        shards.append({"file": f"train_{i:05d}.bin", "tokens": int(arr.size)})
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"source": name, "shards": shards, "tokens": n_tokens}, f)


def test_loader_mixture_and_resume():
    with tempfile.TemporaryDirectory() as root:
        _write_source(root, "a", 4000, 0)
        _write_source(root, "b", 4000, 1)
        ld = MixtureLoader(root, {"a": 0.5, "b": 0.5}, seq_len=16, batch_size=8, seed=3)
        x, y = ld.next_batch()
        assert x.shape == (8, 16) and y.shape == (8, 16) and x.dtype == torch.long
        assert torch.equal(x[:, 1:], y[:, :-1])            # y is x shifted by one
        state = ld.state_dict()
        a1 = [ld.next_batch()[0] for _ in range(3)]
        ld2 = MixtureLoader(root, {"a": 0.5, "b": 0.5}, seq_len=16, batch_size=8, seed=999)
        ld2.load_state_dict(state)
        a2 = [ld2.next_batch()[0] for _ in range(3)]
        assert all(torch.equal(p, q) for p, q in zip(a1, a2)), "loader must resume exactly from its RNG state"
        # reading every shard once leaves the sampler where it was
        state = ld.state_dict()
        gib, _ = ld.preread()
        assert gib * 2**30 == sum(s.nbytes for src in ld.sources.values() for s in src.shards)
        assert ld.state_dict() == state
        # a zero-weight source is never sampled, or read
        only_a = MixtureLoader(root, {"a": 1.0, "b": 0.0}, seq_len=16, batch_size=4, seed=0)
        only_a.next_batch()
        assert only_a.preread()[0] * 2**30 == sum(s.nbytes for s in only_a.sources["a"].shards)
        # val split reads val.bin
        v = MixtureLoader(root, {"a": 1.0}, seq_len=16, batch_size=2, split="val", seed=0)
        v.next_batch()


def test_loader_reads_each_window_once():
    with tempfile.TemporaryDirectory() as root:
        d = os.path.join(root, "a")
        os.makedirs(d)
        # each token's id is its position, so a window shows where it was read from
        np.arange(1000, dtype=np.uint32).tofile(os.path.join(d, "train_00000.bin"))
        np.arange(100000, 100500, dtype=np.uint32).tofile(os.path.join(d, "train_00001.bin"))
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"source": "a"}, f)

        def loader(rank=0, world=1):
            return MixtureLoader(root, {"a": 1.0}, seq_len=16, batch_size=4, seed=1, rank=rank, world=world)

        def starts(ld, batches):
            return [int(x) for _ in range(batches) for x in ld.next_batch()[0][:, 0]]

        one = loader()
        windows = one.sources["a"].order.size
        assert windows >= 1500 // 16 - 4
        batches = windows // 4
        whole = starts(one, batches)
        assert len(set(whole)) == len(whole), "a pass reads no window twice"
        for low, high in ((0, 1000), (100000, 100500)):
            inside = sorted(s for s in whole if low <= s < high)
            assert len({s % 16 for s in inside}) == 1, "windows in a shard do not overlap"
        assert one.sources["a"].pass_number == 0

        # two processes take turns through the same order
        r0, r1 = loader(0, 2), loader(1, 2)
        half = batches // 4
        a0, a1 = starts(r0, half), starts(r1, half)
        assert set(a0).isdisjoint(a1)
        assert set(a0 + a1) == set(whole[:len(a0) + len(a1)])
        assert r0.state_dict() == r1.state_dict(), "any process's state resumes them all"

        # a resume on another process count carries on where they stopped
        solo = loader()
        solo.load_state_dict(r0.state_dict())
        rest = starts(solo, batches - 2 * half)
        assert set(a0 + a1 + rest) == set(whole)

        # the next pass shifts the windows
        first_phase = one.sources["a"].phase.copy()
        for _ in range(2):
            one.next_batch()
        assert one.sources["a"].pass_number == 1 and not np.array_equal(one.sources["a"].phase, first_phase)


def test_ngram_hashes():
    from mathlm.data.repack_shards import ngram_hashes

    ids = np.random.default_rng(0).integers(0, 1000, 200, dtype=np.uint64)
    ids[120:150] = ids[10:40]                       # the same 30 ids in two places
    h = ngram_hashes(ids, n=8)
    assert len(h) == 193 and len(ngram_hashes(ids[:7], n=8)) == 0
    assert np.array_equal(h[120:143], h[10:33]), "the same ids hash the same anywhere"
    assert len(np.unique(np.delete(h, range(120, 143)))) == 193 - 23, "different ids do not collide here"
    assert h[5] == ngram_hashes(ids[5:13], n=8)[0], "a hash does not depend on what comes before"


def test_config_overrides():
    @dataclass
    class C:
        a: int = 1
        b: float = 2.0
        c: bool = False
        d: str = "x"
        m: dict = field(default_factory=lambda: {"p": 1.0})

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("a: 5\nm: {q: 2.0}\n")
        path = f.name
    c = load_config(C, path, ["b=1e-3", "c=true", "d=hello", 'm={"r": 3}'])
    assert c.a == 5 and c.b == 1e-3 and c.c is True and c.d == "hello" and c.m == {"r": 3}
    try:
        load_config(C, None, ["nope=1"])
        raise AssertionError("unknown key must raise")
    except KeyError:
        pass
    os.unlink(path)


def test_config_reads_bare_exponents_as_numbers():
    # YAML reads 1.6e9 as a string because the exponent has no sign; every training config writes total_tokens that way
    @dataclass
    class C:
        tokens: float = 0.0
        steps: int = 0
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.yaml")
        with open(path, "w") as f:
            f.write("tokens: 1.6e9\nsteps: 1e3\n")
        c = load_config(C, path)
    assert c.tokens == 1.6e9 and isinstance(c.tokens, float) and c.steps == 1000 and isinstance(c.steps, int)


def test_chat_format():
    p = format_prompt("What is 2+2?", "Answer briefly.")
    assert p.startswith(f"{IM_START}user\n") and p.endswith(f"{IM_END}\n{IM_START}assistant\n")
    prompt, completion = format_example("Q", "A", None)
    assert prompt + completion == f"{IM_START}user\nQ{IM_END}\n{IM_START}assistant\nA{IM_END}\n"


def test_eval_problem_files():
    """run_eval --problems: a jsonl of problems is a task named after the file, cut by --limit, with accuracy per source."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dev.jsonl")
        with open(path, "w") as f:
            for i in range(5):
                f.write(json.dumps({"id": f"p{i}", "problem": f"{i} + 1?", "answer": str(i + 1), "source": "a/x" if i < 3 else "b"}) + "\n")
        (name, rows), = load_tasks([], [path], None)
        assert name == "dev" and [r["id"] for r in rows] == [f"p{i}" for i in range(5)]
        assert len(load_tasks([], [path], 2)[0][1]) == 2
    records = [{"source": r["source"], "correct": i in (0, 1, 4)} for i, r in enumerate(rows)]
    assert by_source(records) == {"a/x": {"n": 3, "accuracy": 2 / 3}, "b": {"n": 2, "accuracy": 0.5}}
    assert by_source(records[:3]) == {} and by_source([{"correct": True}]) == {}


def test_student_writes_in_the_sft_format():
    """gen_corpus with one of our exports as the writer: the SFT prompt, and the count of samples whose text gives back the
    sampled tokens. compare_runs: the pair counts that check one model in two engines."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("tokenizer/qwen38-math96k")
    with tempfile.TemporaryDirectory() as d:
        assert not is_own_export(d)
        open(os.path.join(d, "mathlm_config.json"), "w").close()
        assert is_own_export(d) and build_prompts(tok, d, ["1 + 1?"]) == [format_prompt("1 + 1?")]
    end = tok.convert_tokens_to_ids(IM_END)
    ids = tok.encode("So the answer is \\boxed{2}.", add_special_tokens=False)
    texts = ["So the answer is \\boxed{2}."] * 3
    sampled = [ids + [end], ids, ids[:-1] + tok.encode(" .", add_special_tokens=False)]     # the last spells other text
    assert same_tokens(tok, texts, sampled, [end]) == 2
    a = [{"problem": str(i), "correct": i < 3, "pred": str(i), "output": f"x{i}"} for i in range(6)]
    b = [{"problem": str(i), "correct": i in (0, 1, 4, 5), "pred": str(i) if i < 4 else "?", "output": f"x{i}" if i < 2 else "y"}
         for i in range(6)]
    c = compare(a, b)
    assert (c["correct_a"], c["correct_b"], c["both"], c["only_a"], c["only_b"]) == (3, 4, 2, 1, 2)
    assert abs(c["same_answer"] - 4 / 6) < 1e-9 and abs(c["same_text"] - 2 / 6) < 1e-9 and c["sign_test_p"] == 1.0
    assert abs(c["solved_again"] - 2 / 3) < 1e-9


def test_overfit_one_batch():
    """The model + chunked loss + AdamW can memorise a fixed random batch: loss -> ~0 in 80 steps."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64)
    model = CausalLM(cfg)
    x = torch.randint(0, 256, (4, 33))
    ids, tgt = x[:, :-1], x[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    first = last = None
    for step in range(80):
        h = model(ids)
        ls, n = chunked_cross_entropy(h.reshape(-1, 64), model.lm_head.weight, tgt.reshape(-1), chunk_size=16)
        loss = ls / n
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        last = loss.item()
    assert first > 5.0 and last < 0.5, (first, last)


def test_grad_accum_follows_the_gpu_count():
    cfg = PretrainConfig(micro_batch_size=8, seq_len=1024, tokens_per_step=65536)
    assert [grad_accum_for(cfg, n) for n in (1, 2, 4)] == [8, 4, 2]
    for bad in (3, 16):                     # not a whole number of micro-batches, and more tokens per micro-batch than the step
        try:
            grad_accum_for(cfg, bad)
        except ValueError as e:
            assert "tokens_per_step" in str(e)
        else:
            raise AssertionError(f"{bad} GPUs should be refused")
    assert grad_accum_for(PretrainConfig(grad_accum=3), 4) == 3, "without tokens_per_step, grad_accum is taken as given"


def test_generate_shapes():
    cfg = ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=32)
    model = CausalLM(cfg).eval()
    out = model.generate(torch.zeros(2, 3, dtype=torch.long), max_new_tokens=5, temperature=0.0, eos_id=None)
    assert out.shape == (2, 8)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
    print("units: all checks passed")
