"""run_eval's grading and its vLLM generator, without vLLM: a stand-in vllm module records what the generator asks for.
WebInstruct rows carry a rel_tol, which the grading must use as gen_corpus did; vLLM gets a budget per prompt that keeps
prompt and answer inside the context, and every answer's token counts and end come back in the records.

    python -m tests.test_run_eval        seconds (or pytest); needs math-verify and the repo's tokenizer
"""
import os
import sys
import types

from mathlm.chat import MATH_INSTRUCTION, format_prompt
from mathlm.eval import run_eval

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.path.join(REPO, "tokenizer", "qwen38-math96k")


def test_records_use_the_rows_rel_tol():
    rows = [{"id": "a", "source": "webinstruct/Mathematics", "problem": "p", "answer": "127781.122", "rel_tol": 0.01},
            {"id": "b", "source": "webinstruct/Physics", "problem": "p", "answer": "127781.122", "rel_tol": 1e-6},
            {"id": "c", "source": "omi2/augmented_math", "problem": "p", "answer": "127781.122"}]
    outputs = ["... so the amount is \\boxed{\\$127,780}."] * 3
    got = run_eval.make_records(rows, outputs)
    assert [r["correct"] for r in got] == [True, False, False]     # within 1% only where the row allows it
    assert [r["pred"] for r in got] == ["\\$127,780"] * 3 and got[0]["source"] == "webinstruct/Mathematics"
    assert "finish" not in got[0] and run_eval.length_summary(got) == {}          # no meta: the HF backend's records


class FakeLLM:
    """vllm.LLM as the generator uses it: generate() ends an answer after 8 tokens with an end token, or cuts it when its
    budget is smaller, and remembers the requests."""
    calls = []

    def __init__(self, model, dtype, max_model_len, gpu_memory_utilization):
        self.max_model_len = max_model_len

    def generate(self, prompts, params):
        FakeLLM.calls.append((prompts, params))
        outs = []
        for p, sp in zip(prompts, params):
            assert len(p["prompt_token_ids"]) + sp.max_tokens <= self.max_model_len
            n, finish = (sp.max_tokens, "length") if sp.max_tokens < 8 else (8, "stop")
            text = " ".join(["x"] * (n - 1)) + " \\boxed{5}" if finish == "stop" else " ".join(["x"] * n)
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text, token_ids=list(range(n)),
                                                                             finish_reason=finish)]))
        return outs


class FakeSamplingParams:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def with_fake_vllm(fn):
    def run():
        old = sys.modules.get("vllm")
        sys.modules["vllm"] = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams)
        FakeLLM.calls.clear()
        try:
            fn()
        finally:
            if old is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = old
    run.__name__ = fn.__name__
    return run


@with_fake_vllm
def test_vllm_budgets_and_lengths():
    from transformers import AutoTokenizer

    short = format_prompt("What is 2+3?", MATH_INSTRUCTION)
    long = format_prompt("What is " + " + ".join(["1"] * 12) + "?", MATH_INSTRUCTION)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    n_short, n_long = (len(tok(p).input_ids) for p in (short, long))
    ctx = n_long + 6                                                      # 6 tokens left for the long one, 20 asked
    assert n_short + 20 <= ctx, (n_short, n_long)
    gen = run_eval.VLLMGenerator(TOKENIZER, max_model_len=ctx)
    texts = gen.generate([short, long], max_new_tokens=20, stops=[], batch_size=1)
    (prompts, params), = FakeLLM.calls
    assert [len(p["prompt_token_ids"]) for p in prompts] == [n_short, n_long]
    assert prompts[0]["prompt_token_ids"] == tok(short).input_ids
    assert [sp.max_tokens for sp in params] == [20, 6]                    # what is left of the context
    assert all(sp.temperature == 0.0 and sp.stop_token_ids == gen.ends and sp.stop is None for sp in params)
    assert gen.meta == [{"prompt_tokens": n_short, "new_tokens": 8, "finish": "stop"},
                        {"prompt_tokens": n_long, "new_tokens": 6, "finish": "length"}]
    rows = [{"problem": "What is 2+3?", "answer": "5"}, {"problem": "long", "answer": "12"}]
    got = run_eval.make_records(rows, texts, gen.meta)
    assert [r["correct"] for r in got] == [True, False] and got[1]["finish"] == "length" and got[0]["new_tokens"] == 8
    assert run_eval.length_summary(got) == {"mean_new_tokens": 7.0, "cut_at_limit": 0.5}


@with_fake_vllm
def test_vllm_refuses_a_prompt_that_fills_the_context():
    gen = run_eval.VLLMGenerator(TOKENIZER, max_model_len=16)
    try:
        gen.generate([format_prompt("What is 2+3?", MATH_INSTRUCTION)], max_new_tokens=8, stops=[], batch_size=1)
    except SystemExit as e:
        assert "fill the whole 16-token context" in str(e)
    else:
        raise AssertionError("a prompt longer than the context was sent")
    assert not FakeLLM.calls


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
