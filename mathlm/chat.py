"""One fixed chat format for SFT, OPD and evaluation.

We build ChatML strings by hand instead of calling tokenizer.apply_chat_template, so the
prompt/completion boundary is exact and does not depend on which Qwen tokenizer version
(2.5 vs 3, thinking-mode quirks) is installed. The format is ChatML, which is what every
Qwen checkpoint was trained on, so exported models still behave with their own template.
"""
from __future__ import annotations

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS = "<|endoftext|>"

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def format_prompt(problem: str, instruction: str | None = MATH_INSTRUCTION) -> str:
    """Prompt up to and including the assistant header; the model continues from here."""
    user = problem.strip() if not instruction else f"{problem.strip()}\n{instruction}"
    return f"{IM_START}user\n{user}{IM_END}\n{IM_START}assistant\n"


def format_example(problem: str, solution: str, instruction: str | None = MATH_INSTRUCTION,
                   ends: bool = True) -> tuple[str, str]:
    """Returns (prompt, completion); concatenate for the training string. ends=False leaves out the closing <|im_end|>\\n,
    for a solution cut at the token limit: its writer never ended it (see was_cut)."""
    return format_prompt(problem, instruction), solution.strip() + (f"{IM_END}\n" if ends else "")


def was_cut(row: dict) -> bool:
    """A generated row (gen_corpus) whose solution stopped at the token limit: it trains without <|im_end|>."""
    return row.get("finish") == "length"


def format_conversation(messages: list[dict]) -> list[tuple[str, bool]]:
    """A whole conversation as ChatML, in (text, trained) pieces: each assistant turn's content and its <|im_end|> are trained,
    and the system and user turns and the assistant headers are context. Nothing is added to the turns. One user turn and one
    assistant turn give exactly format_example(user, assistant, instruction=None)."""
    pieces = []
    for m in messages:
        if m["role"] == "assistant":
            pieces += [(f"{IM_START}assistant\n", False), (f"{m['content'].strip()}{IM_END}\n", True)]
        else:
            pieces.append((f"{IM_START}{m['role']}\n{m['content'].strip()}{IM_END}\n", False))
    return pieces


def end_token_ids(tokenizer) -> list[int]:
    ids = []
    for tok in (IM_END, EOS):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid >= 0:
            ids.append(tid)
    return ids
