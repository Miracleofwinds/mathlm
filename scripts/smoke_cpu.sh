#!/usr/bin/env bash
# End-to-end smoke test on CPU with a 10M-param model: data -> pretrain -> midtrain -> export -> SFT -> OPD -> eval.
# Takes ~5-10 min (mostly downloads: Qwen3.5-0.8B as the smoke teacher, a few MB of FineWeb-Edu/FineMath, GSM8K).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
rm -rf data/smoke out/smoke

echo "== 0. data"
$PY -m mathlm.data.prepare_pretrain --out data/smoke --tokenizer Qwen/Qwen3.5-0.8B \
    --source fineweb_edu=300000 --source finemath=150000 --val-tokens 20000 --shard-tokens 100000 --workers 2 --decontam
$PY - <<'PY'
from mathlm.data.problem_sets import load_problems, write_jsonl
rows = load_problems("gsm8k", "train", 48)
write_jsonl("data/smoke/prompts.jsonl", [{"problem": r["problem"], "answer": r["answer"]} for r in rows])
write_jsonl("data/smoke/sft_train.jsonl", [{"problem": r["problem"], "solution": r["solution"]} for r in rows[:40]])
write_jsonl("data/smoke/sft_val.jsonl", [{"problem": r["problem"], "solution": r["solution"]} for r in rows[40:]])
PY
$PY -m mathlm.data.decontam --in data/smoke/sft_train.jsonl --out data/smoke/sft_train_clean.jsonl --fields problem solution

echo "== 1. pretrain"
$PY -m mathlm.train.pretrain configs/smoke/pretrain.yaml
echo "== 2. midtrain (+ export)"
$PY -m mathlm.train.pretrain configs/smoke/midtrain.yaml
$PY -m mathlm.train.export_hf --ckpt out/smoke/midtrain/ckpt.pt --out out/smoke/midtrain/hf_again --tokenizer Qwen/Qwen3.5-0.8B
echo "== 3. base eval (2-shot, 4 problems)"
$PY -m mathlm.eval.run_eval --model out/smoke/midtrain/hf --tasks gsm8k --mode base --shots 2 --limit 4 --max-new-tokens 16 --out results/smoke --tag smoke_midtrain
echo "== 4. SFT"
$PY -m mathlm.train.sft configs/smoke/sft.yaml
echo "== 5. OPD (teacher Qwen3.5-0.8B on CPU)"
$PY -m mathlm.train.opd configs/smoke/opd.yaml
echo "== 6. chat eval + NLL"
$PY -m mathlm.eval.run_eval --model out/smoke/opd --tasks gsm8k --mode chat --limit 4 --max-new-tokens 32 --out results/smoke --tag smoke_opd
$PY -m mathlm.eval.run_eval --model out/smoke/opd --nll data/smoke/sft_val.jsonl --out results/smoke --tag smoke_opd
echo "== 7. teacher solution generation (4 problems)"
$PY -m mathlm.data.gen_teacher_solutions --teacher Qwen/Qwen3.5-0.8B --dataset gsm8k --split train --limit 4 \
    --max-new-tokens 128 --temperature 0 --keep all --out data/smoke/teacher_gsm8k.jsonl
echo "== SMOKE OK"
