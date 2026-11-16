#!/usr/bin/env bash
# Full 100M pipeline on one 16 GB GPU. Run stages one at a time the first time through.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
TOKENIZER=${TOKENIZER:-tokenizer/qwen38-math96k}   # student vocab: Qwen3.8 trimmed to ~101K tokens (build_vocab.py)
TEACHER=${TEACHER:-Qwen/Qwen3.5-4B}        # fits next to the student on 16 GB; 9B / 27B teachers need NSCC

# 0. data from HF: 1.5B FineWeb-Edu + 0.5B FineMath-4+ tokens, decontaminated against GSM8K/MATH-500 (~10 min + download).
#    With the admitted release on disk, use scripts/build_pretrain_data.sh RELEASE_DIR instead (no download, ~5 min).
python -m mathlm.data.prepare_pretrain --out data/pretrain --tokenizer "$TOKENIZER" \
    --source fineweb_edu=1.5e9 --source finemath=0.5e9 --decontam
# your own synthetic midtrain corpus, if you have one ({"text": ...} per line):
# python -m mathlm.data.prepare_pretrain --out data/pretrain --tokenizer "$TOKENIZER" --jsonl math_synthetic=data/raw/math_synthetic.jsonl --decontam

# 1. pretrain (stable phase)            ~4 h on a 5070 Ti, ~2 h on an A100 (estimates, trimmed vocab)
python -m mathlm.train.pretrain configs/pretrain_100m.yaml
python -m mathlm.eval.run_eval --model out/pretrain_100m/hf --tasks gsm8k --mode base --limit 500 --tag pretrain_100m

# 2. midtrain / anneal on math-heavy mix   a quarter of the pretrain time
python -m mathlm.train.pretrain configs/midtrain_100m.yaml
python -m mathlm.eval.run_eval --model out/midtrain_100m/hf --tasks gsm8k --mode base --limit 500 --tag midtrain_100m

# 3. teacher-written SFT data (per teacher!) + prompt sets
python -m mathlm.data.make_prompt_sets --out data/sft
python -m mathlm.data.gen_teacher_solutions --teacher "$TEACHER" --dataset gsm8k --split train --out data/sft/teacher_gsm8k.jsonl
python -m mathlm.data.gen_teacher_solutions --teacher "$TEACHER" --dataset math  --split train --out data/sft/teacher_math.jsonl
cat data/sft/teacher_gsm8k.jsonl data/sft/teacher_math.jsonl > data/sft/teacher_all.jsonl
python -m mathlm.data.decontam --in data/sft/teacher_all.jsonl --out data/sft/all_clean.jsonl --fields problem solution
python - <<'PY'
import random; rows=open("data/sft/all_clean.jsonl").readlines(); random.Random(0).shuffle(rows)
n=max(1,int(0.03*len(rows))); open("data/sft/val.jsonl","w").writelines(rows[:n]); open("data/sft/train.jsonl","w").writelines(rows[n:])
print(len(rows)-n,"train",n,"val")
PY

# 4. SFT, then eval                       ~30 min
python -m mathlm.train.sft configs/sft_100m.yaml
python -m mathlm.eval.run_eval --model out/sft_100m/hf --tasks gsm8k math500 --mode chat --tag sft_100m
python -m mathlm.eval.run_eval --model out/sft_100m/hf --nll data/sft/val.jsonl --tag sft_100m

# 5. OPD, then eval                       ~1-2 h for 500 steps with a 4B teacher
python -m mathlm.train.opd configs/opd_100m.yaml --set teacher="$TEACHER"
python -m mathlm.eval.run_eval --model out/opd_100m --tasks gsm8k math500 --mode chat --tag opd_100m
python -m mathlm.eval.run_eval --model out/opd_100m --nll data/sft/val.jsonl --tag opd_100m

echo "summary table: results/summary.jsonl"
