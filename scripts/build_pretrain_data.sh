#!/usr/bin/env bash
# Build data/pretrain from the admitted release, which is already tokenized with the full Qwen3.8
# tokenizer: drop documents that overlap GSM8K / MATH-500 and convert ids to the student vocab.
# Nothing is re-tokenized. About 5 minutes on an M4 Pro; the output (~8.4 GB) is what gets uploaded.
#   bash scripts/build_pretrain_data.sh /path/to/mathlm_qwen_full_20261101
# The full-vocab variant (no trimming; same documents, Qwen3.8 ids, for configs/*_fullvocab.yaml):
#   VOCAB=tokenizer/qwen38-full OUT=data/pretrain_fullvocab bash scripts/build_pretrain_data.sh /path/to/release
#
# The student vocab (tokenizer/qwen38-math96k, in the repo) was built once from the same release with
#   python -m mathlm.data.build_vocab --out tokenizer/qwen38-math96k --top-k 98304 \
#       --count-dirs $REL/lm/fineweb_edu $REL/lm/finemath $REL/lm/authored $REL/lm/curriculum_attributed \
#       --task-jsonl $REL/sft/train.jsonl $REL/sft/val.jsonl $REL/heldout/sft/eval.jsonl \
#                    $REL/heldout/sft/test.jsonl $REL/opd/opd_train_2048.jsonl $REL/opd/opd_pilot_512.jsonl \
#                    $REL/evaluation/generation_dev.jsonl $REL/evaluation/generation_final.jsonl \
#                    $REL/evaluation/gsm8k_final.jsonl \
#       --teacher Qwen/Qwen3.5-0.8B --teacher-jsonl $REL/sft/train.jsonl
# and the full-vocab copy (tokenizer/qwen38-full: every id kept, padded like the teachers) with
#   python -m mathlm.data.build_vocab --out tokenizer/qwen38-full --top-k 248077 --pad-to 256 --eval-sets \
#       --count-dirs $REL/lm/fineweb_edu $REL/lm/finemath $REL/lm/authored $REL/lm/curriculum_attributed
set -euo pipefail
REL=${1:?usage: build_pretrain_data.sh RELEASE_DIR}
cd "$(dirname "$0")/.."
VOCAB=${VOCAB:-tokenizer/qwen38-math96k}
OUT=${OUT:-data/pretrain}
export TOKENIZERS_PARALLELISM=false

# all 600M FineWeb-Edu tokens (pretrain 0.75 + midtrain 0.3 of the mix read them ~2.2 times)
python -m mathlm.data.repack_shards --src "$REL/lm/fineweb_edu" --out "$OUT/fineweb_edu" \
    --vocab "$VOCAB" --decontam
# 1.5B of the 10.1B FineMath tokens: pretrain + midtrain read ~0.7B of them
python -m mathlm.data.repack_shards --src "$REL/lm/finemath" --out "$OUT/finemath" \
    --vocab "$VOCAB" --tokens 1.5e9 --val-tokens 5e6 --decontam
du -sh "$OUT"/*
