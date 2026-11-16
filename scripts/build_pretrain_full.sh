#!/usr/bin/env bash
# Build data/pretrain_full for the main student: every training token in the admitted release, in the student's ids.
# About 40 GiB and half an hour on an M4 Pro, estimated from the 2.1B build. It ends by printing the mixture and total_tokens for configs/pretrain_545m.yaml.
#   bash scripts/build_pretrain_full.sh /path/to/mathlm_qwen_full_20261101
set -euo pipefail
REL=${1:?usage: build_pretrain_full.sh RELEASE_DIR}
cd "$(dirname "$0")/.."
VOCAB=${VOCAB:-tokenizer/qwen38-math96k}
OUT=${OUT:-data/pretrain_full}
export TOKENIZERS_PARALLELISM=false

# authored holds much of the SFT data and the OPD prompts word for word (60% of its tokens are in such documents).
# Keeping them out leaves those stages' text unseen, so SFT and OPD can be compared. The curriculum pools have no such overlap.
python -m mathlm.data.repack_shards --src "$REL/lm/authored" "$REL"/lm/curriculum_attributed/* --out "$OUT/textbook" --vocab "$VOCAB" --decontam \
    --drop-overlap "$REL/sft/train.jsonl" "$REL/sft/val.jsonl" "$REL/heldout/sft/eval.jsonl" "$REL/heldout/sft/test.jsonl" \
    "$REL/opd/opd_train_2048.jsonl" "$REL/opd/opd_pilot_512.jsonl"
python -m mathlm.data.repack_shards --src "$REL/lm/fineweb_edu" --out "$OUT/fineweb_edu" --vocab "$VOCAB" --decontam
python -m mathlm.data.repack_shards --src "$REL/lm/finemath" --out "$OUT/finemath" --vocab "$VOCAB" --val-tokens 5e6 --decontam
du -sh "$OUT"/*
python - "$OUT" <<'EOF'
import json, os, sys
tokens = {n: json.load(open(os.path.join(sys.argv[1], n, "meta.json")))["tokens"] for n in sorted(os.listdir(sys.argv[1]))}
total = sum(tokens.values())
print("mixture: {" + ", ".join(f"{n}: {t / total:.4f}" for n, t in tokens.items()) + "}")
print(f"total_tokens: {total:.4e}")
EOF
