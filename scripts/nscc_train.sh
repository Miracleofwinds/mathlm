#!/usr/bin/env bash
# Submit pretraining or midtraining on 1, 2 or 4 A100s of one node, with the CPUs and memory that go with them.
#   PROJECT=<project-id> GPUS=2 HOURS=12 CONFIG=configs/pretrain_545m.yaml bash scripts/nscc_train.sh
# Up to 24 hours runs in g1, g2 or g3, and longer in glong, up to 120. Cost is 64 SU per GPU-hour of what the job really uses.
# If the walltime runs out, run the same command again: the job continues from the last checkpoint, also on another GPU count
# when the config sets tokens_per_step. EXTRA adds options for the trainer, for example EXTRA="--set eval_interval=1000".
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT=${PROJECT:?set PROJECT to your project id, see myprojects}
CONFIG=${CONFIG:?set CONFIG to a config file, for example configs/pretrain_545m.yaml}
GPUS=${GPUS:-2}
HOURS=${HOURS:-24}
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 1; }
case "$GPUS" in
    1 | 2 | 4) ;;
    *) echo "GPUS must be 1, 2 or 4, got $GPUS" >&2; exit 1 ;;
esac
if [ "$HOURS" -lt 1 ] || [ "$HOURS" -gt 120 ]; then
    echo "HOURS must be between 1 and 120, got $HOURS" >&2
    exit 1
fi
qsub -P "$PROJECT" -l "select=1:ncpus=$((16 * GPUS)):ngpus=$GPUS:mem=$((110 * GPUS))gb" -l "walltime=$HOURS:00:00" \
    -v "NGPUS=$GPUS,CONFIG=$CONFIG,EXTRA=${EXTRA:-}" scripts/nscc_pretrain.pbs
