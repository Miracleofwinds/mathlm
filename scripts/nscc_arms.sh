#!/usr/bin/env bash
# Submit the first batch of small retraining arms, one single-GPU job each, so they run side by side.
# arm_key16 took about 5.3 hours and 340 SU per 1B tokens with the older fla kernel, so fla_fused should take less; arm_stock's bigger keys will take longer.
# tests/test_fla_kernel.py passed for arm_stock and arm_key16 on fla_fused on 2026-11-06. Run it on a GPU again after changing a kernel.
#   PROJECT=<project-id> bash scripts/nscc_arms.sh
# After they finish:
#   python scripts/summarize_runs.py 'out/arm_*'
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT=${PROJECT:?set PROJECT to your project id, see myprojects}
submit() {
    qsub -P "$PROJECT" -N "$1" -v "NAME=$1,MODEL=$2,SEED=$3" scripts/nscc_arm.pbs
}
submit arm_stock_s0 arm_stock 0
submit arm_stock_s1 arm_stock 1
submit arm_key16_s0 arm_key16 0
submit arm_key16_1to1_s0 arm_key16_1to1 0
