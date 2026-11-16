#!/usr/bin/env bash
# SFT on one Colab GPU, then the chat-mode eval of the result. scripts/colab_start.py starts it on the VM; the steps on the Mac are in
# README.md ("SFT 在 Colab 上跑"). Drive (MyDrive/mathlm) holds the inputs and every output, so a lost VM loses nothing: start again on
# a new VM and a finished run is skipped, an interrupted one resumes from its last checkpoint. DRIVE=/content/io (any path outside
# /content/drive) runs without Drive: the same layout on the VM's own disk, without the checkpoint copies, and nothing outlives the VM.
#
#   bash scripts/colab_sft.sh configs/sft_m_545m.yaml [--set key=value ...]
#
# Inputs on Drive, uploaded from the Mac: mathlm_code.tgz (this repo's code), mathlm_sft_data.tgz (data/sft_m and data/sft_c),
# mathlm_start.tar (the HF export the config's `model` names, e.g. out/midtrain_545m/hf). A config with targets_dir is offline
# distillation (mathlm/train/kd.py): it reads score_teacher's directories, its targets_dir and val_targets, from
# mathlm_kd_data.tar instead of the SFT data.
# Outputs on Drive: out/<run>/ with log.jsonl, config.json and hf/; ckpt.pt only while the run is unfinished (6.8 GB at 545M, only
# for resuming, so it is removed once hf/ is there); results/<run>/ from the eval, with its lines of results/summary.jsonl.
# CHECK=1 (the default) first runs the fused-CE and fla kernel gradient tests, a few minutes: the kernels were checked only on A100s,
# and on another GPU (L4, G4) they must pass before training on it. EVAL=1 (the default) then runs GSM8K and MATH-500 in chat mode
# with the boxed instruction; EVAL_ARGS changes the options.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:?usage: colab_sft.sh CONFIG [--set key=value ...]}
shift
DRIVE=${DRIVE:-/content/drive/MyDrive/mathlm}
SYNC_SECONDS=${SYNC_SECONDS:-300}
CHECK=${CHECK:-1}
EVAL=${EVAL:-1}
EVAL_ARGS=${EVAL_ARGS:-"--tasks gsm8k math500 --mode chat --max-new-tokens 1536 --batch-size 64"}
export TOKENIZERS_PARALLELISM=false

cfg_get() {     # a key of the YAML config; a --set key=value override wins
    python -c 'import sys, yaml
key, path, args = sys.argv[1], sys.argv[2], sys.argv[3:]
val = (yaml.safe_load(open(path)) or {}).get(key, "")
for a in args:
    k, _, v = a.partition("=")
    if k == key:
        val = v
print(val)' "$@"
}
RUN=$(cfg_get out_dir "$CONFIG" "$@")
MODEL=$(cfg_get model "$CONFIG" "$@")
TRAIN=$(cfg_get train_jsonl "$CONFIG" "$@")
TARGETS=$(cfg_get targets_dir "$CONFIG" "$@")         # set: offline distillation (mathlm/train/kd.py) from scored rows
SCORED="$TARGETS $(cfg_get val_targets "$CONFIG" "$@" | tr ',' '\n' | sed 's/^[^=]*=//' | tr '\n' ' ')"
TRAINER=sft
[ -n "$TARGETS" ] && TRAINER=kd
TAG=$(basename "$RUN")
echo "== $(date '+%F %T') $CONFIG -> $RUN"
if [ -f "$DRIVE/$RUN/hf/model.safetensors" ] && { [ "$EVAL" != 1 ] || [ -f "$DRIVE/results/$TAG/summary.jsonl" ]; }; then
    echo "$RUN is already done on Drive, skipping it"
    exit 0
fi

if python -c 'import sys, torch; c = torch.cuda.get_device_capability(); sys.exit("sm_%d%d" % c not in torch.cuda.get_arch_list())'; then
    pip install -q -r requirements.txt "transformers==5.20.2" "flash-linear-attention==0.6.0" "fla-core[cuda]==0.6.0"
else
    # A fresh G4 may come with a torch that has no kernels for its sm_120. vLLM's torch has them (2.14.0+cu130, on which
    # test_fla_kernel passed for this model on a G4), so it goes in first, as in the teacher pass, and fla then goes in without
    # its own requirements; if pip changed torch after that, the run stops.
    echo "torch $(python -c 'import torch; print(torch.__version__)') has no kernels for this GPU: installing vLLM for its torch"
    (command -v uv >/dev/null && uv pip install --system -q -U vllm) || pip install -q -U vllm
    torch_before=$(python -c 'import torch; print(torch.__version__)')
    pip install -q -r requirements.txt "transformers==5.20.2" einops
    pip install -q --no-deps "flash-linear-attention==0.6.0" "fla-core==0.6.0"
    torch_after=$(python -c 'import torch; print(torch.__version__)')
    [ "$torch_before" = "$torch_after" ] || { echo "pip replaced torch $torch_before by $torch_after" >&2; exit 1; }
fi
command -v rsync >/dev/null || apt-get -qq install -y rsync >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; print("torch", torch.__version__, "CUDA", torch.version.cuda)'

# Inputs onto the local disk
if [ "$TRAINER" = kd ]; then
    for d in $SCORED; do [ -d "$d" ] || { tar xf "$DRIVE/mathlm_kd_data.tar"; break; }; done
    for d in $SCORED; do [ -d "$d" ] || { echo "mathlm_kd_data.tar has no $d, which $CONFIG reads" >&2; exit 1; }; done
else
    [ -f "$TRAIN" ] || tar xzf "$DRIVE/mathlm_sft_data.tgz"
fi
[ -f "$MODEL/config.json" ] || tar xf "$DRIVE/mathlm_start.tar"
[ -f "$MODEL/config.json" ] || { echo "mathlm_start.tar has no $MODEL, which $CONFIG starts from" >&2; exit 1; }

if [ "$CHECK" = 1 ]; then
    if python -c 'import sys, torch.nn.functional as F; sys.exit(not hasattr(F, "linear_cross_entropy"))'; then
        python -m tests.test_fused_ce
    else
        echo "this torch has no F.linear_cross_entropy: sft.py falls back to the chunked loss"
    fi
    python -m tests.test_fla_kernel
fi

if [ -f "$DRIVE/$RUN/hf/model.safetensors" ]; then     # trained on an earlier VM; only the eval is left
    mkdir -p "$RUN/hf"
    rsync -a "$DRIVE/$RUN/hf/" "$RUN/hf/"
else
    if [ -f "$DRIVE/$RUN/ckpt.pt" ] && [ ! -f "$RUN/ckpt.pt" ]; then
        mkdir -p "$RUN"
        cp "$DRIVE/$RUN/ckpt.pt" "$RUN/"
        if [ -f "$DRIVE/$RUN/log.jsonl" ]; then cp "$DRIVE/$RUN/log.jsonl" "$RUN/"; fi
        echo "resuming from the checkpoint on Drive"
    fi
    SYNCED="log.jsonl config.json"
    case "$DRIVE" in /content/drive/*) SYNCED="ckpt.pt $SYNCED" ;; esac     # off Drive a copy of the checkpoint outlives nothing
    sync_out() {     # what changed since the last copy; copy, then rename, so Drive never holds half a file
        mkdir -p "$DRIVE/$RUN"
        for f in $SYNCED; do
            if [ -f "$RUN/$f" ] && [ "$RUN/$f" -nt "$DRIVE/$RUN/$f" ]; then
                cp "$RUN/$f" "$DRIVE/$RUN/$f.tmp" && mv "$DRIVE/$RUN/$f.tmp" "$DRIVE/$RUN/$f"
            fi
        done
    }
    ( while sleep "$SYNC_SECONDS"; do sync_out; done ) &
    SYNC_PID=$!
    trap 'kill $SYNC_PID 2>/dev/null || true; sync_out' EXIT
    python -m "mathlm.train.$TRAINER" "$CONFIG" --set auto_resume=true "$@"
    kill $SYNC_PID 2>/dev/null || true
    trap - EXIT
    sync_out
    mkdir -p "$DRIVE/$RUN/hf"
    rsync -a "$RUN/hf/" "$DRIVE/$RUN/hf/"
    rm -f "$DRIVE/$RUN/ckpt.pt"
    echo "copied $RUN/hf to Drive"
fi

if [ "$EVAL" = 1 ]; then
    # shellcheck disable=SC2086
    python -m mathlm.eval.run_eval --model "$RUN/hf" --tag "$TAG" $EVAL_ARGS
    mkdir -p "$DRIVE/results/$TAG"
    rsync -a "results/$TAG/" "$DRIVE/results/$TAG/"
    grep "\"tag\": \"$TAG\"" results/summary.jsonl > "$DRIVE/results/$TAG/summary.jsonl"
fi
echo "== $(date '+%F %T') $RUN done"
