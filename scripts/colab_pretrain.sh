#!/usr/bin/env bash
# Pretrain / midtrain on a Colab GPU with checkpoints mirrored to Google Drive, so a dropped session
# resumes where it stopped. Pick an A100, H100 or L4 runtime (a T4 has no bf16). Notebook cells:
#
#   from google.colab import drive; drive.mount('/content/drive')
#   !git clone -q /content/drive/MyDrive/mathlm/mathlm.bundle /content/mathlm || git -C /content/mathlm pull -q
#   !bash /content/mathlm/scripts/colab_pretrain.sh configs/pretrain_100m.yaml
#
# Drive layout, uploaded from the Mac: MyDrive/mathlm/mathlm.bundle and the config's data_dir under
# MyDrive/mathlm/ (data/pretrain/, or data/pretrain_fullvocab/ for the *_fullvocab.yaml configs).
# After a disconnect, rerun the last two cells. Extra arguments go to pretrain.py, e.g.
#   !bash /content/mathlm/scripts/colab_pretrain.sh configs/pretrain_100m.yaml --set total_tokens=3e7
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:-configs/pretrain_100m.yaml}
shift || true
DRIVE=${DRIVE:-/content/drive/MyDrive/mathlm}
SYNC_SECONDS=${SYNC_SECONDS:-600}
export TOKENIZERS_PARALLELISM=false

pip install -q -r requirements.txt "transformers==5.20.2"      # torch comes with the Colab image
command -v rsync >/dev/null || apt-get -qq install -y rsync >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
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
DATA_DIR=$(cfg_get data_dir "$CONFIG" "$@")
DATA_DIR=${DATA_DIR:-data/pretrain}

# Data onto the local disk: random-offset reads straight from the Drive mount are far too slow.
mkdir -p "$(dirname "$DATA_DIR")"
rsync -a "$DRIVE/$DATA_DIR/" "$DATA_DIR/"

# Checkpoints from earlier sessions (this run's, and the pretrain one a midtrain run starts from).
if [ -d "$DRIVE/out" ]; then
    rsync -a --exclude 'hf/' "$DRIVE/out/" out/
fi

sync_out() {     # copy, then rename, so Drive never holds half a checkpoint
    mkdir -p "$DRIVE/$RUN"
    for f in ckpt.pt log.jsonl config.json; do
        if [ -f "$RUN/$f" ]; then
            cp "$RUN/$f" "$DRIVE/$RUN/$f.tmp" && mv "$DRIVE/$RUN/$f.tmp" "$DRIVE/$RUN/$f"
        fi
    done
    if [ -d "$RUN/hf" ]; then rsync -a "$RUN/hf/" "$DRIVE/$RUN/hf/"; fi
}
( while sleep "$SYNC_SECONDS"; do sync_out; done ) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_out' EXIT

python -m mathlm.train.pretrain "$CONFIG" --set auto_resume=true "$@"
