#!/usr/bin/env bash
# Stream score_teacher directories to a Colab VM for offline distillation (mathlm/train/kd.py), with no archive on the Mac: a
# step's targets are 6-11 GB, and an archive would need as much free disk again. Only what kd.py reads goes: per part
# rows.jsonl.gz and the top-k arrays (ids, hard, top_ids, top_logp, log_rest), about 82% of a part, and its .done. They are
# unpacked under /content/mathlm (REMOTE), at the paths the config names, where scripts/colab_sft.sh then finds them; the
# number of files and their bytes are compared on both sides. Run it before scripts/colab_start.py.
#
#   bash scripts/colab_put_kd.sh kd data/stage1/qwen35_4b/scores                                         # step 1
#   bash scripts/colab_put_kd.sh kd data/stage2/midtrain2_545m/scores data/stage1/qwen35_4b/scores/dev   # step 2
set -euo pipefail
SESSION=${1:?usage: colab_put_kd.sh SESSION DIR...}
shift
[ $# -gt 0 ] || { echo "usage: colab_put_kd.sh SESSION DIR..." >&2; exit 2; }
COLAB=${COLAB:-colab}
REMOTE=${REMOTE:-/content/mathlm}
cd "$(dirname "$0")/.."
rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
             -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }

files=$(find "$@" -type f \( -name rows.jsonl.gz -o -name ids.npy -o -name hard.npy -o -name top_ids.npy \
                              -o -name top_logp.npy -o -name log_rest.npy -o -name 'part_*.done' \) | sort)
[ -n "$files" ] || { echo "no score_teacher parts in $*" >&2; exit 1; }
want="$(printf '%s\n' "$files" | wc -l | tr -d ' ') $(printf '%s\n' "$files" | tr '\n' '\0' | xargs -0 stat -f%z | paste -sd+ - | bc)"
echo "streaming $(echo "$want" | awk '{printf "%d files, %.2f GB", $1, $2 / 1e9}') to $REMOTE"
printf '%s\n' "$files" | COPYFILE_DISABLE=1 tar cf - -T - | rssh "mkdir -p '$REMOTE' && tar xf - -C '$REMOTE'"
got=$(printf '%s\n' "$files" | rssh "cd '$REMOTE' && python3 -c 'import os, sys
fs = [l.strip() for l in sys.stdin if l.strip()]
print(len(fs), sum(os.path.getsize(f) for f in fs if os.path.exists(f)))'")
if [ "$got" != "$want" ]; then
    echo "on the VM: $got (files, bytes); here: $want" >&2
    exit 1
fi
echo "done: $want (files, bytes) on both sides"
