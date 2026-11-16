#!/usr/bin/env bash
# Upload a large file to a Colab session in parts, then join them on the VM and check the sha256 against the local file.
# `colab upload` sends a whole file as one base64 JSON request, which the VM's server refuses beyond a few hundred MB: the 1.1 GB
# start checkpoint failed with "500 Server Error" on 2026-11-08, while the 56 MB data archive went through.
#
#   bash scripts/colab_put.sh sft ~/mathlm_start.tar /content/io/mathlm_start.tar
#   SSH=1 bash scripts/colab_put.sh kd ~/mathlm_kd_data.tar /content/io/mathlm_kd_data.tar     # GBs: one ssh stream
#
# PART_MB sets the part size (default 50). COLAB names the CLI (default colab). REQUEST_TIMEOUT (default here 60) is how long the CLI
# waits for the kernel connection; at its own default of 10 s, a busy VM gives "Connection was lost".
set -euo pipefail
SESSION=${1:?usage: colab_put.sh SESSION LOCAL_FILE REMOTE_FILE}
LOCAL=${2:?usage: colab_put.sh SESSION LOCAL_FILE REMOTE_FILE}
REMOTE=${3:?usage: colab_put.sh SESSION LOCAL_FILE REMOTE_FILE}
PART_MB=${PART_MB:-50}
COLAB=${COLAB:-colab}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}

if [ "${SSH:-0}" = 1 ]; then    # SSH=1: one stream over `colab ssh` instead of parts, for files of several GB
    want=$(shasum -a 256 "$LOCAL" | cut -d' ' -f1)
    rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
                 -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
    echo "uploading $LOCAL ($(du -h "$LOCAL" | cut -f1)) over ssh"
    rssh "mkdir -p '$(dirname "$REMOTE")' && cat > '$REMOTE.part'" < "$LOCAL"
    got=$(rssh "sha256sum '$REMOTE.part'" | cut -d' ' -f1)
    if [ "$got" != "$want" ]; then
        echo "sha256 differs: local $want, on the VM ${got:-none}" >&2
        exit 1
    fi
    rssh "mv '$REMOTE.part' '$REMOTE'"
    echo "uploaded $REMOTE, sha256 matches"
    exit 0
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
split -b "${PART_MB}m" "$LOCAL" "$TMP/part."
want=$(shasum -a 256 "$LOCAL" | cut -d' ' -f1)
PARTS_DIR="$REMOTE.parts"
n=$(ls "$TMP" | grep -c '^part\.')
echo "uploading $LOCAL in $n parts of $PART_MB MB"
echo "import os, shutil; shutil.rmtree('$PARTS_DIR', ignore_errors=True); os.makedirs('$PARTS_DIR')" | $COLAB exec -s "$SESSION"
i=0
for p in "$TMP"/part.*; do
    i=$((i + 1))
    for try in 1 2 3; do
        if out=$($COLAB upload -s "$SESSION" "$p" "$PARTS_DIR/$(basename "$p")" 2>&1); then
            break
        fi
        echo "$out" | sed -E 's/\?[^ ]*//g' | tail -n 3 >&2       # without the URL's query, which carries the session token
        if [ "$try" = 3 ]; then
            echo "part $i of $n failed three times" >&2
            exit 1
        fi
        echo "part $i of $n failed, retrying" >&2
        sleep 5
    done
    echo "  part $i of $n"
done

cat > "$TMP/join.py" <<EOF
import glob, hashlib, os, shutil
parts = sorted(glob.glob("$PARTS_DIR/part.*"))
h = hashlib.sha256()
with open("$REMOTE", "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            data = f.read()
        h.update(data)
        out.write(data)
shutil.rmtree("$PARTS_DIR")
print("joined", len(parts), "parts")
print("sha256", h.hexdigest())
EOF
got=$($COLAB exec -s "$SESSION" --timeout 600 -f "$TMP/join.py" | grep -a '^sha256' | cut -d' ' -f2)
if [ "$got" != "$want" ]; then
    echo "sha256 differs: local $want, on the VM ${got:-none}" >&2
    exit 1
fi
echo "uploaded $REMOTE, sha256 matches"
