#!/usr/bin/env bash
# Download a large file from a Colab session in parts, join them here and check the sha256 against the file on the VM.
# `colab download` fetches a whole file as one base64 JSON response, which fails for large files as uploads do (see colab_put.sh).
#
#   bash scripts/colab_get.sh sft /content/io/sft_outputs.tar ~/sft_outputs.tar
#
# PART_MB, COLAB and REQUEST_TIMEOUT as in colab_put.sh. The local file is written only once every part has arrived and the
# sha256 matches, so a failed run leaves nothing half-written; run it again.
set -euo pipefail
SESSION=${1:?usage: colab_get.sh SESSION REMOTE_FILE LOCAL_FILE}
REMOTE=${2:?usage: colab_get.sh SESSION REMOTE_FILE LOCAL_FILE}
LOCAL=${3:?usage: colab_get.sh SESSION REMOTE_FILE LOCAL_FILE}
PART_MB=${PART_MB:-50}
COLAB=${COLAB:-colab}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
PARTS_DIR="$REMOTE.parts"
cat > "$TMP/split.py" <<EOF
import hashlib, os, shutil
shutil.rmtree("$PARTS_DIR", ignore_errors=True)
os.makedirs("$PARTS_DIR")
h, n = hashlib.sha256(), 0
with open("$REMOTE", "rb") as f:
    while True:
        data = f.read($PART_MB * 2**20)
        if not data:
            break
        h.update(data)
        with open(f"$PARTS_DIR/part.{n:04d}", "wb") as out:
            out.write(data)
        n += 1
print("parts", n)
print("sha256", h.hexdigest())
EOF
out=$($COLAB exec -s "$SESSION" --timeout 600 -f "$TMP/split.py")
n=$(echo "$out" | grep -a '^parts' | cut -d' ' -f2)
want=$(echo "$out" | grep -a '^sha256' | cut -d' ' -f2)
if [ -z "$n" ] || [ -z "$want" ]; then
    echo "could not split $REMOTE on the VM:" >&2
    echo "$out" >&2
    exit 1
fi
echo "downloading $REMOTE in $n parts of $PART_MB MB"
for i in $(seq 0 $((n - 1))); do
    p=$(printf 'part.%04d' "$i")
    for try in 1 2 3; do
        if out=$($COLAB download -s "$SESSION" "$PARTS_DIR/$p" "$TMP/$p" 2>&1); then
            break
        fi
        echo "$out" | sed -E 's/\?[^ ]*//g' | tail -n 3 >&2       # without the URL's query, which carries the session token
        if [ "$try" = 3 ]; then
            echo "part $((i + 1)) of $n failed three times" >&2
            exit 1
        fi
        echo "part $((i + 1)) of $n failed, retrying" >&2
        sleep 5
    done
    echo "  part $((i + 1)) of $n"
done
cat "$TMP"/part.* > "$TMP/joined"
got=$(shasum -a 256 "$TMP/joined" | cut -d' ' -f1)
if [ "$got" != "$want" ]; then
    echo "sha256 differs: on the VM $want, here $got" >&2
    exit 1
fi
mv "$TMP/joined" "$LOCAL"
echo "import shutil; shutil.rmtree('$PARTS_DIR', ignore_errors=True)" | $COLAB exec -s "$SESSION" >/dev/null || true
echo "downloaded $LOCAL, sha256 matches"
