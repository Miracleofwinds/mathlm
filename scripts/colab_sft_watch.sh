#!/usr/bin/env bash
# Run one training config of scripts/colab_sft.sh (SFT or distillation) on a Colab VM from this Mac, and keep its metrics
# here as it goes. With `start` it uploads the inputs over ssh and starts the run (scripts/colab_start.py, no Drive:
# DRIVE=/content/io): the code (CODE, default ~/mathlm_code.tgz), the start model (START_TAR, default ~/mathlm_start.tar,
# holding the HF export the config's `model` names) and, for a distillation config (targets_dir), the score_teacher arrays
# kd.py reads, streamed by scripts/colab_put_kd.sh (its targets_dir and every val_targets directory); for an SFT config the
# data archive instead (SFT_DATA, default ~/mathlm_sft_data.tgz).
# Then every POLL_S seconds (default 300) it runs scripts/colab_tail.py on the VM, the contact that keeps a VM from being
# reclaimed, copies the run's log.jsonl and the VM's log (/content/sft.log) into the run's out/ directory here
# (out/RUN/log.jsonl, out/RUN/colab.log) and prints the last training and validation numbers. A VM lost mid-run so loses at
# most POLL_S of the curves. When colab_sft.sh has ended and packed its outputs (out/RUN with hf/, and the eval's
# results/TAG), it downloads them, checks the sha256, copies them over out/RUN and results/TAG here and stops the VM. A run
# that ended without finishing leaves the VM running, for a look at /content/mathlm/out/RUN (its checkpoint is there).
# The Mac must stay awake and online all along: plugged in, lid open, under caffeinate. Ctrl-C ends the watch and leaves the
# VM running, until Colab reclaims it; started again without `start`, it watches the same run.
#
#   colab new -s kd2 --gpu G4
#   caffeinate -is bash scripts/colab_sft_watch.sh kd2 configs/kd_rkl_545m.yaml start
#
# STOP=0 leaves the VM running at the end too. EVAL, CHECK and EVAL_ARGS are passed on to colab_sft.sh. REMOTE (default
# /content), COLAB and PY are for local tests. The watch's own log is out/RUN/watch_SESSION.log; a macOS notification says
# when the run ends, the VM is gone or polls keep failing.
set -uo pipefail
SESSION=${1:?usage: colab_sft_watch.sh SESSION CONFIG [start]}
CONFIG=${2:?usage: colab_sft_watch.sh SESSION CONFIG [start]}
START=${3:-}
POLL_S=${POLL_S:-300}
STOP=${STOP:-1}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
CODE=${CODE:-$HOME/mathlm_code.tgz}
START_TAR=${START_TAR:-$HOME/mathlm_start.tar}
SFT_DATA=${SFT_DATA:-$HOME/mathlm_sft_data.tgz}
REMOTE=${REMOTE:-/content}
PY=${PY:-.venv/bin/python}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}
case "$START" in start|"") ;; *) echo "usage: colab_sft_watch.sh SESSION CONFIG [start]" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." || exit 1                      # the repo root: scripts/, configs/, out/ and results/ are here
[ -f "$CONFIG" ] || { echo "$CONFIG is missing" >&2; exit 2; }
cfg() { "$PY" -c 'import sys, yaml; print((yaml.safe_load(open(sys.argv[1])) or {}).get(sys.argv[2], "") or "")' "$CONFIG" "$1"; }
RUN=$(cfg out_dir) || exit 1
[ -n "$RUN" ] || { echo "$CONFIG has no out_dir" >&2; exit 2; }
TAG=$(basename "$RUN")
TARGETS=$(cfg targets_dir)
VALS=$(cfg val_targets | tr ',' '\n' | sed 's/^[^=]*=//' | grep -vxF "$TARGETS" | sort -u | tr '\n' ' ')
mkdir -p "$RUN" || exit 1
LOG=$RUN/watch_$SESSION.log

say() { echo "$(date '+%m-%d %H:%M')  $*" | tee -a "$LOG"; }
notify() { osascript -e "display notification \"$1\" with title \"colab $SESSION\"" >/dev/null 2>&1 || true; }
# A hard time limit: the CLI's own --timeout does not end a wait for a cell (it spins instead; google-colab-cli issue #183).
tmo() { python3 -c 'import os, signal, sys; signal.alarm(int(sys.argv[1])); os.execvp(sys.argv[2], sys.argv[2:])' "$@"; }
colab_cmd() { tmo "$1" "$COLAB" "${@:2}" 2>&1 | sed -E 's/\?[^ ]*//g'; }        # URL queries carry the session token
colab_exec() { colab_cmd 180 exec -s "$SESSION" --timeout 120 --env DRIVE="$REMOTE/io" "$@"; }
rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
             -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
sha_here() { shasum -a 256 "$1" | cut -d' ' -f1; }
size() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }
sha_there() { rssh "python3 -c 'import hashlib, sys; h = hashlib.sha256(); f = open(sys.argv[1], \"rb\")
for b in iter(lambda: f.read(1 << 20), b\"\"): h.update(b)
print(h.hexdigest())' '$1'" 2>/dev/null; }

upload() {      # local file, its name in REMOTE/io; checked by sha256
    local want
    say "uploading $1 ($(du -h "$1" | cut -f1))"
    want=$(sha_here "$1")
    rssh "mkdir -p '$REMOTE/io' && cat > '$REMOTE/io/$2.part'" < "$1" || return 1
    [ "$(sha_there "$REMOTE/io/$2.part")" = "$want" ] || { say "$2 arrived damaged (sha256 differs)"; return 1; }
    rssh "mv '$REMOTE/io/$2.part' '$REMOTE/io/$2'"
}

start_run() {
    local out
    upload "$CODE" mathlm_code.tgz && upload "$START_TAR" mathlm_start.tar || return 1
    if [ -z "$TARGETS" ]; then
        upload "$SFT_DATA" mathlm_sft_data.tgz || return 1
    else
        say "streaming the teacher targets: $TARGETS $VALS"
        # shellcheck disable=SC2086
        COLAB=$COLAB REMOTE=$REMOTE/mathlm bash scripts/colab_put_kd.sh "$SESSION" "$TARGETS" $VALS 2>&1 | tee -a "$LOG"
        [ "${PIPESTATUS[0]}" = 0 ] || return 1
    fi
    out=$(colab_exec --env CONFIGS="$CONFIG" ${EVAL:+--env EVAL="$EVAL"} ${CHECK:+--env CHECK="$CHECK"} \
              ${EVAL_ARGS:+--env EVAL_ARGS="$EVAL_ARGS"} -f scripts/colab_start.py)
    printf '%s\n' "$out" | tee -a "$LOG"
    printf '%s\n' "$out" | grep -q "^started "
}

pull_logs() {   # the run's log.jsonl and the VM's log, each replacing the copy here only if it did not shrink
    local remote local_ f
    for f in "$REMOTE/mathlm/$RUN/log.jsonl:$RUN/log.jsonl" "$REMOTE/sft.log:$RUN/colab.log"; do
        remote=${f%%:*}
        local_=${f#*:}
        if rssh "cat '$remote'" > "$local_.part" 2>/dev/null && [ -s "$local_.part" ] &&
            [ "$(size "$local_.part")" -ge "$(size "$local_")" ]; then
            mv "$local_.part" "$local_"
        else
            rm -f "$local_.part"
        fi
    done
}

latest() {      # one line: the last training row and the last validation of each set, from the log.jsonl here
    [ -s "$RUN/log.jsonl" ] || { echo "no log.jsonl yet"; return; }
    "$PY" - "$RUN/log.jsonl" <<'EOF'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
train = [r for r in rows if "train/loss" in r]
val = [r for r in rows if any(k.startswith("val/") for k in r)]
out = []
if train:
    t = train[-1]
    out.append(f"step {t['step']}: train loss {t['train/loss']:.4f} (ce {t['train/ce']:.3f} fkl {t['train/fkl']:.3f} "
               f"rkl {t['train/rkl']:.3f}), lr {t['lr']:.1e}, {t['tok_per_s'] / 1000:.1f}k tok/s")
if val:
    v = val[-1]
    sets = sorted({k.split("/")[1] for k in v if k.startswith("val/")})
    out.append(f"val at {v['step']}: " + "; ".join(
        f"{s} " + " ".join(f"{m} {v[f'val/{s}/{m}']:.4f}" for m in ("ce", "fkl", "rkl") if f"val/{s}/{m}" in v) for s in sets))
print(" | ".join(out) or "no rows yet")
EOF
}

poll() {        # 0: colab_sft.sh runs; 1: it does not; 2: the check failed; 3: the VM is gone
    local out st
    out=$(colab_exec -f scripts/colab_tail.py)
    { echo "== $(date '+%m-%d %H:%M')"; printf '%s\n' "$out"; } >> "$LOG"
    if printf '%s\n' "$out" | grep -qE "Session '[^']*' (appears to be lost|not found)"; then return 3; fi
    if printf '%s\n' "$out" | grep -q "colab_sft.sh is not running"; then st=1
    elif printf '%s\n' "$out" | grep -q "colab_sft.sh is running"; then st=0
    else return 2
    fi
    PACKED=0
    printf '%s\n' "$out" | grep -q "^outputs packed: " && PACKED=1
    return "$st"
}

fetch_outputs() {   # the packed outputs, checked, copied over out/RUN and results/TAG here; 1 if they did not arrive whole
    local tmp want st=1
    tmp=$(mktemp -d "$RUN/.fetch.XXXXXX") || return 1
    want=$(sha_there "$REMOTE/io/sft_outputs.tar")
    say "downloading the outputs ($(rssh "du -h '$REMOTE/io/sft_outputs.tar' | cut -f1" 2>/dev/null))"
    if [ -n "$want" ] && rssh "cat '$REMOTE/io/sft_outputs.tar'" > "$tmp/out.tar" && [ "$(sha_here "$tmp/out.tar")" = "$want" ] &&
        mkdir -p "$tmp/x" && tar xf "$tmp/out.tar" -C "$tmp/x"; then
        [ -d "$tmp/x/$RUN" ] && rsync -a "$tmp/x/$RUN/" "$RUN/"
        [ -d "$tmp/x/results/$TAG" ] && mkdir -p "results/$TAG" && rsync -a "$tmp/x/results/$TAG/" "results/$TAG/"
        say "outputs here: $RUN ($(ls "$RUN" | tr '\n' ' ' | sed 's/ $//'))$([ -d "results/$TAG" ] && echo " and results/$TAG")"
        st=0
    else
        say "the outputs did not arrive whole; they are tried again next round"
    fi
    rm -rf "$tmp"
    return "$st"
}

if [ "$START" = start ]; then
    for f in "$CODE" "$START_TAR"; do [ -f "$f" ] || { echo "$f is missing" >&2; exit 1; }; done
    start_run || { say "could not start $CONFIG"; notify "could not start the run"; exit 1; }
fi
say "watching $CONFIG on $SESSION: logs into $RUN every ${POLL_S}s"
fails=0; idle=0; seen=0; PACKED=0
while :; do
    poll
    st=$?
    case $st in
        0) fails=0; idle=0; seen=1 ;;
        1) fails=0; idle=$((idle + 1)) ;;
        2) fails=$((fails + 1)); say "check failed ($fails in a row; the output is in $LOG)"
           [ "$fails" -eq 3 ] && notify "checks keep failing: the VM may be reclaimed" ;;
        3) say "the VM is gone; the logs here are as of the last poll"; notify "the VM is gone"; exit 1 ;;
    esac
    if [ "$st" -le 1 ]; then
        pull_logs
        say "$([ "$st" = 0 ] && echo running || echo 'not running'); $(latest)"
    fi
    if [ "$st" = 1 ] && { [ "$PACKED" = 1 ] || [ "$idle" -ge 2 ]; }; then
        if [ "$PACKED" = 0 ]; then
            if [ "$seen" = 0 ]; then
                say "colab_sft.sh is not running and was not seen running; the VM is left as it is (its log: $RUN/colab.log)"
                notify "the run did not start"
            else
                say "colab_sft.sh has ended without packing its outputs; the VM is left running (its log: $RUN/colab.log)"
                notify "$TAG ended without its outputs"
            fi
            exit 1
        fi
        if fetch_outputs; then
            pull_logs
            if grep -aq "== .* $RUN done" "$RUN/colab.log" 2>/dev/null; then
                if [ "$STOP" = 1 ]; then
                    say "the run is done and its outputs are here; stopping the VM"
                    colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
                else
                    say "the run is done and its outputs are here; the VM is left running (STOP=0)"
                fi
                notify "$TAG done, outputs here"
                exit 0
            fi
            say "the run ended without finishing (see $RUN/colab.log); the VM is left running for a look"
            notify "$TAG ended without finishing"
            exit 1
        fi
        if [ "$idle" -ge 4 ]; then
            say "the run has ended but its outputs do not arrive whole; the VM is left running"
            notify "the outputs do not arrive"
            exit 1
        fi
    fi
    sleep "$POLL_S"
done
