#!/usr/bin/env bash
# Evaluate students in vLLM on a Colab GPU from this Mac; scripts/colab_eval_start.py says what runs on the VM. With "start",
# this packs the repo's code and uploads it, the problem files and each student's hf export over ssh, then starts the
# evaluation. Every POLL_S seconds (default 300) it runs scripts/colab_eval_tail.py on the VM, which also keeps Colab from
# reclaiming it (about 20-25 minutes after a client last contacted it, whatever its GPU is doing). Once the evaluation has
# ended, it copies the VM's log and the packed results here, checks the archive, unpacks it into results/ and stops the VM.
# The Mac must stay awake and online all along: plugged in, lid open, under caffeinate. Ctrl-C ends the watch and leaves the
# VM running, until Colab reclaims it.
#
#   tail -n +100001 data/pool_new/webinstruct.jsonl > data/pool_new/webinstruct_dev.jsonl     # WebInstruct's shard 20
#   colab new -s ev --gpu G4
#   caffeinate -is bash scripts/colab_eval_watch.sh ev start      # upload, start, watch, fetch, stop
#   caffeinate -is bash scripts/colab_eval_watch.sh ev            # watch an evaluation already started
#
# MODELS (default "midtrain3_545m midtrain2_545m") are runs in out/, each evaluated from out/NAME/hf, in that order; a model
# already on the VM is not uploaded again. PROBLEMS (default data/pool/dev.jsonl data/pool_new/webinstruct_dev.jsonl) are the
# problem files answered besides GSM8K and MATH-500. MAX_NEW (default 3584), CTX and VLLM go to the start script. The results
# land in results/NAME_vllmMAX_NEW/, the VM's log in results/eval_SESSION.log and this watch's in
# results/watch_eval_SESSION.log; the terminal gets a line per poll and the results table at the end. A macOS notification
# says when the evaluation is done, failed or did not start, or the VM is gone. STOP=0 leaves the VM running at the end. The
# watch exits with the evaluation's status ("pipeline exit N" in the VM's log).
set -uo pipefail
SESSION=${1:?usage: colab_eval_watch.sh SESSION [start]}
ACTION=${2:-}
MODELS=${MODELS:-"midtrain3_545m midtrain2_545m"}
PROBLEMS=${PROBLEMS:-"data/pool/dev.jsonl data/pool_new/webinstruct_dev.jsonl"}
MAX_NEW=${MAX_NEW:-3584}
STOP=${STOP:-1}
POLL_S=${POLL_S:-300}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}
cd "$(dirname "$0")/.." || exit 1                      # the repo root: out/, data/ and results/ are read from here
mkdir -p results || exit 1
LOG=results/watch_eval_$SESSION.log
VMLOG=results/eval_$SESSION.log
problem_names=$(for f in $PROBLEMS; do basename "$f"; done | paste -sd, -)
model_names=$(printf '%s\n' $MODELS | paste -sd, -)

say() { echo "$(date '+%m-%d %H:%M')  $*" | tee -a "$LOG"; }
notify() { osascript -e "display notification \"$1\" with title \"colab $SESSION\"" >/dev/null 2>&1 || true; }
# A hard time limit: the CLI's own --timeout does not end a wait for a cell (it spins instead; google-colab-cli issue #183).
tmo() { python3 -c 'import os, signal, sys; signal.alarm(int(sys.argv[1])); os.execvp(sys.argv[2], sys.argv[2:])' "$@"; }
colab_cmd() { tmo "$1" "$COLAB" "${@:2}" 2>&1 | sed -E 's/\?[^ ]*//g'; }        # URL queries carry the session token
colab_exec() { colab_cmd 180 exec -s "$SESSION" --timeout 120 --env DRIVE=/content/io --env MODELS="$model_names" \
                   --env PROBLEMS="$problem_names" --env MAX_NEW="$MAX_NEW" ${CTX:+--env CTX="$CTX"} \
                   ${VLLM:+--env VLLM="$VLLM"} "$@"; }
rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
             -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
upload() {      # stdin to /content/io/NAME, under another name until it is whole
    rssh "cat > /content/io/$1.part && mv /content/io/$1.part /content/io/$1"
}

start() {
    local f m have code
    for f in $PROBLEMS; do [ -f "$f" ] || { say "$f is missing"; return 1; }; done
    for m in $MODELS; do [ -f "out/$m/hf/model.safetensors" ] || { say "out/$m/hf has no model.safetensors"; return 1; }; done
    have=$(rssh "mkdir -p /content/io && ls -1 /content/io") || { say "ssh to the VM failed"; return 1; }
    code=$(mktemp -t mathlm_code) || return 1
    COPYFILE_DISABLE=1 tar czf "$code" --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer \
        requirements.txt pyproject.toml || { rm -f "$code"; return 1; }
    say "uploading the code ($(du -h "$code" | cut -f1 | tr -d ' '))"
    upload mathlm_code.tgz < "$code"
    f=$?
    rm -f "$code"
    [ "$f" = 0 ] || return 1
    for f in $PROBLEMS; do
        say "uploading $f"
        upload "$(basename "$f")" < "$f" || return 1
    done
    for m in $MODELS; do
        if printf '%s\n' "$have" | grep -qx "${m}_hf.tar"; then
            say "out/$m/hf is on the VM already"
            continue
        fi
        say "uploading out/$m/hf"
        COPYFILE_DISABLE=1 tar cf - -C "out/$m" hf | upload "${m}_hf.tar" || return 1
    done
    colab_exec -f scripts/colab_eval_start.py | tee -a "$LOG"
}

poll() {        # 0: the evaluation runs; 1: it does not; 2: the check failed; 3: the VM is gone. Sets ended to N of
    local out st #    the log's last "pipeline exit N", if any
    out=$(colab_exec -f scripts/colab_eval_tail.py)
    { echo "== $(date '+%m-%d %H:%M')"; printf '%s\n' "$out"; } >> "$LOG"
    if printf '%s\n' "$out" | grep -qE "Session '[^']*' (appears to be lost|not found)"; then return 3; fi
    if printf '%s\n' "$out" | grep -q "the evaluation is not running"; then st=1
    elif printf '%s\n' "$out" | grep -q "the evaluation is running"; then st=0
    else return 2
    fi
    ended=$(printf '%s\n' "$out" | grep -aE '^pipeline exit [0-9]+$' | tail -1 | grep -oE '[0-9]+$')
    echo "$(date '+%m-%d %H:%M')  $([ "$st" = 0 ] && echo running || echo 'not running');" \
        "$(printf '%s\n' "$out" | grep -aE '^  \[[^]]+\] ' | tail -1 | sed 's/^  //')" \
        "$(printf '%s\n' "$out" | grep -aE '^== ' | tail -1)" \
        "$(printf '%s\n' "$out" | grep -a ' MiB, ' | tail -1 | awk -F', ' '{print "GPU " $2}')"
    return "$st"
}

fetch() {       # the VM's log and its packed results, unpacked into results/; 0 when every model's results are here
    local tmp want got m
    if rssh "cat /content/eval.log" > "$VMLOG.part"; then mv "$VMLOG.part" "$VMLOG"; else say "could not copy the VM's log"; fi
    rssh "test -f /content/io/eval_outputs.tar" || { say "the VM has packed no results"; return 1; }
    tmp=$(mktemp -t eval_outputs) || return 1
    want=$(rssh "sha256sum /content/io/eval_outputs.tar" | cut -d' ' -f1)
    rssh "cat /content/io/eval_outputs.tar" > "$tmp"
    got=$(shasum -a 256 "$tmp" | cut -d' ' -f1)
    if [ -z "$want" ] || [ "$want" != "$got" ]; then
        say "the results archive did not arrive whole"
        rm -f "$tmp"
        return 1
    fi
    tar xf "$tmp" || { rm -f "$tmp"; return 1; }
    say "unpacked the results into results/: $(tar tf "$tmp" | grep -c '_chat\.json$') *_chat.json files"
    rm -f "$tmp"
    for m in $MODELS; do
        [ -f "results/${m}_vllm${MAX_NEW}/summary.jsonl" ] || return 1
    done
}

report() {      # each model's accuracy per set, and how long its answers were
    python3 - "$MAX_NEW" $MODELS <<'EOF'
import json
import sys

max_new, models = sys.argv[1], sys.argv[2:]
for m in models:
    try:
        rows = [json.loads(line) for line in open(f"results/{m}_vllm{max_new}/summary.jsonl")]
    except FileNotFoundError:
        print(f"{m}: no results")
        continue
    print(f"{m}, up to {max_new} new tokens:")
    for r in rows:
        print(f"  {r['task']:16s} {r['accuracy']:7.2%} ± {r['stderr']:.2%}  n={r['n']:<5d} "
              f"{r.get('mean_new_tokens', float('nan')):5.0f} new tokens on average, {r.get('cut_at_limit', float('nan')):.1%} cut")
EOF
}

case "$ACTION" in
    start) start || { say "could not start the evaluation; the VM is left as it is"; exit 1; } ;;
    "") ;;
    *) echo "usage: colab_eval_watch.sh SESSION [start]" >&2; exit 2 ;;
esac
fails=0; idle=0; seen=0; tries=0
while :; do
    ended=""
    poll
    st=$?
    case $st in
        0) fails=0; idle=0; seen=1 ;;
        1) fails=0; idle=$((idle + 1)) ;;
        2) fails=$((fails + 1)); say "check failed ($fails in a row; the output is in $LOG)"
           [ "$fails" -eq 3 ] && notify "checks keep failing: the VM may be reclaimed" ;;
        3) say "the VM is gone"; notify "the VM is gone"; exit 1 ;;
    esac
    if [ "$st" = 1 ] && { [ -n "$ended" ] || [ "$idle" -ge 2 ]; }; then
        if [ -z "$ended" ] && [ "$seen" = 0 ]; then
            say "the evaluation is not running and was not seen running; the VM is left as it is (see $LOG)"
            notify "the evaluation is not running"
            exit 1
        fi
        status=${ended:-1}
        if ! fetch && [ "$status" = 0 ]; then
            tries=$((tries + 1))
            say "the evaluation has ended but its results did not all arrive (try $tries); trying again next round"
            [ "$tries" -eq 3 ] && notify "the evaluation has ended but fetching its results fails"
            sleep "$POLL_S"
            continue
        fi
        report 2>&1 | tee -a "$LOG"                     # after a failure too: the models done before it
        if [ "$status" != 0 ]; then
            say "the evaluation failed (exit $status); the VM's log is $VMLOG"
            notify "the evaluation failed (exit $status)"
        else
            notify "evaluation done, results here"
        fi
        if [ "$STOP" = 0 ]; then
            say "the evaluation has ended; the VM is left running (STOP=0)"
        else
            say "the evaluation has ended; stopping the VM"
            colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
        fi
        exit "$status"
    fi
    sleep "$POLL_S"
done
