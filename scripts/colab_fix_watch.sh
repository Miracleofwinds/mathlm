#!/usr/bin/env bash
# Run the fix set (mathlm/data/fixset.py), its two SFT arms and their evaluations on a Colab GPU from this Mac;
# scripts/colab_fix_start.py says what runs on the VM. With "start", this packs the repo's code and uploads it, the student's
# hf export, stage2 and dev over ssh, with the stage files already in out/RUN (from an earlier try) so those stages are
# skipped, then starts the pipeline. Every POLL_S seconds (default 300) it runs scripts/colab_fix_tail.py on the VM, which
# also keeps Colab from reclaiming it (about 20-25 minutes after a client last contacted it), and copies the VM's log and
# every finished file at the top of out/RUN here (the stage files, the arms' training rows, the reports), so what is done
# stays on the Mac if the VM is lost. Once the pipeline has ended, it checks that every one of those files is here whole,
# copies the packed outputs (the arms, their held-out samples, results/RUN_*), checks the archive, unpacks it into out/RUN
# and results/, and stops the VM. The Mac must stay awake and online all along: plugged in, lid open, under caffeinate.
# Ctrl-C ends the watch and leaves the VM running, until Colab reclaims it.
#
#   colab new -s fix --gpu G4
#   caffeinate -is bash scripts/colab_fix_watch.sh fix start      # upload, start, watch, fetch, stop
#   caffeinate -is bash scripts/colab_fix_watch.sh fix            # watch a pipeline already started
#
# STUDENT (default rl_b1g_545m) is the run of out/ whose hf export answers and is trained; RUN (default fix_545m) names the
# output, out/RUN; CONFIG (default configs/fix_545m.yaml) and SET (key=value settings of the fix set, spaces between them)
# go to the start script. The watch's log is results/watch_fix_SESSION.log and the VM's results/fix_SESSION.log. STOP=0
# leaves the VM running at the end; after a failure it is always left running. A macOS notification says when the pipeline
# is done, failed or did not start, or the VM is gone. The watch exits with the pipeline's status ("pipeline exit N").
set -uo pipefail
SESSION=${1:?usage: colab_fix_watch.sh SESSION [start]}
ACTION=${2:-}
STUDENT=${STUDENT:-rl_b1g_545m}
RUN=${RUN:-fix_545m}
CONFIG=${CONFIG:-configs/fix_545m.yaml}
SET=${SET:-}
STOP=${STOP:-1}
POLL_S=${POLL_S:-300}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}
cd "$(dirname "$0")/.." || exit 1
mkdir -p results "out/$RUN" || exit 1
LOG=results/watch_fix_$SESSION.log
VMLOG=results/fix_$SESSION.log
REMOTE=/content/mathlm/out/$RUN

say() { echo "$(date '+%m-%d %H:%M')  $*" | tee -a "$LOG"; }
notify() { osascript -e "display notification \"$1\" with title \"colab $SESSION\"" >/dev/null 2>&1 || true; }
# A hard time limit: the CLI's own --timeout does not end a wait for a cell (it spins instead; google-colab-cli issue #183).
tmo() { python3 -c 'import os, signal, sys; signal.alarm(int(sys.argv[1])); os.execvp(sys.argv[2], sys.argv[2:])' "$@"; }
colab_cmd() { tmo "$1" "$COLAB" "${@:2}" 2>&1 | sed -E 's/\?[^ ]*//g'; }        # URL queries carry the session token
colab_exec() { colab_cmd 180 exec -s "$SESSION" --timeout 120 --env DRIVE=/content/io --env STUDENT="$STUDENT" --env RUN="$RUN" \
                   --env CONFIG="$CONFIG" ${SET:+--env SET="$SET"} "$@"; }
rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
             -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
upload() {      # stdin to /content/io/NAME, under another name until it is whole
    rssh "cat > /content/io/$1.part && mv /content/io/$1.part /content/io/$1"
}
remote_files() {        # "SIZE NAME" for each file at the top of out/RUN on the VM
    rssh "cd $REMOTE 2>/dev/null && for f in *; do [ -f \"\$f\" ] && echo \"\$(stat -c %s \"\$f\") \$f\"; done" 2>/dev/null
}

start() {
    local f have code done_files
    for f in data/pool/stage2.jsonl data/pool/dev.jsonl "out/$STUDENT/hf/model.safetensors"; do
        [ -f "$f" ] || { say "$f is missing"; return 1; }
    done
    have=$(rssh "mkdir -p /content/io && ls -1 /content/io") || { say "ssh to the VM failed"; return 1; }
    code=$(mktemp -t mathlm_code) || return 1
    COPYFILE_DISABLE=1 tar czf "$code" --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer \
        requirements.txt pyproject.toml || { rm -f "$code"; return 1; }
    say "uploading the code ($(du -h "$code" | cut -f1 | tr -d ' '))"
    upload mathlm_code.tgz < "$code"
    f=$?
    rm -f "$code"
    [ "$f" = 0 ] || return 1
    for f in stage2 dev; do
        say "uploading data/pool/$f.jsonl"
        upload "$f.jsonl" < "data/pool/$f.jsonl" || return 1
    done
    if printf '%s\n' "$have" | grep -qx "${STUDENT}_hf.tar"; then
        say "out/$STUDENT/hf is on the VM already"
    else
        say "uploading out/$STUDENT/hf"
        COPYFILE_DISABLE=1 tar cf - -C "out/$STUDENT" hf | upload "${STUDENT}_hf.tar" || return 1
    fi
    done_files=$(cd "out/$RUN" && for f in *; do [ -f "$f" ] && echo "$f"; done | grep -v '\.part$' | grep -vx 'progress.jsonl')
    if [ -n "$done_files" ]; then
        say "uploading the stage files of an earlier try, whose stages are skipped: $(echo $done_files)"
        [ -f "out/$RUN/progress.jsonl" ] && done_files="$done_files progress.jsonl"
        (cd "out/$RUN" && COPYFILE_DISABLE=1 tar cf - $done_files) | upload fix_resume.tar || return 1
    else
        rssh "rm -f /content/io/fix_resume.tar"
    fi
    colab_exec -f scripts/colab_fix_start.py | tee -a "$LOG"
}

pull() {        # the VM's log, and each finished file at the top of out/RUN whose size differs from the copy here
    local size name
    if rssh "cat /content/fix.log" > "$VMLOG.part" 2>/dev/null; then mv "$VMLOG.part" "$VMLOG"; else rm -f "$VMLOG.part"; fi
    remote_files | while read -r size name; do
        case "$name" in *.part|"") continue ;; esac
        [ "$(stat -f %z "out/$RUN/$name" 2>/dev/null)" = "$size" ] && continue
        # ssh reads its stdin, which here is the rest of the listing: without < /dev/null one file came per round
        if rssh "cat $REMOTE/$name" < /dev/null > "out/$RUN/$name.part" 2>/dev/null &&
           [ "$(stat -f %z "out/$RUN/$name.part")" = "$size" ]; then
            mv "out/$RUN/$name.part" "out/$RUN/$name"
            [ "$name" = progress.jsonl ] || say "copied out/$RUN/$name ($size bytes)"
        else
            rm -f "out/$RUN/$name.part"
        fi
    done
}

all_pulled() {  # 0 when every finished file at the top of out/RUN on the VM is here with its size
    local size name listing
    listing=$(remote_files) || return 1
    [ -n "$listing" ] || return 1
    while read -r size name; do
        case "$name" in *.part|"") continue ;; esac
        [ "$(stat -f %z "out/$RUN/$name" 2>/dev/null)" = "$size" ] || { say "out/$RUN/$name is not here whole yet"; return 1; }
    done <<< "$listing"
}

poll() {        # 0: the pipeline goes; 1: it does not; 2: the check failed; 3: the VM is gone. Sets ended to N of the log's
    local out st #    last "pipeline exit N", if any
    out=$(colab_exec -f scripts/colab_fix_tail.py)
    { echo "== $(date '+%m-%d %H:%M')"; printf '%s\n' "$out"; } >> "$LOG"
    if printf '%s\n' "$out" | grep -qE "Session '[^']*' (appears to be lost|not found)"; then return 3; fi
    if printf '%s\n' "$out" | grep -q "the run is not going"; then st=1
    elif printf '%s\n' "$out" | grep -q "the run is going"; then st=0
    else return 2
    fi
    ended=$(printf '%s\n' "$out" | grep -aE '^pipeline exit [0-9]+$' | tail -1 | grep -oE '[0-9]+$')
    echo "$(date '+%m-%d %H:%M')  $([ "$st" = 0 ] && echo going || echo 'not going');" \
        "$(printf '%s\n' "$out" | grep -aE '^stage [a-z]+:' | tail -1 | cut -c1-160)" \
        "$(printf '%s\n' "$out" | grep -aE '^== ' | tail -1 | cut -c1-60)" \
        "$(printf '%s\n' "$out" | grep -a ' MiB, ' | tail -1 | awk -F', ' '{print "GPU " $2}')"
    pull
    return "$st"
}

fetch() {       # every stage file, then the packed outputs, unpacked here; 0 when they all arrived whole
    local tmp want got
    pull
    all_pulled || return 1
    rssh "test -f /content/io/fix_outputs.tar" || { say "the VM has packed no outputs"; return 1; }
    tmp=$(mktemp -t fix_outputs) || return 1
    want=$(rssh "sha256sum /content/io/fix_outputs.tar" | cut -d' ' -f1)
    rssh "cat /content/io/fix_outputs.tar" > "$tmp"
    got=$(shasum -a 256 "$tmp" | cut -d' ' -f1)
    if [ -z "$want" ] || [ "$want" != "$got" ]; then
        say "the outputs archive did not arrive whole"
        rm -f "$tmp"
        return 1
    fi
    tar xf "$tmp" || { rm -f "$tmp"; return 1; }
    say "unpacked the outputs: $(tar tf "$tmp" | cut -d/ -f1-3 | sort -u | tr '\n' ' ')"
    rm -f "$tmp"
}

case "$ACTION" in
    start) start || { say "could not start the fix set; the VM is left as it is"; exit 1; } ;;
    "") ;;
    *) echo "usage: colab_fix_watch.sh SESSION [start]" >&2; exit 2 ;;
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
        3) say "the VM is gone; the stage files copied so far are in out/$RUN, and start on a new VM goes on from them"
           notify "the VM is gone"; exit 1 ;;
    esac
    if [ "$st" = 1 ] && { [ -n "$ended" ] || [ "$idle" -ge 2 ]; }; then
        if [ -z "$ended" ] && [ "$seen" = 0 ]; then
            say "the fix set is not going and was not seen going; the VM is left as it is (see $LOG)"
            notify "the fix set is not going"
            exit 1
        fi
        status=${ended:-1}
        if [ "$status" = 0 ] && ! fetch; then
            tries=$((tries + 1))
            say "the fix set has ended but its outputs did not all arrive (try $tries); trying again next round"
            [ "$tries" -eq 3 ] && notify "the fix set has ended but fetching its outputs fails"
            sleep "$POLL_S"
            continue
        fi
        if [ "$status" != 0 ]; then       # left running, so a fix can be started on it with the install in place
            say "the fix set failed (exit $status); the VM's log is $VMLOG; the VM is left running (Colab reclaims it in about 25 min)"
            notify "the fix set failed (exit $status)"
            exit "$status"
        fi
        notify "fix set done, outputs here"
        if [ "$STOP" = 0 ]; then
            say "the fix set has ended; the VM is left running (STOP=0)"
        else
            say "the fix set has ended; stopping the VM"
            colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
        fi
        exit "$status"
    fi
    sleep "$POLL_S"
done
