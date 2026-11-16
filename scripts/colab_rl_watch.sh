#!/usr/bin/env bash
# Run the GRPO run (mathlm/train/rl.py) on a Colab GPU from this Mac; scripts/colab_rl_start.py says what runs on the VM. With
# "start", this packs the repo's code and uploads it, the student's hf export and the problem files over ssh, then starts the
# run. Every POLL_S seconds (default 300) it runs scripts/colab_rl_tail.py on the VM, which also keeps Colab from reclaiming
# it (about 20-25 minutes after a client last contacted it), and copies the run's log.jsonl and the VM's log here, so the
# metrics are on the Mac while the run goes; each new export of the run (out/RUN/hf, every save_interval steps) is copied to
# out/RUN/hf_latest.tar, its step in out/RUN/hf_latest.step, to resume from if the VM is lost. Once the run has ended, it
# copies the packed outputs, checks the archive, unpacks it here (out/RUN, and results/RUN_vllm3584 when the final evaluation
# ran) and stops the VM. The Mac must stay awake and online all along: plugged in, lid open, under caffeinate.
# Ctrl-C ends the watch and leaves the VM running, until Colab reclaims it.
#
# To resume a lost run of configs/rl_prm2_545m.yaml from its last export at step N, on a new VM:
#   tar xf out/rl_prm2_545m/hf_latest.tar -C out/rl_prm2_545m
#   STUDENT=rl_prm2_545m RUN=rl_prm2_545m_r1 CONFIG=configs/rl_prm2_545m.yaml SET="start_step=N max_hours=H" \
#       caffeinate -is bash scripts/colab_rl_watch.sh rl start
#
#   colab new -s rl --gpu G4
#   caffeinate -is bash scripts/colab_rl_watch.sh rl start      # upload, start, watch, fetch, stop
#   caffeinate -is bash scripts/colab_rl_watch.sh rl            # watch a run already started
#
# B1, the two arms on two VMs at once, each from the 6-hour run's step-125 export (README, "B1"):
#   STUDENT=rl_prm2_545m RUN=rl_b1g_545m CONFIG=configs/rl_b1g_545m.yaml caffeinate -is bash scripts/colab_rl_watch.sh b1g start
#   STUDENT=rl_prm2_545m RUN=rl_b1c_545m CONFIG=configs/rl_b1c_545m.yaml caffeinate -is bash scripts/colab_rl_watch.sh b1c start
# A lost B1 run resumes as above, with SET="start_step=N max_hours=H" (its skip_problems stays in the config).
#
# STUDENT (default midtrain3_545m) is the run of out/ to start from; RUN (default rl_prm_545m) names the output, out/RUN;
# CONFIG (default configs/rl_prm_545m.yaml) and SET (key=value settings, spaces between them, e.g. SET="judge_mode=off") go to
# the start script. The watch's log is results/watch_rl_SESSION.log and the VM's results/rl_SESSION.log. STOP=0 leaves the VM
# running at the end; after a failure it is always left running. A macOS notification says when the run is done, failed or did
# not start, or the VM is gone. The watch exits with the run's status ("pipeline exit N" in the VM's log).
set -uo pipefail
SESSION=${1:?usage: colab_rl_watch.sh SESSION [start]}
ACTION=${2:-}
STUDENT=${STUDENT:-midtrain3_545m}
RUN=${RUN:-rl_prm_545m}
CONFIG=${CONFIG:-configs/rl_prm_545m.yaml}
SET=${SET:-}
STOP=${STOP:-1}
POLL_S=${POLL_S:-300}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}
cd "$(dirname "$0")/.." || exit 1
mkdir -p results "out/$RUN" || exit 1
LOG=results/watch_rl_$SESSION.log
VMLOG=results/rl_$SESSION.log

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

start() {
    local f have code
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
    for f in data/pool/stage2.jsonl data/pool/dev.jsonl; do
        say "uploading $f"
        upload "$(basename "$f")" < "$f" || return 1
    done
    if printf '%s\n' "$have" | grep -qx "${STUDENT}_hf.tar"; then
        say "out/$STUDENT/hf is on the VM already"
    else
        say "uploading out/$STUDENT/hf"
        COPYFILE_DISABLE=1 tar cf - -C "out/$STUDENT" hf | upload "${STUDENT}_hf.tar" || return 1
    fi
    colab_exec -f scripts/colab_rl_start.py | tee -a "$LOG"
}

pull_logs() {   # the run's log.jsonl and the VM's log, each replaced only when it arrives whole
    if rssh "cat /content/mathlm/out/$RUN/log.jsonl" > "out/$RUN/log.jsonl.part" 2>/dev/null && [ -s "out/$RUN/log.jsonl.part" ]; then
        mv "out/$RUN/log.jsonl.part" "out/$RUN/log.jsonl"
    else
        rm -f "out/$RUN/log.jsonl.part"
    fi
    if rssh "cat /content/rl.log" > "$VMLOG.part" 2>/dev/null; then mv "$VMLOG.part" "$VMLOG"; else rm -f "$VMLOG.part"; fi
}

pull_hf() {     # the run's export when it has written a newer one than the copy here: out/RUN/hf_latest.tar, kept only whole
    local step have
    step=$(rssh "cat /content/mathlm/out/$RUN/hf_step 2>/dev/null" 2>/dev/null | tr -dc '0-9')
    [ -n "$step" ] || return 0
    have=$(cat "out/$RUN/hf_latest.step" 2>/dev/null)
    [ "$step" = "$have" ] && return 0
    if rssh "cd /content/mathlm/out/$RUN && tar cf - hf" > "out/$RUN/hf_latest.tar.part" 2>/dev/null &&
            tar tf "out/$RUN/hf_latest.tar.part" 2>/dev/null | grep -qx 'hf/model.safetensors'; then
        mv "out/$RUN/hf_latest.tar.part" "out/$RUN/hf_latest.tar"
        echo "$step" > "out/$RUN/hf_latest.step"
        say "copied the step-$step export to out/$RUN/hf_latest.tar"
    else
        rm -f "out/$RUN/hf_latest.tar.part"
    fi
}

poll() {        # 0: the run goes; 1: it does not; 2: the check failed; 3: the VM is gone. Sets ended to N of the log's last
    local out st #    "pipeline exit N", if any
    out=$(colab_exec -f scripts/colab_rl_tail.py)
    { echo "== $(date '+%m-%d %H:%M')"; printf '%s\n' "$out"; } >> "$LOG"
    if printf '%s\n' "$out" | grep -qE "Session '[^']*' (appears to be lost|not found)"; then return 3; fi
    if printf '%s\n' "$out" | grep -q "the run is not going"; then st=1
    elif printf '%s\n' "$out" | grep -q "the run is going"; then st=0
    else return 2
    fi
    ended=$(printf '%s\n' "$out" | grep -aE '^pipeline exit [0-9]+$' | tail -1 | grep -oE '[0-9]+$')
    echo "$(date '+%m-%d %H:%M')  $([ "$st" = 0 ] && echo going || echo 'not going');" \
        "$(printf '%s\n' "$out" | grep -aE '^step [0-9]+:' | tail -1 | cut -c1-160)" \
        "$(printf '%s\n' "$out" | grep -aE '^eval at step' | tail -1)" \
        "$(printf '%s\n' "$out" | grep -a ' MiB, ' | tail -1 | awk -F', ' '{print "GPU " $2}')"
    pull_logs
    [ "$st" = 0 ] && pull_hf
    return "$st"
}

fetch() {       # the packed outputs, unpacked into out/RUN; 0 when they arrived whole
    local tmp want got
    pull_logs
    rssh "test -f /content/io/rl_outputs.tar" || { say "the VM has packed no outputs"; return 1; }
    tmp=$(mktemp -t rl_outputs) || return 1
    want=$(rssh "sha256sum /content/io/rl_outputs.tar" | cut -d' ' -f1)
    rssh "cat /content/io/rl_outputs.tar" > "$tmp"
    got=$(shasum -a 256 "$tmp" | cut -d' ' -f1)
    if [ -z "$want" ] || [ "$want" != "$got" ]; then
        say "the outputs archive did not arrive whole"
        rm -f "$tmp"
        return 1
    fi
    tar xf "$tmp" || { rm -f "$tmp"; return 1; }
    say "unpacked the outputs into out/$RUN: $(tar tf "$tmp" | wc -l | tr -d ' ') entries"
    rm -f "$tmp"
}

case "$ACTION" in
    start) start || { say "could not start the run; the VM is left as it is"; exit 1; } ;;
    "") ;;
    *) echo "usage: colab_rl_watch.sh SESSION [start]" >&2; exit 2 ;;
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
            say "the run is not going and was not seen going; the VM is left as it is (see $LOG)"
            notify "the run is not going"
            exit 1
        fi
        status=${ended:-1}
        if [ "$status" = 0 ] && ! fetch; then
            tries=$((tries + 1))
            say "the run has ended but its outputs did not arrive (try $tries); trying again next round"
            [ "$tries" -eq 3 ] && notify "the run has ended but fetching its outputs fails"
            sleep "$POLL_S"
            continue
        fi
        if [ "$status" != 0 ]; then       # left running, so a fix can be started on it with the install and the judge in place
            say "the run failed (exit $status); the VM's log is $VMLOG; the VM is left running (Colab reclaims it in about 25 min)"
            notify "the run failed (exit $status)"
            exit "$status"
        fi
        notify "RL run done, outputs here"
        if [ "$STOP" = 0 ]; then
            say "the run has ended; the VM is left running (STOP=0)"
        else
            say "the run has ended; stopping the VM"
            colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
        fi
        exit "$status"
    fi
    sleep "$POLL_S"
done
