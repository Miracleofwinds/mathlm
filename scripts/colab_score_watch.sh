#!/usr/bin/env bash
# Run the teacher pass of loss study 1a (scripts/colab_score_start.py: the teacher's distributions that arms C and E train on)
# on a Colab VM from this Mac. With `start` it uploads the inputs over ssh and starts the pipeline. Then, as scripts/colab_gen_watch.sh does for generation, it runs
# scripts/colab_score_tail.py on the VM through `colab exec` every POLL_S seconds (default 300), the contact that keeps a VM
# from being reclaimed, and copies the finished parts here every PULL_EVERY polls (default 6, 30 minutes). When two polls in a
# row find the pipeline ended, it pulls once more and, when every done part of the VM is here, stops the VM and says how the
# pipeline exited. The Mac must stay awake and online all along: plugged in, lid open, under caffeinate. Ctrl-C ends the watch
# and leaves the VM running, until Colab reclaims it.
#
# Meant to follow the stage1 generation on the same PRO 6000 (G4), which colab_gen_watch.sh then leaves running (STOP=0):
#   colab new -s st1 --gpu G4
#   caffeinate -is bash -c 'JOB=stage1 STOP=0 bash scripts/colab_gen_watch.sh st1 0:11 && bash scripts/colab_score_watch.sh st1 start'
# On a VM of its own (an A100 also works, in one process) or to watch a pipeline already started:
#   caffeinate -is bash scripts/colab_score_watch.sh sc1 start
#   caffeinate -is bash scripts/colab_score_watch.sh st1
# JOB=student scores a student's own samples (the start script says how), for step 2 of the distillation, right after the
# student job on the same VM; STUDENT names the student as for colab_gen_watch.sh, DIR is data/stage2/STUDENT, 6 shards:
#   JOB=student STUDENT=kd_fkl_545m STOP=0 caffeinate -is bash -c 'bash scripts/colab_gen_watch.sh stu2 0: && bash scripts/colab_score_watch.sh stu2 start'
# It also uploads kernel_check.jsonl, the first 300 of the teacher's own dev solutions (CHECK_ROWS), for the kernel check.
#
# Inputs: CODE (default ~/mathlm_code.tgz), the stage1 shards in DIR/out (DIR: data/stage1/qwen35_4b; all SHARDS_EXPECTED,
# default 11, must be there) and data/pool/dev.jsonl. Outputs in DIR: scores/dev and scores/train, each part a directory
# part_XXXXX and its part_XXXXX.done, moved in last, once every array has been loaded and checked against it; the VM's log as
# score_SESSION.log; and this watch's as watch_score_SESSION.log. A macOS notification says when the VM is gone, polls keep
# failing, the pipeline did not start, or the VM was stopped. REMOTE (default /content) and PY (default .venv/bin/python, with
# numpy) are for local tests.
set -uo pipefail
SESSION=${1:?usage: colab_score_watch.sh SESSION [start]}
START=${2:-}
POLL_S=${POLL_S:-300}
PULL_EVERY=${PULL_EVERY:-6}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
CODE=${CODE:-$HOME/mathlm_code.tgz}
JOB=${JOB:-stage1}
STUDENT=${STUDENT:-midtrain2_545m}
case "$JOB" in
    stage1) dir=data/stage1/qwen35_4b; shards=11; tar_name=stage1_out.tar; rscores=scores ;;
    student) dir=data/stage2/$STUDENT; shards=6; tar_name=${STUDENT}_out.tar; rscores=scores_$STUDENT ;;
    *) echo "JOB=$JOB: choose stage1 or student" >&2; exit 2 ;;
esac
DIR=${DIR:-$dir}
SHARDS_EXPECTED=${SHARDS_EXPECTED:-$shards}
CHECK_ROWS=${CHECK_ROWS:-data/stage1/qwen35_4b/scores/dev/part_00000/rows.jsonl.gz}
REMOTE=${REMOTE:-/content}
PY=${PY:-.venv/bin/python}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}
case "$START" in start|"") ;; *) echo "usage: colab_score_watch.sh SESSION [start]" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." || exit 1                      # the repo root: scripts/ and data/ are read from here
mkdir -p "$DIR/scores/dev" "$DIR/scores/train" || exit 1
LOG=$DIR/watch_score_$SESSION.log
VM_LOG=$DIR/score_$SESSION.log

say() { echo "$(date '+%m-%d %H:%M')  $*" | tee -a "$LOG"; }
notify() { osascript -e "display notification \"$1\" with title \"colab $SESSION\"" >/dev/null 2>&1 || true; }
# A hard time limit: the CLI's own --timeout does not end a wait for a cell (it spins instead; google-colab-cli issue #183).
tmo() { python3 -c 'import os, signal, sys; signal.alarm(int(sys.argv[1])); os.execvp(sys.argv[2], sys.argv[2:])' "$@"; }
colab_cmd() { tmo "$1" "$COLAB" "${@:2}" 2>&1 | sed -E 's/\?[^ ]*//g'; }        # URL queries carry the session token
colab_exec() { colab_cmd 180 exec -s "$SESSION" --timeout 120 --env DRIVE="$REMOTE/io" --env CONTENT="$REMOTE" \
                   --env JOB="$JOB" --env STUDENT="$STUDENT" "$@"; }
rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
             -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
count() { ls "$1"/part_*.done 2>/dev/null | wc -l | tr -d ' '; }

upload() {      # local file, its name in REMOTE/io
    say "uploading $1 ($(du -h "$1" | cut -f1))"
    rssh "mkdir -p '$REMOTE/io' && cat > '$REMOTE/io/$2.part' && mv '$REMOTE/io/$2.part' '$REMOTE/io/$2'" < "$1"
}

start_job() {
    local n tmp st
    n=$(ls "$DIR"/out/shard_*.done 2>/dev/null | wc -l | tr -d ' ')
    if [ "$n" -lt "$SHARDS_EXPECTED" ]; then
        say "only $n of $SHARDS_EXPECTED stage1 shards are in $DIR/out: pull the rest first (or set SHARDS_EXPECTED)"
        return 1
    fi
    tmp=$(mktemp -d) || return 1
    (cd "$DIR/out" && tar cf "$tmp/$tar_name" $(ls shard_*.jsonl.gz | grep -v raw)) &&
        upload "$CODE" mathlm_code.tgz && upload "$tmp/$tar_name" "$tar_name" && upload data/pool/dev.jsonl dev.jsonl &&
        if [ "$JOB" = student ]; then
            "$PY" -c 'import gzip, itertools, sys; sys.stdout.writelines(itertools.islice(gzip.open(sys.argv[1], "rt"), 300))' \
                "$CHECK_ROWS" > "$tmp/kernel_check.jsonl" && upload "$tmp/kernel_check.jsonl" kernel_check.jsonl
        fi
    st=$?
    rm -rf "$tmp"
    [ "$st" = 0 ] || return 1
    colab_exec -f scripts/colab_score_start.py | tee -a "$LOG"
}

poll() {        # 0: the pipeline runs; 1: it does not; 2: the check failed; 3: the VM is gone
    local out st
    out=$(colab_exec -f scripts/colab_score_tail.py)
    { echo "== $(date '+%m-%d %H:%M')"; printf '%s\n' "$out"; } >> "$LOG"
    if printf '%s\n' "$out" | grep -qE "Session '[^']*' (appears to be lost|not found)"; then return 3; fi
    if printf '%s\n' "$out" | grep -q "the teacher pass is not running"; then st=1
    elif printf '%s\n' "$out" | grep -q "the teacher pass is running"; then st=0
    else return 2
    fi
    echo "$(date '+%m-%d %H:%M')  $([ "$st" = 0 ] && echo running || echo 'not running');" \
        "$(printf '%s\n' "$out" | grep -aE '^(dev|train): ' | cut -d, -f1-2 | tr '\n' ' ')" \
        "$(printf '%s\n' "$out" | grep -aE 'teacher tokens, |^part [0-9]+:|^pipeline exit' | tail -1 | cut -c1-110)"
    return "$st"
}

check_part() {  # part dir, its .done: every array loads and matches the counts in .done
    "$PY" - "$1" "$2" <<'EOF'
import gzip, json, sys
import numpy as np
d, done = sys.argv[1], json.load(open(sys.argv[2]))
pos = ("ids", "hard", "top_ids", "top_logp", "log_rest", "tgt_logp", "entropy", "oov", "n_draw")
a = {n: np.load(f"{d}/{n}.npy", mmap_mode="r") for n in pos + ("draw_ids", "draw_cnt", "draw_logp")}
assert all(len(a[n]) == done["positions"] for n in pos), "position arrays"
assert len(a["draw_ids"]) == len(a["draw_cnt"]) == len(a["draw_logp"]) == int(a["n_draw"].sum(dtype=np.int64)), "draws"
with gzip.open(f"{d}/rows.jsonl.gz", "rt") as f:
    assert sum(1 for _ in f) == done["rows"], "rows"
EOF
}

pull() {        # the done parts not here yet, each checked, and the VM's log; 1 if the VM could not be reached
    local split names f p tmp n_ok=0
    for split in dev train; do
        names=$(rssh "ls -1 '$REMOTE/io/$rscores/$split' 2>/dev/null; true") || return 1
        for f in $(printf '%s\n' "$names" | grep -E '^part_[0-9]+\.done$'); do
            p=${f%.done}
            [ -f "$DIR/scores/$split/$f" ] && continue
            tmp=$(mktemp -d "$DIR/scores/$split/.pull.XXXXXX") || return 1
            if rssh "cd '$REMOTE/io/$rscores/$split' && tar cf - '$p' '$f'" | tar xf - -C "$tmp" &&
                check_part "$tmp/$p" "$tmp/$f" >> "$LOG" 2>&1; then
                rm -rf "$DIR/scores/$split/$p" && mv "$tmp/$p" "$DIR/scores/$split/" && mv "$tmp/$f" "$DIR/scores/$split/" &&
                    n_ok=$((n_ok + 1))
            else
                say "$split/$p did not arrive whole; it is tried again next time"
            fi
            rm -rf "$tmp"
        done
    done
    if rssh "cat '$REMOTE/score.log'" > "$VM_LOG.tmp" 2>/dev/null; then mv "$VM_LOG.tmp" "$VM_LOG"; else rm -f "$VM_LOG.tmp"; fi
    say "pulled $n_ok part(s); here $(count "$DIR/scores/dev") dev and $(count "$DIR/scores/train") train parts" \
        "($(du -sh "$DIR/scores" | cut -f1))"
    return 0
}

all_here() {    # every done part of the VM is here
    local split names f
    for split in dev train; do
        names=$(rssh "ls -1 '$REMOTE/io/$rscores/$split' 2>/dev/null; true") || return 1
        for f in $(printf '%s\n' "$names" | grep -E '^part_[0-9]+\.done$'); do
            [ -f "$DIR/scores/$split/$f" ] || return 1
        done
    done
    return 0
}

if [ "$START" = start ]; then
    for f in "$CODE" data/pool/dev.jsonl $([ "$JOB" = student ] && echo "$CHECK_ROWS"); do
        [ -f "$f" ] || { echo "$f is missing" >&2; exit 1; }
    done
    start_job || { say "could not start the teacher pass"; notify "could not start the teacher pass"; exit 1; }
fi
n=0; fails=0; idle=0; seen=0
while :; do
    poll
    st=$?
    case $st in
        0) fails=0; idle=0; seen=1 ;;
        1) fails=0; idle=$((idle + 1)) ;;
        2) fails=$((fails + 1)); say "check failed ($fails in a row; the output is in $LOG)"
           [ "$fails" -eq 3 ] && notify "checks keep failing: the VM may be reclaimed" ;;
        3) say "the VM is gone"; notify "the VM is gone"; exit 1 ;;
    esac
    n=$((n + 1))
    if [ "$idle" -ge 2 ]; then
        if [ "$seen" = 0 ]; then
            pull
            say "the pipeline is not running and was not seen running; the VM is left as it is (its log: $VM_LOG)"
            notify "the teacher pass did not run"
            exit 1
        fi
        pull
        if all_here; then
            code=$(grep -a '^pipeline exit' "$VM_LOG" 2>/dev/null | tail -1 | awk '{print $3}')
            say "the pipeline has ended (exit ${code:-unknown}) and every done part is here; stopping the VM"
            colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
            notify "teacher pass ended (exit ${code:-?}), parts here, VM stopped"
            [ "${code:-1}" = 0 ]
            exit $?
        fi
        say "the pipeline has ended but not every part is here yet; trying again next round"
        [ "$idle" -eq 4 ] && notify "the teacher pass has ended but pulling fails"
    elif [ $((n % PULL_EVERY)) -eq 0 ]; then
        pull
    fi
    sleep "$POLL_S"
done
