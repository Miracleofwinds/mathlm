#!/usr/bin/env bash
# Keep a Colab VM of the generation alive from this Mac and copy its shards here as they finish. Colab reclaims a VM
# about 20-25 minutes after a client last contacted it, whatever its GPU or kernel is doing, so every POLL_S seconds (default
# 300) this runs scripts/colab_gen_tail.py on the VM through `colab exec`, and every PULL_EVERY polls (default 6, 30 minutes)
# scripts/colab_gen_pull.sh. Given SHARDS, it first uploads the code and the job's problems over ssh and starts that part of
# the job (scripts/colab_gen_start.py, which leaves a running job alone). When two polls in a row find the job ended, it
# pulls once more and, when every done shard of the VM is here, stops the VM. The Mac must stay awake and online all along:
# plugged in, lid open, under caffeinate. Ctrl-C ends the watch and leaves the VM running, until Colab reclaims it.
#
#   colab new -s gen1 --gpu G4
#   caffeinate -is bash scripts/colab_gen_watch.sh gen1 0:28      # part 1 of the corpus, in a terminal tab of its own
#   caffeinate -is bash scripts/colab_gen_watch.sh gen1           # watch a job already started
#
# STOP=0 leaves the VM running at the end, for a next job on it; the stage1 solutions are followed by the teacher's
# distributions over them (scripts/colab_score_watch.sh) on the same VM, whose disk already holds the teacher:
#   caffeinate -is bash -c 'JOB=stage1 STOP=0 bash scripts/colab_gen_watch.sh st1 0:11 && bash scripts/colab_score_watch.sh st1 start'
#
# JOB=student has the student write its own samples, the input of on-policy distillation (the start script says how). It
# also uploads the student, out/STUDENT/hf (STUDENT defaults to midtrain2_545m), and its shards land in data/stage2/STUDENT/out:
#   cat data/pool/dev.jsonl data/pool/stage2.jsonl | gzip > ~/stage2_dev.jsonl.gz
#   colab new -s stu --gpu G4
#   JOB=student caffeinate -is bash scripts/colab_gen_watch.sh stu 0:           # all 6 shards; SEQS=1024 for fewer slots
#
# The no-limit jobs of 2026-11-12, one VM each, about 7 h of generation each (HOURS, default 6.5, then the shards in
# progress); the shards land in data/corpus/qwen35_4b_cont/out and data/corpus/qwen35_4b_new/out:
#   python -m mathlm.data.build_continuations --shards data/corpus/qwen35_4b/out --out data/pool_new/cont.jsonl
#   gzip -c data/pool_new/cont.jsonl > ~/cont.jsonl.gz; gzip -c data/pool_new/webinstruct.jsonl > ~/webinstruct.jsonl.gz
#   colab new -s cont --gpu G4;  JOB=cont caffeinate -is bash scripts/colab_gen_watch.sh cont 0:
#   colab new -s new --gpu G4;   JOB=new caffeinate -is bash scripts/colab_gen_watch.sh new 0:
# The second round, also one VM each: the rest of WebInstruct (shards 10-19; shard 20 is the dev split and never generated),
# whose shards join the first half's in data/corpus/qwen35_4b_new/out (a session name of its own keeps the first log), and the
# problems with cut solutions from the sources that paid off, sampled again from the start (JOB=tail, build_continuations
# --from-start --sources, into qwen35_4b_tail/out; build_corpus_pool --rewritten drops what they had before):
#   colab new -s new2 --gpu G4;  JOB=new HOURS=8 caffeinate -is bash scripts/colab_gen_watch.sh new2 10:20
#   colab new -s tail --gpu G4;  JOB=tail caffeinate -is bash scripts/colab_gen_watch.sh tail 0:
# The 9B pilot: Qwen3.5-9B on 10,000 problems the 4B wrote on (mathlm/data/build_pilot.py), no new shard after 0.75 h; its
# shards land in data/corpus/qwen35_9b_pilot/out, and mathlm/data/compare_teachers.py compares the two teachers:
#   colab new -s p9b --gpu G4;   JOB=pilot9b caffeinate -is bash scripts/colab_gen_watch.sh p9b 0:
# The third round, Qwen3.5-9B, one VM each: the rest of tail (shards 10-16 of the same file) and WebInstruct's expression
# answers (build_new_pool.py --expressions), 3 samples each; their shards land in data/corpus/qwen35_9b_tail/out and
# data/corpus/qwen35_9b_expr/out. The Mac's lid stays open and its charger in: caffeinate cannot stop a closed lid's sleep,
# and a Mac asleep for 25 minutes loses the VM (2026-11-12, the pilot):
#   colab new -s t9b --gpu G4;   JOB=tail9b caffeinate -is bash scripts/colab_gen_watch.sh t9b 10:
#   colab new -s e9b --gpu G4;   JOB=expr9b caffeinate -is bash scripts/colab_gen_watch.sh e9b 0:
#
# CODE (default ~/mathlm_code.tgz) and PROBLEMS (~/corpus.jsonl.gz, ~/stage1_dev.jsonl.gz for JOB=stage1, ~/stage2_dev.jsonl.gz
# for JOB=student, ~/cont.jsonl.gz for cont, ~/webinstruct.jsonl.gz for new, ~/tail.jsonl.gz for tail and tail9b,
# ~/pilot9b.jsonl.gz for pilot9b, ~/webinstruct_expr.jsonl.gz for expr9b) are uploaded; JOB, HOURS and ENGINE are the
# start script's. The terminal gets a line per poll, and DIR/watch_SESSION.log (DIR:
# data/corpus/qwen35_4b, data/stage1/qwen35_4b or data/stage2/STUDENT) everything; the shards land in DIR/out. A macOS
# notification says when the VM is gone, polls keep failing, the job did not start or failed, or the VM was stopped. The
# watch exits with the job's status when the VM's log gives one ("pipeline exit N").
set -uo pipefail
SESSION=${1:?usage: colab_gen_watch.sh SESSION [SHARDS]}
SHARDS=${2:-}
JOB=${JOB:-corpus}
STUDENT=${STUDENT:-midtrain2_545m}
STOP=${STOP:-1}
POLL_S=${POLL_S:-300}
PULL_EVERY=${PULL_EVERY:-6}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-60}
case "$JOB" in
    corpus) problems=$HOME/corpus.jsonl.gz; remote_name=corpus.jsonl.gz; out=out; dir=data/corpus/qwen35_4b ;;
    stage1) problems=$HOME/stage1_dev.jsonl.gz; remote_name=stage1_dev.jsonl.gz; out=out_stage1; dir=data/stage1/qwen35_4b ;;
    student) problems=$HOME/stage2_dev.jsonl.gz; remote_name=stage2_dev.jsonl.gz; out=out_$STUDENT; dir=data/stage2/$STUDENT ;;
    cont) problems=$HOME/cont.jsonl.gz; remote_name=cont.jsonl.gz; out=out_cont; dir=data/corpus/qwen35_4b_cont ;;
    new) problems=$HOME/webinstruct.jsonl.gz; remote_name=webinstruct.jsonl.gz; out=out_new; dir=data/corpus/qwen35_4b_new ;;
    tail) problems=$HOME/tail.jsonl.gz; remote_name=tail.jsonl.gz; out=out_tail; dir=data/corpus/qwen35_4b_tail ;;
    pilot9b) problems=$HOME/pilot9b.jsonl.gz; remote_name=pilot9b.jsonl.gz; out=out_pilot9b; dir=data/corpus/qwen35_9b_pilot ;;
    tail9b) problems=$HOME/tail.jsonl.gz; remote_name=tail.jsonl.gz; out=out_tail9b; dir=data/corpus/qwen35_9b_tail ;;
    expr9b) problems=$HOME/webinstruct_expr.jsonl.gz; remote_name=webinstruct_expr.jsonl.gz; out=out_expr9b
            dir=data/corpus/qwen35_9b_expr ;;
    *) echo "JOB=$JOB: choose corpus, stage1, student, cont, new, tail, pilot9b, tail9b or expr9b" >&2; exit 2 ;;
esac
CODE=${CODE:-$HOME/mathlm_code.tgz}
PROBLEMS=${PROBLEMS:-$problems}
DIR=${DIR:-$dir}
cd "$(dirname "$0")/.." || exit 1                      # the repo root: scripts/ and data/ are read from here
mkdir -p "$DIR/out" || exit 1
LOG=$DIR/watch_$SESSION.log

say() { echo "$(date '+%m-%d %H:%M')  $*" | tee -a "$LOG"; }
notify() { osascript -e "display notification \"$1\" with title \"colab $SESSION\"" >/dev/null 2>&1 || true; }
# A hard time limit: the CLI's own --timeout does not end a wait for a cell (it spins instead; google-colab-cli issue #183).
tmo() { python3 -c 'import os, signal, sys; signal.alarm(int(sys.argv[1])); os.execvp(sys.argv[2], sys.argv[2:])' "$@"; }
colab_cmd() { tmo "$1" "$COLAB" "${@:2}" 2>&1 | sed -E 's/\?[^ ]*//g'; }        # URL queries carry the session token
colab_exec() { colab_cmd 180 exec -s "$SESSION" --timeout 120 --env DRIVE=/content/io --env JOB="$JOB" --env STUDENT="$STUDENT" \
                   ${SEQS:+--env SEQS="$SEQS"} ${BATCHED:+--env BATCHED="$BATCHED"} ${HOURS:+--env HOURS="$HOURS"} \
                   ${ENGINE:+--env ENGINE="$ENGINE"} "$@"; }
rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
             -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
pull() { SESSION=$SESSION JOB=$JOB STUDENT=$STUDENT COLAB=$COLAB DEST=$DIR/out bash scripts/colab_gen_pull.sh 2>&1 | tee -a "$LOG"; }
job_status() {  # the N of the last "pipeline exit N" in the VM's log as last pulled; nothing if the log has none
    grep -a 'pipeline exit [0-9]' "$DIR/gen_$SESSION.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$'
}

upload() {      # local file, name in /content/io
    say "uploading $1"
    rssh "cat > /content/io/$2.part && mv /content/io/$2.part /content/io/$2" < "$1"
}

start_part() {
    local have
    have=$(rssh "mkdir -p /content/io && ls -1 /content/io") || { say "ssh to the VM failed"; return 1; }
    upload "$CODE" mathlm_code.tgz || return 1
    if ! printf '%s\n' "$have" | grep -qx "$remote_name"; then
        upload "$PROBLEMS" "$remote_name" || return 1
    fi
    if [ "$JOB" = student ] && ! printf '%s\n' "$have" | grep -qx "${STUDENT}_hf.tar"; then
        say "uploading $MODEL"
        COPYFILE_DISABLE=1 tar cf - -C "$(dirname "$MODEL")" hf |
            rssh "cat > /content/io/${STUDENT}_hf.tar.part && mv /content/io/${STUDENT}_hf.tar.part /content/io/${STUDENT}_hf.tar" || return 1
    fi
    colab_exec --env SHARDS="$SHARDS" -f scripts/colab_gen_start.py | tee -a "$LOG"
}

poll() {        # 0: the job runs; 1: it does not; 2: the check failed; 3: the VM is gone
    local out st
    out=$(colab_exec -f scripts/colab_gen_tail.py)
    { echo "== $(date '+%m-%d %H:%M')"; printf '%s\n' "$out"; } >> "$LOG"
    if printf '%s\n' "$out" | grep -qE "Session '[^']*' (appears to be lost|not found)"; then return 3; fi
    if printf '%s\n' "$out" | grep -q "gen_corpus is not running"; then st=1
    elif printf '%s\n' "$out" | grep -q "gen_corpus is running"; then st=0
    else return 2
    fi
    echo "$(date '+%m-%d %H:%M')  $([ "$st" = 0 ] && echo running || echo 'not running');" \
        "$(printf '%s\n' "$out" | grep -a 'shards done' | tail -1)" \
        "$(printf '%s\n' "$out" | grep -a '^shard [0-9]*:' | tail -1 | sed 's/.*new tokens in/last shard/')" \
        "$(printf '%s\n' "$out" | grep -aE '^== check|same answer|pipeline exit' | tail -1)" \
        "$(printf '%s\n' "$out" | grep -a ' MiB, ' | tail -1 | awk -F', ' '{print "GPU " $2}')"
    return "$st"
}

all_here() {    # every done shard of the VM is here
    local names f
    names=$(rssh "ls -1 /content/io/$out 2>/dev/null; true") || return 1
    for f in $(printf '%s\n' "$names" | grep -E '^shard_[0-9]+\.done$'); do
        [ -f "$DIR/out/$f" ] || return 1
    done
    return 0
}

MODEL=${MODEL:-out/$STUDENT/hf}                        # the student's export, a directory named hf
if [ -n "$SHARDS" ]; then
    for f in "$CODE" "$PROBLEMS"; do
        [ -f "$f" ] || { echo "$f is missing" >&2; exit 1; }
    done
    if [ "$JOB" = student ] && { [ "$(basename "$MODEL")" != hf ] || [ ! -f "$MODEL/model.safetensors" ]; }; then
        echo "$MODEL is not a student's hf directory" >&2; exit 1
    fi
    start_part || say "could not start the job; watching anyway"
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
            say "the job is not running and was not seen running; the VM is left as it is (see $LOG)"
            notify "the job is not running"
            exit 1
        fi
        pull
        if all_here; then
            status=$(job_status)
            if [ -n "$status" ] && [ "$status" != 0 ]; then
                say "the job failed (exit $status); its log is $DIR/gen_$SESSION.log"
                notify "the job failed (exit $status)"
                if [ "$STOP" != 0 ]; then
                    say "stopping the VM"
                    colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
                fi
                exit "$status"
            fi
            if [ "$STOP" = 0 ]; then
                say "the job has ended and every done shard is here; the VM is left running (STOP=0)"
                notify "job done, shards here, VM left running"
            else
                say "the job has ended and every done shard is here; stopping the VM"
                colab_cmd 120 stop -s "$SESSION" | tee -a "$LOG"
                notify "job done, shards here, VM stopped"
            fi
            exit 0
        fi
        say "the job has ended but not every shard is here yet; trying again next round"
        [ "$idle" -eq 4 ] && notify "the job has ended but pulling fails"
    elif [ $((n % PULL_EVERY)) -eq 0 ]; then
        pull
    fi
    sleep "$POLL_S"
done
