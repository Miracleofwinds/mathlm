#!/usr/bin/env bash
# Copy the finished shards of the Colab generation (scripts/colab_gen_start.py) to this machine over ssh: only those
# not here yet, plus the VM's log. Safe to run at any time and again; with MINUTES it repeats until Ctrl-C.
#
#   SESSION=gen1 bash scripts/colab_gen_pull.sh                    # the corpus from the VM of colab session gen1, once
#   SESSION=gen2 JOB=stage1 bash scripts/colab_gen_pull.sh 15      # stage1 + dev from session gen2, every 15 minutes
#   SESSION=stu JOB=student bash scripts/colab_gen_pull.sh         # the student's samples, into data/stage2/STUDENT/out
# scripts/colab_gen_watch.sh runs it every 30 minutes and once more when the job ends.
#
# SESSION names the VM by its colab session, reached through `colab ssh --proxy-mode` (it needs ~/.ssh/id_ed25519; COLAB is
# the colab command); the VM's log then lands here as gen_SESSION.log. Without SESSION, HOST (default colab-gen) is an ssh
# alias for the VM set up in ~/.ssh/config, and the log lands as gen.log:
#   Host colab-gen
#     HostName colab-runtime
#     User root
#     ProxyCommand ~/.local/bin/colab ssh --proxy-mode -s gen
#     StrictHostKeyChecking no
#     UserKnownHostsFile /dev/null
# JOB (corpus, stage1, student, cont, new, tail, pilot9b, tail9b or expr9b, as in scripts/colab_gen_start.py) sets REMOTE, the VM's out dir (/content/io/out, out_stage1
# or out_STUDENT), REMOTE_LOG, the job's log there, and DEST, the local out dir (data/corpus/qwen35_4b/out,
# data/stage1/qwen35_4b/out or data/stage2/STUDENT/out; STUDENT defaults to midtrain2_545m); each can also be set itself. The log lands next to DEST, replaced on every pull. A shard is here once its .done file is, and
# that is moved in last, after both files have been checked, so an interrupted pull leaves no half shard behind.
set -uo pipefail
JOB=${JOB:-corpus}
STUDENT=${STUDENT:-midtrain2_545m}
case "$JOB" in
    corpus) remote=/content/io/out; remote_log=/content/gen.log; dest=data/corpus/qwen35_4b/out ;;
    stage1) remote=/content/io/out_stage1; remote_log=/content/gen_stage1.log; dest=data/stage1/qwen35_4b/out ;;
    student) remote=/content/io/out_$STUDENT; remote_log=/content/gen_$STUDENT.log; dest=data/stage2/$STUDENT/out ;;
    cont) remote=/content/io/out_cont; remote_log=/content/gen_cont.log; dest=data/corpus/qwen35_4b_cont/out ;;
    new) remote=/content/io/out_new; remote_log=/content/gen_new.log; dest=data/corpus/qwen35_4b_new/out ;;
    tail) remote=/content/io/out_tail; remote_log=/content/gen_tail.log; dest=data/corpus/qwen35_4b_tail/out ;;
    pilot9b) remote=/content/io/out_pilot9b; remote_log=/content/gen_pilot9b.log; dest=data/corpus/qwen35_9b_pilot/out ;;
    tail9b) remote=/content/io/out_tail9b; remote_log=/content/gen_tail9b.log; dest=data/corpus/qwen35_9b_tail/out ;;
    expr9b) remote=/content/io/out_expr9b; remote_log=/content/gen_expr9b.log; dest=data/corpus/qwen35_9b_expr/out ;;
    *) echo "JOB=$JOB: choose corpus, stage1, student, cont, new, tail, pilot9b, tail9b or expr9b" >&2; exit 2 ;;
esac
SESSION=${SESSION:-}
HOST=${HOST:-colab-gen}
COLAB=${COLAB:-$(command -v colab || echo "$HOME/.local/bin/colab")}
REMOTE=${REMOTE:-$remote}
REMOTE_LOG=${REMOTE_LOG:-$remote_log}
DEST=${DEST:-$dest}
LOCAL_LOG=$DEST/../gen${SESSION:+_$SESSION}.log
EVERY=${1:-0}
mkdir -p "$DEST" || exit 1

if [ -n "$SESSION" ]; then
    rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=no \
                 -o UserKnownHostsFile=/dev/null -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION" root@colab-runtime "$@"; }
else
    rssh() { ssh -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$HOST" "$@"; }
fi

pull_once() {
    local names f s files n_new n_ok tmp
    names=$(rssh "ls -1 '$REMOTE' 2>/dev/null; true") || return 1
    files=""
    n_new=0
    for f in $(printf '%s\n' "$names" | grep -E '^shard_[0-9]+\.done$'); do
        if [ ! -f "$DEST/$f" ]; then
            files="$files ${f%.done}.jsonl.gz $f"
            n_new=$((n_new + 1))
        fi
    done
    tmp=$(mktemp -d "$DEST/.pull.XXXXXX") || return 1
    n_ok=0
    if [ "$n_new" -gt 0 ]; then
        if ! rssh "cd '$REMOTE' && tar cf - $files" | tar xf - -C "$tmp"; then
            rm -rf "$tmp"
            return 1
        fi
        for f in $files; do
            case "$f" in *.done) ;; *) continue ;; esac
            s=${f%.done}
            if gzip -t "$tmp/$s.jsonl.gz" 2>/dev/null &&
                python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$tmp/$f" 2>/dev/null; then
                mv "$tmp/$s.jsonl.gz" "$DEST/" && mv "$tmp/$f" "$DEST/" && n_ok=$((n_ok + 1))
            else
                echo "$s did not arrive whole; it is tried again next time" >&2
            fi
        done
    fi
    if rssh "cat '$REMOTE_LOG'" > "$tmp/gen.log" 2>/dev/null; then
        mv "$tmp/gen.log" "$LOCAL_LOG"
    fi
    rm -rf "$tmp"
    printf '%s  pulled %d new shard(s)' "$(date '+%H:%M')" "$n_ok"
    python3 - "$DEST" <<'EOF'
import glob, json, sys
d = [json.load(open(p)) for p in glob.glob(f"{sys.argv[1]}/shard_*.done")]
s = sum(x["samples"] for x in d)
print(f"; here {len(d)} shards, {sum(x['problems'] for x in d):,} problems, "
      + (f"{sum(x['correct'] for x in d) / s:.1%} correct, " if s else "")
      + (f"{sum(x.get('loops', 0) for x in d) / s:.1%} stopped in a loop, " if s and any("loops" in x for x in d) else "")
      + f"{sum(x['kept_tokens'] for x in d):,} kept tokens")
EOF
    if [ -f "$LOCAL_LOG" ]; then
        grep -a '^shard [0-9]*:' "$LOCAL_LOG" | tail -1 | sed 's/^/       VM: /'
    fi
    return 0
}

while :; do
    pull_once
    status=$?
    [ "$status" -eq 0 ] || echo "$(date '+%H:%M')  pull failed: is the VM still there? (colab sessions)" >&2
    [ "$EVERY" -gt 0 ] || exit "$status"
    sleep $((EVERY * 60))
done
