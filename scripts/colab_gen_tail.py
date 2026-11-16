"""How the generation on the Colab VM is going: the last progress lines of the log, the GPU, whether gen_corpus still
runs, and what the done shards hold. scripts/colab_gen_watch.sh runs it every 5 minutes, which also keeps the VM alive; by
hand, from the Mac:

    colab exec -s gen1 -f scripts/colab_gen_tail.py                    # the corpus
    colab exec -s gen1 --env JOB=stage1 -f scripts/colab_gen_tail.py   # stage1 + dev
    colab exec -s stu --env JOB=student -f scripts/colab_gen_tail.py   # the student's samples (STUDENT as in the start script)
    colab exec -s cont --env JOB=cont -f scripts/colab_gen_tail.py     # the cut solutions written on (JOB=new: the new problems,
                                                                       # JOB=tail: unsolved problems sampled again)

JOB, STUDENT and DRIVE are the start script's. DRIVE, when unset, is /content/drive/MyDrive/mathlm/gen if it exists, else
/content/io. The job counts as running from its start to the end of its command, so also while it installs or checks.
"""
import glob
import json
import os
import subprocess

STUDENT = os.environ.get("STUDENT", "midtrain2_545m")
JOBS = {"corpus": ("out", "/content/gen.log"), "stage1": ("out_stage1", "/content/gen_stage1.log"),
        "student": (f"out_{STUDENT}", f"/content/gen_{STUDENT}.log"),
        "cont": ("out_cont", "/content/gen_cont.log"), "new": ("out_new", "/content/gen_new.log"),
        "tail": ("out_tail", "/content/gen_tail.log"),
        "pilot9b": ("out_pilot9b", "/content/gen_pilot9b.log"), "tail9b": ("out_tail9b", "/content/gen_tail9b.log"),
        "expr9b": ("out_expr9b", "/content/gen_expr9b.log")}                                      # as in the start script
JOB = os.environ.get("JOB", "corpus")
DRIVE = os.environ.get("DRIVE") or next(
    (d for d in ("/content/drive/MyDrive/mathlm/gen", "/content/io") if os.path.isdir(d)), "/content/io")
OUT = f"{DRIVE}/{JOBS[JOB][0]}"
LOG = JOBS[JOB][1]
try:
    with open(LOG, errors="replace") as f:
        lines = f.read().splitlines()
    marks = ("shard", "worker", "target", "rows in", "problems in", "stream", " h of generation", "Error", "Traceback",
             "== check", " chat: ", "same answer", "FAILED", "pipeline exit")          # the student job's check, and how a job ended
    keep = [ln for ln in lines if any(k in ln for k in marks)]
    print("\n".join(keep[-20:]) or "\n".join(lines[-15:]))
except FileNotFoundError:
    print(f"no {LOG} yet")
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())
except FileNotFoundError:
    print("no nvidia-smi here")
done = []
for p in sorted(glob.glob(f"{OUT}/shard_*.done")):
    with open(p) as f:
        done.append(json.load(f))
if done:
    samples = sum(d["samples"] for d in done)
    new = sum(d["new_tokens"] for d in done)
    if all("started" in d for d in done):            # the stream engine's shards overlap in time: take the span
        wall = max(d["ended"] for d in done) - min(d["started"] for d in done)
    else:
        wall = sum(d.get("generate_s", 0) for d in done)
    print(f"{JOB}: {len(done)} shards done: {sum(d['problems'] for d in done):,} problems, {samples:,} samples, "
          f"{sum(d['correct'] for d in done) / samples:.1%} correct, {sum(d['cut_at_limit'] for d in done) / samples:.1%} cut, "
          + (f"{sum(d.get('loops', 0) for d in done) / samples:.1%} stopped in a loop, " if any("loops" in d for d in done) else "")
          + f"{sum(d['kept_tokens'] for d in done):,} kept tokens of {new:,} generated"
          + (f", {new / wall:,.0f} tokens/s" if wall else "")
          + (f", {sum(d['same_tokens'] * d['samples'] for d in done) / samples:.1%} of samples keep their tokens when tokenized again"
             if all("same_tokens" in d for d in done) else ""))
running = subprocess.run(["pgrep", "-f", "mathlm.data.gen_corpus"], capture_output=True, text=True).stdout.split()
print("gen_corpus is running" if running else "gen_corpus is not running")
