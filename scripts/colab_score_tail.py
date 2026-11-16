"""How the teacher pass on the Colab VM is going (scripts/colab_score_start.py): the last lines of its log, the GPU, the parts
done in each split, and whether the pipeline still runs. scripts/colab_score_watch.sh runs it every 5 minutes, which also keeps
the VM alive; by hand, from the Mac:

    colab exec -s st1 -f scripts/colab_score_tail.py

CONTENT and DRIVE are the start script's.
"""
import glob
import json
import os
import subprocess

CONTENT = os.environ.get("CONTENT", "/content")
DRIVE = os.environ.get("DRIVE", f"{CONTENT}/io")
LOG = f"{CONTENT}/score.log"
SCRIPT = f"{CONTENT}/score_pipeline.sh"
SCORES = f"{DRIVE}/scores" if os.environ.get("JOB", "stage1") == "stage1" else \
    f"{DRIVE}/scores_{os.environ.get('STUDENT', 'midtrain2_545m')}"
try:
    with open(LOG, errors="replace") as f:
        lines = f.read().splitlines()
    keys = ("== ", "part ", "rows from", "teacher Qwen", "tokens/s", "dev check", "process(es)", "replaced torch", "pipeline exit",
            "Error", "Traceback", "ok", "FAIL")         # JOB and STUDENT, as the start script's, say which scores to count
    keep = [ln for ln in lines if any(k in ln for k in keys)]
    print("\n".join(keep[-12:]) or "\n".join(lines[-12:]))
except FileNotFoundError:
    print(f"no {LOG} yet")
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())
except FileNotFoundError:
    print("no nvidia-smi here")
for split in ("dev", "train"):
    done = []
    for p in sorted(glob.glob(f"{SCORES}/{split}/part_*.done")):
        with open(p) as f:
            done.append(json.load(f))
    if done:
        seconds = sum(d["seconds"] for d in done)
        print(f"{split}: {len(done)} parts done, {sum(d['rows'] for d in done):,} rows, "
              f"{sum(d['positions'] for d in done):,} positions, {sum(d.get('bytes', 0) for d in done) / 1e9:.2f} GB, "
              f"{sum(d['teacher_tokens'] for d in done) / max(seconds, 1e-9):,.0f} teacher tokens/s per process")
running = subprocess.run(["pgrep", "-f", f"bash {SCRIPT}"], capture_output=True, text=True).stdout.split()
print("the teacher pass is running" if running else "the teacher pass is not running")
