"""How the fix set on the Colab VM is going (scripts/colab_fix_start.py): the stages done so far with their counts, the end
of the log, the GPU, whether the pipeline still goes, and what it has packed. From the Mac (scripts/colab_fix_watch.sh runs
it every few minutes, which also keeps the VM from being reclaimed):

    colab exec -s fix --env RUN=fix_545m -f scripts/colab_fix_tail.py
"""
import json
import os
import re
import subprocess

LOG = "/content/fix.log"
PIPELINE = "/content/fix_pipeline.sh"
RUN = os.environ.get("RUN", "fix_545m")
PROGRESS = f"/content/mathlm/out/{RUN}/progress.jsonl"
OUTPUTS = f"{os.environ.get('DRIVE', '/content/io')}/fix_outputs.tar"

try:
    for line in open(PROGRESS):
        r = json.loads(line)
        print(f"stage {r.pop('stage')}: " + ", ".join(f"{k} {v}" for k, v in r.items())[:400])
except FileNotFoundError:
    print(f"no {PROGRESS} yet")
try:
    with open(LOG, errors="replace", newline="") as f:
        lines = [line.split("\r")[-1].rstrip() for line in f.read().split("\n")]
    lines = [line for line in lines if line.strip()]
    print("\n".join(line[:300] for line in lines[-10:]))
    stages = [line for line in lines if line.startswith("== ")]
    if stages and stages[-1] not in lines[-10:]:
        print(stages[-1])
    streams = [line for line in lines if line.startswith("stream: ")]
    if streams and streams[-1] not in lines[-10:]:
        print(streams[-1][:300])
    ended = [line for line in lines if re.match(r"^pipeline exit \d+$", line)]
    if ended and ended[-1] not in lines[-10:]:
        print(ended[-1])
except FileNotFoundError:
    print(f"no {LOG} yet")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
running = subprocess.run(["pgrep", "-f", PIPELINE], capture_output=True, text=True).stdout.split()
print("the run is going" if running else "the run is not going")
if os.path.isfile(OUTPUTS):
    print(f"outputs packed: {OUTPUTS}, {os.path.getsize(OUTPUTS) / 2**20:.1f} MiB")
