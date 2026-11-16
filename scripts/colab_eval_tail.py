"""How the evaluation on the Colab VM is going (scripts/colab_eval_start.py): the results so far, the end of the log, the GPU,
whether the evaluation still runs, how it ended, and what it has packed. From the Mac (scripts/colab_eval_watch.sh runs it
every few minutes, which also keeps the VM from being reclaimed):

    colab exec -s ev -f scripts/colab_eval_tail.py
"""
import os
import re
import subprocess

LOG = "/content/eval.log"
PIPELINE = "/content/eval_pipeline.sh"
OUTPUTS = f"{os.environ.get('DRIVE', '/content/io')}/eval_outputs.tar"

try:
    with open(LOG, errors="replace", newline="") as f:          # newline="": a progress bar's \r stays in its line
        lines = [line.split("\r")[-1].rstrip() for line in f.read().split("\n")]     # and only its last state is kept
    lines = [line for line in lines if line.strip()]
    results = [line for line in lines if re.match(r"^\[[^\]]+\] \S+ (chat|base): ", line)]
    if results:
        print("results so far:\n  " + "\n  ".join(results))
    print("\n".join(line[:300] for line in lines[-12:]))
    ended = [line for line in lines if re.match(r"^pipeline exit \d+$", line)]
    if ended and ended[-1] not in lines[-12:]:
        print(ended[-1])
except FileNotFoundError:
    print(f"no {LOG} yet")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
running = subprocess.run(["pgrep", "-f", PIPELINE], capture_output=True, text=True).stdout.split()
print("the evaluation is running" if running else "the evaluation is not running")
if os.path.isfile(OUTPUTS):
    print(f"outputs packed: {OUTPUTS}, {os.path.getsize(OUTPUTS) / 2**20:.1f} MiB")
