"""How the RL run on the Colab VM is going (scripts/colab_rl_start.py): the last training rows in short, the end of the log,
the GPU, whether the run still goes, how it ended, and what it has packed. From the Mac (scripts/colab_rl_watch.sh runs it
every few minutes, which also keeps the VM from being reclaimed):

    colab exec -s rl -f scripts/colab_rl_tail.py
"""
import json
import os
import re
import subprocess

LOG = "/content/rl.log"
PIPELINE = "/content/rl_pipeline.sh"
RUN = os.environ.get("RUN", "rl_prm_545m")
ROWS = f"/content/mathlm/out/{RUN}/log.jsonl"
OUTPUTS = f"{os.environ.get('DRIVE', '/content/io')}/rl_outputs.tar"
SHOW = ("reward", "acc", "invalid", "loop", "tokens", "signal", "all_wrong", "right_flagged", "wrong_located", "invalid_located",
        "tok_down", "nll", "lp_diff", "tis_mean", "grad_norm", "x_eligible", "x_rescued", "x_acc", "g_ok1", "g_leak1", "g_fail1",
        "g_err", "sft_n", "sft_nll", "t_sample", "t_judge", "t_guide", "t_xsample", "t_xjudge", "t_train", "gpu_gb")

try:
    rows = [json.loads(line) for line in open(ROWS)]
    for r in [r for r in rows if "eval/dev_acc" in r][-2:]:
        print(f"eval at step {r['step']}: dev acc {r['eval/dev_acc']:.3f}, {r['eval/dev_tokens']:.0f} tokens, "
              f"cut {r['eval/dev_cut']:.3f}, loop {r['eval/dev_loop']:.3f}")
    for r in [r for r in rows if "reward" in r][-3:]:
        print(f"step {r['step']}: " + " ".join(f"{k}={r[k]:.3g}" for k in SHOW if k in r))
except FileNotFoundError:
    print(f"no {ROWS} yet")
try:
    with open(LOG, errors="replace", newline="") as f:
        lines = [line.split("\r")[-1].rstrip() for line in f.read().split("\n")]
    lines = [line for line in lines if line.strip() and not line.startswith(("lr=", "eval/"))]
    print("\n".join(line[:300] for line in lines[-10:]))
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
