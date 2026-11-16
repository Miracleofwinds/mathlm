"""Evaluate students in vLLM on a Colab VM and return; the evaluation goes on there. Usually run by
scripts/colab_eval_watch.sh, which uploads the inputs and keeps the VM alive; by hand it is sent from the Mac, where it is
read, so it need not be on the VM:

    colab exec -s ev --timeout 120 --env DRIVE=/content/io --env MODELS=midtrain3_545m,midtrain2_545m -f scripts/colab_eval_start.py

Each of MODELS (runs of out/, default midtrain3_545m then midtrain2_545m) answers the test sets of TASKS (default GSM8K and
MATH-500) and the problem files of PROBLEMS (default dev.jsonl, the pool's 5,000 held-out problems, and webinstruct_dev.jsonl,
WebInstruct's shard 20, which no teacher wrote on) with mathlm/eval/run_eval.py --backend vllm: chat mode, greedy, up to
MAX_NEW (3584) new tokens in a CTX-token context (4096, the students' training window), so a prompt longer than CTX - MAX_NEW
leaves its answer less room. WebInstruct's answers are graded within their rel_tol, as when the corpus was graded. The
models run one after the other; each one's results go to results/NAME_vllmMAX_NEW/ with its lines of results/summary.jsonl,
and DRIVE/eval_outputs.tar is packed again after each, so it holds every model done so far. A model whose results are
complete is skipped when the evaluation is started again on the same VM.

DRIVE (default /content/io) must hold mathlm_code.tgz, the problem files, and NAME_hf.tar for each model, its hf directory
(`tar cf - -C out/NAME hf`). The job installs VLLM (default vllm==0.33.0, the vLLM of the student job of 2026-11-11, when
the students first ran in it and matched transformers), math-verify and datasets (GSM8K and MATH-500 come from the Hugging
Face hub), then fixes vLLM's GDN prefill for the students' keys, which are smaller than their values, and checks it on the
GPU at their sizes (scripts/patch_vllm_gdn.py). Its log is /content/eval.log and ends with "pipeline exit N". Watch it with
scripts/colab_eval_tail.py. DRY=1 prints the pipeline and does nothing else.
"""
import os
import re
import shlex
import subprocess
import sys


def words(name: str, default: str) -> list[str]:
    return [w for w in re.split(r"[,\s]+", os.environ.get(name, default)) if w]


DRIVE = os.environ.get("DRIVE", "/content/io")
MODELS = words("MODELS", "midtrain3_545m,midtrain2_545m")
PROBLEMS = words("PROBLEMS", "dev.jsonl,webinstruct_dev.jsonl")
TASKS = words("TASKS", "gsm8k,math500")
MAX_NEW = os.environ.get("MAX_NEW", "3584")
CTX = os.environ.get("CTX", "4096")
VLLM = os.environ.get("VLLM", "vllm==0.33.0")
DRY = os.environ.get("DRY") == "1"
LOG = "/content/eval.log"
PIPELINE = "/content/eval_pipeline.sh"
OUTPUTS = f"{DRIVE}/eval_outputs.tar"
SETS = "data/eval_sets"                     # where the problem files go in the repo; run_eval names a task after its file
q = shlex.quote
py = q(sys.executable)                      # the VM's Python, which `uv pip install --system` installs into

if not MODELS or not (TASKS or PROBLEMS):
    raise SystemExit("MODELS and at least one of TASKS and PROBLEMS must name something")
if int(MAX_NEW) >= int(CTX):
    raise SystemExit(f"MAX_NEW={MAX_NEW} leaves no room for a prompt in CTX={CTX}")
needs = ["mathlm_code.tgz", *PROBLEMS, *(f"{m}_hf.tar" for m in MODELS)]
if not DRY:
    running = subprocess.run(["pgrep", "-f", PIPELINE], capture_output=True, text=True).stdout.split()
    if running:
        raise SystemExit(f"the evaluation is already running (pid {' '.join(running)}); see {LOG}")
    missing = [n for n in needs if not os.path.isfile(f"{DRIVE}/{n}")]
    if missing:
        raise SystemExit(f"missing in {DRIVE}: {', '.join(missing)}; upload them first")

n_sets = len(TASKS) + len(PROBLEMS)
problems = " ".join(q(f"{SETS}/{p}") for p in PROBLEMS)
install = (f"(command -v uv >/dev/null && uv pip install --system -q -U {q(VLLM)} math-verify datasets) || "
           f"{py} -m pip install -q -U {q(VLLM)} math-verify datasets")
lines = [
    "set -euo pipefail",
    "export TOKENIZERS_PARALLELISM=false",
    "mkdir -p /content/mathlm /content/students && cd /content/mathlm",
    f"tar xzf {q(DRIVE)}/mathlm_code.tgz",
    f"mkdir -p {SETS} && cp {' '.join(q(f'{DRIVE}/{p}') for p in PROBLEMS)} {SETS}/" if PROBLEMS else ":",
]
for m in MODELS:
    lines.append(f"[ -f /content/students/{q(m)}/hf/model.safetensors ] || "
                 f"{{ mkdir -p /content/students/{q(m)} && tar xf {q(DRIVE)}/{q(m)}_hf.tar -C /content/students/{q(m)}; }}")
lines += [
    f"echo \"== $(date '+%F %T') installing {VLLM}, math-verify and datasets\"",
    install,
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
    f"{py} scripts/patch_vllm_gdn.py --model /content/students/{q(MODELS[0])}/hf",     # before anything imports vLLM
    f"{py} -c 'import vllm, torch; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__)'",
]
done = []
for m in MODELS:
    tag = f"{m}_vllm{MAX_NEW}"
    done.append(f"results/{tag}")
    run = (f"{py} -m mathlm.eval.run_eval --model /content/students/{q(m)}/hf --tag {q(tag)} --mode chat --backend vllm "
           f"--max-new-tokens {q(MAX_NEW)} --max-model-len {q(CTX)}"
           + (f" --tasks {' '.join(q(t) for t in TASKS)}" if TASKS else "") + (f" --problems {problems}" if PROBLEMS else ""))
    lines += [
        f"if [ -f results/{q(tag)}/summary.jsonl ] && [ \"$(wc -l < results/{q(tag)}/summary.jsonl)\" -ge {n_sets} ]; then",
        f"    echo \"== {tag} is done already\"",
        "else",
        f"    echo \"== $(date '+%F %T') {m}: {', '.join(TASKS + PROBLEMS)}, up to {MAX_NEW} new tokens\"",
        f"    {run}",
        f"    grep -F '\"tag\": \"{tag}\"' results/summary.jsonl | tail -n {n_sets} > results/{q(tag)}/summary.jsonl",
        "fi",
        # results/ holds only what this job wrote: the code archive has none
        f"tar cf {q(OUTPUTS)}.part {' '.join(q(d) for d in done)} && mv {q(OUTPUTS)}.part {q(OUTPUTS)}",
        f"echo \"packed {' '.join(done)} into {OUTPUTS}\"",
    ]
lines.append("echo \"== $(date '+%F %T') all done\"")
script = "\n".join(lines) + "\n"
if DRY:
    print(script)
    raise SystemExit(0)
with open(PIPELINE, "w") as f:
    f.write(script)
subprocess.Popen(f"( bash {PIPELINE} ) >> {LOG} 2>&1; echo \"pipeline exit $?\" >> {LOG}", shell=True,
                 start_new_session=True)
print(f"started the evaluation of {', '.join(MODELS)} on {', '.join(TASKS + PROBLEMS)}; log in {LOG}, results packed into "
      f"{OUTPUTS}", flush=True)
