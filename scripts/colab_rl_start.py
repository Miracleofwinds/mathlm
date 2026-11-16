"""Start the GRPO run (mathlm/train/rl.py) on a Colab VM and return; the run goes on there. Usually run by
scripts/colab_rl_watch.sh, which uploads the inputs and keeps the VM alive; by hand it is sent from the Mac:

    colab exec -s rl --timeout 120 --env DRIVE=/content/io -f scripts/colab_rl_start.py

DRIVE (default /content/io) must hold mathlm_code.tgz, STUDENT_hf.tar (`tar cf - -C out/STUDENT hf`), stage2.jsonl and
dev.jsonl. The job installs VLLM (default vllm==0.33.0, the vLLM the students have run in since 2026-11-11) with math-verify,
then the training kernel's package (flash-linear-attention and fla-core 0.6.0, as on NSCC) without their dependencies, so the
torch vLLM brought stays. It fixes vLLM's GDN prefill for the students' keys (scripts/patch_vllm_gdn.py), downloads the judge
(JUDGE, default Qwen/Qwen3.5-9B) before training starts, and runs CONFIG (default configs/rl_prm_545m.yaml) with model and
out_dir set for the VM (out/RUN, RUN default rl_prm_545m) plus the `key=value` settings of SET (spaces between them). Then
out/RUN (log.jsonl, config.json, eval/, samples/, hf/) is packed into DRIVE/rl_outputs.tar, and, unless EVAL=0, the final
export answers GSM8K, MATH-500 and the whole dev set as midtrain3 did in scripts/colab_eval_start.py (run_eval, chat mode,
vLLM, greedy, up to MAX_NEW=3584 new tokens in a CTX=4096 context, results in results/RUN_vllmMAX_NEW/, to pair with
results/midtrain3_545m_vllm3584/), within an hour, and the archive is packed again with those results; a failed evaluation
leaves the archive as it was. Unless HELDOUT=0, the final export then answers B0's held-out problems (the last 1,200 of the
seed-1 order, 8 answers each at temperature 1, guide_pilot's sample stage with configs/guide_b0.yaml) into out/RUN/heldout,
and the archive is packed again. The log is /content/rl.log and ends with "pipeline exit N"; scripts/colab_rl_tail.py shows
how it goes. DRY=1 prints the pipeline and does nothing else.

When the run's extra_mode (CONFIG with SET) is guide (B1), the 9B (JUDGE) is first started as vLLM's OpenAI-compatible
server on 127.0.0.1:GUIDE_PORT (default 8100, the config's guide_url), in fp8 with an fp8 KV cache as B0 generated, with
GUIDE_MEM (default 0.2) of the GPU's memory and a GUIDE_LEN (default 6144) token context, before the run's own vLLM takes
its share; its log is /content/guide_server.log. It is stopped when training ends, before the evaluations, and when the
pipeline fails.
"""
import json
import os
import shlex
import subprocess
import sys

DRIVE = os.environ.get("DRIVE", "/content/io")
STUDENT = os.environ.get("STUDENT", "midtrain3_545m")
RUN = os.environ.get("RUN", "rl_prm_545m")
CONFIG = os.environ.get("CONFIG", "configs/rl_prm_545m.yaml")
JUDGE = os.environ.get("JUDGE", "Qwen/Qwen3.5-9B")
SET = os.environ.get("SET", "").split()
VLLM = os.environ.get("VLLM", "vllm==0.33.0")
FLA = os.environ.get("FLA", "flash-linear-attention==0.6.0 fla-core==0.6.0")
EVAL = os.environ.get("EVAL", "1") != "0"
HELDOUT = os.environ.get("HELDOUT", "1") != "0"
GUIDE_PORT = os.environ.get("GUIDE_PORT", "8100")
GUIDE_MEM = os.environ.get("GUIDE_MEM", "0.2")
GUIDE_LEN = os.environ.get("GUIDE_LEN", "6144")
MAX_NEW = os.environ.get("MAX_NEW", "3584")
CTX = os.environ.get("CTX", "4096")
TAG = f"{RUN}_vllm{MAX_NEW}"
DRY = os.environ.get("DRY") == "1"
LOG = "/content/rl.log"
PIPELINE = "/content/rl_pipeline.sh"
OUTPUTS = f"{DRIVE}/rl_outputs.tar"
q = shlex.quote
py = q(sys.executable)

needs = ["mathlm_code.tgz", f"{STUDENT}_hf.tar", "stage2.jsonl", "dev.jsonl"]
if not DRY:
    running = subprocess.run(["pgrep", "-f", PIPELINE], capture_output=True, text=True).stdout.split()
    if running:
        raise SystemExit(f"the run is already going (pid {' '.join(running)}); see {LOG}")
    missing = [n for n in needs if not os.path.isfile(f"{DRIVE}/{n}")]
    if missing:
        raise SystemExit(f"missing in {DRIVE}: {', '.join(missing)}; upload them first")
    if os.path.exists(OUTPUTS):
        os.rename(OUTPUTS, OUTPUTS + ".old")

pip = f"(command -v uv >/dev/null && uv pip install --system -q {{}}) || {py} -m pip install -q {{}}"
sets = " ".join(f"--set {q(s)}" for s in [f"model=/content/students/{STUDENT}/hf", f"out_dir=out/{RUN}", f"judge={JUDGE}", *SET])
lines = [
    "set -euo pipefail",
    "export TOKENIZERS_PARALLELISM=false",
    "mkdir -p /content/mathlm /content/students && cd /content/mathlm",
    f"tar xzf {q(DRIVE)}/mathlm_code.tgz",
    f"mkdir -p data/pool && cp {q(DRIVE)}/stage2.jsonl {q(DRIVE)}/dev.jsonl data/pool/",
    f"[ -f /content/students/{q(STUDENT)}/hf/model.safetensors ] || {{ mkdir -p /content/students/{q(STUDENT)} && "
    f"tar xf {q(DRIVE)}/{q(STUDENT)}_hf.tar -C /content/students/{q(STUDENT)}; }}",
    f"echo \"== $(date '+%F %T') installing {VLLM}, math-verify, einops, datasets; then {FLA} without dependencies\"",
    pip.format(f"-U {q(VLLM)} math-verify einops datasets", f"-U {q(VLLM)} math-verify einops datasets"),
    pip.format(f"--no-deps {FLA}", f"--no-deps {FLA}"),
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
    f"{py} scripts/patch_vllm_gdn.py --model /content/students/{q(STUDENT)}/hf",      # before anything imports vLLM
    f"{py} -c 'import vllm, torch, fla; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__, \"fla\", fla.__version__)'",
    f"echo \"== $(date '+%F %T') downloading the judge {JUDGE}\"",
    f"{py} -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' {q(JUDGE)}",
    # B1's guided arm: the 9B as a vLLM server next to the run, started before the run's own vLLM takes its share
    f"MODE=$({py} -c 'import sys; from mathlm.train.common import load_config; from mathlm.train.rl import RLConfig; "
    f"print(load_config(RLConfig, sys.argv[1], sys.argv[2:]).extra_mode)' {q(CONFIG)} {' '.join(q(x) for x in SET)})",
    "GUIDE_PID=\"\"",
    "stop_guide() { if [ -n \"$GUIDE_PID\" ]; then kill \"$GUIDE_PID\" 2>/dev/null || true; "
    "for i in $(seq 1 30); do kill -0 \"$GUIDE_PID\" 2>/dev/null || break; sleep 2; done; "
    "pkill -9 -f 'vllm serve' 2>/dev/null || true; GUIDE_PID=\"\"; sleep 5; echo \"stopped the guide server\"; fi; }",
    "trap stop_guide EXIT",
    'if [ "$MODE" = guide ]; then',
    f"    echo \"== $(date '+%F %T') starting the guide server: {JUDGE}, fp8, {GUIDE_MEM} of the GPU, port {GUIDE_PORT}\"",
    f"    nohup vllm serve {q(JUDGE)} --served-model-name guide --host 127.0.0.1 --port {q(GUIDE_PORT)} --dtype bfloat16 "
    f"--quantization fp8 --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 --max-model-len {q(GUIDE_LEN)} "
    f"--max-num-seqs 64 --gpu-memory-utilization {q(GUIDE_MEM)} "
    f"--limit-mm-per-prompt {q(json.dumps({'image': 0, 'video': 0}))} --seed 0 > /content/guide_server.log 2>&1 &",
    "    GUIDE_PID=$!",
    "    for i in $(seq 1 120); do",
    f"        if curl -sf http://127.0.0.1:{q(GUIDE_PORT)}/health > /dev/null; then break; fi",
    "        if ! kill -0 \"$GUIDE_PID\" 2>/dev/null; then echo \"the guide server died:\"; tail -n 60 /content/guide_server.log; "
    "exit 1; fi",
    "        sleep 5",
    "    done",
    f"    curl -sf http://127.0.0.1:{q(GUIDE_PORT)}/health > /dev/null || {{ echo \"the guide server did not come up in 10 "
    "minutes:\"; tail -n 60 /content/guide_server.log; exit 1; }",
    "    echo \"guide server up; GPU memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)\"",
    "fi",
    f"echo \"== $(date '+%F %T') training: {CONFIG} {' '.join(SET)}\"",
    f"{py} -m mathlm.train.rl {q(CONFIG)} {sets}",
    "stop_guide",
    f"tar cf {q(OUTPUTS)}.part out/{q(RUN)} && mv {q(OUTPUTS)}.part {q(OUTPUTS)}",
    f"echo \"packed out/{RUN} into {OUTPUTS}\"",
]
if EVAL:
    run = (f"timeout 3600 {py} -m mathlm.eval.run_eval --model out/{q(RUN)}/hf --tag {q(TAG)} --mode chat --backend vllm "
           f"--max-new-tokens {q(MAX_NEW)} --max-model-len {q(CTX)} --tasks gsm8k math500 --problems data/pool/dev.jsonl")
    lines += [
        f"echo \"== $(date '+%F %T') final evaluation of out/{RUN}/hf: gsm8k, math500, dev, up to {MAX_NEW} new tokens\"",
        f"if [ -f out/{q(RUN)}/hf/model.safetensors ] && {run}; then",
        f"    grep -F '\"tag\": \"{TAG}\"' results/summary.jsonl | tail -n 3 > results/{q(TAG)}/summary.jsonl",
        f"    tar cf {q(OUTPUTS)}.part out/{q(RUN)} results/{q(TAG)} && mv {q(OUTPUTS)}.part {q(OUTPUTS)}",
        f"    echo \"packed out/{RUN} and results/{TAG} into {OUTPUTS}\"",
        "else",
        f"    echo \"the final evaluation failed or had no export; {OUTPUTS} holds the training only\"",
        "fi",
    ]
if HELDOUT:
    pack = f"tar cf {q(OUTPUTS)}.part out/{q(RUN)} $([ -d results/{q(TAG)} ] && echo results/{q(TAG)}) && mv {q(OUTPUTS)}.part {q(OUTPUTS)}"
    lines += [
        f"echo \"== $(date '+%F %T') held-out: B0's 1,200 problems, 8 answers each at temperature 1, by out/{RUN}/hf\"",
        f"if [ -f out/{q(RUN)}/hf/model.safetensors ] && timeout 1800 {py} -m mathlm.train.guide_pilot configs/guide_b0.yaml "
        f"--stage sample --set student=out/{q(RUN)}/hf --set out_dir=out/{q(RUN)}/heldout; then",
        f"    {pack}",
        f"    echo \"packed out/{RUN}/heldout too: $(cat out/{q(RUN)}/heldout/progress.jsonl)\"",
        "else",
        "    echo \"the held-out evaluation failed or had no export\"",
        "fi",
    ]
lines.append("echo \"== $(date '+%F %T') all done\"")
script = "\n".join(lines) + "\n"
if DRY:
    print(script)
    raise SystemExit(0)
with open(PIPELINE, "w") as f:
    f.write(script)
subprocess.Popen(f"( bash {PIPELINE} ) >> {LOG} 2>&1; echo \"pipeline exit $?\" >> {LOG}", shell=True, start_new_session=True)
print(f"started the RL run {RUN} ({CONFIG}); log in {LOG}, outputs packed into {OUTPUTS} at the end", flush=True)
