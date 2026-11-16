"""Start B0, the guidance pilot (mathlm/train/guide_pilot.py), on a Colab VM and return; it goes on there. Usually run by
scripts/colab_guide_watch.sh, which uploads the inputs and keeps the VM alive; by hand it is sent from the Mac:

    colab exec -s gd --timeout 120 --env DRIVE=/content/io -f scripts/colab_guide_start.py

DRIVE (default /content/io) must hold mathlm_code.tgz, STUDENT_hf.tar (`tar cf - -C out/STUDENT hf`, STUDENT default
rl_prm2_545m, the RL run's step-125 export) and stage2.jsonl; a guide_resume.tar there (stage files of an earlier try, which
the watch uploads) is unpacked into out/RUN first, so the stages it holds are skipped. The job installs VLLM (default
vllm==0.33.0) with math-verify and einops, then flash-linear-attention and fla-core 0.6.0 without their dependencies (the
judge runs in model35), fixes vLLM's GDN prefill for the student (scripts/patch_vllm_gdn.py), downloads the 9B (GUIDE,
default Qwen/Qwen3.5-9B), and runs the stages of CONFIG (default configs/guide_b0.yaml) one process each, with student and
out_dir set for the VM (out/RUN, RUN default guide_b0) plus the `key=value` settings of SET. Then out/RUN is packed into
DRIVE/guide_outputs.tar. The log is /content/guide.log and ends with "pipeline exit N"; scripts/colab_guide_tail.py shows how
it goes. DRY=1 prints the pipeline and does nothing else.
"""
import os
import shlex
import subprocess
import sys

DRIVE = os.environ.get("DRIVE", "/content/io")
STUDENT = os.environ.get("STUDENT", "rl_prm2_545m")
RUN = os.environ.get("RUN", "guide_b0")
CONFIG = os.environ.get("CONFIG", "configs/guide_b0.yaml")
GUIDE = os.environ.get("GUIDE", "Qwen/Qwen3.5-9B")
SET = os.environ.get("SET", "").split()
VLLM = os.environ.get("VLLM", "vllm==0.33.0")
FLA = os.environ.get("FLA", "flash-linear-attention==0.6.0 fla-core==0.6.0")
STAGES = ("sample", "judge", "guide", "retry", "nll", "judge2", "guide2", "retry2", "report")
DRY = os.environ.get("DRY") == "1"
LOG = "/content/guide.log"
PIPELINE = "/content/guide_pipeline.sh"
OUTPUTS = f"{DRIVE}/guide_outputs.tar"
q = shlex.quote
py = q(sys.executable)

needs = ["mathlm_code.tgz", f"{STUDENT}_hf.tar", "stage2.jsonl"]
if not DRY:
    running = subprocess.run(["pgrep", "-f", PIPELINE], capture_output=True, text=True).stdout.split()
    if running:
        raise SystemExit(f"the pilot is already going (pid {' '.join(running)}); see {LOG}")
    missing = [n for n in needs if not os.path.isfile(f"{DRIVE}/{n}")]
    if missing:
        raise SystemExit(f"missing in {DRIVE}: {', '.join(missing)}; upload them first")
    if os.path.exists(OUTPUTS):
        os.rename(OUTPUTS, OUTPUTS + ".old")

pip = f"(command -v uv >/dev/null && uv pip install --system -q {{}}) || {py} -m pip install -q {{}}"
sets = " ".join(f"--set {q(s)}" for s in [f"student=/content/students/{STUDENT}/hf", f"out_dir=out/{RUN}", f"guide={GUIDE}",
                                          f"judge={GUIDE}", *SET])
lines = [
    "set -euo pipefail",
    "export TOKENIZERS_PARALLELISM=false",
    "mkdir -p /content/mathlm /content/students && cd /content/mathlm",
    f"tar xzf {q(DRIVE)}/mathlm_code.tgz",
    f"mkdir -p data/pool out/{q(RUN)} && cp {q(DRIVE)}/stage2.jsonl data/pool/",
    f"if [ -f {q(DRIVE)}/guide_resume.tar ]; then tar xf {q(DRIVE)}/guide_resume.tar -C out/{q(RUN)} && "
    f"echo \"resuming from: $(ls out/{q(RUN)} | tr '\\n' ' ')\"; fi",
    f"[ -f /content/students/{q(STUDENT)}/hf/model.safetensors ] || {{ mkdir -p /content/students/{q(STUDENT)} && "
    f"tar xf {q(DRIVE)}/{q(STUDENT)}_hf.tar -C /content/students/{q(STUDENT)}; }}",
    f"echo \"== $(date '+%F %T') installing {VLLM}, math-verify, einops; then {FLA} without dependencies\"",
    pip.format(f"-U {q(VLLM)} math-verify einops", f"-U {q(VLLM)} math-verify einops"),
    pip.format(f"--no-deps {FLA}", f"--no-deps {FLA}"),
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
    f"{py} scripts/patch_vllm_gdn.py --model /content/students/{q(STUDENT)}/hf",      # before anything imports vLLM
    f"{py} -c 'import vllm, torch, fla; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__, \"fla\", fla.__version__)'",
    f"echo \"== $(date '+%F %T') downloading {GUIDE}\"",
    f"{py} -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' {q(GUIDE)}",
]
for stage in STAGES:
    lines += [f"echo \"== $(date '+%F %T') stage {stage}\"",
              f"{py} -m mathlm.train.guide_pilot {q(CONFIG)} --stage {stage} {sets}"]
lines += [
    f"tar cf {q(OUTPUTS)}.part -C out {q(RUN)} && mv {q(OUTPUTS)}.part {q(OUTPUTS)}",
    f"echo \"packed out/{RUN} into {OUTPUTS}\"",
    "echo \"== $(date '+%F %T') all done\"",
]
script = "\n".join(lines) + "\n"
if DRY:
    print(script)
    raise SystemExit(0)
with open(PIPELINE, "w") as f:
    f.write(script)
subprocess.Popen(f"( bash {PIPELINE} ) >> {LOG} 2>&1; echo \"pipeline exit $?\" >> {LOG}", shell=True, start_new_session=True)
print(f"started the guidance pilot {RUN} ({CONFIG}); log in {LOG}, outputs packed into {OUTPUTS} at the end", flush=True)
