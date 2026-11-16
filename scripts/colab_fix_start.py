"""Start the fix set (mathlm/data/fixset.py), its two SFT arms and their evaluations on a Colab VM, and return; it goes on
there. Usually run by scripts/colab_fix_watch.sh, which uploads the inputs and keeps the VM alive; by hand, from the Mac:

    colab exec -s fix --timeout 120 --env DRIVE=/content/io -f scripts/colab_fix_start.py

DRIVE (default /content/io) must hold mathlm_code.tgz, STUDENT_hf.tar (`tar cf - -C out/STUDENT hf`, STUDENT default
rl_b1g_545m, B1's guided arm at step 500), stage2.jsonl and dev.jsonl; a fix_resume.tar there (stage files of an earlier
try, which the watch uploads) is unpacked into out/RUN first, so the stages it holds are skipped. The job:
  1. installs VLLM (default vllm==0.33.0) with math-verify, einops and datasets, then flash-linear-attention and fla-core
     0.6.0 without their dependencies, as scripts/colab_rl_start.py does; fixes vLLM's GDN prefill for the student
     (scripts/patch_vllm_gdn.py); downloads the teacher (TEACHER, default Qwen/Qwen3.5-4B)
  2. runs the fix set's stages of CONFIG (default configs/fix_545m.yaml), a process each, with student, teacher, out_dir
     (out/RUN, RUN default fix_545m) and work_dir (/content/fix_work, not part of the outputs) set for the VM, plus the
     `key=value` settings of SET
  3. checks the training kernels on this GPU (tests.test_fused_ce, tests.test_fla_kernel, as scripts/colab_sft.sh does),
     then trains arm self (CONFIG_SELF, default configs/sft_fix_self_545m.yaml) and arm all (CONFIG_ALL, default
     configs/sft_fix_all_545m.yaml) from the student into out/RUN/sft_self and out/RUN/sft_all, and packs them
  4. evaluates the student and both arms as the final evaluations did (run_eval, chat mode, vLLM, greedy, up to
     MAX_NEW=3584 new tokens in a CTX=4096 context): GSM8K, MATH-500, the whole dev set, B0's held-out problems
     (heldout_b0) and the three probes -> results/RUN_{base,self,all}_vllmMAX_NEW/; then each arm answers B0's held-out
     problems 8 times at temperature 1 (guide_pilot's sample stage) -> out/RUN/heldout_{self,all}; packs again
The packed outputs, DRIVE/fix_outputs.tar, hold the arms (no ckpt.pt), the held-out samples and the results; the stage
files at the top of out/RUN are not in it, since the watch copies each one as soon as it is written. The log is
/content/fix.log and ends with "pipeline exit N"; scripts/colab_fix_tail.py shows how it goes. DRY=1 prints the pipeline
and does nothing else.
"""
import os
import shlex
import subprocess
import sys

DRIVE = os.environ.get("DRIVE", "/content/io")
STUDENT = os.environ.get("STUDENT", "rl_b1g_545m")
RUN = os.environ.get("RUN", "fix_545m")
CONFIG = os.environ.get("CONFIG", "configs/fix_545m.yaml")
CONFIG_SELF = os.environ.get("CONFIG_SELF", "configs/sft_fix_self_545m.yaml")
CONFIG_ALL = os.environ.get("CONFIG_ALL", "configs/sft_fix_all_545m.yaml")
TEACHER = os.environ.get("TEACHER", "Qwen/Qwen3.5-4B")
SET = os.environ.get("SET", "").split()
VLLM = os.environ.get("VLLM", "vllm==0.33.0")
FLA = os.environ.get("FLA", "flash-linear-attention==0.6.0 fla-core==0.6.0")
MAX_NEW = os.environ.get("MAX_NEW", "3584")
CTX = os.environ.get("CTX", "4096")
STAGES = ("slice", "greedy", "sample", "loops", "teacher", "build")
ARMS = (("self", CONFIG_SELF), ("all", CONFIG_ALL))
DRY = os.environ.get("DRY") == "1"
LOG = "/content/fix.log"
PIPELINE = "/content/fix_pipeline.sh"
OUTPUTS = f"{DRIVE}/fix_outputs.tar"
q = shlex.quote
py = q(sys.executable)
out = f"out/{RUN}"
student = f"/content/students/{STUDENT}/hf"

needs = ["mathlm_code.tgz", f"{STUDENT}_hf.tar", "stage2.jsonl", "dev.jsonl"]
if not DRY:
    running = subprocess.run(["pgrep", "-f", PIPELINE], capture_output=True, text=True).stdout.split()
    if running:
        raise SystemExit(f"the fix set is already going (pid {' '.join(running)}); see {LOG}")
    missing = [n for n in needs if not os.path.isfile(f"{DRIVE}/{n}")]
    if missing:
        raise SystemExit(f"missing in {DRIVE}: {', '.join(missing)}; upload them first")
    if os.path.exists(OUTPUTS):
        os.rename(OUTPUTS, OUTPUTS + ".old")

pip = f"(command -v uv >/dev/null && uv pip install --system -q {{}}) || {py} -m pip install -q {{}}"
sets = " ".join(f"--set {q(s)}" for s in [f"student={student}", f"teacher={TEACHER}", f"out_dir={out}",
                                          "work_dir=/content/fix_work", *SET])
tags = {"base": f"{RUN}_base_vllm{MAX_NEW}", "self": f"{RUN}_self_vllm{MAX_NEW}", "all": f"{RUN}_all_vllm{MAX_NEW}"}
models = {"base": student, "self": f"{out}/sft_self/hf", "all": f"{out}/sft_all/hf"}
problem_files = f"data/pool/dev.jsonl {out}/heldout_b0.jsonl {out}/probe_a.jsonl {out}/probe_b.jsonl {out}/probe_c.jsonl"
packed = " ".join([f"{out}/sft_self", f"{out}/sft_all", f"{out}/heldout_self", f"{out}/heldout_all",
                   *(f"results/{t}" for t in tags.values())])
pack = (f"tar cf {q(OUTPUTS)}.part --exclude=ckpt.pt $(for p in {packed}; do [ -e \"$p\" ] && echo \"$p\"; done) "
        f"&& mv {q(OUTPUTS)}.part {q(OUTPUTS)} && echo \"packed: $(tar tf {q(OUTPUTS)} | cut -d/ -f1-3 | sort -u | tr '\\n' ' ')\"")
lines = [
    "set -euo pipefail",
    "export TOKENIZERS_PARALLELISM=false",
    "mkdir -p /content/mathlm /content/students && cd /content/mathlm",
    f"tar xzf {q(DRIVE)}/mathlm_code.tgz",
    f"mkdir -p data/pool {out} && cp {q(DRIVE)}/stage2.jsonl {q(DRIVE)}/dev.jsonl data/pool/",
    f"if [ -f {q(DRIVE)}/fix_resume.tar ]; then tar xf {q(DRIVE)}/fix_resume.tar -C {out} && "
    f"echo \"resuming from: $(ls {out} | tr '\\n' ' ')\"; fi",
    f"[ -f {student}/model.safetensors ] || {{ mkdir -p /content/students/{q(STUDENT)} && "
    f"tar xf {q(DRIVE)}/{q(STUDENT)}_hf.tar -C /content/students/{q(STUDENT)}; }}",
    f"echo \"== $(date '+%F %T') installing {VLLM}, math-verify, einops, datasets; then {FLA} without dependencies\"",
    pip.format(f"-U {q(VLLM)} math-verify einops datasets", f"-U {q(VLLM)} math-verify einops datasets"),
    pip.format(f"--no-deps {FLA}", f"--no-deps {FLA}"),
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
    f"{py} scripts/patch_vllm_gdn.py --model {student}",      # before anything imports vLLM
    f"{py} -c 'import vllm, torch, fla; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__, \"fla\", fla.__version__)'",
    f"echo \"== $(date '+%F %T') downloading the teacher {TEACHER}\"",
    f"{py} -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' {q(TEACHER)}",
]
for stage in STAGES:
    lines += [f"echo \"== $(date '+%F %T') stage {stage}\"",
              f"{py} -m mathlm.data.fixset {q(CONFIG)} --stage {stage} {sets}"]
lines += [
    f"echo \"== $(date '+%F %T') checking the training kernels on this GPU\"",
    f"if {py} -c 'import sys, torch.nn.functional as F; sys.exit(not hasattr(F, \"linear_cross_entropy\"))'; then "
    f"{py} -m tests.test_fused_ce; fi",
    f"{py} -m tests.test_fla_kernel",
]
for arm, config in ARMS:
    lines += [
        f"echo \"== $(date '+%F %T') SFT arm {arm}: {config}\"",
        f"if [ ! -f {out}/sft_{arm}/hf/model.safetensors ]; then "
        f"{py} -m mathlm.train.sft {q(config)} --set model={student} --set out_dir={out}/sft_{arm} "
        f"--set train_jsonl={out}/sft_{arm}.jsonl --set val_jsonl={out}/val_{arm}.jsonl; fi",
        f"rm -f {out}/sft_{arm}/ckpt.pt",
        pack,
    ]
for name in ("base", "self", "all"):
    tag = tags[name]
    lines += [
        f"echo \"== $(date '+%F %T') evaluating {name} ({models[name]}): gsm8k, math500, dev, heldout_b0, probes\"",
        f"timeout 3600 {py} -m mathlm.eval.run_eval --model {models[name]} --tag {q(tag)} --mode chat --backend vllm "
        f"--max-new-tokens {q(MAX_NEW)} --max-model-len {q(CTX)} --tasks gsm8k math500 --problems {problem_files}",
        f"grep -F '\"tag\": \"{tag}\"' results/summary.jsonl > results/{q(tag)}/summary.jsonl",
    ]
for arm, _ in ARMS:
    lines += [
        f"echo \"== $(date '+%F %T') held-out at temperature 1: arm {arm}\"",
        f"timeout 1800 {py} -m mathlm.train.guide_pilot configs/guide_b0.yaml --stage sample "
        f"--set student={out}/sft_{arm}/hf --set out_dir={out}/heldout_{arm}",
    ]
lines += [pack, "echo \"== $(date '+%F %T') all done\""]
script = "\n".join(lines) + "\n"
if DRY:
    print(script)
    raise SystemExit(0)
with open(PIPELINE, "w") as f:
    f.write(script)
subprocess.Popen(f"( bash {PIPELINE} ) >> {LOG} 2>&1; echo \"pipeline exit $?\" >> {LOG}", shell=True, start_new_session=True)
print(f"started the fix set {RUN} ({CONFIG}); log in {LOG}, outputs packed into {OUTPUTS}", flush=True)
