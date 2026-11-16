"""Start the teacher pass of loss study 1a on a Colab VM and return; it goes on there. The pass (mathlm/data/score_teacher.py)
reads the kept stage1 solutions with Qwen3.5-4B and stores, at every position, what arms C and E train on: the top 20 with
the rest, and 256 draws. Usually run by scripts/colab_score_watch.sh, which also uploads the inputs, keeps the VM alive and
copies the results to the Mac; by hand it is sent from the Mac, where it is read:

    colab exec -s st1 --timeout 120 --env DRIVE=/content/io -f scripts/colab_score_start.py

It is meant for the PRO 6000 (G4) that generated the solutions, right after the generation (colab_gen_watch.sh STOP=0): vLLM
has installed a torch built for that GPU and downloaded the teacher there. An A100 also works.

DRIVE (default /content/io) must hold mathlm_code.tgz (the repo's code, packed as in the README), stage1_out.tar (the stage1
shards of scripts/colab_gen_start.py JOB=stage1, data/stage1/qwen35_4b/out/shard_*.jsonl.gz) and dev.jsonl (data/pool/dev.jsonl,
whose ids are the validation rows). The pipeline, /content/score_pipeline.sh, logs to /content/score.log:
  1. transformers 5.20.2 and flash-linear-attention 0.6.0, as SFT uses them, with fla's own requirements left alone; it stops
     if pip changed torch, since only the torch already there is built for the GPU. On a VM that did not generate, whose torch
     has no kernels for the GPU (a fresh G4: sm_120), it first installs vLLM for vLLM's torch, which has;
  2. tests/test_fla_kernel: the teacher runs in model35's fla_fused kernel, so far checked on A100s only;
  3. score_teacher on the dev rows into DRIVE/scores/dev, then a check that the teacher's NLL on its own solutions and its
     top-1 probability are as on the Mac (0.08 and 0.95 there), which a wrong kernel would not give;
  4. score_teacher on the other rows into DRIVE/scores/train in parts of 10,000 rows, in two processes splitting the parts
     on a GPU of 80 GB or more (each about 20 GB, with its own copy of the teacher), else in one.
The last line of the log is "pipeline exit N". The teacher (Qwen/Qwen3.5-4B, 8.7 GB) and the Qwen3.8 tokenizer.json the
vocab map reads come from the HF hub, or its cache. A run started again skips the parts that are done; this script leaves a
running pipeline alone.

JOB=student scores a student's own samples instead (scripts/colab_gen_start.py JOB=student; STUDENT names the student,
default midtrain2_545m), for on-policy distillation: DRIVE must hold STUDENT_out.tar (its shards) in place of
stage1_out.tar, and kernel_check.jsonl, a few hundred of the teacher's own dev solutions. score_teacher runs with --all-rows,
keeping wrong and cut samples; step 3's check runs on kernel_check.jsonl, since on a student's samples the teacher's NLL is
expected to be high (0.72 on six of them on the Mac), and the parts go to DRIVE/scores_STUDENT.

CONTENT (default /content) is the VM's working directory; PIPELINE replaces steps 1-4 and DRY=1 only prints the pipeline:
all three for local tests.
"""
import os
import shlex
import subprocess
import sys

CONTENT = os.environ.get("CONTENT", "/content")
DRIVE = os.environ.get("DRIVE", f"{CONTENT}/io")
JOB = os.environ.get("JOB", "stage1")
STUDENT = os.environ.get("STUDENT", "midtrain2_545m")
if JOB not in ("stage1", "student"):
    raise SystemExit(f"JOB={JOB!r}: choose stage1 or student")
LOG = f"{CONTENT}/score.log"
SCRIPT = f"{CONTENT}/score_pipeline.sh"
q = shlex.quote
py = q(sys.executable)
code, dev = f"{CONTENT}/mathlm", f"{DRIVE}/dev.jsonl"
if JOB == "stage1":         # the teacher's solutions: correct and uncut ones only
    SCORES, TAR, solutions, keep = f"{DRIVE}/scores", "stage1_out.tar", f"{CONTENT}/stage1", ""
    checked, needs = f"{SCORES}/dev", []
else:                       # a student's own samples, for on-policy distillation: every one, wrong and cut ones too
    SCORES, TAR, solutions, keep = f"{DRIVE}/scores_{STUDENT}", f"{STUDENT}_out.tar", f"{CONTENT}/stage2_{STUDENT}", " --all-rows"
    checked, needs = f"{CONTENT}/kernel_check", ["kernel_check.jsonl"]
score_cmd = f"{py} -m mathlm.data.score_teacher --rows-per-part 10000"
score = f"{score_cmd} --solutions {q(solutions + '/shard_*.jsonl.gz')}{keep}"
check = (f"{py} -c \"import json; d = json.load(open('{checked}/part_00000.done')); "
         "print('dev check: teacher NLL %.3f, top-1 %.3f on its own solutions' % (d['teacher_nll'], d['top1'])); "
         "assert d['teacher_nll'] < 0.3 and d['top1'] > 0.85, 'the teacher looks wrong: check the kernel'\"")
first = ([f"{score} --only-ids {q(dev)} --out-dir {q(SCORES + '/dev')}", check] if JOB == "stage1" else
         [f"{score_cmd} --solutions {q(DRIVE + '/kernel_check.jsonl')} --out-dir {q(checked)}", check,
          f"{score} --only-ids {q(dev)} --out-dir {q(SCORES + '/dev')}"])
vllm = f"((command -v uv >/dev/null && uv pip install --system -q -U vllm) || {py} -m pip install -q -U vllm)"
steps = os.environ.get("PIPELINE") or "\n".join([
    # A fresh G4 may come with a torch that has no kernels for its sm_120; vLLM brings one that has, as in the generation job
    f"{py} -c 'import sys, torch; c = torch.cuda.get_device_capability(); "
    "sys.exit(\"sm_%d%d\" % c not in torch.cuda.get_arch_list())' || "
    f"{{ echo 'this torch has no kernels for the GPU: installing vLLM for its torch'; {vllm}; }}",
    f"torch_before=$({py} -c 'import torch; print(torch.__version__)')",
    f"{py} -m pip install -q -r requirements.txt 'transformers==5.20.2' einops",
    f"{py} -m pip install -q --no-deps 'flash-linear-attention==0.6.0' 'fla-core==0.6.0'",
    f"torch_after=$({py} -c 'import torch; print(torch.__version__)')",
    '[ "$torch_before" = "$torch_after" ] || { echo "pip replaced torch $torch_before by $torch_after"; exit 1; }',
    f"{py} -c 'import torch; print(\"torch\", torch.__version__, \"CUDA\", torch.version.cuda, torch.cuda.get_device_name(), "
    "torch.cuda.get_device_capability())'",
    f"{py} -m tests.test_fla_kernel",
    *first,
    "mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)",
    'workers=1; [ "${mem:-0}" -ge 80000 ] && workers=2',
    'echo "scoring the train rows in $workers process(es)"',
    'pids=""',
    f"for w in $(seq 0 $((workers - 1))); do {score} --exclude-ids {q(dev)} --out-dir {q(SCORES + '/train')} "
    '--worker "$w" --num-workers "$workers" & pids="$pids $!"; done',
    'st=0; for p in $pids; do wait "$p" || st=1; done; [ "$st" = 0 ]',
])
pipeline = (f"set -euo pipefail\ntrap 'echo \"pipeline exit $?\"' EXIT\ncd {q(code)}\n"
            "export TOKENIZERS_PARALLELISM=false\necho \"== $(date '+%F %T') teacher pass\"\n" + steps + "\n")
if os.environ.get("DRY") == "1":
    print(pipeline, end="")
    raise SystemExit(0)

running = subprocess.run(["pgrep", "-f", f"bash {SCRIPT}"], capture_output=True, text=True).stdout.split()
if running:
    raise SystemExit(f"the teacher pass is already running (pid {' '.join(running)}); see {LOG}")
for name in ["mathlm_code.tgz", TAR, "dev.jsonl", *needs]:
    if not os.path.isfile(f"{DRIVE}/{name}"):
        raise SystemExit(f"{DRIVE}/{name} is missing: upload it first")
for d in (code, solutions, SCORES):
    os.makedirs(d, exist_ok=True)
subprocess.run(["tar", "xzf", f"{DRIVE}/mathlm_code.tgz", "-C", code], check=True)
subprocess.run(["tar", "xf", f"{DRIVE}/{TAR}", "-C", solutions], check=True)
with open(SCRIPT, "w") as f:
    f.write(pipeline)
subprocess.Popen(f"bash {q(SCRIPT)} >> {q(LOG)} 2>&1", shell=True, start_new_session=True,      # holds none of our fds
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f"started the teacher pass on the {JOB} rows ({SCRIPT}); log in {LOG}; parts in {SCORES}/dev and {SCORES}/train",
      flush=True)
