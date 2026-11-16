"""Start large-scale generation (mathlm/data/gen_corpus.py) on a Colab VM and return; it goes on there. Usually run by
scripts/colab_gen_watch.sh, which also uploads the inputs and keeps the VM alive; by hand it is sent from the Mac, where it
is read, so it need not be on the VM:

    colab exec -s gen1 --timeout 120 --env DRIVE=/content/io --env SHARDS=0:28 -f scripts/colab_gen_start.py   # corpus, part 1
    colab exec -s gen1 --timeout 120 --env DRIVE=/content/io --env JOB=stage1 -f scripts/colab_gen_start.py    # stage1 + dev
    colab exec -s stu --timeout 120 --env DRIVE=/content/io --env JOB=student --env SHARDS=0: -f scripts/colab_gen_start.py
    colab exec -s cont --timeout 120 --env DRIVE=/content/io --env JOB=cont --env SHARDS=0: -f scripts/colab_gen_start.py

JOB says what to generate (JOBS below; an environment variable of the same name overrides one of its settings):
    corpus  data/pool/corpus.jsonl, 3 samples per problem, until the done shards hold 1B kept tokens: the midtrain v2 corpus.
            Its 82 shards of 10,000 problems take about 28 h on one PRO 6000, so it runs in parts, each on its own VM:
            SHARDS=0:28, 28:55 and 55:82 (gen_corpus --shards), about 10 h each. The shard numbers are those of the whole job,
            so the parts' shards go into one directory on the Mac. The target counts only the done shards on the VM.
    stage1  data/pool/dev.jsonl followed by data/pool/stage1.jsonl, one sample per problem: the solutions of loss study 1a
            (arms A, C, E) and its validation rows, which are told apart by id. Make the file with
            `cat data/pool/dev.jsonl data/pool/stage1.jsonl | gzip > ~/stage1_dev.jsonl.gz`. Shards of 20,000 problems keep the
            PRO 6000 full: each vLLM call gets 20,000 sequences for its 1,024 slots (about 660 run at once at fp8, as KV memory
            allows), so the end of a call, when only its last long solutions are still running, is a small part of it.
    student data/pool/dev.jsonl followed by data/pool/stage2.jsonl (`cat ... | gzip > ~/stage2_dev.jsonl.gz`), one sample per
            problem, written by the student itself: what on-policy distillation trains on once the teacher pass has scored
            it. STUDENT (default midtrain2_545m) names the model; DRIVE must hold STUDENT_hf.tar, its hf directory
            (`tar cf - -C out/STUDENT hf`). Sampling is at temperature 1 with no top-p cut, the student's own distribution,
            and in bf16 without fp8, the precision it was trained in; it is small enough that memory sets no limit.
            Shards of 20,000 problems, as for stage1; a later round can write the next shards with a newer STUDENT. Shards
            and log carry the student's name (DRIVE/out_STUDENT, /content/gen_STUDENT.log), so two students never mix.
            Concurrency: the student is about a seventh of the 4B teacher, so at the teacher's 1,024 slots the card would
            be partly idle; memory allows more (vLLM's log says how many). SEQS=2048 slots, with BATCHED=8192 tokens per
            step so that freed slots refill at once. Neither was measured on this model: the log's tokens/s and the GPU
            load in every poll say whether to go higher; SEQS=1024 BATCHED=0 are the teacher's settings.
            vLLM (0.33.0, and main as of 2026-11-11) cannot compile its GDN prefill for keys smaller than values, as the
            students' are (64 and 128): right after the install, scripts/patch_vllm_gdn.py fixes that kernel and checks it
            at the student's sizes.
            Our export's shape has never run in vLLM, so before the first shard the student answers the first CHECK (default
            64) problems greedily in transformers and in vLLM, and mathlm/eval/compare_runs.py stops the job unless vLLM
            solves at least 60% of the problems transformers solved (rounding alone keeps about 94%, and changes four
            answers in ten). A check that passed is not repeated on that VM; CHECK=0 skips it.
    cont    the corpus samples that were cut at 1,024 tokens, written on from where they stopped with no limit
            (cont.jsonl.gz from mathlm/data/build_continuations.py: tier 1, one sample of each of the 377,280 problems
            without a correct finished solution, 1.24 GB unpacked). Shards of 5,000.
    new     new problems: WebInstruct-verified's 102,167 with one-number answers (webinstruct.jsonl.gz from
            mathlm/data/build_new_pool.py), 2 samples each, no limit, graded as numbers (rel_tol). Shards of 5,000.
            Both no-limit jobs (NO_LIMIT): solutions may run to the 32,768-token context, a solution that repeats itself is
            stopped (--loop-guard, finish "loop"), and no new shard is started after HOURS (6.5) of generation, so with the
            shards in progress a VM generates for about 7 h. They use gen_corpus's stream engine, which keeps vLLM full
            across shards; ENGINE=batch is the old engine (no guard, no continuations).
    tail    the problems of cont's tier 1 from the sources that paid off in the first round (cn_k12, orca_math, the MATH
            and GSM rephrasings, amc_aime; 8.3k generated tokens per solved problem, against 31k for omi2/augmented_math,
            which is left out), MATH-like ones first, sampled from the start: the cut text is not used, and the 5,567 of
            them that cont wrote on are written again, their continuations then dropped (tail.jsonl.gz from
            build_continuations --from-start --sources ...; 81,934 problems; build_corpus_pool --rewritten). One sample
            each, no limit, as new otherwise.
            The second half of new runs as JOB=new with SHARDS=10:20 on a VM of its own; shard 20 (2,167 problems) is
            never generated, it is the dev split of these problems.
    pilot9b Qwen3.5-9B (MODEL) on problems the 4B already wrote on, to see which teacher gives more training tokens per
            GPU hour (pilot9b.jsonl.gz from mathlm/data/build_pilot.py: 5,000 of new's problems and 5,000 of tail's,
            shuffled). One sample each, the 4B's settings otherwise (fp8_s16, no limit, loop guard, stream engine), and
            no new shard after 0.75 h of generation: the shards of 1,000 that are done by then are a fair sample, and
            mathlm/data/compare_teachers.py sets them against the 4B's samples of the same problems.
            The VM of the first pilot was lost (the Mac slept), and the 9B was then taken without it (2026-11-12).
    tail9b  the rest of tail written by Qwen3.5-9B: SHARDS=10: of the same tail.jsonl.gz (31,934 problems: the end of
            cn_k12, the GSM rephrasings, orca_math, augmented_gsm8k), one sample each, as tail otherwise. Its own out dir
            (out_tail9b, data/corpus/qwen35_9b_tail on the Mac), so the two teachers' shards never mix.
    expr9b  WebInstruct's questions whose answer is an expression math-verify can check (webinstruct_expr.jsonl.gz from
            build_new_pool.py --expressions; 11,941, 90% mathematics), written by Qwen3.5-9B, 3 samples each (as many
            as build_corpus_pool keeps per problem), graded with math-verify (rel_tol 0). Shards of 2,000.
MODEL is the teacher, a Hugging Face model id (gen_corpus's default, Qwen/Qwen3.5-4B, when unset); JOB=student sets its own.
DRIVE (default /content/drive/MyDrive/mathlm/gen) must hold mathlm_code.tgz (the repo's code, packed as in the README) and the
job's problems file. The job installs vLLM and math-verify, then runs gen_corpus, writing shards to DRIVE/<OUT> and its log to
<LOG>; every job has its own, so they never mix, even on one VM. The log ends with "pipeline exit N". DRY=1 prints the
job's command and does nothing else.

Keeping the VM. Colab reclaims a VM about 20-25 minutes after a client last contacted it. A job in a process of its own does
not count, however busy the GPU, and neither does a kernel busy with a long cell: a VM was lost each way on 2026-11-09. So
something must reach the VM every few minutes for as long as the job runs: scripts/colab_gen_watch.sh on a Mac that stays
awake (plugged in, lid open, under caffeinate), which runs scripts/colab_gen_tail.py there through `colab exec` every 5 min.

Settings, from the PRO 6000 benchmark of 2026-11-09 (scripts/colab_bench_vllm.py): fp8 weights and KV cache with a bf16
linear-attention state ran at 15.0k tokens/s, twice vLLM's default, with no loss of accuracy. Sampling at 0.7.
"""
import os
import re
import shlex
import subprocess
import sys

TEACHER = {"CONFIG": "fp8_s16", "TEMP": "0.7", "TOP_P": "0.95"}
NO_LIMIT = {"MAX_NEW": "0", "CTX": "32768", "GUARD": "1", "HOURS": "6.5"}     # no limit on new tokens, loops stopped
JOBS = {
    "corpus": {"PROBLEMS": "corpus.jsonl.gz", "N": "3", "SHARD": "10000", "TARGET": "1e9", "OUT": "out",
               "LOG": "/content/gen.log", "MAX_NEW": "1024", **TEACHER},
    "stage1": {"PROBLEMS": "stage1_dev.jsonl.gz", "N": "1", "SHARD": "20000", "TARGET": "0", "OUT": "out_stage1",
               "LOG": "/content/gen_stage1.log", "MAX_NEW": "1024", **TEACHER},
    "student": {"PROBLEMS": "stage2_dev.jsonl.gz", "N": "1", "SHARD": "20000", "TARGET": "0", "OUT": "out_{student}",
                "LOG": "/content/gen_{student}.log", "CONFIG": "bf16_s16", "TEMP": "1.0", "TOP_P": "1.0",
                "SEQS": "2048", "BATCHED": "8192", "MAX_NEW": "1024"},
    "cont": {"PROBLEMS": "cont.jsonl.gz", "N": "1", "SHARD": "5000", "TARGET": "0", "OUT": "out_cont",
             "LOG": "/content/gen_cont.log", **TEACHER, **NO_LIMIT},
    "new": {"PROBLEMS": "webinstruct.jsonl.gz", "N": "2", "SHARD": "5000", "TARGET": "0", "OUT": "out_new",
            "LOG": "/content/gen_new.log", **TEACHER, **NO_LIMIT},
    "tail": {"PROBLEMS": "tail.jsonl.gz", "N": "1", "SHARD": "5000", "TARGET": "0", "OUT": "out_tail",
             "LOG": "/content/gen_tail.log", **TEACHER, **NO_LIMIT},
    "pilot9b": {"PROBLEMS": "pilot9b.jsonl.gz", "N": "1", "SHARD": "1000", "TARGET": "0", "OUT": "out_pilot9b",
                "LOG": "/content/gen_pilot9b.log", "MODEL": "Qwen/Qwen3.5-9B", **TEACHER, **NO_LIMIT, "HOURS": "0.75"},
    "tail9b": {"PROBLEMS": "tail.jsonl.gz", "N": "1", "SHARD": "5000", "TARGET": "0", "OUT": "out_tail9b",
               "LOG": "/content/gen_tail9b.log", "MODEL": "Qwen/Qwen3.5-9B", **TEACHER, **NO_LIMIT},
    "expr9b": {"PROBLEMS": "webinstruct_expr.jsonl.gz", "N": "3", "SHARD": "2000", "TARGET": "0", "OUT": "out_expr9b",
               "LOG": "/content/gen_expr9b.log", "MODEL": "Qwen/Qwen3.5-9B", **TEACHER, **NO_LIMIT},
}
JOB = os.environ.get("JOB", "corpus")
if JOB not in JOBS:
    raise SystemExit(f"JOB={JOB!r}: choose one of {', '.join(JOBS)}")
STUDENT = os.environ.get("STUDENT", "midtrain2_545m")
DRY = os.environ.get("DRY") == "1"


def setting(name: str) -> str:
    return os.environ.get(name) or JOBS[JOB].get(name, "").format(student=STUDENT)


DRIVE = os.environ.get("DRIVE", "/content/drive/MyDrive/mathlm/gen")
OUT = f"{DRIVE}/{setting('OUT')}"
LOG = setting("LOG")
SHARDS = os.environ.get("SHARDS", "")          # START:END, a part of the job (gen_corpus --shards); empty: all of it
ARGS = ["--config", setting("CONFIG"), "--n", setting("N"), "--temperature", setting("TEMP"), "--top-p", setting("TOP_P"),
        "--max-new-tokens", setting("MAX_NEW"), "--shard-size", setting("SHARD"), "--target-kept-tokens", setting("TARGET"),
        "--graders", "6"]
if SHARDS:
    ARGS += ["--shards", SHARDS]
if setting("CTX"):                                     # the context a solution may run to; gen_corpus's 2,048 otherwise
    ARGS += ["--max-model-len", setting("CTX")]
if setting("GUARD") == "1":
    ARGS += ["--loop-guard"]
if setting("HOURS") not in ("", "0"):
    ARGS += ["--max-hours", setting("HOURS")]
if setting("ENGINE"):                                  # ENGINE=batch: one vLLM call per shard, as before 2026-11-12
    ARGS += ["--engine", setting("ENGINE")]
if setting("SEQS"):                                    # vLLM's slots; unset for the teacher jobs, which run gen_corpus's 1,024
    ARGS += ["--max-num-seqs", setting("SEQS")]
if setting("BATCHED") not in ("", "0"):
    ARGS += ["--max-num-batched-tokens", setting("BATCHED")]
problems = setting("PROBLEMS")
local = "/content/" + problems.removesuffix(".gz")              # read from local disk, not through the Drive mount
needs = ["mathlm_code.tgz", problems]
if JOB == "student":
    model = f"/content/students/{STUDENT}/hf"
    needs.append(f"{STUDENT}_hf.tar")
    ARGS += ["--teacher", model]
elif setting("MODEL"):                                 # a teacher other than gen_corpus's default, Qwen/Qwen3.5-4B
    ARGS += ["--teacher", setting("MODEL")]

if not DRY:
    pattern = f"mathlm.data.gen_corpus .*--out-dir {re.escape(OUT)} "
    running = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    if running:
        raise SystemExit(f"the {JOB} job is already running (pid {' '.join(running)}); see {LOG}")
    for name in needs:
        if not os.path.isfile(f"{DRIVE}/{name}"):
            raise SystemExit(f"{DRIVE}/{name} is missing: mount Drive (colab drivemount) or upload it first")
    os.makedirs("/content/mathlm", exist_ok=True)
    subprocess.run(["tar", "xzf", f"{DRIVE}/mathlm_code.tgz", "-C", "/content/mathlm"], check=True)
    if not os.path.isfile(local):
        read = "gunzip -c" if problems.endswith(".gz") else "cat"
        subprocess.run(f"{read} {shlex.quote(DRIVE + '/' + problems)} > {shlex.quote(local)}.tmp && "
                       f"mv {shlex.quote(local)}.tmp {shlex.quote(local)}", shell=True, check=True)
    if JOB == "student" and not os.path.isfile(f"{model}/model.safetensors"):
        os.makedirs(os.path.dirname(model), exist_ok=True)
        subprocess.run(["tar", "xf", f"{DRIVE}/{STUDENT}_hf.tar", "-C", os.path.dirname(model)], check=True)
py = shlex.quote(sys.executable)
install = f"((command -v uv >/dev/null && uv pip install --system -q -U vllm math-verify) || {py} -m pip install -q -U vllm math-verify)"
steps = [install]
if JOB == "student":                    # vLLM's GDN prefill does not compile for keys smaller than values, as the students' are
    steps.append(f"{py} scripts/patch_vllm_gdn.py --model {shlex.quote(model)}")
check_n = os.environ.get("CHECK", "64")
if JOB == "student" and check_n != "0":
    out = f"/content/check_{STUDENT}"
    task = os.path.splitext(os.path.basename(local))[0]         # run_eval names a problems file's results after it
    ask = (f"{py} -m mathlm.eval.run_eval --model {shlex.quote(model)} --problems {shlex.quote(local)} --limit {check_n} "
           "--mode chat --max-new-tokens 1024 --batch-size 64")
    steps.append(f"( [ -f {out}/passed ] || ( echo '== check: the student, greedy, in transformers and then in vLLM' && "
                 f"{ask} --backend hf --tag check_hf --out {out}/hf && {ask} --backend vllm --tag check_vllm --out {out}/vllm && "
                 f"{py} -m mathlm.eval.compare_runs {out}/hf/{task}_chat.json {out}/vllm/{task}_chat.json "
                 f"--min-solved-again 0.6 && echo '== check passed' && touch {out}/passed ) )")
gen = (f"{py} -m mathlm.data.gen_corpus --problems {shlex.quote(local)} --out-dir {shlex.quote(OUT)} "
       + " ".join(shlex.quote(a) for a in ARGS))
steps.append(gen)
cmd = (f"cd /content/mathlm && ( {' && '.join(steps)} ) >> {shlex.quote(LOG)} 2>&1; "
       f"echo \"pipeline exit $?\" >> {shlex.quote(LOG)}")
if DRY:
    print(cmd)
    raise SystemExit(0)
subprocess.Popen(cmd, shell=True, start_new_session=True)
print(f"started {JOB}: {gen}\nlog in {LOG}; shards in {OUT}", flush=True)
