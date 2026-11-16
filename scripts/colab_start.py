"""Start the SFT runs on a Colab VM and return; they go on there. Sent from the Mac, where it is read, so it need not be on the VM:

    colab exec -s sft --timeout 120 -f scripts/colab_start.py                              # inputs on the mounted Drive
    colab exec -s sft --timeout 120 --env DRIVE=/content/io -f scripts/colab_start.py      # no Drive: inputs uploaded to /content/io

It unpacks the code and runs scripts/colab_sft.sh for each config in CONFIGS (the environment variable of that name, configs
separated by spaces, replaces the default list; a distillation config works the same way), one after another, into
/content/sft.log. With Drive,
start it again after a lost VM: finished runs are skipped and an interrupted one resumes. Without Drive nothing outlives the VM: at
the end it packs out/ and results/ into <DRIVE>/sft_outputs.tar, which must be downloaded before `colab stop`. Watch with
scripts/colab_tail.py.
"""
import os
import subprocess

CONFIGS = os.environ.get("CONFIGS", "configs/sft_m_545m.yaml configs/sft_c_545m.yaml").split()
DRIVE = os.environ.get("DRIVE", "/content/drive/MyDrive/mathlm")
ON_DRIVE = DRIVE.startswith("/content/drive/")
LOG = "/content/sft.log"

if not os.path.isfile(f"{DRIVE}/mathlm_code.tgz"):
    hint = "mount Drive (colab drivemount)" if ON_DRIVE else "create it"
    raise SystemExit(f"{DRIVE}/mathlm_code.tgz is missing: {hint} and upload the inputs first")
running = subprocess.run(["pgrep", "-f", "colab_sft.sh"], capture_output=True, text=True).stdout.split()
if running:
    raise SystemExit(f"colab_sft.sh is already running (pid {' '.join(running)}); see {LOG}")
os.makedirs("/content/mathlm", exist_ok=True)
subprocess.run(["tar", "xzf", f"{DRIVE}/mathlm_code.tgz", "-C", "/content/mathlm"], check=True)
runs = " && ".join(f"{'' if i == 0 else 'CHECK=0 '}bash scripts/colab_sft.sh {c}" for i, c in enumerate(CONFIGS))
pack = "" if ON_DRIVE else f"; tar cf {DRIVE}/sft_outputs.tar -C {DRIVE} out results && echo packed {DRIVE}/sft_outputs.tar"
subprocess.Popen(f"cd /content/mathlm && ( ({runs}){pack} ) >> {LOG} 2>&1", shell=True, start_new_session=True,
                 env={**os.environ, "DRIVE": DRIVE})
print(f"started {', '.join(CONFIGS)} with inputs and outputs in {DRIVE}; log in {LOG}")
