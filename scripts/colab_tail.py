"""How the SFT runs on the Colab VM are going: the end of the log, the GPU, and whether colab_sft.sh still runs. From the Mac:

    colab exec -s sft -f scripts/colab_tail.py
"""
import os
import subprocess

LOG = "/content/sft.log"
try:
    with open(LOG) as f:
        print("\n".join(f.read().splitlines()[-40:]))
except FileNotFoundError:
    print(f"no {LOG} yet")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
running = subprocess.run(["pgrep", "-f", "colab_sft.sh"], capture_output=True, text=True).stdout.split()
print("colab_sft.sh is running" if running else "colab_sft.sh is not running")
for tar in sorted({f"{os.environ.get('DRIVE', '/content/drive/MyDrive/mathlm')}/sft_outputs.tar", "/content/io/sft_outputs.tar"}):
    if os.path.isfile(tar) and not running:
        print(f"outputs packed: {tar}, {os.path.getsize(tar) / 2**30:.2f} GiB; download it before colab stop")
