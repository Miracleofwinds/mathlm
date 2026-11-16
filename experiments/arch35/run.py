# One command for the whole kit:  python run.py all
# Results land in results/, one text file per section, plus results.zip at the end. Finished sections are skipped on a re-run.
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

for stream_ in (sys.stdout, sys.stderr):
    if hasattr(stream_, "reconfigure"):
        stream_.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
ORDER = ["check", "bench", "memory", "probe", "carry", "stream", "price"]
ap = argparse.ArgumentParser()
ap.add_argument("sections", nargs="*", default=["all"], help="all, or any of: " + " ".join(ORDER))
ap.add_argument("--device", default=None, help="cuda, mps or cpu. Default: the best one found")
ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="Hugging Face id or a local folder")
ap.add_argument("--out", default=str(HERE / "results"))
ap.add_argument("--quick", action="store_true", help="tiny sizes, only to see that everything runs")
ap.add_argument("--price-sets", default="math,finemath,fineweb")
ap.add_argument("--redo", action="store_true", help="run finished sections again")
a = ap.parse_args()
import torch  # noqa: E402

device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, cuda available {torch.cuda.is_available()}, device {device}", flush=True)
if device == "cpu":
    print("WARNING: no GPU found. On the PC this means torch was installed without CUDA. See README.", flush=True)
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
want = ORDER if "all" in a.sections else a.sections
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
status = {}
for s in want:
    f = out / f"{s}.txt"
    if f.exists() and not a.redo and not a.quick and f.read_text(encoding="utf-8", errors="replace").rstrip().endswith("done"):
        print(f"[{s}] already finished, skipping")
        status[s] = "skipped"
        continue
    if s == "bench":
        cmd = [sys.executable, "-u", str(HERE / "bench.py"), "--device", device]
    else:
        cmd = [sys.executable, "-u", str(HERE / "tests_forward.py"), s, "--device", device, "--model", a.model, "--out", str(out), "--price-sets", a.price_sets]
    if a.quick:
        cmd.append("--quick")
    print(f"\n[{s}] starting, writing to {f}", flush=True)
    with open(f, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env, cwd=HERE)
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        p.wait()
    status[s] = "ok" if p.returncode == 0 else f"FAILED, exit {p.returncode}"
    print(f"[{s}] {status[s]}", flush=True)
print("\nsummary:", status)
if not a.quick:
    z = shutil.make_archive(str(HERE / "results"), "zip", out)
    print("send this file back:", z)
