#!/usr/bin/env python3
"""Job scripts run this first. If torch cannot use the GPUs, training falls back to the CPU and uses up the walltime and the quota."""
import os
import sys

import torch

want = int(os.environ.get("NGPUS", 1))
have = torch.cuda.device_count()
print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, GPUs usable: {have}, asked for: {want}")
if not torch.cuda.is_available():
    sys.exit("No usable GPU, stopping here. If torch warned about the driver above, rebuild the venv with scripts/nscc_setup.sh.")
if have < want:
    sys.exit(f"Asked for {want} GPUs but only {have} are usable, stopping here. Check ngpus in the job's -l select.")
