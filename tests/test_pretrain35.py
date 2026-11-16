"""The training loop on the hybrid model: loss falls, a resume is exact, two processes under DDP stay in sync, and a run can move
to another process count. CPU, tiny model.

    python -m tests.test_pretrain35        (or pytest), about a minute

Needs data/smoke (scripts/smoke_cpu.sh builds it) and the Qwen3.8 vocab size it was tokenized with. Skips if it is missing.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import torch

BASE = ["configs/smoke/pretrain.yaml", "--set", "model=configs/model/smoke35.yaml", "--set", "seq_len=64", "--set", "eval_interval=0",
        "--set", "sample_at_eval=false", "--set", "export_hf=false", "--set", "log_interval=1", "--set", "lr=1e-3", "--set", "tokenizer=none", "--set", "loss_fused=true"]


def run(out_dir, *extra, n_proc=1):
    """Plain subprocesses with the variables torchrun would set: torchrun's rendezvous can hang on a Mac's hostname."""
    cmd = [sys.executable, "-m", "mathlm.train.pretrain", *BASE, "--set", f"out_dir={out_dir}", *extra]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    if n_proc > 1:
        env.update(WORLD_SIZE=str(n_proc), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(29500 + os.getpid() % 500), USE_LIBUV="0",
                   GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=dict(env, RANK=str(r), LOCAL_RANK=str(r))) for r in range(n_proc)]
    out = ""
    try:
        for p in procs:
            o, e = p.communicate(timeout=240)
            assert p.returncode == 0, o[-1500:] + e[-1500:]
            out += o
    finally:
        for p in procs:
            p.kill()
    return out


def losses(out_dir):
    with open(os.path.join(out_dir, "log.jsonl")) as f:
        return [json.loads(line)["train/loss"] for line in f if "train/loss" in line]


def weights(out_dir):
    return torch.load(os.path.join(out_dir, "ckpt.pt"), map_location="cpu", weights_only=False)


def ddp_worker(path):
    """One process of ddp_matches_one_process. Same batch everywhere, so the averaged gradient must equal the gradient of one
    process alone, including the tied token table, which the loss reads outside the model's forward."""
    import contextlib

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from mathlm.model35 import CausalLM35, Model35Config
    from mathlm.train.pretrain import PretrainConfig, lm_loss

    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = CausalLM35(Model35Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                                     num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                                     linear_key_head_dim=8, linear_value_head_dim=16, max_position_embeddings=128, precision="fp32"))
    x = torch.randint(0, 100, (2, 65))
    world = int(os.environ.get("WORLD_SIZE", 1))
    net = model
    if world > 1:
        dist.init_process_group("gloo")
        net = DistributedDataParallel(model, broadcast_buffers=False, gradient_as_bucket_view=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = PretrainConfig(loss_chunk=32)
    for _ in range(3):
        for i in range(2):
            with net.no_sync() if world > 1 and i == 0 else contextlib.nullcontext():
                loss_sum, _ = lm_loss(net, x[:, :-1], x[:, 1:], cfg, "cpu", torch.float32)
                (loss_sum / 256).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=world == 1)
    if int(os.environ.get("RANK", 0)) == 0:
        torch.save(model.state_dict(), path)
    if world > 1:
        dist.destroy_process_group()


def ddp_matches_one_process(tmp):
    def launch(path, n_proc):
        env = dict(os.environ, OMP_NUM_THREADS="1")
        if n_proc > 1:
            env.update(WORLD_SIZE=str(n_proc), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(30100 + os.getpid() % 500), USE_LIBUV="0",
                       GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")
        procs = [subprocess.Popen([sys.executable, "-m", "tests.test_pretrain35", "--ddp-worker", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env=dict(env, RANK=str(r), LOCAL_RANK=str(r))) for r in range(n_proc)]
        for p in procs:
            o, e = p.communicate(timeout=120)
            assert p.returncode == 0, o[-1500:] + e[-1500:]
        return torch.load(path, map_location="cpu")

    one, two = launch(os.path.join(tmp, "one.pt"), 1), launch(os.path.join(tmp, "two.pt"), 2)
    worst = max((one[k] - two[k]).abs().max().item() for k in one)
    print(f"two processes under DDP against one alone, same batch, 3 steps with accumulation: max weight diff {worst:.1e}")
    assert worst < 1e-6


def main():
    if not os.path.isdir("data/smoke/finemath"):
        print("skipped: data/smoke is missing, run scripts/smoke_cpu.sh once")
        return
    tmp = tempfile.mkdtemp(prefix="pretrain35_", dir="out" if os.path.isdir("out") else None)
    try:
        ddp_matches_one_process(tmp)
        steps = ["--set", "total_tokens=8192", "--set", "micro_batch_size=4", "--set", "grad_accum=2"]      # 16 steps of 512 tokens
        straight = os.path.join(tmp, "straight")
        run(straight, *steps, "--set", "save_interval=16")
        ls = losses(straight)
        print(f"loss over 16 steps: {ls[0]:.3f} -> {ls[-1]:.3f}")
        assert ls[-1] < ls[0], "loss should fall"
        a = weights(straight)
        assert a["step"] == 16 and a["model_config"]["arch"] == "qwen3_5"

        resumed = os.path.join(tmp, "resumed")
        run(resumed, *steps, "--set", "save_interval=100", "--set", "stop_after_steps=8")
        assert weights(resumed)["step"] == 8
        run(resumed, *steps, "--set", "save_interval=16", "--set", "auto_resume=true")
        b = weights(resumed)
        worst = max((a["model"][k] - b["model"][k]).abs().max().item() for k in a["model"])
        print(f"resume at step 8 against a straight run: max weight diff {worst:.1e}, step {b['step']}, tokens {b['tokens']}")
        assert b["step"] == 16 and b["tokens"] == a["tokens"] and worst == 0.0

        two = os.path.join(tmp, "two")
        same_step = ["--set", "total_tokens=8192", "--set", "micro_batch_size=2", "--set", "tokens_per_step=512"]
        out = run(two, *same_step, "--set", "save_interval=8", "--set", "eval_interval=8", "--set", "eval_batches=1", n_proc=2)
        c = weights(two)
        ls = losses(two)
        print(f"two processes under DDP: tokens/step 512 as above, step {c['step']}, tokens {c['tokens']}, loss {ls[0]:.3f} -> {ls[-1]:.3f}; replicas checked at each save")
        assert "gpus=2" in out and "grad_accum=2" in out and c["step"] == 16 and c["tokens"] == a["tokens"] and ls[-1] < ls[0]

        moved = os.path.join(tmp, "moved")
        run(moved, *same_step, "--set", "save_interval=100", "--set", "stop_after_steps=8", n_proc=2)
        assert weights(moved)["step"] == 8
        out = run(moved, *same_step, "--set", "save_interval=16", "--set", "auto_resume=true")
        d = weights(moved)
        print(f"started on two processes, finished on one: step {d['step']}, tokens {d['tokens']}")
        assert "gpus=1" in out and "grad_accum=4" in out and d["step"] == 16 and d["tokens"] == a["tokens"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("pretrain35: PASS")


def test_pretrain35():
    main()


if __name__ == "__main__":
    if "--ddp-worker" in sys.argv:
        ddp_worker(sys.argv[sys.argv.index("--ddp-worker") + 1])
    else:
        main()
