# mathlm: a 564M math model trained from scratch

mathlm is a from-scratch practice project: a small language model for math word problems, built and trained end to end.
That covers the tokenizer, the model code, pretraining from random initialization, midtraining on teacher-written solutions,
distillation, reinforcement learning and evaluation. The model is a 564M-parameter hybrid in the Qwen3.5 layout (Gated
DeltaNet linear attention plus gated full attention). The final checkpoint solves **41.2% of GSM8K** and **28.4% of MATH-500**
(zero-shot, greedy).

The goal was to learn how each stage of an LLM training pipeline behaves at small scale, so this README is written as a short
technical report: what was built, what each stage changed, and what did not work. The day-by-day lab notebook (in Chinese,
with every command and number) is [`docs/lab_notes_zh.md`](docs/lab_notes_zh.md).

**Weights on Hugging Face:** [`mathlm-564m-final`](https://huggingface.co/YOUR_HF_USERNAME/mathlm-564m-final) (the final
model) and [`mathlm-564m-midtrain3`](https://huggingface.co/YOUR_HF_USERNAME/mathlm-564m-midtrain3) (the checkpoint before RL).

## Highlights

- **Own training stack.** The model ([`mathlm/model35.py`](mathlm/model35.py)), the losses, and the loops for pretraining, SFT,
  distillation and GRPO are plain PyTorch.
  - `transformers` is used only for parity tests, generation and loading teachers.
  - On real Qwen3.5-0.8B weights, the model's logits match the transformers implementation, and checkpoints export as a standard
    `Qwen3_5ForCausalLM`.
- **From random initialization to 41% on GSM8K** with 10.8B pretraining tokens and 3.1B midtraining tokens. Compute:
  - about 150 A100-hours for pretraining and midtraining (NSCC Singapore);
  - one RTX PRO 6000 (Google Colab) for teacher generation, RL and evaluation.
- **Teacher data at scale.** 1.25M answer-verified solutions (0.92B tokens), written by Qwen3.5-4B and 9B with vLLM on one GPU.
  Generation is sharded and resumable, has a loop guard, and grades every answer with math-verify.
- **Controlled comparisons.** Every comparison is paired per problem on the same inference engine. The later experiments had
  decision rules fixed before they ran.

## Results

**Protocol** (all rows):
- zero-shot chat prompt, greedy decoding, up to 3,584 new tokens, vLLM in bf16;
- answers taken from `\boxed{}` and graded with math-verify;
- `dev` is 5,000 held-out problems from the training problem pool: same sources, never trained on;
- GSM8K test and MATH-500 were removed from all training data by 13-gram decontamination.

| Checkpoint | What changed | GSM8K | MATH-500 | dev |
|---|---|---|---|---|
| Midtrain 2 | +1.70B tokens, 80% of them Qwen3.5-4B solutions | 36.8 | 26.4 | 25.9 |
| **Midtrain 3** (released) | +1.15B tokens on the full solution corpus | 37.6 | 24.8 | 27.6 |
| GRPO 1 | 125 steps with a Qwen3.5-9B step judge | 39.0 | 26.4 | 27.2 |
| GRPO 2 | 500 steps, with 9B-guided rollouts for all-wrong groups | 39.1 | 26.4 | 27.4 |
| **Final** (released) | targeted SFT on the model's own failures, plus teacher solutions | **41.2** | **28.4** | **28.4** |

- **Noise.** Standard errors are about 1.3 points on GSM8K, 2.0 on MATH-500 and 0.6 on dev, so most single steps are within noise.
- **Final SFT step.** Paired against its starting point on 6,198 unseen problems (dev plus a held-out set), it gains +1.6 points
  (p = 0.001).
- **The two GRPO runs** left greedy accuracy where it was.
  - Answers became a third shorter, and truncation fell from 9% to 2%.
  - Sampling at temperature 1 got better: GRPO 2 lifted held-out single-sample accuracy from 21.3% to 24.1%, and majority vote
    over 8 samples from 28.3% to 32.3%.

Earlier checkpoints were measured with an older protocol (transformers, shorter limits):

| Checkpoint | Protocol | GSM8K | MATH-500 |
|---|---|---|---|
| Pretrain (10.8B tokens) | base model, 4-shot, ≤512 tokens | 5.5 | 5.6 |
| Midtrain 1 (+0.25B math and textbook tokens) | base model, 4-shot, ≤512 tokens | 6.7 | 7.0 |
| SFT on 14k GSM8K and MATH reference solutions | chat, zero-shot, ≤1,536 tokens | 16.2 | 7.2 |
| Midtrain 2 | chat, zero-shot, ≤1,536 tokens | 36.4 | 23.4 |

## Model

| | |
|---|---|
| Layers | 24: 18 Gated DeltaNet (linear attention) and 6 gated full attention, in a 3:1 pattern |
| Width | hidden 1024, SwiGLU FFN 3584 |
| Linear attention | 16 heads, key dim 64, value dim 128 |
| Full attention | 8 query heads, 2 KV heads, head dim 256 |
| Vocabulary | 101,702 tokens trimmed from the 248,077-token Qwen3.5 tokenizer, padded to 101,760; tied embeddings |
| Parameters | 564M (460M non-embedding, 104M embedding) |
| Training context | 4,096 tokens |

The layout is Qwen3.5-0.8B's, with two changes, both chosen from measurements:
- **Linear-attention key dim 64** instead of 128. [`experiments/arch35`](experiments/arch35) measured the forward cost of each
  shape on an RTX 5070 Ti and an A100.
- **Trimmed vocabulary.** It keeps every token that math and English text use; only 0.047% of corpus tokens fall back to
  shorter pieces. This makes the output layer 2.4× smaller.

## Training pipeline

1. **Tokenizer** ([`data/build_vocab.py`](mathlm/data/build_vocab.py)).
   - Kept: the 98,304 most frequent tokens of the pretraining corpus, every token the task data and the teacher need, the 256
     byte tokens, and the BPE parents those require.
   - Token strings are identical to the teacher's, so a lookup table maps between student and teacher ids.
2. **Pretraining** ([`configs/pretrain_545m.yaml`](configs/pretrain_545m.yaml)).
   - Data: 10.76B tokens (FineMath 10.14B, FineWeb-Edu 0.60B, synthetic textbook text 0.02B).
   - Recipe: sequences of 4,096, 196,608 tokens per step, AdamW, peak LR 8e-4 with 300 warmup steps, then constant, then a
     1-sqrt decay over the last 20% down to 8e-5. Master weights in fp32, matrix multiplies under bf16 autocast.
   - Run: 54,729 steps on 4× A100 40GB at NSCC, 29.9 h (116k tokens/s once the data sat in memory; see the I/O note below).
   - Final validation loss: FineMath 1.429, FineWeb-Edu 3.160. The decay phase alone took 0.16 off FineMath.

   ![Validation loss through pretraining and the first two midtraining stages](docs/loss_curves.png)

3. **Midtraining 1.** 250M tokens: 30% textbook text, 70% FineMath.
4. **SFT baselines.**
   - Trained on 14k GSM8K and MATH reference solutions: 16.2% on GSM8K.
   - Adding 28k synthetic dialogues: 13.5%.
   - Reference solutions alone are too little data.
5. **Teacher corpus** ([`data/build_prompt_pool.py`](mathlm/data/build_prompt_pool.py),
   [`data/gen_corpus.py`](mathlm/data/gen_corpus.py)).
   - Problem pool: GSM8K and MATH train, MetaMathQA, NuminaMath-1.5, OpenMathInstruct-2, and later WebInstruct-verified.
     Deduplicated, decontaminated, and split into disjoint sets for the corpus, RL and evaluation.
   - Solutions: Qwen3.5-4B wrote them with vLLM in fp8 on one RTX PRO 6000; Qwen3.5-9B did the hardest leftovers. Only
     solutions whose boxed answer is correct were kept.
   - Token limit: the first round capped answers at 1,024 tokens and 49% were cut off; later rounds had no cap.
   - Result: 1.25M solutions on 510k problems, 0.92B tokens.
6. **Midtraining 2 and 3.**
   - Data mix: 80% teacher solutions in chat format, 17% FineMath, 3% textbook. LR 1e-4 with 1-sqrt decay.
   - Size: 1.70B tokens, then 1.15B on the full corpus.
   - This is where GSM8K went from 16% to 37%.
7. **Distillation on teacher distributions** ([`train/kd.py`](mathlm/train/kd.py)), a side branch from Midtrain 2.
   - Forward KL on stored teacher distributions changed little (GSM8K 37.2, MATH-500 22.6).
   - Then reverse KL on the student's own samples, scored by the teacher: GSM8K 38.4, but MATH-500 fell to 19.0. The student
     picked up the teacher's "Wait, let me re-check" habit, and 72% of its MATH-500 answers ran to the token limit, nearly all
     of them loops.
8. **GRPO with a step judge** ([`train/rl.py`](mathlm/train/rl.py), [`train/rl_judge.py`](mathlm/train/rl_judge.py)).
   - Each step: 32 unseen problems × 8 samples.
   - Reward: 1 for a correct answer, 0 for a wrong one, −0.2 for truncated or looping answers. Dr. GRPO normalization.
   - Qwen3.5-9B labels every step of a solution in one forward pass, and tokens from the first doubted step get a small extra
     penalty.
   - Rollouts come from vLLM inside the training process; weights are pushed into vLLM after every update.
9. **Guided rollouts** ([`train/guide_pilot.py`](mathlm/train/guide_pilot.py), `extra_mode: guide` in rl.py).
   - For groups where all 8 samples are wrong, the judge finds the first wrong step, Qwen3.5-9B rewrites it, and the student
     continues from there.
   - Pilot on 500 all-wrong problems: this solved 18% within 4 tries, against 9% for fresh retries. Text hints did nothing,
     and second-turn feedback made things worse (4%).
   - In a 9-hour RL run against a resampling control, it did not learn faster at equal steps.
10. **Fix set** ([`data/fixset.py`](mathlm/data/fixset.py)): targeted SFT on 76.6k unseen problems, with four kinds of
    training target:
    - problems the model solves greedily: its own greedy answer (replay);
    - problems it solves only by sampling: its shortest correct sample;
    - problems only the teacher solves: Qwen3.5-4B's solution;
    - greedy answers that loop: a correct continuation from the point where the loop began.

    Two arms were compared, the model's own data alone and own data plus teacher solutions. Only the arm with teacher solutions
    improved greedy accuracy.

## What I learned

- **Data mattered more than algorithms.**
  - SFT on 14k human reference solutions reached 16% on GSM8K; midtraining on about a million answer-verified teacher solutions
    reached 37%.
  - Nothing after that moved a benchmark by more than about 2 points.
- **Matching teacher distributions did not pay off here.**
  - Forward KL was neutral.
  - Reverse KL on the student's own samples imported the teacher's re-checking style, which a small model turns into loops.
- **RL cleaned up the outputs but did not raise greedy accuracy.** Answers got shorter, truncation disappeared, and
  temperature-1 accuracy and majority voting improved. Two likely reasons it stopped there:
  - rollouts at temperature 1 rarely reach the states where greedy decoding fails;
  - about half of the groups were all wrong, so they carried no signal.
- **A weak model can use corrected content, not commentary.** Hints and critiques did not help it, but a rewritten correct step
  did. Inside RL, though, that extra signal was too small to beat plain resampling.
- **Targeted teacher solutions were the only post-midtraining change that moved greedy accuracy** (+1.6 points, p = 0.001).
  - SFT on the model's own correct samples was mostly memorized.
  - Trained problems went from 12% to 34%, while held-out NLL got worse.
- **Greedy loops (about 2% of answers) are not tied to particular problems.**
  - After training on the right continuations, 86–95% of the old loops were gone.
  - About as many new ones appeared on other problems.
- **Compare paired, on the same engine.**
  - 13.5% of the problems the model had answered correctly flipped to wrong when re-run with another inference setup.
  - A 500-problem dev subset once showed a 2-point lead that vanished on the other 4,500 problems.

## Engineering notes

- **Kernels.**
  - The default flash-linear-attention path failed a gradient check against fp32 on the decay parameters (cosine 0.72–0.93).
  - Training used a bf16 path with fused norm and convolution that passes (≥ 0.998). In a profiling run on one A100 it did 29k
    tokens/s, against 8.4k for the naive bf16 path.
  - torch's fused `F.linear_cross_entropy` replaced my chunked loss: same speed, 6 GB less memory.
- **I/O.**
  - Reading shuffled windows from the cluster's Lustre scratch dropped 4-GPU throughput from 116k to 70–98k tokens/s.
  - Copying the 41 GB of shards to `/dev/shm` at job start fixed it.
- **RL on one GPU.** vLLM runs inside the training process and gets the new weights in place after each update; the 9B judge is
  served on the same GPU.
- **vLLM patch.** vLLM's Gated DeltaNet kernel assumed equal key and value dims;
  [`scripts/patch_vllm_gdn.py`](scripts/patch_vllm_gdn.py) patches it for the 64-dim keys.
- **Unattended cloud runs.** Scripts on the laptop upload code and data and start the job. Every 5 minutes they copy logs and
  finished files back, and if the VM is lost they resume on a new one. At the end they verify the outputs' checksums and stop
  the VM.
- **Tests.**
  - Parity with transformers.
  - Resumed runs end bit-identical to uninterrupted ones.
  - Loss masks, losses and kernels against fp32.
  - The RL and fix-set pipelines end to end, with fake generators.

## Repository layout

```
mathlm/
  model35.py      the hybrid model (Gated DeltaNet + gated attention), HF export
  model.py        an earlier Qwen3-compatible dense model
  losses.py       chunked cross-entropy; KL and JSD for distillation
  chat.py         the one ChatML prompt format used for training and evaluation
  vocab.py        student <-> teacher token-id mapping
  data/           tokenizer trimming, pretraining shards, problem pool, teacher generation,
                  corpus building, fix set, loop detection
  train/          pretrain.py, sft.py, kd.py, rl.py + rl_judge.py, guide_pilot.py, opd.py, export_hf.py
  eval/           run_eval.py (transformers or vLLM), compare_runs.py
configs/          model shapes and every run's config
scripts/          NSCC (PBS) and Colab automation, plotting, generate.py
tests/            CPU tests (a few need CUDA and skip without it)
tokenizer/        the trimmed student tokenizer (qwen38-math96k) and a full-vocabulary copy
experiments/      the architecture cost measurements behind the model shape
docs/             figures, design notes and the lab notebook (Chinese)
```

## Running it

```bash
pip install torch          # a build that matches your GPU
pip install -e .
python -m tests.test_losses
python -m tests.test_sft
python -m tests.test_model35_matches_hf     # downloads Qwen3.5-0.8B
```

Datasets, checkpoints and logs are not in the repository; they come to tens of GB. Every stage is one config, for example:

```bash
python -m mathlm.train.pretrain configs/pretrain_545m.yaml
python -m mathlm.train.sft configs/sft_fix_all_545m.yaml
python -m mathlm.eval.run_eval --model PATH --tasks gsm8k math500 --mode chat --backend vllm --max-new-tokens 3584
```

Requirements for training and serving:
- GPU training needs `flash-linear-attention`.
- vLLM needs `scripts/patch_vllm_gdn.py` applied first.
- To try a checkpoint by hand, use `python scripts/generate.py PATH --chat --boxed`. It runs on Apple-silicon Macs too.

## Using the released weights

The models were trained on one fixed prompt format ([`mathlm/chat.py`](mathlm/chat.py)). Build the prompt by hand rather than
with the tokenizer's chat template:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "YOUR_HF_USERNAME/mathlm-564m-final"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)

question = "A bakery sells 24 muffins in the morning and half as many in the afternoon. How many muffins does it sell in all?"
prompt = (f"<|im_start|>user\n{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
          "<|im_start|>assistant\n")
ids = tok(prompt, return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=1024, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

## Limitations

- **Math word problems in English only.** There is no general instruction tuning and no safety tuning.
- **Loops.** About 2% of greedy answers loop until the token limit.
- **Long answers when sampling.** At temperature 1 the final model sometimes copies the teacher's "Wait..." re-checking and runs
  long: 15% of its samples hit 2,048 tokens.
- **`dev` is in-distribution** with the training pool; GSM8K and MATH-500 are the out-of-pool benchmarks.

## Acknowledgements

- **Data:** FineMath and FineWeb-Edu (Hugging Face), NuminaMath-1.5, OpenMathInstruct-2, MetaMathQA, GSM8K, MATH and
  WebInstruct-verified (TIGER-Lab).
- **Teachers:** Qwen3.5-4B and Qwen3.5-9B. The student tokenizer is derived from the Qwen tokenizer (Apache-2.0).
- **Libraries:** PyTorch, transformers, vLLM, flash-linear-attention, math-verify.
- **Compute:** NSCC Singapore (ASPIRE 2A) and Google Colab.

## License

The code is under the MIT License (see [`LICENSE`](LICENSE)). The files in `tokenizer/` stay under the Qwen tokenizer's Apache-2.0
license.
