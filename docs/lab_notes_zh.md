> The original lab notebook, in Chinese, kept as written during the project (it was the README). The English overview is [`../README.md`](../README.md); paths below are relative to the repository root.

# mathlm：从零训练小数学模型（pretrain → midtrain → SFT → OPD）

研究问题（第一阶段只做这一个）：**on-policy distillation 相对 SFT 的收益，随师生规模差距怎么变？**
学生 100M / 200M / 500M 从零预训练，教师 Qwen3.5-2B / 4B / 9B / 27B 和 Qwen3.8-27B，方法 SFT、OPD、SFT→OPD，token 预算对齐。
一张图：横轴教师规模，纵轴 OPD 相对 SFT 的增益，三条线是三个学生。

整个训练主干是自己写的（模型、损失、训练循环、OPD），`transformers` 只用来做对拍、生成和加载教师。
`tests/test_model_matches_hf.py` 证明自写模型与官方 Qwen3-0.6B 权重的 logits 逐位一致。

## 目录

```
mathlm/
  model.py                 Qwen3 兼容的 decoder（RMSNorm / RoPE / GQA / QK-norm / SwiGLU），可导出 HF 格式
  model35.py               Qwen3.5 兼容的混合结构（线性注意力 + 带门的全注意力），主学生用这个，可导出成标准 Qwen3_5ForCausalLM
  vocab.py                 学生词表和教师词表之间的 id 映射；把已切好的数据换成学生 id
  losses.py                分块 cross-entropy；OPD 的 reverse KL / forward KL / JSD / 采样估计
  chat.py                  固定的 ChatML prompt 格式，SFT / OPD / 评测共用
  data/prepare_pretrain.py 流式下载 + 去污染 + 分词 + 写 uint32 shard
  data/build_vocab.py      从 Qwen3.8 分词器裁出学生词表（tokenizer/qwen38-math96k）
  data/repack_shards.py    已切好的池子（admitted release）→ 挑 shard、去污染、换学生 id，不重新分词
  data/filter_pool.py      复制一个池子并去掉匹配某个模式的文档；midtrain 用它去掉带转义换行（字面 \n）的文档
  data/loader.py           多源混合采样器（mixture 权重）
  data/decontam.py         13-gram 去污染（对 GSM8K test / MATH-500）
  data/problem_sets.py     GSM8K / MATH / MATH-500 加载、答案抽取、math_verify 判分
  data/make_prompt_sets.py OPD 的 prompt 集
  data/gen_teacher_solutions.py  教师生成解答 + 拒绝采样（每个教师生成一份 SFT 数据）
  data/build_sft_data.py   主学生的两份 SFT 数据：sft_m（GSM8K、MATH 参考解答）和 sft_c（再加 release 的 SFT 数据）
  data/build_prompt_pool.py  题库：五个来源里带答案的题，去重、去污染，切成互不相交的 corpus / stage1 / stage2 / dev
  data/gen_corpus.py       教师（或学生自己）用 vLLM 给题库大规模写解答并判分，分片、可续跑
  data/build_corpus_pool.py  把答对的教师解答按对话格式做成预训练的数据池，第二次 midtrain 用
  train/pretrain.py        预训练 / midtrain 循环（AdamW、WSD、bf16、断点续训、HF 导出）
  train/sft.py             SFT：只在助手的回答上算 loss，多轮对话整段训；跑在自写模型上（主学生用 fla_fused），可续训
  train/opd.py             on-policy distillation（GKD 风格，λ 可调）
  train/profile_step.py    一步训练的时间花在哪：按模块类型分前向和反向
  train/export_hf.py       ckpt.pt → HF 目录
  eval/run_eval.py         GSM8K / MATH-500 或题目文件（base 少样本、chat 零样本）+ 教师解答 NLL；transformers 或 vLLM，vLLM 下每条输出记 token 数和是否写到上限
  eval/compare_runs.py     两份 run_eval 结果逐题对比：各自正确率、只有一方做对的题数、A 做对的题里 B 也做对的比例、答案一致的比例
tokenizer/qwen38-math96k/  学生 tokenizer（101,702 个 token）和 id 映射表
configs/model/{100m,200m,500m,smoke}.yaml                 旧的全注意力结构
configs/model/{hybrid545m,arm_*,smoke35}.yaml             混合结构
configs/{pretrain,midtrain,sft,opd}_100m.yaml
configs/{pretrain,midtrain,opd}_545m.yaml  主学生的配置，预训练 1、2、4 张 A100 通用。文件名沿用 key 32 时的 545M，现在是 564M
configs/sft_{m,c}_545m.yaml  主学生的两个 SFT：只用参考解答；参考解答加 release 的 SFT 数据
configs/midtrain2_545m.yaml  主学生的第二次 midtrain：Qwen3.5-4B 写的解答占 80%
configs/midtrain3_545m.yaml  主学生的第三次 midtrain：接着 midtrain2 训，解答换成 corpus_4b_v2
configs/arms/pretrain.yaml 小规模重训的训练配置
configs/smoke/*.yaml       CPU 冒烟配置
scripts/setup_pc.sh        5070 Ti 机器一次性安装（CUDA 12.8 wheel）
scripts/run_100m_pipeline.sh  100M 全流程
scripts/build_pretrain_data.sh  在 Mac 上从 admitted release 做出 data/pretrain（去污染 + 换 id）
scripts/build_pretrain_full.sh  同样做出主学生用的 data/pretrain_full：全部训练 token，authored 去掉和 SFT、OPD 重叠的文档
scripts/colab_pretrain.sh  Colab 上 pretrain / midtrain，checkpoint 镜像到 Drive，断线重跑即续训
scripts/colab_sft.sh      Colab 单卡上 SFT，训完做 chat 评测；输入输出都在 Drive，换台虚拟机重跑即续训
scripts/colab_start.py, colab_tail.py  在 Mac 上用 Colab CLI 发给虚拟机：后台依次跑两个 SFT、查看进度
scripts/colab_sft_watch.sh  一次训练（SFT 或蒸馏）从上传、启动到收尾；训练中每 5 分钟把 log.jsonl 和日志拉回 out/RUN
scripts/colab_put.sh, colab_get.sh  分块上传、下载大文件（colab upload/download 超过几百 MB 会 500），两边核对 sha256
scripts/colab_eval_start.py, colab_eval_tail.py, colab_eval_watch.sh  在 Colab G4 上用 vLLM 评测学生：上传、启动、每 5 分钟查看一次，结束后把结果和日志拉回 results/ 再关机
scripts/plot_results.py    蒸馏的 loss 曲线（每个 run 一张）、各阶段结果的总览图、第一步和第二步的对比图
scripts/kd_fit_check.py    在 Mac 上算学生和教师分布的差距：ce、fkl、rkl、熵、和教师首选 token 的一致率
scripts/nscc_setup.sh, nscc_pretrain.pbs  NSCC 一次性环境 + PBS 作业
scripts/nscc_train.sh      在 1、2、4 张 A100 上提交预训练 / midtrain
scripts/nscc_probe.pbs     NSCC 上短跑，比较三种核的速度和显存
scripts/nscc_probe_ddp.pbs 主训练前的短跑：2 卡的速度和显存（key 64、key 32、序列 4096）、GPU 利用率、模块耗时、评估和续训
scripts/nscc_arms.sh, nscc_arm.pbs  NSCC 上提交小规模重训
scripts/nscc_eval.pbs      NSCC 上用一张 A100 评测 HF 模型：GSM8K、MATH-500（默认 base 模式 4 个示例，也可 chat 模式加题目文件）和 SFT 验证集答案的 NLL
scripts/summarize_runs.py  每个 run 一行：速度、显存、验证 loss
scripts/generate.py        手动试 HF 模型：预训练模型续写输入的文本，`--chat` 和 SFT 模型对话（Mac 上用 MPS）
scripts/require_gpu.py     作业开始时检查 GPU，用不了就停止，不在 CPU 上耗 walltime
scripts/smoke_cpu.sh       10M 模型在 CPU 上把全流程跑一遍（约 5-10 分钟）
tests/                     损失函数单测；词表 / repack 检查；与 HF 权重的 logits 对拍；混合结构的对拍、训练循环和 fla 核；SFT 的格式、切批和续训；教师解答的数据池
```

## 环境

5070 Ti 机器（Linux / WSL）：

```bash
bash scripts/setup_pc.sh
source .venv/bin/activate
python -m tests.test_losses
python -m tests.test_model_matches_hf      # 下载 Qwen3-0.6B，约 1.2 GB
bash scripts/smoke_cpu.sh                  # 可选，全流程冒烟
```

Blackwell 显卡要 PyTorch 2.7+ 和 CUDA 12.8 的 wheel，`setup_pc.sh` 已经指定。注意力用 PyTorch 自带的 SDPA，不依赖 flash-attn 包。

## 100M 全流程

按 `scripts/run_100m_pipeline.sh` 里的顺序一步一步跑，第一次不要整个脚本一口气跑。

| 阶段 | 命令 | 预估 |
|---|---|---|
| 数据 | `bash scripts/build_pretrain_data.sh <release>`（或从 HF 重做：`prepare_pretrain --source ... --decontam`） | Mac 上约 5 分钟 |
| 预训练 1.6B token | `train.pretrain configs/pretrain_100m.yaml` | A100 约 2 小时，H100 约 1-1.5 小时，L4 约 6 小时（按 FLOPs 估算） |
| midtrain 0.4B token | `train.pretrain configs/midtrain_100m.yaml` | 预训练的四分之一 |
| 教师写 SFT 数据 | `gen_teacher_solutions --teacher Qwen/Qwen3.5-4B --dataset gsm8k/math` | 1-2 小时，vLLM 更快 |
| SFT | `train.sft configs/sft_100m.yaml` | 30 分钟 |
| OPD 500 步 | `train.opd configs/opd_100m.yaml` | 1-2 小时 |
| 评测 | `eval.run_eval --tasks gsm8k math500 --mode chat` | 每个模型 10-20 分钟 |

每次评测都会往 `results/summary.jsonl` 追加一行，这个文件就是报告里的表。

显存要点：logits 是大头（学生 10 万词表，教师 24.8 万），所有损失都分块计算（`loss_chunk`），从不生成完整 `[B*T, V]`。
100M 学生 + Qwen3.5-4B 教师的 OPD 估计 12-14 GB，偏紧，第一次跑时看一下峰值显存。9B（18 GiB）和 27B 教师放不进 16 GB，只在 NSCC 上跑。

### 词表和教师

教师是 Qwen3.5 / 3.6 / 3.8，全系列共用一套分词器（248,077 个 token，vocab 和 merges 文件相同，实测切出的 id 一致）；Qwen3 系列（151,936）不能当 OPD 教师。

学生用这套分词器的裁剪版 `tokenizer/qwen38-math96k`：101,702 个 token，模型 `vocab_size` 补到 101,760。`build_vocab.py` 从 admitted release 的 108 亿 token 统计频率，保留前 98,304 个，再补上 SFT / OPD / 评测数据用到的 id、全部特殊 token、教师（Qwen3.5-0.8B）在数学解答上给过 ≥1e-4 概率的 token、256 个字节等基础符号，最后按 BPE merge 关系补齐父 token。裁掉的基本是其他语言的 token：

- 被裁 token 只占语料的 0.047%，它们沿 merge 树拆成保留的小段，文本不变；数学任务文本用到的 id 全部保留。
- 数学文本上教师平均只有 0.005% 的概率落在学生词表外（held-out 解答上最多 1.3%）。
- 已切好的数据不用重新分词：`repack_shards.py` 查表换 id。不含被裁 token 的文本，裁剪后的 tokenizer 和查表结果逐 token 相同（`tests/test_vocab.py`）。
- `100m` / `200m` / `500m` 总参数 75M / 154M / 469M（全词表时 150M / 266M / 619M），非嵌入参数 22.6M / 75.5M / 365M 不变，分析时按非嵌入参数算。每 token 算力是全词表的 0.52 / 0.59 / 0.75。
- 学生 id 和教师 id 不同，`mathlm/vocab.py` 的 `VocabMap` 负责换算。`opd.py` 还没接上映射（教师 logits 取 `new_to_old` 那些行再 log_softmax），接上之前它的词表一致性断言会直接报错；冒烟流程仍用完整词表。

#### 两种词表方案并存（还没定用哪个）

不裁剪的方案也能直接跑：`tokenizer/qwen38-full` 是同一个工具（`build_vocab --top-k 248077 --pad-to 256`，不做任务和教师补词）建出的完整副本，id 和 Qwen3.8 完全一样，`vocab_size` 补到 248,320，和教师的 lm_head 一样大。两套数据是同一批文档（同样的分片、同样去掉 516 篇污染文档），只是 id 不同，所以两种方案可以直接对比。

| | 裁剪（默认） | 不裁剪 |
|---|---|---|
| tokenizer | `tokenizer/qwen38-math96k`（101,702） | `tokenizer/qwen38-full`（248,077） |
| 模型配置 | `configs/model/{100m,200m,500m}.yaml` | `configs/model/*_fullvocab.yaml` |
| 训练配置 | `configs/{pretrain,midtrain}_100m.yaml` | `configs/{pretrain,midtrain}_100m_fullvocab.yaml` |
| 数据 | `data/pretrain/` | `data/pretrain_fullvocab/`（`VOCAB=tokenizer/qwen38-full OUT=data/pretrain_fullvocab bash scripts/build_pretrain_data.sh <release>`） |
| 100M 每 token 算力 | 0.52× | 1×（A100 约 4 小时） |
| OPD | 要先给 `opd.py` 加 id 映射 | 现在的 `opd.py` 直接能用 |

教师是线性注意力混合结构。`AutoModelForCausalLM` 会把它加载成纯文本的 `Qwen3_5ForCausalLM`，不带视觉部分，所以实际占用比仓库里的权重文件小（Qwen3.5-4B 的 8.7 GiB 含视觉部分）。`opd.py` 左 padding 后的教师打分已和不 padding 的结果对过，差别在 1e-4 以内。GPU 上做 OPD 前要装 `flash-linear-attention` 和 `causal-conv1d`，否则 transformers 会退回纯 PyTorch 的参考实现，结果正确但慢很多。

### 数据格式

- 预训练 / midtrain 自有语料：每行 `{"text": "..."}`，用 `prepare_pretrain --jsonl name=path --decontam` 变成 shard，然后在 midtrain 的 `mixture` 里给权重。已经用完整 Qwen3.8 词表切好的池子（admitted release 的 `lm/<pool>`）用 `repack_shards --decontam` 换成学生 id。
- SFT：每行 `{"problem": "...", "solution": "..."}`，或者 `{"messages": [...]}`。前者在题目后加 boxed 指令；后者原样拼成 ChatML，系统提示照留、不加指令，每一轮助手回答都算 loss。你用 27B 合成的 SFT 数据直接放进来，先过 `decontam`。这批数据只能用在 Qwen3.8-27B 那一组。
- OPD prompt：每行 `{"problem": "...", "answer": "..."}`，有 `answer` 时 `opd.py` 会记录学生采样的正确率。

## 研究网格（问题 1）

| 维度 | 取值 |
|---|---|
| 学生 | 100M / 200M / 500M，同配方预训练（20 token/参数：2B / 4B / 10B） |
| 教师（规模轴） | Qwen3.5-2B / 4B / 9B / 27B：同一代，只差大小 |
| 教师（质量轴） | Qwen3.8-27B 对比 Qwen3.5-27B：层数、宽度、大小相同，只差训练 |
| 方法 | SFT（教师写的数据）、OPD（从 midtrain 模型直接 OPD）、SFT→OPD |
| 对齐 | 每个 arm 的学生看过的 token 数相同（SFT 的 epoch 数和 OPD 的 `steps × samples × 长度` 对齐） |
| 指标 | GSM8K、MATH-500 准确率；教师解答的 held-out NLL（小学生准确率接近 0 时靠它） |
| 对照 | Qwen3.5-0.8B-Base 走完全相同的 midtrain → SFT → OPD |

每个 arm 一行命令，例如：

```bash
python -m mathlm.train.opd configs/opd_100m.yaml --set teacher=Qwen/Qwen3.5-2B --set out_dir=out/opd_100m_t2b
python -m mathlm.train.opd configs/opd_100m.yaml --set divergence=jsd --set out_dir=out/opd_100m_jsd
python -m mathlm.train.sft configs/sft_100m.yaml --set model=Qwen/Qwen3.5-0.8B-Base --set out_dir=out/sft_qwen35_08b
```

SFT 数据必须由做 OPD 的那个教师生成（`gen_teacher_solutions --teacher ...`），否则两个方法的对比混进了数据差异。

## 六个里程碑

骨架把每一步都写好了，但"会用"和"学会"是两回事。建议顺序：

1. **模型对拍**：读 `model.py`，跑 `tests/test_model_matches_hf.py`。练习：删掉 `Attention.forward` 自己重写到对拍通过。
2. **训练循环**：读 `train/pretrain.py` 和 `train/common.py`，跑冒烟，再跑 100M。看懂 WSD、分块 CE、断点续训。
3. **midtrain**：看 anneal 阶段 loss 的下跌和 GSM8K base 分数的变化。
4. **SFT**：读 `train/sft.py` 的 loss mask。练习：改成 packing。
5. **OPD**：读 `losses.token_divergence` 和 `train/opd.py` 的 `divergence_pass`。练习：把 `sampled_reverse_kl` 和 `reverse_kl` 在同一批样本上对比梯度方差。
6. **一张图**：从 `results/summary.jsonl` 画教师规模 × 学生规模的增益图，写下假设、结果、解释。

配套阅读：SmolLM2、OLMo 2、MiniCPM（WSD / anneal），GKD、Thinking Machines 的 OPD 文章（蒸馏），Dr. GRPO（RL）。

## 怎么判断训练正常

- 初始 loss 约 ln(101760) ≈ 11.5，几百步内掉到 6-7，100M 在 1.6B token 后 FineWeb-Edu 验证 loss 大致 3.3-3.8（词表大，数值比 GPT-2 分词的 nanoGPT 高是正常的）。
- `grad_norm` 稳定在 1 以下，突然飙升就降 lr。
- midtrain 开始后 `val/finemath` 明显下降，`val/fineweb_edu` 略升是正常的。
- OPD 的 `reverse_kl/token` 应单调下降，`sample_acc` 缓慢上升，`comp_len` 不应暴涨（暴涨说明学生学会了不停）。

## 混合结构学生（主学生）

`configs/model/hybrid545m.yaml`：1024×24，每 4 层里 3 层线性注意力、1 层全注意力，ffn 3584，key 64，value 128，裁剪词表，最大位置 131,072。主体 460M，token 表 104M，总量 564M，文件名沿用 key 32 时的 545M。和 Qwen3.5-0.8B 比，只有 `in_proj_qkv`、`conv1d` 和 token 表的形状不同。为什么这样定，见 `docs/DESIGN.md` 2.1.1。

上面按 FLOPs 估算的训练时间不适用于这个结构：线性注意力的核只占矩阵乘法量的百分之几，却占线性层大部分训练时间。下面是 key 32 时在单张 A100 上实测的（2026-11-05，30 步，不含评估和保存）：

| 核（`precision`） | batch | tok/s | 显存 | 跑 10B | 费用 |
|---|---|---|---|---|---|
| `bf16` | 6 | 8,398 | 31.9 GiB | 13.8 天 | 约 21,200 SU |
| `fp32` | 6 | 10,257 | 31.6 GiB | 11.3 天 | 约 17,300 SU |
| `fla`（梯度检查没过，不要用） | 8 | 13,863 | 31.2 GiB | 8.4 天 | 约 12,800 SU |
| `fla_bf16`（2026-11-06 测，开着损失 checkpoint） | 8 | 18,031 | 30.1 GiB | 6.4 天 | 约 9,860 SU |
| `fla_fused`（训练用这个，2026-11-06 测，关掉损失 checkpoint） | 8 | 29,122 | 23.6 GiB | 4.0 天 | 约 6,100 SU |

最后两行来自 `profile_step`，它每个 micro-batch 都跑一次 clip 和 Adam，实际训练每 8 个才跑一次。

`configs/pretrain_545m.yaml` 的配方：序列长度 4096，每卡 batch 3，每步 196,608 token（1、2、4 卡分别累积 16、8、4 次），峰值 lr 8e-4，warmup 300 步，最后 20% 用 1-sqrt 衰减到 8e-5，不再单独跑 midtrain。数据是发布数据里的全部训练 token，共 107.6 亿（FineMath 101.40 亿、FineWeb-Edu 6.00 亿，authored 和 curriculum 合并成 `textbook` 共 1,952 万），约 5.47 万步。这个配方 2026-11-06 到 11-08 在 4 卡上跑完了全部数据，结果见下面的「主训练结果」。

下面是 2026-11-06 在 key 64、2 卡、数据都已读过时用 `pretrain.py` 测的：

| 配置 | CE | tok/s | 不同步的 micro-batch | 最后一个 micro-batch | 显存 |
|---|---|---|---|---|---|
| 5 × 2048 | 普通分块 | 58,873 | 341.1 ms | 353.4 ms | 32.69 GiB |
| 5 × 2048 | `F.linear_cross_entropy` | 60,390 | 332.6 ms | 344.5 ms | 26.95 GiB |
| 6 × 2048 | `F.linear_cross_entropy` | 60,403 | 400.0 ms | 411.6 ms | 30.24 GiB |
| 3 × 4096（配方） | `F.linear_cross_entropy` | 58,232 | 415.3 ms | 426.9 ms | 30.25 GiB |

普通分块 CE 下 6 × 2048 在第 2 步爆显存。续训后的第一步多一份梯度，6 × 2048 时是 32.35 GiB，3 × 4096 的 token 数相同。A100 上约 4 GiB 在 PyTorch 之外，它能用的约 35.5 GiB。

更早一次，同一天在 key 32、12 × 1024 下测的。去掉 clip 和 Adam 后，这个 batch 每个 token 比 B=8 快约 4%：

| 运行 | tok/s | 读数据 | 不同步的 micro-batch | 最后一个 micro-batch | 显存 |
|---|---|---|---|---|---|
| 单卡，数据全部首次读取 | 18,039 | 299.6 ms | 379.7 ms | 380.6 ms | 33.40 GiB |
| 2 卡，rank 1 首次读取 | 35,425 | 0.5 ms（rank 0） | 384.6 ms | 1,299 ms | 33.43 GiB |
| 2 卡，数据都已读过 | 62,472 | 0.5 ms | 385.0 ms | 395.5 ms | 35.47 GiB |

首次读取是这里最大的开销：scratch 上每页约 12.5 ms，系统也不会提前多读，而采样器按打乱的顺序读，每个窗口只读一次。因此训练开始时先把用到的分片顺序读一遍（`preread_data`，默认打开）。2.1B 数据的 7.82 GiB 首次读取用了约 30 秒，全部 40 GiB 估计约 2.5 分钟。数据读过之后，2 卡约是单卡估算值（约 32,100 tok/s）的 1.95 倍，同步每步只多约 10 ms。按 3 × 4096 的速度，加上评估和保存（实测每轮约 29 秒），主训练 2 卡约 52.3 小时、6,700 SU，4 卡约 26.7 小时、6,800 SU。

预读的缓存在 scratch 上留不住：主训练开始后 16–30 分钟，读数据就从 0.3 ms 升到 46–201 ms，之后随 scratch 的负载起伏，4 卡速度从 116,000 降到 70,000–98,000 tok/s（2026-11-07）。所以 `scripts/nscc_pretrain.pbs` 现在把数据复制到节点内存盘 `/dev/shm`，从那里训练，作业结束时删除；复制失败就退回预读。上面的估算是数据一直在内存里的速度：2026-11-07 改从 `/dev/shm` 读之后，直到训练结束都在 116,000 tok/s 左右，读数据约 0.25 ms，复制 41 GiB 数据用了 117 秒。

```bash
python -m tests.test_model35_matches_hf       # 和 transformers 对拍，含真实的 Qwen3.5-0.8B 权重，约半分钟
python -m tests.test_pretrain35               # loss 下降、续训完全一致、DDP 和单进程一致、能换进程数续训，约半分钟
python -m tests.test_fla_kernel               # fla_bf16 和 fla_fused 的梯度和 fp32 核对拍，约 2 分钟，需要 CUDA，否则跳过
python -m tests.test_fused_ce                 # F.linear_cross_entropy 的梯度和 fp32、普通分块 CE 对拍，秒级，需要 CUDA，否则跳过
python -m tests.test_sft                      # SFT 的对话格式、loss 的位置、切批，以及续训和一次跑完逐位相同，CPU 上几秒
```

精度：权重和 Adam 状态是 fp32，保存的权重是 bf16，前向的矩阵乘法在 bf16 autocast 下。权重不用 bf16，是因为一步 Adam 的更新大多小于 bf16 的舍入步长（小模型上 lr 2e-5 时约 97% 的权重完全不变）。核和归一化跟着 `precision` 走：`fla` 和 `fp32` 是 fp32，`bf16` 是 bf16。`fla_bf16` 的 q、k、v 和 beta 用 bf16，衰减和核内状态仍是 fp32，归一化也是 fp32。`fla_fused` 再把归一化和短卷积换成 `fla` 的融合实现，公式和权重都不变，训练用它。`fla` 的衰减参数梯度和 fp32 核对不上（`A_log`、`dt_bias` 的余弦只有 0.72–0.93），不要用它训练。模型文件默认 `bf16`，这样 Mac 上也能跑，NSCC 的训练配置用 `model_overrides: {precision: fla_fused}` 换核，换核不影响权重。

### 在 NSCC 上跑

额度和队列见 [NSCC FAQ](https://help.nscc.sg/aspire2a/faqs/)。A100 每张卡每小时 64 SU，`myusage` 查用量，`myprojects` 查 `qsub -P` 要填的项目 ID。

1. 把仓库和 `data/pretrain/`、`data/pretrain_full/` 传到 scratch 下的 `mathlm/mathlm/`，在登录节点运行 `module load python/3.11.7-gcc11 && bash scripts/nscc_setup.sh`。用 rsync 排除目录时要写 `--exclude '/data'`，不带开头的 `/` 会把代码包 `mathlm/data/` 也排除掉。
2. 短跑：`qsub -P <project-id> scripts/nscc_probe.pbs`，结束后 `python scripts/summarize_runs.py 'out/probe/*'`。
3. 主训练前的短跑：`qsub -P <project-id> scripts/nscc_probe_ddp.pbs`，2 卡，约 10 分钟、25 SU，用已有的 2.1B 数据，不用等全部数据传完。CE 走 torch 的 `F.linear_cross_entropy`。它先在 GPU 上核对这个 CE 的梯度，再跑 5 × 2048、6 × 2048、3 × 4096、5 × 2048 的单卡模块耗时，最后跑一遍评估、保存和续训。6 × 2048 崩溃时，续训退回 5 × 2048；3 × 4096 崩溃时，改跑 2 × 4096。日志每行的 `data_ms` 是读一个 micro-batch 的时间，`batch_ms` 是不同步的 micro-batch，`last_batch_ms` 是一步里最后一个，2 卡时还包括平均梯度和等另一张卡，`scripts/summarize_runs.py` 会列出它们的中位数。这个作业不再核对梯度，因为梯度和 B 无关，换核之后在 GPU 上跑 `python -m tests.test_fla_kernel`。2026-11-06 的核对结果：两个核都通过，最差余弦 0.9986 和 0.9982。不用 4 卡，是因为 2026-11-06 申请 4 卡的作业启动 1 秒就退出（退出码 28，日志为空），1 卡和 2 卡正常，原因还不清楚。
4. 小规模重训：`PROJECT=<project-id> bash scripts/nscc_arms.sh`，结束后 `python scripts/summarize_runs.py 'out/arm_*'`。每个模型占一张卡，并排跑。比较相同 token 数和相同时间下的验证 loss，差距小于两个种子之间的差距就算没有差别。
5. 主训练用 4 卡。2026-11-06 这样提交后正常运行，第 1–50 步 116,497 tok/s，正好是 2 卡（58,232 tok/s）的 2 倍。之前进 `gdev` 的 4 卡作业启动就退出（退出码 28），原因不清楚，这次没有出现：

```bash
PROJECT=<project-id> GPUS=4 HOURS=32 CONFIG=configs/pretrain_545m.yaml bash scripts/nscc_train.sh
```

`GPUS` 可以是 1、2、4，CPU 和内存按卡数配好。不超过 24 小时走 g1、g2、g3，超过走 `glong`，上限 120 小时。超 walltime 就再运行一次同样的命令，它从最后的 checkpoint 接着训，也可以换卡数（用 2 卡时写 `GPUS=2 HOURS=56`）。2 卡比单卡多花约 3% 的 SU，时间减半；4 卡比 2 卡估计多花约 2%，时间再减半。`configs/pretrain_545m.yaml` 的 `total_tokens` 和 mixture 对应 `data/pretrain_full`。`configs/opd_545m.yaml` 还没跑过；`opd.py` 还要先接上词表映射、改教师的 prompt，并支持把 27B 教师分到多张卡上。

### 主训练结果（2026-11-08）

`configs/pretrain_545m.yaml` 在 4 张 A100 上跑完了全部 54,729 步、107.6 亿 token。
- 第一个作业 2026-11-06 开始，读 scratch，跑到第 22,500 步。
- 第二个作业从第 22,501 步的 checkpoint 续训，改读 `/dev/shm`，用了 15 小时 46 分钟，2026-11-08 03:44 结束，退出码 0。
- 两个作业共约 29.9 小时、7,670 SU。按数据一直在内存里估算是 26.7 小时，多出的约 3.2 小时主要花在 scratch 变慢的那段。

| 验证 loss | 第 21,000 步 | 第 43,500 步（衰减前） | 第 54,728 步（结束） |
|---|---|---|---|
| `val/finemath` | 1.6565 | 1.5923 | 1.4290 |
| `val/fineweb_edu` | 3.4848 | 3.4006 | 3.1600 |
| `val/textbook` | 2.4722 | 2.3059 | 2.0999 |

- 学习率不变的第 21,000–43,500 步，finemath 只降了 0.064。最后 20% 的衰减让 finemath 降了 0.163（困惑度降 15%），fineweb_edu 降了 0.241。按衰减前的趋势外推，结束时 finemath 约为 1.574，所以衰减多带来约 0.145。
- 衰减开始后的 1,500 步降得最快，之后每 500 步稳定降 0.004–0.009。到最后，finemath 每 1,000 步还在降约 0.010，再多给数据还会变好。
- 衰减后半段 val 的波动明显变小：finemath 约 0.0014，之前约 0.004。
- `val/finemath` 的绝对值偏乐观：它有 31.9% 的 32-gram 出现在训练集里。它只适合看趋势，不能直接和别的模型比。

`out/pretrain_545m/hf` 是 bf16 的导出，transformers 直接识别为 `Qwen3_5ForCausalLM`。2026-11-08 在 Mac 上核对过两项：
- 和 `CausalLM35` 载入同一份权重后，在一个验证窗口上，两者的隐藏状态和 logits 完全相同。
- 在训练评估用的同 60 个 finemath 窗口上，val 是 1.4288，日志里是 1.4290。

用 `scripts/generate.py` 可以手动试生成，在 Mac 上用 MPS，每秒约 40 个 token：

```bash
python scripts/generate.py out/pretrain_545m/hf                       # 交互，空行退出
python scripts/generate.py out/pretrain_545m/hf -p 'Question: What is 17 + 26?\nAnswer:'
python scripts/generate.py out/sft_c_545m/hf --chat                   # SFT 模型：每行是一个用户问题
```

预训练模型只会续写，提示要写成文档开头的样子，比如 `Question: ...\nAnswer:` 或 `Problem: ...\nSolution:`。SFT 模型加 `--chat`，`--boxed` 再加上评测用的 boxed 指令。

### midtrain 结果（2026-11-08）

`configs/midtrain_545m.yaml` 从预训练结束的 checkpoint（连同 Adam 状态）接着训。
- 数据：textbook_clean 占 30%，finemath 占 70%，fineweb_edu 只评估不训练。textbook_clean 是 textbook 池去掉 863 篇带转义换行的文档后的版本（`mathlm/data/filter_pool.py`），2.5 亿 token 里约读了 4 遍。
- 训练：共 1,272 步、2.5 亿 token，学习率 8e-5 按 1-sqrt 降到 8e-6，没有 warmup。
- 用时：4 张 A100，116,000 tok/s，训练部分 2,567 秒，约 195 SU。

| 验证 loss | 预训练结束 | 第 50 步 | 第 600 步 | 结束（第 1,272 步） |
|---|---|---|---|---|
| `val/textbook_clean` | 2.0999* | 2.0096 | 1.9170 | 1.9039 |
| `val/finemath` | 1.4290 | 1.4299 | 1.4280 | 1.4272 |
| `val/fineweb_edu` | 3.1600 | 3.1622 | 3.1765 | 3.1821 |

\* 预训练时记的是 `val/textbook`。验证数据是同一份，但抽哪些窗口由池子的目录名决定，改名以后抽到的是另一批窗口，所以这一格和后面只能粗略比较。

- textbook 降了约 0.196，困惑度降约 18%。
  - 前 50 步只读了约 300 万个 textbook token，就降了 0.090。预训练里这类文本只占 0.18%，现在占 30%，模型很快调高了它的先验。
  - 到第 600 步（约读了 1.9 遍）又降了 0.093，之后只降了 0.013。后半程既是重复读，学习率也小了，可见再加 textbook 的量收益不大。
- finemath 基本没变（−0.002），主分布没受影响。
- fineweb_edu 的训练权重是 0，涨了 0.022（困惑度 +2.2%），学习率降下来以后涨得越来越慢。预训练的衰减阶段让它降了 0.241，现在还回去约 9%。

两个模型都用 `scripts/nscc_eval.pbs` 在一张 A100 上评测：
- GSM8K 测试集和 MATH-500，base 模式，4 个示例，贪心解码，最多生成 512 个 token；
- release 的 SFT 验证集里 989 条单轮对话，回答部分每个 token 的 NLL。

| | 预训练 | midtrain | 变化 |
|---|---|---|---|
| GSM8K（4-shot） | 5.53%（73/1,319） | 6.75%（89） | +1.2 个点 |
| MATH-500（4-shot） | 5.6%（28/500） | 7.0%（35） | +1.4 个点 |
| SFT 验证集 NLL（107 万 token） | 2.129 | 1.955 | −0.174，困惑度 −16% |
| 平均输出长度（GSM8K / MATH-500） | 653 / 811 字符 | 498 / 746 字符 | −24% / −8% |

- 两项准确率的提升单看都在噪声范围内：按两组独立估计，GSM8K 的差距约 1.3 个标准误，MATH-500 约 0.9 个。不过两项方向一致，NLL 也降得明显，所以 midtrain 至少不比预训练差。SFT 从 midtrain 开始。
- NLL 的降幅和 textbook 验证 loss 的降幅差不多。release 的 SFT 数据和 textbook 池都出自同一套合成数据流程，所以这部分下降里可能有一些只是风格更接近了。
- 两个模型的 MATH-500 都和 GSM8K 差不多，这对小模型来说少见。答案没写 `\boxed` 时，判分会退回去取最后一个数字，可能有些题是碰巧对的。两个模型的判分方式相同，所以对比仍然公平。

### SFT 在 Colab 上跑

主学生做两个 SFT。起点都是 midtrain 的 `out/midtrain_545m/hf`，配方相同（2 个 epoch，每步 63 条，学习率 4e-5 余弦降到 4e-6），共用一份验证集，只差训练数据：

| 配置 | 训练数据 | 每个 epoch | 步数 | 40 GB A100 上 |
|---|---|---|---|---|
| `configs/sft_m_545m.yaml` | GSM8K、MATH 训练集的参考解答 14,471 条，题目后加 boxed 指令 | 约 375 万 token | 460 | 约 10 分钟 |
| `configs/sft_c_545m.yaml` | 上面这些，再加 release 的 24,199 条单轮和 3,633 段辅导对话，原样、不加指令 | 约 4,260 万 token | 1,343 | 约 1 小时 |

- release 的回答从不用 `\boxed`，数学也写成纯文本，所以只有带指令的参考解答能教模型按评测要的格式作答，指令也就成了两种风格的开关。两个模型用同一套 chat 评测（GSM8K、MATH-500，加 boxed 指令），对比就能看出 release 数据带来了什么、又让解题变好还是变差。
- 验证集：GSM8K 和 MATH 各留出的 250 条参考解答，加 release 的验证集（989 条单轮、167 段对话）。日志按来源分别记 `val/gsm8k`、`val/math`、`val/release`、`val/dialogue`，训练前先测一次。
- 对话整段训：系统提示和每一轮都在，只有助手的回答（含 `<|im_end|>`）算 loss。最长的一段 3,604 个 token。
- 每步的 63 条按长度排序后再切 micro-batch，每个最多 12,288 个 token（`micro_batch_tokens`）。整步的 loss 是总和除以 token 数，所以梯度和怎么切无关，排序只是去掉补齐：按 release 数据算，补齐从 37% 降到约 3%。
- 训练跑在 `CausalLM35` 上，和预训练同一个 `fla_fused` 核和融合 CE，梯度都核对过。结果导出到 `out/<run>/hf`，生成到 `<|im_end|>` 就停。

数据在 Mac 上做，约半分钟：

```bash
python -m mathlm.data.build_sft_data --release mathlm_qwen_full_20261101/sft
```

单卡的小任务放 Colab，多卡的大训练放 NSCC。Colab 用 [Colab CLI](https://github.com/googlecolab/google-colab-cli)（`uv tool install google-colab-cli`）在 Mac 上操作。GPU 优先 A100（40 GB，每小时 5.40 CU，和 NSCC 同一种卡）；分不到就用 G4（RTX PRO 6000 Blackwell，96 GB，8.71 CU）。新开的 G4 上自带的 torch 如果没有它（sm_120）的内核，`colab_sft.sh` 会先装 vLLM 带来的 torch。L4（22.5 GB）也能跑，但慢约 3 倍，要加 `--set micro_batch_tokens=6144`。有报告说 `--gpu` 拼错不会报错，而是变成 A100。CU 的价格来自第三方整理（[McCormick](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)），100 CU 是 10 美元。Mac 上的步骤：

```bash
# 打包代码、两份数据和起点模型（midtrain 的导出先从 NSCC 拉回 Mac）
COPYFILE_DISABLE=1 tar czf ~/mathlm_code.tgz --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer requirements.txt pyproject.toml
COPYFILE_DISABLE=1 tar czf ~/mathlm_sft_data.tgz data/sft_m data/sft_c
COPYFILE_DISABLE=1 tar cf ~/mathlm_start.tar out/midtrain_545m/hf
# 开虚拟机、挂 Drive、上传到 MyDrive/mathlm/
colab new -s sft --gpu A100
colab drivemount -s sft
echo 'import os; os.makedirs("/content/drive/MyDrive/mathlm", exist_ok=True)' | colab exec -s sft
colab upload -s sft ~/mathlm_code.tgz /content/drive/MyDrive/mathlm/mathlm_code.tgz
colab upload -s sft ~/mathlm_sft_data.tgz /content/drive/MyDrive/mathlm/mathlm_sft_data.tgz
bash scripts/colab_put.sh sft ~/mathlm_start.tar /content/drive/MyDrive/mathlm/mathlm_start.tar     # 1.1 GB，分块传
# 后台启动后立刻返回：先跑核的梯度测试，再依次 SFT-M、SFT-C，各自训完就评测
colab exec -s sft --timeout 120 -f scripts/colab_start.py
colab exec -s sft -f scripts/colab_tail.py      # 看进度
colab stop -s sft                               # 都跑完以后
```

`colab upload` 和 `colab download` 把整个文件编码成一个请求，1.1 GB 的起点模型上传时报 `500 Server Error`（56 MB 的数据包没问题），所以大文件用 `scripts/colab_put.sh` 和 `colab_get.sh` 按 50 MB 分块传，传完核对两边的 sha256。CLI 连内核默认只等 10 秒，虚拟机一忙就报 `Connection was lost`，所以命令前面加 `REQUEST_TIMEOUT=60`（两个分块脚本自带）。先用 `colab sessions` 确认登录正常。`colab drivemount` 要在终端里手动授权。`colab exec` 默认 30 秒超时，启动脚本几秒就返回，但保险起见给了 120 秒。空闲的虚拟机照样扣点数，下面这条每 10 分钟查一次，任务不在跑了就关掉虚拟机（Mac 要保持开机）：

```bash
REQUEST_TIMEOUT=60 caffeinate -i sh -c 'until colab exec -s sft -f scripts/colab_tail.py | grep -q "is not running"; do sleep 600; done; colab exec -s sft -f scripts/colab_tail.py; colab stop -s sft'
```

不挂 Drive 也可以：输入传到虚拟机本地的 `/content/io`，启动时加 `--env DRIVE=/content/io`。这样不同步 checkpoint，跑完把 `out/` 和 `results/` 打包成 `/content/io/sft_outputs.tar`。代价是什么都留不过虚拟机：中途断了只能重新上传、从头跑，结果也要在 `colab stop` 之前下载：

```bash
colab new -s sft --gpu A100
echo 'import os; os.makedirs("/content/io", exist_ok=True)' | colab exec -s sft
colab upload -s sft ~/mathlm_code.tgz /content/io/mathlm_code.tgz
colab upload -s sft ~/mathlm_sft_data.tgz /content/io/mathlm_sft_data.tgz
bash scripts/colab_put.sh sft ~/mathlm_start.tar /content/io/mathlm_start.tar     # 1.1 GB，分块传
colab exec -s sft --timeout 120 --env DRIVE=/content/io -f scripts/colab_start.py
# 跑完后先下载再关机；这条等它跑完，下载日志和结果（约 2.2 GB，分块），sha256 对上才关机，下载失败就留着虚拟机好重试
REQUEST_TIMEOUT=60 caffeinate -i sh -c 'until colab exec -s sft -f scripts/colab_tail.py | grep -q "is not running"; do sleep 600; done; colab download -s sft /content/sft.log ~/sft.log; bash scripts/colab_get.sh sft /content/io/sft_outputs.tar ~/sft_outputs.tar && colab stop -s sft'
tar xf ~/sft_outputs.tar     # 在仓库根目录解开：out/sft_*_545m/（hf 和日志）和 results/sft_*_545m/
```

打包代码要列出目录，不能用 `--exclude ./data` 排除：macOS 的 tar 不锚定开头，会把代码包 `mathlm/data/` 一起排除掉。

输入和全部输出都在 Drive 的 `MyDrive/mathlm/`：
- 训练中的 `out/<run>/ckpt.pt` 和 `log.jsonl` 每 5 分钟同步一次。
- 训完是 `out/<run>/hf/`，评测是 `results/<run>/`（含这次的 `summary.jsonl`）。`ckpt.pt` 只为续训，有 6.8 GB，导出完成后就从 Drive 删掉。

挂 Drive 时，虚拟机断了就开一台新的，挂上 Drive 再跑一次 `colab_start.py`，不用重新上传：跑完的会跳过，没跑完的从最后的 checkpoint 接着训。Colab CLI 的文档没说本地断开后虚拟机上的任务会不会停，所以训练放在虚拟机后台跑，不靠终端一直连着。这些 CLI 命令 2026-11-08 和装好的 0.7.5 的 `colab --help` 核对过，但还没实际跑过。

### 第二次 midtrain：4B 写的解答（2026-11-11 训完）

SFT-M 只有 1.4 万条参考解答。这一步让 Qwen3.5-4B 给题库里的题写解答，用答对的那些接着第一次 midtrain 训练。

数据分三步做：

1. 题库：`python -m mathlm.data.build_prompt_pool` 从 GSM8K 和 MATH 的训练集、MetaMathQA、NuminaMath-1.5、OpenMathInstruct-2 取带答案的题，去重，按 13-gram 对 GSM8K 测试集和 MATH-500 去污染，再切成互不相交的四份。同一道题的改写版分在同一份里。`data/pool/corpus.jsonl` 有 810,993 题，给这一步用；`dev.jsonl` 的 5,000 题留作评测。
2. 教师生成：`mathlm/data/gen_corpus.py` 在 Colab 的 RTX PRO 6000 上用 vLLM 跑（`scripts/colab_gen_*`）。每题采样 3 条，温度 0.7，top-p 0.95，最多 1,024 个 token，按答案判分。
3. 建池，在 Mac 上约一分半：

```bash
python -m mathlm.data.build_corpus_pool --shards data/corpus/qwen35_4b/out --out data/pretrain_full/corpus_4b --expect-shards 82
```

生成的 2,431,596 条里，49.2% 写到 1,024 个 token 还没写完，5.7% 答错，45.1% 可用。810,532 道题里有 407,594 道（50.3%）至少有一条可用，其中大多数三条都可用。

建池的规则：
- 每条可用的解答是一篇文档：题目和解答按 SFT 和评测用的对话格式拼好，题目后带 boxed 指令，末尾加 `<|endoftext|>`。token id 和 `sft.py` 编码同一条数据的结果一致（`tests/test_corpus_pool.py`）。
- 同一题最多留 3 条，文字相同的只留一条。答对的题大多三条都对，所以限制条数不改变各来源的比例，只是少用数据。
- 文档打乱后再写。生成结果里同一题的三条解答挨在一起，而预训练一个窗口读好几篇文档、中间不隔断，不打乱的话后一条能照抄前一条的答案。抽查 300 个窗口，没有窗口里同一道题出现两次。
- 文字里带聊天标记的丢掉，共 15 条：OpenMathInstruct-2 有些题目里混着 Llama 的 `<|eom_id|>`。
- `val.bin` 是 2,000 道题各一条解答，这些题的解答都不进训练。只从 OpenMathInstruct-2 和 NuminaMath 里抽：GSM8K 和 MATH 训练集的题在 MetaMathQA 里有改写版，改写版会留在训练里。

结果是 1,092,146 篇、680,908,971 个 token（平均 624 个，最长 1,980 个），2.5 GB。

| 来源 | 训练 token | 占比 |
|---|---|---|
| NuminaMath-1.5（cn_k12、orca_math、synthetic_math） | 2.76 亿 | 40.6% |
| OpenMathInstruct-2 | 2.56 亿 | 37.6% |
| MetaMathQA | 1.35 亿 | 19.9% |
| GSM8K 训练集 | 688 万 | 1.0% |
| MATH 训练集 | 632 万 | 0.9% |

训练用 `configs/midtrain2_545m.yaml`，训练代码不变：

| 项 | 设置 |
|---|---|
| 起点 | 第一次 midtrain 的 `out/midtrain_545m/ckpt.pt`，带 Adam 状态 |
| 混合 | corpus_4b 80%，finemath 17%，textbook_clean 3%，fineweb_edu 只评估 |
| 总量 | 17.02 亿 token，8,659 步 |
| 各池读的量 | corpus_4b 2 遍，finemath 2.89 亿 token，textbook_clean 2.7 遍 |
| 学习率 | 100 步升到 1e-4，之后按 1-sqrt 降到 1e-5 |
| 用时（估计） | 4 张 A100 约 4.1 小时、1,100 SU，按第一次 midtrain 的 116,000 tok/s 算 |

- 第一次 midtrain 结束时学习率是 8e-6，所以先 warmup。学习率乘步数的总和是第一次的 8.5 倍。
- 1-sqrt 衰减到一半时学习率是峰值的 37%，所以第二遍读解答是低学习率的收尾。
- textbook_clean 第一次读了约 4 遍，后半程已经不降，这次只给 3%。
- 这样打包有两个代价。窗口边界会切开一篇文档，约 8% 的 token 是在看不到题目的情况下训练的。文档之间不隔断，后面的题能看到前面无关的题和解答，而评测时提示是单独一条。主训练读文档也是这样，之后逐条训练的阶段会修正。
- `val/corpus_4b` 在第二遍回升，就说明模型在背训练题。

上传数据池和 dev 题目，训练，然后按 SFT 的评测方式评测（chat 模式，最多 1,536 个 token），多加 dev 的 5,000 题：

```bash
rsync -a data/pretrain_full/corpus_4b <nscc>:<scratch>/mathlm/mathlm/data/pretrain_full/
rsync -a data/pool/dev.jsonl <nscc>:<scratch>/mathlm/mathlm/data/pool/
PROJECT=<project-id> GPUS=4 HOURS=6 CONFIG=configs/midtrain2_545m.yaml bash scripts/nscc_train.sh
qsub -P <project-id> -v MODEL=out/midtrain2_545m/hf,TAG=midtrain2_545m,MODE=chat,MAX_NEW=1536,BATCH=128,PROBLEMS=data/pool/dev.jsonl scripts/nscc_eval.pbs
```

评测估计 70 到 90 分钟，没有实测；dev 排在最后，超时只丢它。对照是 SFT-M 的 GSM8K 16.2% 和 MATH-500 7.2%，GSM8K 上 3 个点以内的差别分不出来。

结果（2026-11-11，NSCC 上 2 张 A100，8.3 小时，日志在 `out/midtrain2_545m/log.jsonl`）：
- 验证集最后是 corpus_4b 0.374，第 6,750 步已经是 0.3754，最后近两千步基本不动。相对第一次 midtrain 结束时，finemath 高了 0.061，fineweb_edu 高了 0.254，模型往 4B 的解答上偏了。
- chat 评测（最多 1,536 个 token）：GSM8K 36.4%，MATH-500 23.4%，dev 5,000 题 25.8%（5.1% 写到上限）。SFT-M 是 16.2% 和 7.2%。后面的蒸馏都从这里出发。

### OPD 第一步：学生自己写解答（2026-11-11 跑完）

在线蒸馏（OPD / GKD）训练的是学生自己写出来的文本：学生先对题目采样，教师再对这些文本逐个位置给出它的分布（`mathlm/data/score_teacher.py`），学生朝这个分布学。这一步只做采样。

- 题目是 `data/pool/dev.jsonl` 后面接 `data/pool/stage2.jsonl`，共 105,000 题，每题 1 条。stage2 的 10 万题没有进过语料，也没有进过 stage1。
- 采样用学生本来的分布：温度 1，不截 top-p，bf16（不用 fp8），最多 1,024 个 token。
- 每片 20,000 题，共 6 片。以后换了新的学生，用新的 `STUDENT` 名字接着写后面的片，输出目录按学生名分开。
- 并发：学生大约是 4B 教师的七分之一，教师用的 1,024 个并发槽填不满这张卡，所以默认开 2,048 个（`SEQS`），每步最多 8,192 个 token（`BATCHED`）。这两个值没有在这个模型上测过；每次轮询会打印 GPU 负载，日志里有每片的 tokens/s。`SEQS=1024 BATCHED=0` 是教师的设置。
- 学生这种尺寸的模型没有在 vLLM 里跑过。所以写第一片之前，学生先用 transformers 和 vLLM 各自贪心解前 64 题，`mathlm/eval/compare_runs.py` 逐题对比：transformers 做对的题里，vLLM 也做对的不到 60% 就停下。判据不用「答案一致的比例」，因为只是舍入不同就会改掉很多答案：这个学生在 Mac 上用 fp32 和 bf16 各解 60 道 dev 题，答案一致的只有 62%，变掉的几乎都是本来就做错的题（29 题里 8 题没变）；fp32 做对的 31 题，bf16 也做对 29 题。
- vLLM 0.33 的 GDN 预填充内核在 key 和 value 大小不同时编译不过（学生是 64 和 128，Qwen3.5 都是 128），所以装完 vLLM 先跑 `scripts/patch_vllm_gdn.py`：改掉这个内核，再在 GPU 上按学生的尺寸和 PyTorch 对一遍结果。

```bash
cat data/pool/dev.jsonl data/pool/stage2.jsonl | gzip > ~/stage2_dev.jsonl.gz
COPYFILE_DISABLE=1 tar czf ~/mathlm_code.tgz --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer requirements.txt pyproject.toml
colab new -s stu --gpu G4
JOB=student caffeinate -is bash scripts/colab_gen_watch.sh stu 0:             # 全部 6 片，结束后关机器
```

监视脚本会上传代码、题目和 `out/midtrain2_545m/hf`，每 5 分钟看一次进度，分片写完就拉回 `data/stage2/midtrain2_545m/out`。每片的 `.done` 里有正确率、被截断的比例，以及 `same_tokens`：文本重新分词后和采样时的 token 完全相同的样本比例（教师那一步是对文本重新分词的）。

在 Mac 上用假的 vLLM（内部是 MPS 上的 transformers）试过 16 题：流程走通，温度 1 下 16 条里 5 条答对、3 条被截断，1 条重新分词后有差别。把其中 6 条送进教师那一步，教师的 NLL 是 0.72，top-1 是 0.877；在教师自己的解答上是 0.088 和 0.951。真正的 vLLM 没有在这个学生上跑过，速度也没有测过。

2026-11-11 跑完（前两次失败：一次是 CUDA 在 vLLM fork 引擎之前就初始化了，一次是上面那个内核）：104,951 条样本，8,380 万个新 token（平均 798 个），答对 15.8%，39.5% 截在 1,024，`same_tokens` 0.718。教师那一步用 `--all-rows` 保留全部样本，见下一节。

### 离线蒸馏：先 FKL，再 RKL

两份数据，各用以它为采样分布的那个方向。序列级的 KL 按链式法则拆成逐位置的 KL 之和，但期望要在产生样本的模型下取：教师自己的解答（stage1）估计的是 KL(教师‖学生)，学生自己的样本（stage2）估计的是 KL(学生‖教师)。

- 起点是第二次 midtrain（`out/midtrain2_545m/hf`）：它 1.7B 个 token 里 80% 是 4B 的解答，本身就相当于一次大范围的 SFT。之前的 SFT-M、SFT-C 不用。
- 目标都是 `score_teacher` 存下的 21 个桶：教师在每个位置的 top-20，加上其余词表的总质量（学生那边用排除这 20 个 id 的 logsumexp 精确算）。`mathlm/losses.py` 的 `kd_terms`：
  - FKL = Σ P·log(P/Q)，对 logits 的梯度：列出的 token 是 q − P，其余是 q·(1 − P_rest/Q_rest)；
  - RKL = Σ Q·log(Q/P)，梯度是 q·(log(Q_b/P_b) − RKL)，b 是 token 所在的桶。下一个 token 的期望是精确求和的，不用策略梯度和重要性权重；前缀当作数据，和 GKD 一样。教师给某个桶的对数概率低于 −30 时按 −30 算，免得变成无穷；
  - 学生的 token 切开了教师 token 的位置（约 0.2%）没有教师分布，三种 loss 在那里都用 CE。
- `mathlm/train/kd.py` 训练，行、切批、续训和导出都用 SFT 的那一套；每一行都核对一遍，必须和教师打分时的 token 逐个相同。日志里每一步和每个验证集都同时记 ce、fkl、rkl，不管这次训的是哪个，所以也能看到它对另一个方向的影响。midtrain2 在 48 条教师 dev 解答上（Mac，fp32）：ce 0.270，fkl 0.184，rkl 0.337。

第一步，FKL（`configs/kd_fkl_545m.yaml`）：stage1 的 90,226 条、4,870 万个位置，一个 epoch，1,433 步，学习率等照 SFT-M。A100 上估计一小时左右，没实测。训练数据只传 kd 读的数组（每个位置的 top-k 和行），用 ssh 边打包边传，Mac 上不落归档：

```bash
COPYFILE_DISABLE=1 tar czf ~/mathlm_code.tgz --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer requirements.txt pyproject.toml
COPYFILE_DISABLE=1 tar cf ~/mathlm_start.tar out/midtrain2_545m/hf
colab new -s kd --gpu A100
echo 'import os; os.makedirs("/content/io", exist_ok=True)' | colab exec -s kd
colab upload -s kd ~/mathlm_code.tgz /content/io/mathlm_code.tgz
SSH=1 bash scripts/colab_put.sh kd ~/mathlm_start.tar /content/io/mathlm_start.tar
bash scripts/colab_put_kd.sh kd data/stage1/qwen35_4b/scores                     # 约 6.1 GB
colab exec -s kd --timeout 120 --env DRIVE=/content/io --env CONFIGS=configs/kd_fkl_545m.yaml -f scripts/colab_start.py
REQUEST_TIMEOUT=60 caffeinate -i sh -c 'until colab exec -s kd -f scripts/colab_tail.py | grep -q "is not running"; do sleep 600; done; colab download -s kd /content/sft.log ~/kd_fkl.log; bash scripts/colab_get.sh kd /content/io/sft_outputs.tar ~/kd_fkl_outputs.tar && colab stop -s kd'
tar xf ~/kd_fkl_outputs.tar      # out/kd_fkl_545m/（hf 和日志）、results/kd_fkl_545m/
```

学生样本的教师分布（可以和第一步同时跑）：`JOB=student` 用 `--all-rows`，错的、截断的都留；截断的样本不补 `<|im_end|>`。先在 300 条教师自己的 dev 解答上核对内核（学生样本上教师的 NLL 本来就高）。新开的 G4 上 torch 如果没有这张卡的内核，流水线会先装 vLLM 带来的 torch。约 9,700 万个教师 token，两个进程，估计两小时以内；拉回 Mac 约 13 GB：

```bash
colab new -s sc2 --gpu G4
JOB=student caffeinate -is bash scripts/colab_score_watch.sh sc2 start    # STUDENT 默认 midtrain2_545m，6 片
```

第一步的结果（2026-11-11，A100，训练 70 分钟、评测 32 分钟）：
- 1,000 条教师 dev 上：fkl 0.1956 → 0.1834（−6.2%），交叉熵 0.2857 → 0.2804，rkl 0.3725 → 0.4025（+8.1%）。曲线见 `docs/kd_fkl_curves.png`。
- GSM8K 36.4% → 37.2%，MATH-500 23.4% → 22.6%，逐题配对都在噪声以内。
- `scripts/kd_fit_check.py` 在 Mac 上用 fp32 重算同一组 1,000 条，和日志差不到 0.0004。学生的熵 0.277 → 0.329，本来就比教师宽：教师温度 1 时 0.135，按采样设置（温度 0.7、top-p 0.95）是 0.073。学生最可能的 token 和教师一致的比例 91.7% → 91.9%。所以 FKL 让学生的概率摊得更开（rkl 因此上升），贪心解码的选择几乎没变（分数因此没动）。
- 教师的解答是 fp8、温度 0.7、top-p 0.95 采的，只留答对且没截断的；目标是教师温度 1 的分布。
- 各阶段的结果汇总在 `docs/results_overview.png`，由 `scripts/plot_results.py` 生成。

第二步，RKL（`configs/kd_rkl_545m.yaml`），是第一步的对照：
- **和第一步相同**：起点（midtrain2）、目标（C）、学习率和调度、每步 63 条、1,433 步。
- **只换两样**：文本换成学生自己的样本，方向换成 RKL。样本就是 midtrain2 采的，所以起点上完全同策略。
- **步数**：`epochs: 0.9027` 从 99,952 条里随机取 90,226 条，正好 1,433 步。学生的样本更长，约 7,200 万个位置。
- **两组验证集**：学生 dev 1,000 条，rkl 是这一步要降的；第一步用过的同一组教师 dev 1,000 条，fkl 看代价。

在 G4 上训。新开的 G4 自带的 torch 如果没有 sm_120 的内核，`colab_sft.sh` 会先装 vLLM 带来的 torch（2.14.0+cu130，学生这个结构的梯度测试就是在它上面过的），fla 不带依赖装，pip 要是换掉了 torch 就停下。A100 上照旧。

`scripts/colab_sft_watch.sh` 一条命令做完上传、启动、看护和收尾：
- 上传代码和起点模型，都核对 sha256；用 `colab_put_kd.sh` 传 kd 读的数组，约 11 GB。
- 每 5 分钟查一次虚拟机，把 `log.jsonl` 和虚拟机日志拉到 `out/kd_rkl_545m/`（`log.jsonl`、`colab.log`），打印最新的训练和验证数。虚拟机中途丢了，曲线也已经在 Mac 上。
- 跑完取回输出（`hf/` 和评测结果），核对后放进 `out/` 和 `results/`，再停机。没跑完就停下的，虚拟机留着，方便看。

```bash
COPYFILE_DISABLE=1 tar czf ~/mathlm_code.tgz --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer requirements.txt pyproject.toml
COPYFILE_DISABLE=1 tar cf ~/mathlm_start.tar out/midtrain2_545m/hf      # 第一步打的包就是它，没变就不用重打
colab new -s kd2 --gpu G4
caffeinate -is bash scripts/colab_sft_watch.sh kd2 configs/kd_rkl_545m.yaml start
```

第二步的结果（2026-11-11，G4，约 2 小时，预估是 2.5 到 3 小时）：上传 35 分钟，训练 63 分钟（每秒 2.65 万 token，第一步在 A100 上是 1.94 万），评测 12 分钟，取回输出后监视脚本自动停机。中间的检查点留在虚拟机上没取回，只有最终的 `hf/`。曲线见 `docs/kd_rkl_curves.png`，和第一步的对比见 `docs/kd_compare.png`。

- 第 0 步的验证和 Mac 上 fp32 重算的数对得上：学生 dev 差不到 0.0003，教师 dev 差不到 0.0005。
- 训练目标降了：学生 dev 上 rkl 0.3296 → 0.2281（−30.8%），fkl 0.4225 → 0.3018（−28.6%）。ce 0.6355 → 0.7555（+18.9%），即学生离 midtrain2 自己的采样分布远了。
- 代价在教师 dev 上：ce +14.2%，fkl 0.1956 → 0.2395（+22.4%），rkl +7.5%。两组的变化大多在前 100 步。
- 基准：GSM8K 36.4% → 38.4%（逐题配对 +2.0，95% 区间 −0.4 到 +4.3）；MATH-500 23.4% → 19.0%（−4.4，−7.7 到 −1.1，显著变差）。
- 变差是因为输出停不下来：
  - 写到 1,536 个 token 上限的，GSM8K 32.7%、MATH-500 72.4%，midtrain2 是 0.8% 和 5.8%。MATH-500 的平均输出从 733 个 token 变成 1,259 个。
  - 写到上限的输出有 91% 到 95% 在循环。一种是复查循环：写 "Wait" 或 "Let's re-read the problem again"，然后把同样的推导再写一遍，GSM8K 的循环里占 57%，MATH-500 里占 37%。其余是同几行原样重复。
- "Wait" 是从教师那里学来的：
  - 在 midtrain2 的样本上，教师每 1,000 个位置期望写 3.70 个 "Wait"（概率求和），样本本身只有 0.13 个，教师在自己的解答上是 0.05 个。错的和截断的样本里，每 1,000 个位置有 4.3 到 4.5 个位置教师的 top-1 就是 "Wait"。
  - 教师这么写，是因为它看出了学生前缀里的错。RKL 把学生推向教师的众数，学生学到了这个反应，没学到找错，于是重新推导出同样的东西，再写 "Wait"。kd_rkl 的贪心输出每 1,000 个 token 有 0.96 个 "Wait"，midtrain2 是 0.04 个。
  - 不是结束符的问题：学生样本结束的位置，教师给 `<|im_end|>` 的概率平均 0.96 到 0.99。
- 在 kd_rkl 写完了的题上（GSM8K 888 题、MATH-500 138 题），它答对 55.4% 和 62.3%，midtrain2 在同样的题上是 47.7% 和 54.3%。这批题是按 kd_rkl 自己写不写得完挑出来的，不能直接当成提升。
- 根本上是离线训练的问题：样本是 midtrain2 采的，里面没有新学生的循环，循环一旦出现，数据里没有信号纠正它。

三个模型在两组 dev 上的拟合（Mac，fp32，各 1,000 条，`scripts/kd_fit_check.py`）：

| 模型 | 教师 dev：fkl | rkl | 学生熵 | top-1 一致 | 学生 dev：fkl | rkl | 学生熵 | top-1 一致 |
|---|---|---|---|---|---|---|---|---|
| midtrain2 | 0.196 | 0.373 | 0.277 | 91.7% | 0.423 | 0.330 | 0.630 | 82.6% |
| 第一步 FKL | 0.184 | 0.403 | 0.329 | 91.9% | 0.375 | 0.327 | 0.714 | 82.8% |
| 第二步 RKL | 0.240 | 0.400 | 0.246 | 90.9% | 0.302 | 0.228 | 0.590 | 85.5% |

教师自己的熵：在它的解答上 0.135，在学生的样本上 0.641。top-1 一致：学生最可能的 token 和教师的相同的比例。

两个方向把学生往相反的方向推：FKL 让学生的分布变宽（两组上熵都升），RKL 让它变尖（教师文本上 0.277 → 0.246，学生样本上 0.630 → 0.590）。RKL 之后，学生在自己的样本上更常和教师选同一个 token（82.6% → 85.5%），在教师的文本上反而少了（91.7% → 90.9%）。分布变尖以后贪心解码更容易原样重复，这可能是另一半循环（纯重复）的来源，没有验证。

```bash
.venv/bin/python scripts/kd_fit_check.py 1000 out/kd_rkl_545m/hf > results/kd_rkl_545m/fit_check.json
.venv/bin/python scripts/kd_fit_check.py --dev data/stage2/midtrain2_545m/scores/dev 1000 out/midtrain2_545m/hf out/kd_fkl_545m/hf > results/kd_fkl_545m/fit_check_student.json
.venv/bin/python scripts/kd_fit_check.py --dev data/stage2/midtrain2_545m/scores/dev 1000 out/kd_rkl_545m/hf > results/kd_rkl_545m/fit_check_student.json
.venv/bin/python scripts/plot_results.py curves out/kd_rkl_545m --out docs/kd_rkl_curves.png
.venv/bin/python scripts/plot_results.py compare --out docs/kd_compare.png        # 读 results/kd_*/fit_check*.json
```

下一步（2026-11-11 记下存档，先不做）：
- 诊断评估：三个模型都禁止 20 个 token 的片段原样重复（transformers 的 `no_repeat_ngram_size=20`）再测一次，看循环底下有多少真实的提升。`run_eval` 要加这个参数；G4 上约 40 分钟。
- 改第二步：不去掉 "Wait"，也不截短，那样会留下不自然的文本。改成 GKD 那样的在线多轮：每轮用当前学生重新采样，教师在新样本上打分，再按比例混进教师自己的文本（第一步的数据）。打分部分等看完近期的技术报告再定（2026-11-12）。
- 换更大的教师（2026-11-12 测过，结论见下一节：4B 够用，问题在 1,024 的上限）：
  - 先测 Qwen3.5-9B 自己的正确率：和 4B 同样的设置（fp8、温度 0.7、top-p 0.95、最多 1,024 个 token）在 dev 上采样，再测 GSM8K 和 MATH-500。4B 在 dev 上答对 48.3%、48.6% 被截断；它在 PRO 6000 上每秒生成 1.5 万个 token（fp8_s16），9B 的速度没测。
  - 9B 明显更好的话，用它写一份和 midtrain2 同样做法的语料（4B 那份是 109 万条解答、6.81 亿 token），再 midtrain 一次，看学生还能不能涨。
  - 27B 走同样的路子，先测正确率。它慢得多，语料量按测到的速度定。
  - 离线蒸馏这一段（score_teacher 的目标、第一步和第二步）也可以换成 9B 或 27B 当教师。换之前确认词表和 4B 一样，score_teacher 的折叠表才能照用。
  - 第二步的循环大概率和教师大小无关：更强的教师在学生写错的前缀上同样会想纠错。所以换教师之前，先定第二步怎么改。

备选（记下，先不做）：
- 学生样本上的 FKL：把"换文本"和"换方向"拆开看；
- E 方案（256 次抽样）做 FKL 的目标。RKL 只能用 top-k 加剩余，因为抽样没抽到的 token 在 E 里概率是 0。教师自己的文本上，72% 的位置 256 次全抽到同一个 token，E 在那里接近硬标签；
- 第一步换成峰值 1e-5 的学习率再跑一次：看学习率低一些 fkl 会不会更好，以及 rkl 的上升有多少是学习率造成的；
- 混合训：每一步按比例混教师样本（FKL）和学生样本（RKL），和先后训对比；
- 学生样本里 39.5% 截在 1,024，约占一半的 token。查过了，这些不是循环：39,528 条里只有 75 条的结尾在重复，主要是写得太长、越写越偏，教师在这些样本上的 NLL 最高（1.16）。所以不降权，也不截短；
- Thinking Machines 那种只看采到的 token 的 RKL（需要重要性权重）；多轮：每轮用新学生重采。

### 不设上限的语料（2026-11-12）

4B 语料一直用 1,024 个 token 的上限。这个上限是最早测速时留下来的，没有专门的理由。在 G4 上用 `scripts/colab_bench_vllm.py ... max_new=none` 不设上限各测一次（fp8，贪心，GSM8K 和 MATH 训练集共 6,000 题，上下文 32,768）：

| | 4B | 9B |
|---|---|---|
| 不设上限的正确率 | 92.8% | 94.9% |
| GSM8K / MATH | 93.5% / 92.0% | 94.7% / 95.1% |
| 同一批输出按 1,024 截断 | 75.8% | 76.7% |
| 写到上下文还没停 | 4.9%，占生成量的 65% | 2.3%，占 44% |
| 可用解答的平均长度 | 841 | 934 |
| 生成用时 | 3,029 秒 | 1,876 秒 |

- 两者的差距几乎全被 1,024 的上限挡住了。去掉上限后 4B 只差 2 个点，所以继续用 4B。
- 4B 反而更慢，因为停不下来的输出更多。整批的速度由最后这些写到 32,768 的输出决定。

旧语料的代价：49% 的样本写到 1,024 被截断，占 19 亿生成 token 里的 12 亿。81 万题里有 37.7 万题（47%）没有一条写完的正确解答，其中 34.7 万题三条全被截断。这些多半是需要长解答的难题，语料因此偏向简单题。

接下来分两个 G4 会话，各生成约 7 小时：

1. **补齐**（`JOB=cont`）：被截断的样本从截断处接着写，不设上限。从截断处接着采样，和一开始就不设上限采出来的分布相同，只要付后半段的钱。`mathlm/data/build_continuations.py` 按价值分层列出：第 1 层是没有正确解答的 37.7 万题各一条（`data/pool_new/cont.jsonl`，1.24 GB），第 2 层是这些题的另外两条，第 3 层是已有正确解答的题。7 小时大概只够第 1 层的一部分，具体看实测速度。
2. **新题**（`JOB=new`）：WebInstruct-verified（TIGER-Lab，Apache-2.0，`data/raw/webinstruct_verified/`，版本记在 `SOURCE.txt`）里答案是单个数字的题。`mathlm/data/build_new_pool.py` 去重、对 GSM8K 测试集和 MATH-500 去污染后剩 102,167 题：物理 4.1 万、数学 2.2 万、化学 1.5 万、金融和商科 2 万。每题 2 条，不设上限。答案带单位、货币符号和四舍五入，所以按数字判分：小数和百分数允许 1% 的误差，其余要求相等（`problem_sets.parse_number` 和 `is_correct` 的 `rel_tol`）。Big-Math 在 Hugging Face 上要登录并同意条款才能下载，暂时没加。

两个会话共用的改动，都在 `mathlm/data/gen_corpus.py`：
- `--max-new-tokens 0` 不设上限，解答可以写到 `--max-model-len`（32,768）。
- 默认改成流式引擎：样本一条条送进 vLLM，后一个分片的样本补上前一个分片最后几条长解答空出来的位置，不再每个分片都等最慢的那条。原来的方式保留为 `--engine batch`。
- `--loop-guard`：解答结尾在原样重复的就停掉，记为 `finish: loop`。判据见 `mathlm/data/loop_guard.py`：最后 1,024 和 4,096 个 token 里，不重复的 8-gram 不到四分之一就算循环，连续两次检查都判为循环才停。在 4B 第一片语料的 29,982 条解答上一条都没误停。只换数字、一行行往下数的情况（"If n = 25 … If n = 26 …"）只记录位置，不停：长的分情况讨论本来就是正常解答。
- `--max-hours`：生成满这么久后不再开新分片，已开的分片写完为止。两个任务都设 6.5，所以每个会话大约生成 7 小时。

这些改动在 Mac 上用一个假的 vLLM 引擎测过：续写、循环中途停止、写到上下文、按时间停、重启后接着做。还没在真的 vLLM 上跑过，第一次运行时先看头二三十分钟的日志。

```bash
python -m mathlm.data.build_continuations --shards data/corpus/qwen35_4b/out --out data/pool_new/cont.jsonl
python -m mathlm.data.build_new_pool --webinstruct data/raw/webinstruct_verified/train-00000-of-00001.parquet --existing data/pool --out data/pool_new/webinstruct.jsonl
gzip -c data/pool_new/cont.jsonl > ~/cont.jsonl.gz; gzip -c data/pool_new/webinstruct.jsonl > ~/webinstruct.jsonl.gz
COPYFILE_DISABLE=1 tar czf ~/mathlm_code.tgz --exclude __pycache__ --exclude .DS_Store mathlm configs scripts tests tokenizer requirements.txt pyproject.toml
colab new -s cont --gpu G4
JOB=cont caffeinate -is bash scripts/colab_gen_watch.sh cont 0:      # 在自己的终端标签里
colab new -s new --gpu G4
JOB=new caffeinate -is bash scripts/colab_gen_watch.sh new 0:        # 另一个终端标签
```

两个任务的结果分别落在 `data/corpus/qwen35_4b_cont/out` 和 `data/corpus/qwen35_4b_new/out`。之后建新的语料池，三个目录按顺序读，旧语料里被截断的那条丢掉，用它接着写完的那条：

```bash
python -m mathlm.data.build_corpus_pool --shards data/corpus/qwen35_4b/out data/corpus/qwen35_4b_cont/out data/corpus/qwen35_4b_new/out --out data/pretrain_full/corpus_4b_v2 --expect-shards 82
```

用新池再训之前还要改两处：
- 评测上限现在是 1,536，学生学了更长的解答后会被截断，要提高，并且新旧两个数都报。
- 学生的训练窗口是 4,096。比这长的文档会被窗口切开，后半段看不到题目。建池时会报告这类文档的数量和 token 占比，再决定怎么处理。

#### 第一轮的结果和第二轮

两个会话都正常跑完，各约 7.5 小时，一共约 135 点。配置和 benchmark 一样是 fp8_s16，但速度没到 15k tokens/s：benchmark 的输出平均只有 592 个 token，这里长得多，每生成一个 token 要读的 KV cache 和状态多得多。两次运行开头 5 分钟分别是 9.5k 和 13.2k，随着解答变长才降下来，GPU 全程 99–100%。

| | cont | new |
|---|---|---|
| 做了多少 | 第 1 层的前 25,000 条 | 前 10 片：5 万题 × 2 条 |
| 生成 | 1.63 亿 token，6.2k/s | 2.48 亿 token，9.6k/s |
| 写完且答对 | 7,078 条（28%） | 53,725 条 |
| 可用的学生 token | 1,440 万 | 7,165 万 |

- 6,702 条正确解答是先写约 8,000 token 的思考，再写 `</think>`，后面是约 1,000 token 的干净解答，最后的 `\boxed` 就是判分用的答案。1,024 的上限以前把它们全截掉了。学生没有 thinking 开关（`mathlm/chat.py` 的格式里没有 `<think>`），所以只用 `</think>` 之后的部分，上表已按这样计算；思考部分留在分片里。
- 补齐的成本由来源决定。第 1 层的三分之二是 omi2/augmented_math（Llama 写的题，答案是多数投票），每解出一题要生成 3.1 万 token；cn_k12、orca_math、MATH 和 GSM 的改写、amc_aime 只要 8,300，解出 40%。生成量的 46% 花在最后陷入循环的样本上：循环中位要到 1.1 万 token 才出现，守卫在 512 个 token 内停掉它，浪费的是循环之前的那段。加长度上限或在"逐个列举"时就停，在好来源上都省不了多少（8,192 的上限省 18%，但丢一半带思考的正确解答）。
- 三条样本都写完、都答错的 25,651 题，按来源有 63–87% 是老师三次答案相同而和参考答案不同，多半是参考答案错了，不再重做。

第二轮也是两个 G4 会话，各约 7 小时，共约 140 点：

```bash
python -m mathlm.data.build_continuations --shards data/corpus/qwen35_4b/out --out data/pool_new/tail.jsonl \
    --from-start --sources math/train omi2/math metamath/MATH_ numina/amc_aime numina/cn_k12 metamath/GSM_ \
    gsm8k/train numina/orca_math omi2/augmented_gsm8k
gzip -c data/pool_new/tail.jsonl > ~/tail.jsonl.gz
colab new -s new2 --gpu G4
JOB=new HOURS=8 caffeinate -is bash scripts/colab_gen_watch.sh new2 10:20    # 在自己的终端标签里
colab new -s tail --gpu G4
JOB=tail caffeinate -is bash scripts/colab_gen_watch.sh tail 0:            # 另一个终端标签
```

- `new2`：WebInstruct 剩下的 5 万题，每题 2 条，预计可用约 7,000 万 token。分片和第一半放在同一个目录（`data/corpus/qwen35_4b_new/out`），日志按会话名另存，不覆盖第一半的。第 20 片（2,167 题）不生成，留作这类题的 dev。`HOURS=8` 保证 10 片都能开始。
- `tail`：好来源里还没解出、有被截断解答的 81,934 题，按 MATH 类、amc_aime、cn_k12、GSM 类、orca_math、augmented_gsm8k 的顺序排，每题从题目开始重新生成 1 条，截断的内容不用（`--from-start`），这样整条解答出自同一次采样。不再续写：第一轮 cont 续写过的这几类题（5,567 题，各组里排在最前）也重写，建池时用 `--rewritten` 丢掉它们原来的续写解答，只用重写的；重写没跑到的题保留原有的。代价比接着写高：这些题在旧语料里 92.9% 的样本被截断，写完的全错，所以每条平均约 4,100 token（接着写只要 3,344），解出率约 37%（接着写 40%）。6.5 小时大约做完 4–4.6 万题，预计可用 2,800–3,300 万 token，剩下的以后从下一片接着做（`tail N:`）。结果在 `data/corpus/qwen35_4b_tail/out`。

全部跑完后建池，被截断和答错的解答本来就不进池，重写过的题只用重写的解答（加上第三轮 9B 目录后的命令见后面"第三轮"一节）：

```bash
python -m mathlm.data.build_corpus_pool --shards data/corpus/qwen35_4b/out data/corpus/qwen35_4b_cont/out \
    data/corpus/qwen35_4b_new/out data/corpus/qwen35_4b_tail/out --rewritten data/corpus/qwen35_4b_tail/out \
    --out data/pretrain_full/corpus_4b_v2 --expect-shards 82
```
- augmented_math 的 23.6 万条不做：要生成约 18 亿 token 才能得到约 1.1 亿可用的，按实测速度约 82 个 G4 小时。

#### 第二轮的结果，和 9B 对照试跑（2026-11-12）

两个会话在 18:15 左右跑完。tail 到 6.5 小时上限时做完 10 片（5 万题），剩下 31,934 题没做。

| | new2 | tail |
|---|---|---|
| 做了多少 | 第 10–19 片：5 万题 × 2 条 | 第 0–9 片：5 万题 × 1 条 |
| 生成 | 2.47 亿 token，9.5k/s | 2.10 亿 token，8.5k/s |
| 写完且答对 | 53,364 条 | 22,510 条 |
| 可用的学生 token | 7,050 万 | 4,540 万 |

两轮合计生成 8.68 亿 token，可用的学生 token 1.98 亿（tail 重写替换掉第一轮 1,720 条续写解答，共 346 万 token）。v2 约 6.81 + 1.98 ≈ 8.8 亿 token。

第二轮生成量的去向：判错 44%，循环 18%，做对但先写了长思考 17%（只能留 12–16%），直接做对 21%。
- 思考模式是关着的：模板在回答前预填空的 `<think></think>`。但 4B 在难题上写到一半会自己滑进思考，最后写出 `</think>`。WebInstruct 有 10.6% 的样本这样，tail 有 19.6%，分别占生成量的 40% 和 46%。这类样本的做对率还更低（43% 对 55%，40% 对 46%）。
- WebInstruct 判错的 84,473 条：离参考答案超过 20% 的占 32%，在 5% 以内的 24%，答案不是单个数（比如符号形式）的 22%，差 10 的整数次幂（单位不同）的 6%，正负号相反的 5%。两条都判错的 26,511 题里，77% 的两条答案彼此一致，只是和参考答案对不上。
- 限制每条的长度：WebInstruct 设 8,192 能省 12% 的生成量、丢 6% 的可用 token；对 tail 几乎没用，难题做对的解答本来就长。
- 剩下的 tail 估计要生成约 1.39 亿 token、4.5–5 小时，只能多出约 1,700 万可用 token（orca_math 每题 478，augmented_gsm8k 313）。

无上限 bench 里，9B 每条可用解答花的生成量只有 4B 的 68%（1,844 对 2,720），停不下来的输出少一半。但 bench 是批量模式，9B 满载时多快没测过，所以先在 4B 做过的题上对照一次：
- `mathlm/data/build_pilot.py`：从 4B 做过的题里随机抽 WebInstruct 和 tail 各 5,000 道，打乱，题目字段照抄分片里的（含 `rel_tol`）。
- `JOB=pilot9b`：Qwen3.5-9B（启动脚本新加的 `MODEL`），其余设置和 4B 一样（fp8_s16、温度 0.7、不设上限、循环截停、流式引擎），每题 1 条，每片 1,000 题，生成满 0.75 小时后不再开新片。做完的片是整份文件的公平样本。整个会话约 1–1.2 小时、10 点左右。
- `mathlm/data/compare_teachers.py`：在同样的题上和 4B 逐项对比：每条的生成量、做对率、循环和 `</think>` 的比例、每条能进语料的学生 token。速度取日志里满载时的中位数：4B 用整个运行开始 0.25 小时以后的；9B 的试跑只有开始后 0.25–0.75 小时这一段。题目文件打乱过，这一段就已经是稳定速度：4B 在打乱的 WebInstruct 上这一段是 9,528 token/s，整个运行是 9,586。（tail 的文件按来源排序，开头是 MATH 类，所以这一段偏慢，7,890 对 8,616。）4B 两类题各按各的速度算时间，9B 是混着跑的。最后折算成每小时、每点能得到的可用 token。

```bash
python -m mathlm.data.build_pilot --runs data/corpus/qwen35_4b_new/out:5000 data/corpus/qwen35_4b_tail/out:5000 \
    --out data/pool_new/pilot9b.jsonl
gzip -c data/pool_new/pilot9b.jsonl > ~/pilot9b.jsonl.gz
colab new -s p9b --gpu G4
JOB=pilot9b caffeinate -is bash scripts/colab_gen_watch.sh p9b 0:          # 在自己的终端标签里
python -m mathlm.data.compare_teachers --pilot data/corpus/qwen35_9b_pilot \
    --refs data/corpus/qwen35_4b_new data/corpus/qwen35_4b_tail --out results/pilot9b_compare.json
```

#### 第三轮：换 9B（2026-11-12）

9B 对照试跑没有跑完。21:57 盖子合上，Mac 进入睡眠，`caffeinate` 拦不住合盖导致的睡眠。VM 25 分钟没人联系，被 Colab 收回，一片都没拉回来，花掉约 8 点。日志里只有前 15 分钟：0.25 小时时 9B 每秒 8.0k token，4B 两类题分别是 9.1k 和 6.4k；到这时陷入循环的样本，9B 有 19 条，4B 两类题分别是 69 条和 131 条。速度差不多，循环少得多，所以不再试跑，直接换 9B。跑的时候 Mac 的盖子要一直开着，并且插着电。

两个任务，各用一台 G4。老师由 `colab_gen_start.py` 的 `MODEL` 指定，输出目录和 4B 的分开：
- `tail9b`：tail 剩下的第 10–16 片，共 31,934 题，每题 1 条。
- `expr9b`：WebInstruct 里答案是表达式的题。`build_new_pool.py --expressions` 只留 math-verify 能判分的：
  - 答案是一个闭式表达式、集合、区间、元组，或一个等式；不超过 80 个字符和 3 个未知量。
  - 没有文字、积分、极限、求和、不等式、箭头和 ±。
  - 没有 math-verify 会读错的纯文本写法。它按 LaTeX 读：`1/2 x^2` 读成 1/(2x²)，`ln(2x)` 读成 l·n·2x，老师用 LaTeX 写对了也会被判错。
  - math-verify 要判这个答案等于它自己，并且不等于它加一。只读进一部分的答案（比如化学方程式）过不了这一关。

  40,520 题里剩 11,941 题，90% 是数学，以大学难度为主。每题 3 条，因为建池每题最多收 3 条。`rel_tol` 为 0，用 math-verify 判分。积分常数的处理在 `problem_sets.is_correct` 里：判分时两边末尾的 `+ C` 都去掉，不定积分写不写常数都能判对。
- 两个任务预计各跑 4–4.5 小时（9B 的速度按 4B 估）。

```bash
python -m mathlm.data.build_new_pool --webinstruct data/raw/webinstruct_verified/train-00000-of-00001.parquet \
    --existing data/pool --exclude data/pool_new/webinstruct.jsonl --expressions --out data/pool_new/webinstruct_expr.jsonl
gzip -c data/pool_new/webinstruct_expr.jsonl > ~/webinstruct_expr.jsonl.gz
colab new -s t9b --gpu G4
JOB=tail9b caffeinate -is bash scripts/colab_gen_watch.sh t9b 10:      # 在自己的终端标签里；盖子开着、插着电
colab new -s e9b --gpu G4
JOB=expr9b caffeinate -is bash scripts/colab_gen_watch.sh e9b 0:       # 另一个终端标签
```

查表达式题时发现了数字题池（`webinstruct.jsonl`）的一个老问题。池里有 8,454 题的答案类型是 Expression，其中约 6,800 题其实是符号答案，比如 `t/5`、`p > 0`、`π(e^6-e-5)`。`parse_number` 只从中读出一个数，判分也只比这个数，所以 `5t` 也会被判对。new 和 new2 里这类题共写完 13,205 条，按数字判对 5,514 条，math-verify 只认可其中 42%。建 v2 时，这类题要两种判法都判对才收。

这两处已经加进 `build_corpus_pool.py`：带 `</think>` 的解答只留后面那段（`document_text`）；上面这类符号答案要两种判法都判对（`graded_as_number`）。在已有的分片上算过：new 和 new2 因为第二条少了 3,629 条、480 万 token，剩 103,460 条、1.373 亿 token；cont、tail 和旧语料不变（旧语料的样本在 1,024 处截断，没有一条带 `</think>`）。不算 9B 的两个目录，v2 约 6.81 + 1.94 ≈ 8.75 亿 token。建池命令：

```bash
python -m mathlm.data.build_corpus_pool --shards data/corpus/qwen35_4b/out data/corpus/qwen35_4b_cont/out \
    data/corpus/qwen35_4b_new/out data/corpus/qwen35_4b_tail/out data/corpus/qwen35_9b_tail/out \
    data/corpus/qwen35_9b_expr/out --rewritten data/corpus/qwen35_4b_tail/out data/corpus/qwen35_9b_tail/out \
    --out data/pretrain_full/corpus_4b_v2 --expect-shards 82 --val-from-first
```

#### 第三轮的结果和 corpus_4b_v2（2026-11-13）

两个任务都正常结束（expr9b 03:39，tail9b 04:37），分片全部拉回，两台 VM 自动停掉。合计约 9.2 小时 G4，约 83 点。

| | tail9b | expr9b |
|---|---|---|
| 做了多少 | 第 10–16 片：31,934 题 × 1 条 | 11,941 题 × 3 条 |
| 生成 | 1.28 亿 token，7.4k/s | 1.06 亿 token，7.9k/s |
| 判对 / 循环截停 | 38.6% / 6.5% | 39.2% / 2.1% |
| 进语料的学生 token | 2,020 万（11,801 条） | 2,490 万（13,896 条） |

- tail9b 替换掉 cont 里同一批题的 512 条续写（80 万 token），净增 1,940 万。
  - 4B 对这批题的估计是约 1,700 万 token、4.1–4.5 小时。9B 每题多得 19%，按点数算和 4B 持平。
  - 同是 cn_k12 的题（不是同一批），9B 做对 48.7%（4B 是 41.7%），循环 3.7%（4B 是 6.3%），生成量里能进语料的比例 27.8%（4B 是 20.4%）。
  - 一半以上仍是判错。orca_math 和 augmented_gsm8k 的参考答案本来就不可靠，换老师解决不了。
- expr9b 的对错由题决定，不是采样运气。
  - 3 条全错的 6,689 题，全对的 4,049 题，对一部分的只有 1,203 题。如果各条独立，全错应该只有约 22%。
  - 全错的题里，4,500 道至少两条答案完全相同。抽 40 道看：约 1/5 是判分漏判（隐式和显式写法、粗体向量、四舍五入、特征多项式差一个符号），约 1/6 是参考答案错了或要求的形式不同，其余确实不同。
  - 漏判能救回的估计只有几百万 token。
- 9B 也会滑进思考：orca_math 23%，augmented_gsm8k 33%，表达式题 11%。
- 每点换来的可用 token：第二轮的 new2 约 100 万，这一轮 tail9b 约 42 万，expr9b 约 67 万。剩下的题越来越难挖，再要数据应该找新的题源。

v2 的 val 和 corpus_4b 相同。
- `--val-from-first` 只在第一个目录（第一轮语料）里，按同样的种子抽 val 题。每题的 val 解答也取第一个目录的，所以 val.bin 和单独用第一轮建池得到的是同一个文件。
- corpus_4b 的 2,000 道 val 题不进 v2 的训练集，所以 midtrain3 的 val loss 能直接和 midtrain2 的 0.374 比。
- 已核对：v2 的 val.bin 和 corpus_4b 的逐字节相同。题号写在 `val_problems.txt` 里。

建好的 `data/pretrain_full/corpus_4b_v2`（Mac 上 175 秒，内存峰值 4.9 GB）：
- 训练集 1,248,659 条、9.188 亿 token，分 18 个文件；val 2,000 条、135 万 token。
  - 比 corpus_4b 多 2.38 亿 token（+35%）。有解答的题从 40.8 万道变成 51.0 万道。
  - 按来源：numina 3.29 亿，omi2 2.68 亿，webinstruct 1.62 亿，metamath 1.44 亿，math 930 万，gsm8k 690 万。
- 文档长度：中位数 634，p90 1,069，p99 2,743，最长 31,847。超过 4,096 的有 3,934 条，占 2.9% 的 token。
- 去掉的：
  - 截断 119.6 万条（都是第一轮的）；
  - 判错 29.6 万条；
  - 循环截停 2.26 万条；
  - 符号答案没被 math-verify 确认的 3,629 条；
  - 被重写替换的 2,232 条；
  - 和 val 同题的 3,317 条。
- 带 `</think>` 的解答取后面那段的有 17,844 条。
- math-verify 有 32 次比较超时，按判错处理。没被确认的条数和之前单独统计的一致。
- loader 读得出来：训练文件的 token 数、文档数和 meta.json 一致，每个文件都以 `<|endoftext|>` 结尾。

### 第三次 midtrain：整个 v2（2026-11-13 训完）

从 midtrain2 接着训，数据换成整个 corpus_4b_v2。新增部分读一遍，旧解答读第三遍。另一种做法是把新增部分单独建池读两遍、旧解答只少量回放（约 6.9 亿 token），最后选了整个 v2。

配置 `configs/midtrain3_545m.yaml`，除了数据和总量，都和 midtrain2 一样：

| 项 | 设置 |
|---|---|
| 起点 | midtrain2 的 `out/midtrain2_545m/ckpt.pt`，带 Adam 状态 |
| 混合 | corpus_4b_v2 80%，finemath 17%，textbook_clean 3%，fineweb_edu 只评估 |
| 总量 | 11.49 亿 token，5,842 步：v2 正好一遍，textbook_clean 1.8 遍 |
| 学习率 | 100 步升到 1e-4，之后按 1-sqrt 降到 1e-5（1/4 处 5.6e-5，一半处 3.7e-5） |
| 其他 | 序列 4,096，每步 196,608 token，weight decay 0.1，梯度裁剪 1.0，seed 3 |
| 用时（估计） | 4 张 A100 约 2.8 小时，2 张约 5.6 小时，都约 720 SU |

- 学习率和 midtrain2 一样，所以两次训练只有数据不同。midtrain2 结束时是 1e-5。从这里升回 1e-4，midtrain2 当时也这样做过：midtrain1 结束在 8e-6。
- v2 的 val.bin 就是 corpus_4b 的，`val/corpus_4b_v2` 接着 midtrain2 的 `val/corpus_4b`（最后是 0.374）。
  - warmup 时它会先升。
  - 如果 1,000 步以后还明显高于 0.374（比如超过 0.39），说明峰值对旧解答太高，就改成 5e-5 重训。
- 新增部分没有自己的 val，学得怎么样只能看评测。
- 超过 4,096 的 3,934 篇文档（占 2.9% 的 token）照常训练。窗口在 token 流里随处切，所以 v2 有 13.2% 的 token 训练时看不到自己的题目：corpus_4b 是 8.5%，新增部分是 26.5%。

```bash
rsync -a data/pretrain_full/corpus_4b_v2 <nscc>:<scratch>/mathlm/mathlm/data/pretrain_full/
# 在 NSCC 上确认 out/midtrain2_545m/ckpt.pt 还在：接着训要用它（Mac 上只有 hf）
PROJECT=<project-id> GPUS=4 HOURS=4 CONFIG=configs/midtrain3_545m.yaml bash scripts/nscc_train.sh     # 2 张卡：GPUS=2 HOURS=8
```

结果（2026-11-13，4 张 A100，日志在 `out/midtrain3_545m/log.jsonl`）：
- 一次跑完，没有续训：2.91 小时，约 11.6 万 tok/s，约 745 SU。梯度范数中位数 0.168，最大 0.85（第 4,610 步），没碰到 1.0 的裁剪线。
- `val/corpus_4b_v2`（和 midtrain2 的 `val/corpus_4b` 是同一份 val.bin）：
  - warmup 把学习率从 1e-5 拉回 1e-4，第 250 步升到 0.379；
  - 第 1,000 步回到 0.374，离 0.39 的重训线很远；
  - 最后 0.356，比 midtrain2 结束时低 0.018（−4.9%）。midtrain2 的第二遍只从 0.385 降到 0.372。第 4,500 步（0.357）以后基本平了。
- 其他验证集：
  - finemath 1.488 → 1.502（+0.014），前 1,000 步升完就不动了；
  - fineweb_edu 3.436 → 3.494（+0.058），还在慢慢升，但比 midtrain2 的 +0.254 小得多；
  - textbook_clean 1.931 → 1.934。中间跳了两次：第 250 步（warmup），和第 3,250 步。后一次在它开始读第二遍（约第 3,200 步）之后；midtrain2 的第二、三遍开始后也各跳过约 0.01。
- 训练 loss（混合）约 0.62 → 0.57，比 midtrain2 结束时的约 0.50 高，因为混合里换进了新的长解答。
- corpus_4b 只覆盖旧的题型。v2 新增的 2.38 亿 token 里有 1.62 亿是 WebInstruct，没有验证集，学到多少要看评测。
- 四个阶段的总览图：`python scripts/plot_loss.py out/pretrain_545m=Pretrain out/midtrain_545m=Midtrain out/midtrain2_545m='Midtrain 2' out/midtrain3_545m='Midtrain 3' --same textbook=textbook_clean --same corpus_4b_v2=corpus_4b`。

评测原计划在 NSCC 上用 transformers 跑（两个作业约 300 SU）。后来改在 Colab G4 上用 vLLM 跑，见下一节。

### 第三次 midtrain 的评测：G4 上用 vLLM（2026-11-13 准备）

midtrain3 和 midtrain2 按同样的设置测，逐题比较。

| 项 | 设置 |
|---|---|
| 模型 | midtrain3；midtrain2 也重测，因为引擎和上限都换了 |
| 题集 | GSM8K 1,319 题，MATH-500，dev 5,000 题，WebInstruct dev 2,167 题 |
| 生成 | chat 模式，贪心，bf16，最多 3,584 个新 token，上下文 4,096（训练窗口） |
| 引擎 | vLLM 0.33.0，装完先跑 `scripts/patch_vllm_gdn.py` |
| 机器 | 一台 G4，两个模型依次测。估计 40 分钟到 1 小时、6–9 units，没实测 |

为什么改用 vLLM：
- vLLM 连续批处理，一条写到上限只占它自己的时间。transformers 一批里只要有一条写到 3,584，整批都要等它。
- 学生在 vLLM 里已经验证过（2026-11-11 学生采样前的检查）：同样 64 题，transformers 做对 33 题，vLLM 做对 36 题；transformers 做对的题 vLLM 也做对 93.9%，sign test p = 0.45。
- 换引擎后贪心输出会因为舍入不同而变，所以 midtrain2 在同一设置下重测，两者逐题比较。

WebInstruct dev：
- 就是 `data/pool_new/webinstruct.jsonl` 的第 20 片，当初特意没生成，留作这类题的 dev。它的 id 和题面都不在生成过的 20 片里。
- 按类别：Physics 869，Mathematics 472，Chemistry 311，Finance 223，Business 190，其余 102。
- 判分和生成语料时一样，用每题自带的 rel_tol：1,502 题是 0.01，665 题是 1e-6。
- 其中 152 题的答案类型是 Expression，多数其实是含一个数字的表达式（`144π`、`sin(1)`）。判分时两边各取出一个数字来比，偶尔会误判，所以分析时报告含和不含这 152 题的两个数。
  - 语料里这类题保留了 7,100 条解答（1,950 万 token），其中 6,756 条是这样判对的。抽查的例子都对：教师写出的就是同一个表达式。

`run_eval.py` 的改动：
- 判分时用每行自带的 rel_tol；没有这个字段的题照旧是 0，所以 GSM8K、MATH 和 dev 的判法不变。
- vLLM 一次收下全部题目。题目长到放不下 3,584 个新 token 时，只给上下文剩下的部分：dev 有 21 题、WebInstruct dev 有 15 题超过 512 token。
- 每条记录多了 `prompt_tokens`、`new_tokens` 和 `finish`（`stop` 或 `length`），汇总多了平均新 token 数和写到上限的比例。
- 有了 token 数，就能从 3,584 的结果里算出上限 1,536 时的正确率，和 NSCC 上 midtrain2 的 36.4 / 23.4 / 25.8 逐题对照，量出换引擎带来的差别。

跑法（Colab 命令由用户执行；跑的时候 Mac 插着电源、别合盖）：

```bash
tail -n +100001 data/pool_new/webinstruct.jsonl > data/pool_new/webinstruct_dev.jsonl     # 第 20 片，2,167 题
colab new -s ev --gpu G4
caffeinate -is bash scripts/colab_eval_watch.sh ev start
```

- 监视脚本每次都现打包代码，所以不用先做 `~/mathlm_code.tgz`。
- 它上传两个题目文件和 `out/midtrain3_545m/hf`、`out/midtrain2_545m/hf`，启动后每 5 分钟看一次进度。
- 测完把结果拉回 `results/midtrain3_545m_vllm3584/` 和 `results/midtrain2_545m_vllm3584/`：每个目录有四个 `*_chat.json` 和 `summary.jsonl`。
- 虚拟机的日志在 `results/eval_ev.log`，监视记录在 `results/watch_eval_ev.log`；拉回后打印结果表，然后关机。
- 中途失败时，已测完的模型照样拉回。同一台虚拟机上重新 `start`，测完的模型会跳过。
- 在 Mac 上用假的 colab、ssh 和 vllm 走通过：上传、启动、轮询、取回、核对 sha256、解包、关机，以及中途失败的情形。真的 vLLM 只能在 GPU 上跑。

### RL：GRPO 加 9B 逐步评分（2026-11-14）

从 midtrain3 出发，在一张 G4 上先跑 100 步看看。代码在 `mathlm/train/rl.py` 和 `mathlm/train/rl_judge.py`，配置是 `configs/rl_prm_545m.yaml`。

| 项 | 设置 |
|---|---|
| 题目 | stage2 的 10 万题（语料没用过，已按 13-gram 对 GSM8K 测试集和 MATH-500 去污染），打乱后每题只用一次 |
| 采样 | 每步 32 题 × 8 个，温度 1，最多 2,048 个新 token；vLLM 和训练在同一个进程、同一张卡上 |
| 对错奖励 | 最后一个 `\boxed{}` 对 1 分，错 0 分；写到上限、循环（`loop_guard`）或没有 `\boxed{}` 得 −0.2 |
| 优势 | 奖励减组内均值，不除以标准差（Dr. GRPO）；loss 除以固定常数（样本数 × 1,024） |
| 评分器 | Qwen3.5-9B，bf16，跑在本仓库的 model35 上（fla_fused），一次前向，不生成 |
| 更新 | 每批只更新一次（on-policy，不用 clip）；学习率 1e-6，前 5 步预热；token 级截断重要性采样，上限 2 |
| 评测 | 训练前和每 25 步，用 dev 前 500 题贪心测一次，判法同 `run_eval` |

评分器怎么打分：
- 学生的解答按空行切成步骤：只有标题的段落并到下一段，不到 20 个字符的碎段并到上一段，超过 24 步就两两合并。
- 9B 读到评分标准、题目、标准答案和编号的步骤。它的回答由我们写好：关掉思考，每步一行 "Step k: correct"，在每个 " correct" 处读它给 " correct" 和 " incorrect" 的概率。
- 评分标准里，重复前面的内容而没有进展也算错，专门对付学生的循环。
- 概率低于 0.5 的第一步算作"第一个错步"。

评分器怎么改奖励（`judge_mode: first_error`；设成 `off` 就是只看对错的对照）：
- 答案对但有错步：奖励从 1 降到 0.5。
- 答案错：第一个错步之前的 token，优势至少是 0，不往下压；从第一个错步起，优势再减 0.1。
- 所以一组全错时，GRPO 原本没有信号，现在仍会压低出错的地方；对的步骤不加分，免得模型靠多写步骤刷分。

权重同步：
- vLLM 设 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，引擎就在训练进程里。每次更新后通过 `collective_rpc` 调 `get_model().load_weights(...)` 原地换权重，再清前缀缓存。
- 照 vLLM 的 RLHF 示例，先关掉 CUDA graph（`vllm_eager: true`）。
- 开跑前先自检：把每层 MLP 的输出投影减半后传进去，贪心输出必须变;再传回原权重，输出必须复原。否则直接停。

日志和样本：
- `log.jsonl` 每步一行：奖励、正确率、无效比例、循环比例、平均长度、有信号的组、全错的组、答对却被判出错步的比例、答错且定位到错步的比例、vLLM 与训练端 logprob 之差、重要性权重、梯度范数、各阶段耗时、显存。
- 第 1、26、51、76、100 步的全部样本存进 `samples/`，带奖励和每步的评分。
- 第 50 步和第 100 步导出到 `hf/`，后一次覆盖前一次。

Mac 上验证过的（`python -m tests.test_rl`）：
- 切步骤;
- 步骤起点映射回采样的 token;
- 奖励和优势;
- loss 的梯度和手算的 Σ A·w·CE 一致;
- 评分器在每个标签处读到的概率和直接算的一致;
- 用假的 vLLM 和假的评分器把整个循环跑两步。

G4 上第一次跑（2026-11-14，100 步，输出在 `out/rl_prm_545m/`）：
- 原地换权重可用：自检 8/8 变、8/8 复原。整个训练里 vLLM 与训练端每 token 的 logprob 平均差 0.012（p99 约 0.095），重要性权重几乎都是 1，没有一个被截。
- fla 0.6.0 在 sm_120 上能编译（torch 2.14.0+cu130）。显存峰值 70 GB（nvidia-smi 75 / 96 GB）。
- 每步 65 秒：采样 36 秒、评分 13 秒、训练 11 秒（前几步在预热，第 1 步用了 5 分钟）。100 步 1.95 小时；连安装、上传、取回，虚拟机约 2.2 小时、约 20 units。

| dev 前 500 题，贪心 | 第 0 步 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| 正确率 | 29.4% | 29.8% | 30.6% | 30.8% | 30.2% |
| 平均长度 | 865 | 880 | 837 | 824 | 830 |
| 写到上限 | 10.8% | 10.8% | 8.4% | 7.2% | 9.4% |
| 循环 | 3.6% | 4.0% | 3.2% | 2.6% | 3.0% |

| 训练样本（温度 1），每 25 步平均 | 1–25 | 26–50 | 51–75 | 76–100 |
|---|---|---|---|---|
| 奖励 | 0.039 | 0.031 | 0.051 | 0.055 |
| 正确率 | 16.6% | 14.9% | 16.8% | 16.9% |
| 无效（几乎全是写到上限） | 38.2% | 37.9% | 34.7% | 32.9% |
| 平均长度 | 1,278 | 1,282 | 1,238 | 1,222 |
| 答对却被判出错步 | 63% | 59% | 57% | 58% |

- 学习率 1e-6 跑 100 步，策略几乎没动：dev 正确率的变化在噪声内（500 题里净多对 4 题）。
- 方向是对的，只是幅度太小。100 步后 bf16 权重只有 9% 变了（相对 L2 1.2e-4）：MLP 权重绝对值的中位数是 0.033，那里 bf16 一格是 2.4e-4，而 1e-6 的 Adam 走 100 步最多只能动 9.8e-5。拿第 1 步的样本（midtrain3 自己采的）算，KL 只有 0.0003 nats/token。每 token log-prob 的变化按样本分类，顺序和奖励设计一致：答对且无错步 +0.0012，答对有错步 +0.0006，答错的错步之前 +0.0003、之后 −0.0003，截断 −0.0005，截断样本的前半段和后半段被压得一样多。
- 信号多半花在截断样本上：5 份样本里 60% 的 token 属于截断样本、33% 属于答错的、6.5% 属于答对的；按 token 累加的优势绝对值，截断样本占 54%，答对的只占 18.5%。答错的样本里，第一个错步之前的 token 只占 14%。
- 唯一确定的变化是写到上限的少了：训练样本的无效比例从 38% 降到 33%（按每步的波动算约 4 个标准误），这是 −0.2 的无效分在起作用。
- 读样本看评分器靠谱。答对却被判出错步的，多是验算段里写了错话，或是温度 1 采出的乱码 token（"MySQLA"、"に"）。答错的几乎每条都定位到了错步，平均在前五分之一处，读过的几条都标在真正第一个出错的地方。
- 评分器的毛病：第一个错步之后，对顺着错下去的步骤打分偏高。first_error 模式只用第一个错步，不受影响。
- stage2 里有坏题，例如 99033cce（字母随机赋值、H=10，问值为 30 的词有几个，标准答案却是 18）。
- 没有只看对错的对照，评分器的作用还分不出来。

跑法（Colab 命令由用户执行；跑的时候 Mac 插着电源、别合盖）：

```bash
colab new -s rl --gpu G4
caffeinate -is bash scripts/colab_rl_watch.sh rl start
```

- 监视脚本上传代码、`out/midtrain3_545m/hf`、stage2 和 dev。
- 每 5 分钟看一次进度，同时把 `log.jsonl` 和虚拟机日志拉回 `out/rl_prm_545m/` 和 `results/rl_rl.log`。
- 跑完把整个输出目录拉回来，然后关机。
- 失败时虚拟机留着(约 25 分钟后被回收)，可以改完代码在同一台机器上重新 `start`，不用重装、不用重下 9B。
- 只看对错的对照：`RUN=rl_vr_545m SET="judge_mode=off" caffeinate -is bash scripts/colab_rl_watch.sh rl start`。

#### 6 小时版本（2026-11-14 准备）

配置是 `configs/rl_prm2_545m.yaml`，按上面的诊断改了这些：

| 项 | 100 步测试 | 6 小时版本 |
|---|---|---|
| 学习率 | 1e-6，预热 5 步 | 3e-6，预热 10 步 |
| 长度 | 100 步 | 训练到 5.25 小时为止（约 240 步） |
| 截断、循环、没答案的样本 | 不送 9B，整条 −0.2 | 也送 9B：第一个错步之前不压，从它起再减 0.1（`judge_invalid`） |
| 答对但有错步 | 整条奖励降到 0.5 | 奖励保持 1，只把错步的 token 压下去，优势 min(A, 0) − 0.1（`right_flag_mode: steps`） |
| 题目顺序 | seed 0 | seed 1 |
| 提前停 | 无 | dev 正确率掉 3 个点、dev 循环比例翻倍（至少按 1% 算），或最近 10 步的 NLL 均值低于 0.4，就停；`hf/` 留着停之前那次导出 |
| 导出 | 第 50、100 步 | 每 25 步，写好后整个换上，步数记在 `hf_step` |
| dev 评测 | 只有总数 | 每题结果存进 `eval/step_NNNN.jsonl`，可以做配对检验 |
| 训练之后 | 无 | 最终导出按 midtrain3 当时的设置测 GSM8K、MATH-500 和整个 dev，结果在 `results/rl_prm2_545m_vllm3584/`，和 `results/midtrain3_545m_vllm3584/` 逐题配对 |

估计：每步约 75–80 秒，评分要多读截断样本，从 13 秒涨到 30 秒左右。加上安装、最终评测和取回，虚拟机约 5.6 小时、约 50 units。

跑法：

```bash
colab new -s rl2 --gpu G4
```

```bash
RUN=rl_prm2_545m CONFIG=configs/rl_prm2_545m.yaml caffeinate -is bash scripts/colab_rl_watch.sh rl2 start
```

- 会话名用 `rl2`：监视脚本按会话名写 `results/watch_rl_SESSION.log` 和 `results/rl_SESSION.log`，再用 `rl` 会覆盖 100 步测试的虚拟机日志。
- 每次导出后，监视脚本把它拷回 `out/rl_prm2_545m/hf_latest.tar`。虚拟机中途丢了，可以从那里在新机器上接着跑，命令在 `scripts/colab_rl_watch.sh` 开头；`start_step` 跳过已经用过的题。
- Mac 上新加的测试：新的奖励规则；提前停的判断；用假的 vLLM 和评分器从第 3 步续跑一步，读所有样本，到时间就停，写出每题结果和 `hf_step`。

#### 6 小时版本的结果（2026-11-14）

输出在 `out/rl_prm2_545m/`，最终评测在 `results/rl_prm2_545m_vllm3584/`。

- 第 148 步停下，用时 2.81 小时：最近 10 步的 NLL 均值降到 0.393，低于 0.4。`hf/` 留的是第 125 步的导出，最终评测测的就是它。
- 每步 65 秒（采样 31–37 秒、评分 16–36 秒、训练 7–24 秒），比估计的快，因为截断样本很快就没了。虚拟机约 3.1 小时、约 28 units。
- 会话名实际用的是 `rl`。所以 `results/rl_rl.log` 现在是这次的虚拟机日志，100 步测试的那份被覆盖了，它的 `log.jsonl` 和样本还在 `out/rl_prm_545m/`。`results/watch_rl_rl.log` 是追加写的，两次都在。

| dev 前 500 题，贪心，上限 2,048 | 第 0 步 | 25 | 50 | 75 | 100 | 125 | 148 |
|---|---|---|---|---|---|---|---|
| 正确率 | 29.4% | 29.6% | 29.8% | 28.4% | 29.0% | 29.2% | 27.6% |
| 平均长度 | 865 | 829 | 758 | 682 | 652 | 641 | 627 |
| 写到上限 | 10.8% | 8.2% | 7.0% | 3.2% | 1.6% | 0.4% | 1.2% |
| 循环 | 3.6% | 3.2% | 2.8% | 0.8% | 0.6% | 0% | 0.4% |

| 训练样本（温度 1），分段平均 | 1–25 | 26–50 | 51–75 | 76–100 | 101–125 | 126–148 |
|---|---|---|---|---|---|---|
| 奖励 | 0.061 | 0.124 | 0.158 | 0.195 | 0.181 | 0.199 |
| 正确率 | 14.0% | 17.1% | 18.1% | 20.3% | 18.6% | 20.2% |
| 无效（几乎全是写到上限） | 39.3% | 23.8% | 11.3% | 4.1% | 2.3% | 1.5% |
| 写完的样本里答对的 | 23.0% | 22.5% | 20.4% | 21.2% | 19.0% | 20.5% |
| 平均长度 | 1,316 | 1,101 | 923 | 789 | 734 | 691 |
| 一组 8 个全错 | 63% | 57% | 54% | 53% | 56% | 52% |
| 答对却被判出错步 | 61% | 58% | 58% | 51% | 52% | 50% |
| NLL（采样 token 的平均） | 0.83 | 0.71 | 0.61 | 0.51 | 0.45 | 0.42 |

| 最终评测（第 125 步，贪心，上限 3,584） | midtrain3 | RL | 只有 RL 对 / 只有 midtrain3 对 | 配对检验 p |
|---|---|---|---|---|
| GSM8K（1,319 题） | 37.6% | 39.0% | 108 / 90 | 0.23 |
| MATH-500 | 24.8% | 26.4% | 38 / 30 | 0.40 |
| dev（5,000 题） | 27.6% | 27.2% | 348 / 367 | 0.50 |
| 平均长度（GSM8K / MATH-500 / dev） | 522 / 1,003 / 1,005 | 359 / 678 / 675 | | |
| 写到上限（同上） | 3.5% / 7.4% / 9.1% | 0.3% / 1.4% / 1.7% | | |

- **学到的主要是不再写到上限。** 训练样本的无效比例从 39% 降到 1.5%，长度减半。温度 1 的正确率从 14% 升到 20%，但升的部分全来自原来会被截断、现在写完了的样本。写完的样本里答对的比例反而从 23% 降到 20.5%：新写完的多是难题，大多答错。
- **贪心正确率没变。** midtrain3 贪心本来就有约 90% 能写完，截断消失帮不了多少。最终评测三项的差都在噪声内。
  - 收益只出现在 midtrain3 写到上限的题上：GSM8K +7 / −0，dev +28 / −12（p 都约 0.02）。
  - midtrain3 本来写完的题上，dev 是 +320 / −355。
- **长度降了约三分之一，省的是长段。** 两边都答对的题上，中位长度只短 4–9%，省下的主要是原来写到上限的长段。
- **写法变了。** 对比第 1 步和第 148 步的样本：
  - 提到验算（verify / check）的答案从 64% 降到 19%；
  - 出现 "Wait" 的从 10% 降到 3%；
  - 每个答案仍是约 11 步，每步从 75 个 token 缩到 53 个。
- **模型在迎合评分器，但贪心正确率没跟着动。** 答对却被判出错步的从 61% 降到 50%。答对的样本里，最低一步的概率平均从 0.31 升到 0.61（只看了两份样本，噪声大）。
- **信号构成。** 这里按 token 累加优势的绝对值；优势从样本重建，和日志里每条样本首尾的优势完全一致。
  - 第 1、26 步的样本：82% 是往下压，其中 60% 压在截断样本上。
  - 第 126、148 步的样本：仍有 70% 是往下压，主要压在答错样本第一个错步之后，其中一组全错的占 29%。
  - 往上推的 30% 全来自有对有错的组里答对的样本；答对样本里错步的惩罚只占 1%。
  - 一组全错的题仍超过一半，它们只得到"别这样写"的信号。
- **NLL 触发了停止。** NLL 从 0.83 降到 0.42，它就是温度 1 下的熵。分布明显变尖，温度 1 的样本越来越像贪心；其中多少是因为高熵的长段没了，日志分不出来。奖励从第 75 步起就停在 0.18–0.20，跑满 240 步多半只会继续变尖。
- **500 题 dev 评测本身的噪声。**
  - 同一个模型、同样 500 题，训练中的评测（上限 2,048，eager）和最终评测（上限 3,584，CUDA graph）有 33–34 题对错不一样。
  - 各次评测和第 0 步相比，都是 +23–33 / −23–35。
  - 500 题里每次都对的只有 97 题，至少对过一次的有 222 题。
- **还是没有只看对错的对照。** 截断减少很可能主要来自 −0.2 的无效分，9B 的作用分不出来。

结论：这一版把 midtrain3 变成了输出短三分之一、几乎不再写到上限、正确率不变的模型，没有提高贪心正确率。

#### B0：9B 指导试点（2026-11-14 准备）

要回答的问题：学生（RL 第 125 步的导出）8 个全错的题，9B 给的指导它用不用得上，哪种形式最有用。

这一步只测、不训练，结果决定 B1 怎么给全错的组正信号。代码在 `mathlm/train/guide_pilot.py`，配置在 `configs/guide_b0.yaml`；提示词和各条件的拼法见代码开头的说明和常量。

- **题目**：stage2 按 seed 1 打乱后的最后 1,200 题（RL 只用了前 4,000 题）。
  - 每题在温度 1 下采 8 个。
  - 8 个全错的组里，随机挑一个写完了、至少两步的错答案。
  - 最后随机留下 500 组。
- **定位第一个错步**：9B 用思考模式自己找；RL 用的 bf16 评分器也标一次，报告两者的一致率。
- **9B 生成指导**（fp8）：
  - 思考模式：一次给出第一个错步、错在哪、提示、改写后的这一步。
  - 不思考模式：只改写评分器标出的那一步。
  - 两种都查泄露。算作泄露的情况：标准答案出现在"="后面或 `\boxed{}` 里；答案不是 10 以下的整数时，出现在任何数学式或数字里也算。
- **学生重做**：9 种条件，每种 8 个，前缀计入 2,048 的上限。

  | 条件 | 含义 |
  |---|---|
  | F | 重做 |
  | R / Rj | 回退到 9B / 评分器找到的错步之前，接着写 |
  | C / Cf | 回退后接上 9B 改写的一步（思考 / 不思考） |
  | H1 / H1r | 题目里附提示 / 附别的题的提示 |
  | H2 / H2w | 第二轮反馈 / 第二轮只说"错了" |

- **附带的三项测量**：
  - 学生对自己那一步错步、以及对 9B 改写的每 token NLL。
  - C 做错的答案，由评分器定位新错出在哪：学生前缀、改写，还是续写。
  - C 的 8 个续写全错的题做第二轮：评分器找续写里的第一个错步，9B 不思考改写，学生再接 8 个。
- **报告**（`out/guide_b0/report.md`）：
  - 每种条件的做对率、pass@4、pass@8、截断率、没答案的比例，以及重复原错答案的比例。
  - 配对差和 bootstrap 区间，全部题和没泄露的题各算一份。
- **判定规则**（跑之前先定好）：
  - C 的 pass@4 比 R 高 10 个点以上，且区间不含 0 → B1 用 9B 改写；否则只用回退分支。
  - Cf 和 C 相差 3 个点以内 → B1 用不思考的 9B。
  - H1、H2 要分别明显好于 H1r、H2w，才算学生用得上提示。
  - 在第一轮全错的题上，第二轮 pass@4 达到 15% 以上，B1 才保留第二轮。
- **Mac 上的测试**（`python -m tests.test_guide_pilot`）：解析 9B 的回复、泄露检查、各条件的输入、pass@k；再用假学生、假评分器、假 9B 和一个小模型，把 9 个阶段完整跑通。
- **估计**：约 1 小时 G4，约 9–10 units。

跑法（Colab 命令由用户执行；跑的时候 Mac 插着电源、别合盖）：

```bash
colab new -s gd --gpu G4
```

```bash
caffeinate -is bash scripts/colab_guide_watch.sh gd start
```

- 每个阶段单独一个进程。跑完的阶段文件每 5 分钟拷回 `out/guide_b0/`。
- 虚拟机中途丢了，在新机器上再 `start` 一次，会把这些文件传上去，跳过已经完成的阶段。
- 跑完后把整个输出拉回 `out/guide_b0/` 并关机。日志在 `results/watch_guide_gd.log` 和 `results/guide_gd.log`。

#### B0 的结果（2026-11-14）

输出在 `out/guide_b0/`，自动生成的完整报告是 `out/guide_b0/report.md`。

- 管线 42 分钟跑完，exit 0。虚拟机约 1 小时，约 9 units，和估计一致。
- 1,198 题里 629 题 8 个全错（52.5%，和 RL 后段一样），随机留 500 题。
- 9B 思考模式在 500 题里能用的只有 294 题：
  - 188 题在 8,192 token 内没想完，18 题回复缺部分。
  - 想完的中位数也要 5,952 token。
- 不思考模式改写能用 457 题。另外 43 题写到 1,024 上限，多是对着标准答案自我怀疑、来回绕。

| 条件（每题 8 个） | 题数 | 单个做对 | pass@4 | pass@8 | 重复原错答案 |
|---|---|---|---|---|---|
| F 重做 | 500 | 2.7% | 9.3% | 16.0% | 8.3% |
| R 回退到 9B 找的错步之前 | 294 | 3.9% | 11.9% | 18.7% | 10.1% |
| Rj 回退到评分器找的错步之前 | 500 | 3.2% | 10.6% | 17.2% | 9.5% |
| C 回退 + 9B 思考改写的一步 | 294 | 10.5% | 19.3% | 24.8% | 5.8% |
| 　去掉泄露 | 277 | 9.7% | 18.1% | 23.5% | 5.8% |
| Cf 回退 + 9B 不思考改写的一步 | 457 | 13.6% | 23.7% | 29.5% | 6.6% |
| 　去掉泄露 | 397 | 8.9% | 17.8% | 22.9% | 6.6% |
| H1 题目附提示 | 294 | 3.2% | 10.4% | 16.7% | 6.5% |
| H1r 附别的题的提示 | 294 | 2.8% | 9.8% | 16.3% | 6.4% |
| H2 第二轮反馈（错在哪 + 提示） | 294 | 1.0% | 3.6% | 6.5% | 22.7% |
| H2w 第二轮只说"错了" | 500 | 1.0% | 4.0% | 7.6% | 23.3% |

| 配对差，pass@4（95% bootstrap 区间） | 全部题 | 去掉泄露 |
|---|---|---|
| C − R | +7.4 [+3.5, +11.4] | +6.2 [+2.7, +10.2] |
| Cf − Rj | +13.4 [+10.1, +16.9] | +9.1 [+5.9, +12.7] |
| R − F | +2.5 [−0.6, +5.8] | +2.5 [−0.7, +5.6] |
| Cf − C | +6.7 [+2.3, +11.1] | +4.3 [−0.2, +8.9] |
| H1 − H1r | +0.7 [−2.5, +3.7] | +1.1 [−2.0, +4.2] |
| H2 − H2w | −0.7 [−2.6, +1.2] | −0.8 [−2.6, +1.1] |
| H2 − F | −5.8 [−8.4, −3.0] | −5.9 [−8.8, −3.1] |

按事先定的判定规则：

| 规则 | 结果 |
|---|---|
| C 的 pass@4 比 R 高 10 个点以上，且区间不含 0 | **没达到**：+7.4 [+3.5, +11.4]。不思考版 Cf − Rj 在全部题上达到（+13.4 [+10.1, +16.9]）；去掉泄露后是 +9.1 [+5.9, +12.7]，点估计差一点 |
| Cf 和 C 相差 3 个点以内 → 用不思考 | Cf 反而更好，而且便宜得多 → **用不思考** |
| H1、H2 明显好于 H1r、H2w | **没达到**：提示没用，第二轮反馈更差 |
| 第二轮 pass@4 达到 15% | **达到**：全部 25.6%，去掉泄露 18.7%（131 题） |

- **学生用不上文字指导。**
  - 题目里附提示，和附别的题的提示、不附提示都一样。
  - 第二轮告诉它错在哪，反而比重做差 5.8 个点：23% 的错答案原样重复原来的错答案，重做时是 8%。
  - 这个 545M 学生从没在"带提示解题"或多轮纠错的数据上训练过。RLEF、Critique-GRPO 那种文字反馈的路线，对它走不通。
- **起作用的是改好的那一步。**
  - 只回退到错步之前、让学生自己接着写，和从头重做差不多（R − F 的区间含 0，Rj 和 F 也几乎一样）：同一处它还会再错。
  - 接上 9B 改写的一步后，单个做对从约 3% 升到约 9–10%（去掉泄露），pass@4 翻倍。
- **不思考的改写比思考的好，也便宜得多。**
  - 平均输出 283 token，思考模式是 6,786 token。
  - 两种定位到同一步、前缀完全一样的有 206 题。在这些题上 Cf 仍高 6.8 个点；去掉两边的泄露后是 +4.9 [+0.5, +9.7]，所以区别在改写本身。
  - 思考版只改这一步，长度和学生原来那步差不多。不思考版的中位长度是原步的 2 倍，常常顺带写出下一两步或关键的推理，例如把"n 和 2n 的数字和相等"推到"n 是 9 的倍数"。
  - 按改写长度分组，看不出越长越好，所以不只是多给了答案。
- **泄露的改写基本等于直接给答案。**
  - 不思考改写有 60 / 457（13%）含标准答案，这些题 pass@4 是 63%。泄露有两种：9B 一路写到了结果；或者错在最后一步，改对的那一步本来就含答案。
  - 思考版改写的泄露是 17 / 294。
- **评分器定位第一个错步够用。**
  - 和 9B 思考找到的错步相比：同一步 74%，相差 1 步以内 91%。不一致时，评分器多半标得更早（59 对 17）。
  - 第一个错步大多很靠前：平均在第 3 步（共约 12.5 步），85% 在解答的前三分之一。学生多半一开始就把题理解错或把式子列错了。
- **C 改对之后为什么还错。** 评分器评了 C 的 2,041 个错答案，看它第一个怀疑的步在哪里：
  - 73% 在学生的续写里，也就是改对之后又错了一处；
  - 12% 在 9B 改写的那一步；
  - 14% 在改写之前的学生前缀里，也就是 9B 漏掉的更早的错，和上面"评分器标得更早"对得上。
- **第二轮还能再救一些。**
  - C 的 8 个续写全错的有 221 题。其中 179 题在续写里找到了新的错步，155 题改写成功。
  - 两轮合起来，294 题里 122 题至少有一个续写做对：第一轮 73 题，第二轮 49 题。
- **学生对改写的 NLL**（每 token）：
  - 学生自己前面各步约 0.24，自己的错步约 0.5；
  - 9B 思考改写 0.59，不思考改写 0.70。
  - 错步本身的 NLL 已经是前面各步的 2 倍。
- **和多采样比**（同一批去掉泄露的 397 题）：
  - 1 个引导续写（8.9%）约等于 4 个重做（7.9%）；2 个引导续写（13.1%）约等于 8 个重做（13.6%）。
  - 两者救回的不是同一批题。8 个重做救回 54 题，8 个引导续写救回 91 题，两边都救回的只有 31 题。
  - 按每个全错组算（改写失败或泄露都算 0），接 4 个续写后有对的组：引导 14.1%，算上泄露 21.7%。重做 4 个是 9.3%，重做 8 个是 16.0%。

结论：
- 文字形式的指导（提示、第二轮反馈）对这个学生无效，B1 不用。
- 能用的形式是：评分器定位第一个错步，9B 不思考改写这一步，学生接着写。第二轮保留。
- 按事先的规则，思考版没达标。不思考版在全部题上达标，去掉泄露后差一点。
- 收益有限。RL 后段每步 32 题，约 17 个全错组（54%），约 1 个全对组（3.8%）：
  - 第一轮大约能让 2.5–3.5 组出现做对的续写，第二轮约再 1.5 组；
  - 有对有错的组本来就有约 13–14 个。
  - B0 也不能说明这会提高贪心正确率。

#### B1：9B 改写引导的 GRPO，两组各约 10 小时（2026-11-14 准备）

要回答的问题：给全错组加上"9B 改对第一个错步、学生接着写"的续写，比同样多的重新采样更有用吗？两组除了全错组的额外样本从哪来，其他完全一样，各用一台 G4。代码在 `mathlm/train/rl.py`（`extra_mode`），配置是 `configs/rl_b1g_545m.yaml`（引导组）和 `configs/rl_b1c_545m.yaml`（对照组）。

| | 引导组 b1g | 对照组 b1c |
|---|---|---|
| 起点 | 6 小时那次第 125 步的导出（`out/rl_prm2_545m/hf`） | 同左 |
| 题目 | seed 1 的顺序跳过前 5,000 题（6 小时那次用了约前 4,750 题），两组同题同序；B0 留出的最后 1,200 题不会用到 | 同左 |
| 每步 | 32 题 × 8 个，奖励、评分器规则和学习率（3e-6）同 6 小时那次 | 同左 |
| 全错组第一轮 | 评分器第一个怀疑的步（随机挑一个写完、至少两步的错答案）→ 9B 不思考改写这一步 → 学生从这步之前的内容加改写接着写 4 个 | 学生重新答 4 个 |
| 第一轮仍全错 | 挑一个续写，评分器在续写里找到的第一个错步 → 9B 再改写 → 再接 4 个 | 再重新答 4 个 |
| 额外样本的训练 | 每 4 个一组，用组内均值作基线（Dr. GRPO），评分器规则照旧；只有学生自己写的 token 参与策略梯度，前缀不算 | 同左 |
| 9B 的改写 | 有续写做对、且评分器在那条里不怀疑这一步时，改写的每个 token 按 SFT 训练，权重 0.5，不乘重要性权重 | 无 |

- **细节**：
  - 改写含标准答案（用 B0 的泄露检查），或回复里没有改写，就丢掉这一组，不补别的。
  - 9B 输出上限 768 token；B0 里能用的改写 95% 在 520 以内。
  - 前缀计入 2,048 的上限，剩下不到 64 token 的不续写。
  - 续写只按它自己写的部分判对错，前缀里的 `\boxed{}` 不算。
  - 评分器读整段（前缀加续写），只有从续写里开始的步才影响续写的优势。前缀里的步，哪怕和续写开头的短段落连在一起，也不算学生的。
- **损失**：归一化常数不变（32 × 8 × 1,024），额外样本和 SFT 叠加在本步样本之上。`log.jsonl` 里 reward、acc、nll 等仍只统计本步自己的样本，可以和 6 小时那次直接比。
- **9B 服务**：`scripts/colab_rl_start.py` 在训练前起一个 vLLM 的 OpenAI 兼容服务（fp8 权重和 KV，占 0.2 的显存，上下文 6,144），日志在 `/content/guide_server.log`。训练结束、评测之前，以及流程失败时关掉。客户端是 `rl.py` 里的 `GuideClient`：按 B0 的方式套 9B 的对话模板（不思考），每条消息单独请求，最多 32 条同时在跑。
- **和 6 小时那次的其他不同**：
  - 学生的 vLLM 开 CUDA graph（`vllm_eager: false`），采样预计快约 3 倍。
    - 开局的权重传输检查不过就直接停；加 `SET="vllm_eager=true"` 可退回原来的 eager 模式。
    - 训练中 vLLM 和训练端的 logprob 差，最近 5 步均值超过 0.1（6 小时那次是 0.012）也停。
  - 学生 vLLM 的显存从 0.25 降到 0.15，KV 仍装得下 256 条 2,560 token 的样本。
  - 停止规则：
    - NLL 改成相对值：最近 10 步低于前 10 步的 60% 才停。第 125 步本来就在 0.44 左右，原来的 0.4 线很快就会触发。
    - dev-500 的正确率要连续两次低于开局 3 个点才停：同一个模型评两次就有约 33 题对错不同。
  - 训练上限 9 小时（`max_hours: 9.0`），步数上限 2,000 只是上界。
- **日志新增**：
  - `x_*`：全错组数、每轮组数和救回的组数、额外样本的正确率和 NLL；
  - `g_*`：9B 每轮的请求、可用、泄露、失败、出错数和平均 token；
  - `sft_*`：训练的改写条数、token 数和学生对它们的 NLL；
  - `t_guide`、`t_xsample`、`t_xjudge`：耗时。
  - 每 25 步的 `samples/step_NNNN_extra.jsonl.gz` 存额外样本和 9B 的原始回复。
  - 如果连续 3 步 9B 的请求全部出错，导出当前权重后让流程失败退出，虚拟机留着，可以接着跑。
- **评测**：
  - 训练中：每 25 步 dev-500 贪心。每步主样本是新题、温度 1，两组同题同序，可以逐段配对比正确率和全错组比例。
  - 训练后：
    - GSM8K、MATH-500、dev 全部 5,000 题，贪心，上限 3,584，结果在 `results/RUN_vllm3584/`，可以和 RL-125 的 `results/rl_prm2_545m_vllm3584/` 配对。
    - held-out：B0 的 1,200 题每题温度 1 采 8 个（`guide_pilot` 的 sample 阶段），结果在 `out/RUN/heldout/`。RL-125 在这里是正确率 21.3%、全错组 629 个；其中 B0 那 500 道题，RL-125 自己重采能对至少一个的是 16.0%。
- **Mac 上的测试**（`python -m tests.test_rl`，共 15 个）：新增 7 个：
  - 评分器读前缀、只标学生自己的 token；
  - 引导两轮：前缀和 token 对得上，泄露、失败的改写被丢掉，第二轮从续写的错步接着写，SFT 每条改写只训一次；
  - 重采两轮；
  - 停止规则；
  - 连续两次低正确率才停；
  - 用假学生、假评分器、假 9B 把引导的一步完整跑通；
  - 9B 客户端对一个本地 HTTP 服务的请求和重试。
- **估计**：
  - 每步：引导组约 60–65 秒，对照组约 55–60 秒；CUDA graph 不能用时约 120–130 秒。
  - 9 小时约 500 步，退回 eager 约 250 步。
  - 显存峰值约 85 GiB（6 小时那次 70 GiB，减去学生 vLLM 少占的 9 GiB，加上 9B 服务约 19 GiB）。
  - 每台虚拟机约 9.7 小时，两台合计约 175–180 units。

跑法（两台各开一个终端；Colab 命令由用户执行；整段时间 Mac 插着电源、别合盖）：

```bash
colab new -s b1g --gpu G4
```

```bash
colab new -s b1c --gpu G4
```

```bash
STUDENT=rl_prm2_545m RUN=rl_b1g_545m CONFIG=configs/rl_b1g_545m.yaml caffeinate -is bash scripts/colab_rl_watch.sh b1g start
```

```bash
STUDENT=rl_prm2_545m RUN=rl_b1c_545m CONFIG=configs/rl_b1c_545m.yaml caffeinate -is bash scripts/colab_rl_watch.sh b1c start
```

- 监视脚本每 5 分钟把 `log.jsonl` 和虚拟机日志拷回 Mac，每次导出（每 25 步）拷到 `out/RUN/hf_latest.tar`。
- 虚拟机中途丢了，按 `scripts/colab_rl_watch.sh` 开头的说明，用 `SET="start_step=N max_hours=H"` 从最近的导出接着跑。`skip_problems` 留在配置里，题目不会重复；但优化器状态会丢。

#### B1 的结果（2026-11-15）

输出在 `out/rl_b1g_545m/`、`out/rl_b1c_545m/`，最终评测在 `results/rl_b1g_545m_vllm3584/`、`results/rl_b1c_545m_vllm3584/`。

- **两组都正常结束**（exit 0），都是被停止规则停下的：
  - 引导组 525 步，训练 8.95 小时，61.4 秒/步。第 525 步 dev-500 的循环率从开局的 0.6% 升到 2.2%，超过 2 倍规则，保留第 500 步的导出。
  - 对照组 233 步，训练 3.74 小时，57.8 秒/步。最近 10 步的 NLL 是 0.265，低于前 10 步 0.444 的 60%，保留第 225 步的导出。
  - 所以两组最后的模型步数不同：引导组 500 步，对照组 225 步。
- **CUDA graph 可用**：vLLM 和训练端的 logprob 差平均 0.007（6 小时那次 eager 是 0.012）。监视脚本看到的显存峰值：引导组 85.7 GiB，对照组 82.3 GiB（共 95.6 GiB）。9B 服务没有出过错。
- **成本**：虚拟机约 9.4 + 4.2 小时，约 120 units。原估计 175–180，对照组提前停了。
- **每步耗时**（秒）：

| | 采样 | 评分器 | 9B 改写 | 额外采样 | 额外评分 | 训练 | 合计 |
|---|---|---|---|---|---|---|---|
| 引导组 | 9.1 | 14.1 | 14.1 | 6.0 | 7.4 | 9.2 | 60.4 |
| 对照组 | 9.1 | 14.9 | — | 9.4 | 11.3 | 11.7 | 56.7 |

**额外样本**：

| | 引导组 | 对照组 |
|---|---|---|
| 每步全错组 | 16.5 | 16.4 |
| 每步额外样本 | 82 | 126 |
| 额外样本做对 | 8.3% | 2.5% |
| 第一轮：有做对的组 / 有续写的组 | 17.4%（1,189 / 6,841） | 8.9%（340 / 3,825） |
| 第二轮：同上 | 15.2%（604 / 3,964） | 8.6%（300 / 3,485） |
| 第一轮救回 / 全部全错组 | 13.7% | 8.9% |
| 两轮救回 / 全部全错组 | 20.7%（1,793 / 8,668） | 16.7%（640 / 3,825） |

- **B0 的数字在 B1 里重现了**。B0 估计第一轮每个全错组：引导 14.1%，重做 4 个 9.3%，重做 8 个 16.0%。
- **9B 的改写**：
  - 第一轮能用 79%，泄露 11%，失败 10%；第二轮能用 71%，泄露 14%。
  - SFT 训了 2,128 条改写，331k token，每步约 4 条。
  - 学生对这些改写的 NLL 在各段都在 0.58–0.69，没有往下走。
- **做对的续写**（每 25 步存的样本里 195 条）：
  - 长度中位数 219 token，11% 不到 80 token。
  - 短的多半是改写已经把解推到了最后一个方程，学生只写了结论。这就是 B0 里"不思考改写常常顺带写出后面一两步"。

**训练中，两组同一步做同一批题**（配对，步 1–233）：

| | 引导组 | 对照组 | 差（± 标准误） |
|---|---|---|---|
| 本步样本做对（温度 1），步 1–233 | 21.5% | 22.1% | −0.57 ± 0.17 |
| 同上，步 126–233 | 21.6% | 22.5% | −0.90 ± 0.24 |
| 全错组比例 | 51.7% | 51.3% | +0.4 ± 0.5 |
| NLL，步 126–233 | 0.372 | 0.289 | +0.083 |
| 平均长度 | 693 | 676 | +17 |

- 引导组的 NLL 降得慢得多：到第 525 步，最近 10 步还是开头的 76%。
- 引导组后半段的贪心循环变多：dev-500 的循环率在第 300 步以后是 1–2%，之前是 0.2–0.4%。

**dev-500**（训练中每 25 步，贪心，上限 2,048）：
- 从第 75 步起，引导组每次都比对照组高 0.6–2.4 个点，单次都不显著（p ≥ 0.11）。第 250–525 步，引导组在 29.4–31.6% 之间。
- **但这只是这 500 题碰巧**。最终评测里，引导组第 500 步在这 500 题上是 30.0%，在 dev 其余 4,500 题上是 27.07%。RL-125 是 27.4% 和 27.16%，对照组是 28.6% 和 26.84%。
- 同一次训练前后几次评测的模型很像，在同一批题上的偶然领先会一直保持。所以"一直领先"不是多次独立的证据。

**最终评测**（贪心，上限 3,584；所有两两配对 p ≥ 0.56）：

| | RL-125 | 引导组 500 步 | 对照组 225 步 |
|---|---|---|---|
| GSM8K | 38.97% | 39.12% | 39.50% |
| MATH-500 | 26.40% | 26.40% | 25.20% |
| dev 5,000 | 27.18% | 27.36% | 27.02% |
| MATH-500 截断（其中尾部循环） | 7（5） | 23（17） | 12（9） |
| dev 截断（其中尾部循环） | 84（58） | 145（103） | 99（63） |

**held-out**（B0 留出的 1,198 题，每题温度 1 采 8 个）：

| | RL-125 | 引导组 500 步 | 对照组 225 步 |
|---|---|---|---|
| 单个做对 | 21.25% | 24.08% | 22.94% |
| 8 个投票（maj@8） | 28.30% | 32.30% | 30.47% |
| pass@8 | 47.50% | 50.00% | 49.75% |
| 全错组 | 629 | 599 | 602 |
| 平均长度 | 710 | 674 | 684 |
| 截断 | 1.69% | 0.98% | 1.23% |

| 配对差（± 标准误，点） | 单个做对 | maj@8 | pass@8 |
|---|---|---|---|
| 引导组 − RL-125 | +2.83 ± 0.46 | +4.01 ± 1.05 | +2.50 ± 1.18 |
| 对照组 − RL-125 | +1.69 ± 0.43 | +2.17 ± 1.04 | +2.25 ± 1.22 |
| 引导组 − 对照组 | +1.14 ± 0.45 | +1.84 ± 1.02 | +0.25 ± 1.15 |

按 RL-125 在这题上 8 个对几个分组。RL-125 那一列是按它自己的样本选出来的，有回归均值的偏差，所以只比引导组和对照组：

| RL-125 做对 | 题数 | 引导组 单个 / pass@8 | 对照组 单个 / pass@8 | 引导 − 对照（单个） |
|---|---|---|---|---|
| 0 / 8 | 629 | 3.5% / 18.4% | 3.2% / 19.1% | +0.4 ± 0.3 |
| 1–2 / 8 | 257 | 19.7% / 67.7% | 17.6% / 65.8% | +2.2 ± 1.2 |
| 3–5 / 8 | 159 | 55.4% / 98.1% | 49.1% / 96.9% | +6.4 ± 1.9 |
| 6–8 / 8 | 153 | 83.3% / 100% | 86.1% / 100% | −2.9 ± 1.5 |

在 B0 的那 500 题上（RL-125 全错），RL-125 自己重采 8 个的 pass@8 是 16.0%，引导组 20.0%，对照组 19.4%。

结论：
- **B1 的问题，答案是否定的。** 同样的步数，引导没有比重新采样学得快：
  - 同一批训练题上，引导组温度 1 的正确率反而低 0.6 个点，全错组比例一样。
  - held-out 里 RL-125 全错的题，两组救回的一样多（pass@8 18.4% 对 19.1%）。而救这些题正是 B1 的目的。
  - 贪心评测三组都一样。
- **引导本身按 B0 的预期工作了，但多出的信号太少。**
  - 两轮合计每步只多约 0.7 个有对有错的组，而本来就有约 13–14 个。
  - 再加每步约 4 条改写的 SFT。
- **能看到的区别是 NLL**：引导组降得慢得多。
  - 可能的原因：对 9B 改写的 SFT（学生对它们的 NLL 一直在 0.6–0.7），以及在别人写的前缀后面续写。
  - 没有做去掉 SFT 的对照，分不开。
- **因此两组停在不同的步数**：
  - 引导组跑到 525 步，被贪心循环停下；对照组 233 步，被 NLL 规则停下。
  - 引导组在 held-out 上多出的 +1.1（单个）和 +1.8（maj@8），是在步数为对照组 2.2 倍时测的，不能算在引导头上。
  - 对照组停下时并没有变差（dev-500 平稳，循环 0.2%），NLL 的 60% 规则可能太严了。
- **dev-500 不能单独用来判断。** 以后比较要看 dev 全部 5,000 题或 held-out。
- **两次 RL 合起来**（148 + 525 步）：
  - 贪心的 GSM8K、MATH-500、dev 和 midtrain3 比都没动（midtrain3 是 37.6%、24.8%、27.6%）。
  - 变好的是温度 1 的采样：held-out 单个做对 21.3% → 24.1%，maj@8 28.3% → 32.3%，输出更短、截断更少。

#### 纠错集（2026-11-15 准备）

要回答的问题：用学生自己贪心答错的题做 SFT，能不能提高贪心的正确率、去掉贪心的循环？

为什么这样做：
- RL 只在温度 1 的样本上更新，贪心会走到的地方（比如循环）几乎碰不到。
- 信息也只来自学生自己：每步约一半的组全错，没有可学的。
- 纠错集的更新落在贪心的答案上；学生自己能做对的用它自己的写法，做不对的才用老师写的。

**题目**：stage2 按 RL 的顺序（seed 1）取第 22,000–98,800 题，约 76,800 题。
- 6 小时那次用了第 0–4,748 题，B1 用了第 5,000–21,859 题（按 rl.py 跳过超过 512 token 的题目算出）。
- 最后 1,200 题是 B0 的 held-out，不用。
- dev、GSM8K、MATH-500 都不在里面（stage2 建池时已去重、去污染）。

**每道题的训练目标**（学生是 B1 引导组第 500 步，`out/rl_b1g_545m/hf`）：

| 情况 | 训练目标 | 来源标记 |
|---|---|---|
| 贪心做对 | 它自己的贪心答案，抽和 self 一样多的题 | replay |
| 贪心不对（错、截断或循环），温度 1 采 4 个里有做对的 | 最短的那个做对的 | self |
| 4 个也全错 | Qwen3.5-4B 不思考写 2 个，留做对且最短的；都不对就不用这题 | teacher |
| 贪心循环 | 从第一遍写完、第二遍开始之前接着写 8 次（温度 1），留做对且最短的；只训续写 | loop |

- 目标要自己写完（不截断、不被循环检测停下）、不在长枚举（`loop_guard.enumerating`）、自己有 `\boxed{}` 且判对。续写判的是续写自己的 `\boxed{}`，不是前缀里的。
- 循环的起点用 `loop_cut` 找：结尾按字符完全重复同一段至少 3 遍、共 300 字符以上；切在第一遍写完、且是一行文字开头的位置。
- 每个来源随机留 200 道题做验证；同一道题的所有行要么都在训练里，要么都在验证里。

**两组 SFT**（`sft.py`，都从引导组第 500 步开始，2 个 epoch，每步 64 行，lr 2e-5，只对目标计损失）：

| | 用到的来源 |
|---|---|
| 甲：只用自己的（`configs/sft_fix_self_545m.yaml`） | replay、self、loop |
| 乙：再加老师的（`configs/sft_fix_all_545m.yaml`） | replay、self、teacher、loop |

**评测**（同一台虚拟机，引导组第 500 步也重新评一遍作基线）：
- 贪心，上限 3,584：GSM8K、MATH-500、dev 全部 5,000 题、B0 的 held-out（`heldout_b0`）。
- 三个探针，都是训练题，贪心再答一遍：
  - `probe_a`：replay 的题（训练前都对），看会不会变错；
  - `probe_b`：self 的题（训练前都错），看训过的题能不能翻过来；
  - `probe_c`：teacher 的题（训练前都错）。乙组训过，甲组没训过，所以它也是甲组的对照。
- 两组的 held-out 温度 1（每题 8 个），和 B1 的引导组比单个做对、maj@8、pass@8。

**事先定的判定规则**：
- 一组算有用：dev 5,000 题的贪心正确率比基线高 1.5 个点以上（配对 p < 0.05），GSM8K 和 MATH-500 不比基线低 1 个点以上，dev 的贪心循环（截断且结尾重复）降到 1% 以下。
- 乙比甲好，说明老师的数据起作用；一样，说明起作用的是自己的部分。
- 探针：训过的题翻过来了但 dev 没动，说明学到的不泛化；训过的题都没翻过来，说明这个配方太弱。

**代码**：
- `mathlm/data/fixset.py`：slice、greedy、sample、loops、teacher、build 六步。
  - 每步写一个文件，已有就跳过，所以可以断点续跑。
  - 生成全部用 `gen_corpus.py`（vLLM、分片、带循环检测）：学生 bf16，老师 fp8。
  - build 写出 `sft_self.jsonl`、`sft_all.jsonl`、两份验证集、三个探针，以及 `report.json` / `report.md`（各类题数、产出率、token 数）。
- `mathlm/train/sft.py`：行里可以带 `prefix`，前缀只作上下文、不计损失（loop 行用）。
- `configs/fix_545m.yaml`、`configs/sft_fix_self_545m.yaml`、`configs/sft_fix_all_545m.yaml`。
- `scripts/colab_fix_start.py`、`colab_fix_tail.py`、`colab_fix_watch.sh`：
  - 和 B0 的一样，每 5 分钟把日志和已写完的数据文件拷回 Mac，虚拟机丢了可以在新机器上接着跑。
  - SFT 之前先在这块 GPU 上跑一遍训练 kernel 的梯度检查（和 `colab_sft.sh` 一样）。
  - 最后取回两组模型（不含 ckpt.pt）、held-out 样本和 `results/fix_545m_{base,self,all}_vllm3584/`。
- 测试：`python -m tests.test_fixset`（4 个：循环起点、取题范围、gen_corpus 的分片合并、用假生成器跑完六步），`python -m tests.test_sft`（新增前缀的测试）。

**估计**：
- 贪心约 30 分钟，温度 1 采样约 1–1.5 小时，循环续写约 5 分钟，4B 约 1 小时。
- 两组 SFT 约 1 小时，评测约 25 分钟，安装和检查约 20 分钟。
- 合计一台 G4 约 5–6 小时，约 45–55 units。

跑法（Colab 命令由用户执行；整段时间 Mac 插着电源、别合盖）：

```bash
colab new -s fix --gpu G4
```

```bash
caffeinate -is bash scripts/colab_fix_watch.sh fix start
```

- 中途虚拟机丢了：开一台新的，再跑一遍上面那条命令。已经拷回 `out/fix_545m/` 的数据文件会一起上传，那几步会跳过。

#### 纠错集的结果（2026-11-15）

**运行**：一台 G4（RTX PRO 6000），pipeline 退出码 0。虚拟机约 7 小时，按约 9 units/小时算约 63 units，超过了估计的 5–6 小时、45–55 units。

| 步骤 | 用时 | 估计 |
|---|---|---|
| 贪心（76,557 题） | 37 分钟 | 约 30 分钟 |
| 温度 1 采样（56,149 题 × 4） | 1 小时 45 分 | 1–1.5 小时 |
| 循环续写（1,182 × 8） | 6 分钟 | 约 5 分钟 |
| 老师（42,979 题 × 2） | 2 小时 40 分 | 约 1 小时 |
| 两组 SFT（甲 817 步，乙 1,361 步） | 31 + 37 分钟 | 约 1 小时 |
| 评测三个模型，两组 held-out | 31 分钟 | 约 25 分钟 |

- 超时主要在老师那一步。
  - 56% 的题要交给老师。
  - 老师的答案平均 1,477 token，47% 写满 2,048 被截断。
  - 生成速度正常（约 13k tok/s），是我把量估少了。
- 监视脚本当时每轮只拷回一个数据文件，因为 ssh 读走了循环里的文件列表。这不影响结果，`colab_fix_watch.sh` 和 `colab_guide_watch.sh` 都已修好。

**数据**（`out/fix_545m/report.md`）：
- 贪心做对 26.7%（20,408 题）。
- 答错的 56,149 题：
  - 自己温度 1 采样有做对的：23.5%；
  - 只有老师做对：31.4%；
  - 都没做对：45.2%。
- 1,182 个贪心循环，各续写 8 次，208 个有做对的。
- 训练行：
  - 各来源：replay 12,970，self 12,958，teacher 17,420，loop 187。
  - 甲 26,115 行，两个 epoch 共 32M token；乙 43,535 行，共 66M token。

**贪心评测**：
- 上限 3,584 token。
- 基线是引导组第 500 步，在同一台机器上重评。
- 括号里是和基线的差；p 是逐题配对的精确检验。

| | 基线 | 甲：只用自己的 | 乙：再加老师的 |
|---|---|---|---|
| GSM8K | 39.04% | 38.97%（−0.08） | 41.24%（+2.20，p 0.07） |
| MATH-500 | 26.20% | 24.20%（−2.00，p 0.30） | 28.40%（+2.20，p 0.30） |
| dev 5,000 | 27.02% | 27.50%（+0.48，p 0.39） | 28.40%（+1.38，p 0.011） |
| held-out 贪心（B0 的 1,198 题） | 27.46% | 30.05%（+2.59，p 0.02） | 30.05%（+2.59，p 0.03） |
| dev 加 held-out（6,198 题） | 27.11% | +0.89（p 0.07） | +1.61（p 0.0009） |
| dev 循环（截断且结尾重复，按 B1 的数法） | 2.12% | 2.06% | 2.08% |
| dev 平均长度 | 728 | 708 | 768 |

- **乙比甲**：MATH-500 +4.2（p 0.03），GSM8K +2.3（p 0.05），dev +0.9（p 0.11）。
- **held-out 和 dev 可以合起来看**：训练题、held-out、dev 的来源构成几乎一样（都约 45% 是 omi2/augmented_math），所以两者的差别是噪声，合起来更准。
- **按来源看 dev**：
  - 最大的来源 omi2/augmented_math（2,246 题）三个模型都在 17.1–17.3%。
  - 乙涨在 GSM 类的题和 cn_k12：augmented_gsm8k +7.7，cn_k12 +2.7。

**循环**：
- 基线在 dev 上有 106 个循环。训练后其中只有 5 个（甲）和 15 个（乙）还在循环，但又分别新出现 98 个和 89 个，比例一直约 2%。
- 贪心循环不跟着题走：权重稍微一变，循环就换到别的题上。
- loop 数据只有 187 行（0.7%），而且它的验证 NLL 在升。

**探针**（都是训练题，贪心再答一遍）：

| | 基线 | 甲 | 乙 |
|---|---|---|---|
| probe_a：replay 的题（生成数据时都对） | 86.5% | 89.7%（+3.2，p 0.01） | 81.9%（−4.6，p 0.0007） |
| probe_b：self 的题（生成数据时都错） | 12.1% | 33.5%（+21.4） | 34.5%（+22.4） |
| probe_c：teacher 的题（都错；甲没训过） | 2.3% | 6.9%（+4.6） | 10.0%（+7.7） |

- **单题的贪心对错很不稳**：
  - 基线在 probe_a 上只有 86.5%：同一个模型贪心再答一次，只是换了引擎设置和批次，13.5% 的对就变成了错。
  - probe_b 反过来，12.1% 的错变成了对。
  - 所以基线一定要在同一台机器上重评。
- **训过的题大多没翻过来**：
  - 自己做对过的答案训了两遍，这些题的贪心也只从 12% 到 34%。
  - 老师写过的题，乙比没训过的甲只多 3.1 个点（p 0.006）。

**held-out 温度 1**（B0 的 1,198 题，每题 8 个，上限 2,048；基线用 B1 时采的样本）：

| | 基线 | 甲 | 乙 |
|---|---|---|---|
| 单个做对 | 24.08% | 25.29%（+1.21 ± 0.45） | 24.41%（+0.32 ± 0.43） |
| maj@8 | 32.30% | 33.89%（+1.59 ± 1.04） | 33.72%（+1.42 ± 1.00） |
| pass@8 | 50.00% | 51.34%（+1.34 ± 1.13） | 50.33%（+0.33 ± 1.20） |
| 平均长度 | 674 | 658 | 904 |
| 截断 | 0.98% | 0.85% | 14.62% |
| 含 "Wait" 的样本 | 1.1% | 0.5% | 14.2% |

- **乙学来了老师的写法**：
  - 老师的训练答案 6.2% 有 "Wait"。
  - 乙在温度 1 时 14.2% 的样本有 "Wait"，其中 71% 写满 2,048 被截断。
  - "re-evaluate"、"However" 也比甲多得多。
- **贪心时少得多**：dev 里 1.1% 有 "Wait"，长度只多 5%。

**训练中的验证 NLL**（每个来源约 200 题留出）：

| | 第 0 步 | 甲结束 | 乙结束 |
|---|---|---|---|
| replay | 0.061 | 0.050 | 0.059 |
| self | 0.311 | 0.323 | 0.325 |
| loop | 0.441 | 0.458 | 0.460 |
| teacher | 0.403 | — | 0.350 |

- self 和 loop 的验证 NLL 都在升，第二个 epoch 一开始又升一截：训练的答案记住了，没有泛化到别的题的同类答案。
- teacher 在前 100 步就从 0.403 降到 0.355，之后不动。

结论：
- **按事先定的规则，两组都不算有用。**
  - 甲：dev +0.5，不显著；MATH-500 低 2 个点（不显著，但过了 1 个点的线）；循环没降。
  - 乙：dev +1.4（p 0.011），差一点到 1.5；GSM8K、MATH-500 都 +2.2，不显著；循环没降。
- **能提高贪心正确率的只有老师的数据。** 在没训过的 6,198 题上，乙 +1.6（p 0.001），甲 +0.9（p 0.07）。
- **SFT 去不掉贪心循环。** 循环会换题、比例不变，是这个模型贪心解码的普遍性质，要从解码或者损失上处理。
- **学生对这些答案吸收得很少。** 训过的题大多没翻过来，自己答案的验证 NLL 还升了。
- **老师的数据有代价。**
  - 温度 1 时学来了 "Wait"：长度 674 → 904，截断 1% → 15%。
  - replay 的题掉了 4.6 个点。
- **甲在温度 1 上的效果和 RL 差不多**：单个 +1.2（p 0.008），maj@8 +1.6（不显著）。

## 在 Colab / NSCC 上预训练

数据在 Mac 上做好再上传。训练机只需要 `data/pretrain/`（约 7.8 GiB）和代码 bundle，pretrain 不需要从 HF 下载任何东西（tokenizer 在仓库里）。

1. Mac：`bash scripts/build_pretrain_data.sh /path/to/mathlm_qwen_full_20261101`（先 `source .venv/bin/activate`）。fineweb_edu 全部 6 亿 token、finemath 随机 15 亿 token，去污染（finemath 丢 516 篇）并换成学生 id，约 5 分钟。不裁剪方案加 `VOCAB=tokenizer/qwen38-full OUT=data/pretrain_fullvocab`，用 `*_fullvocab.yaml` 配置训练。
2. 代码：提交后 `git bundle create out/mathlm.bundle HEAD master`。
3. Colab（A100 / H100 / L4；T4 没有 bf16，会直接报错）：把 bundle 和 `data/pretrain/` 传到 Drive 的 `MyDrive/mathlm/`，notebook 的三个 cell 见 `scripts/colab_pretrain.sh` 开头。数据先拷到本地盘（直接读 Drive 太慢），checkpoint 写本地、每 10 分钟同步回 Drive。断线后重跑后两个 cell，`auto_resume` 从最近的 checkpoint 接着训。
4. NSCC：把 bundle clone 到 scratch，`rsync` 数据到这个仓库的 `data/pretrain/`，登录节点跑一次 `scripts/nscc_setup.sh`，在 `scripts/nscc_pretrain.pbs` 里填 project ID 后 `qsub`。超 walltime 就再提交一次。scratch 会定期清理，跑完把 checkpoint 拷走。
5. 正式跑之前先跑 probe，看 tok/s 和峰值显存：`--set total_tokens=3e7 --set out_dir=out/probe --set eval_interval=0 --set save_interval=0 --set export_hf=false --set sample_at_eval=false`。再加 `--set lm_head_autocast=false` 跑一次：这是改之前 lm_head 走 TF32 的路径，两次的 tok/s 之比可以写进报告。

换 GPU 续训时保持 `micro_batch_size × grad_accum × seq_len` 不变，否则学习率日程会错位。

500M 的补充：

- 用 PBS 作业数组提交网格里的 arm；环境可以继续用 venv，也可以用 Apptainer 打包。
- 500M 预训练 10B token 单张 H100 约 17 小时（全词表时约 23 小时）；每个 OPD arm 的大头是 27B 教师前向，几 GPU 小时。
- 教师采样和打分建议上 vLLM（`run_eval --backend vllm`，`gen_teacher_solutions --backend vllm`）。
