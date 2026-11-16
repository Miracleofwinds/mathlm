# mathlm 设计说明

本文逐模块、逐函数说明代码骨架的设计，最后一节是测试方法。读代码时建议对照着看。

## 1. 总体设计

### 1.1 目标与边界

- 目标：从零预训练 100M / 200M / 500M 三个学生，经 midtrain、SFT、on-policy distillation（OPD），回答"OPD 相对 SFT 的收益随师生规模差距怎么变"。
- 边界：在 Mac / 5070 Ti 上开发，在 Colab 单卡或 NSCC 单节点 1、2、4 张 A100 上训练（DDP）。没有跨节点，没有 ZeRO，没有流水并行：学生放得下一张卡，这些方法只省显存，不提速。这也让代码量小到能逐行读懂。

### 1.2 五条设计原则

1. **训练主干自己写，HF 只做对拍、生成和教师。** `model.py`、`losses.py`、`train/pretrain.py`、`train/opd.py` 的核心逻辑不依赖 `transformers` 的训练器。
2. **学生用教师 tokenizer 的子集，架构做成 Qwen3 兼容。** OPD 是逐 token 对齐 logprob：教师是 Qwen3.5 / 3.6 / 3.8，共用一套 248,077 个 token 的词表；学生保留其中 101,702 个（数学和英文用得到的），token 和教师的一一对应，只是 id 重新编号，OPD 时查映射表。架构仍是 Qwen3 稠密模型，HF 兼容让 vLLM / TRL / lm-eval 零胶水加载。
3. **永远不生成完整的 `[B·T, V]` logits。** 所有损失都分块计算。主学生的 CE 用 torch 自带的 `F.linear_cross_entropy`（`loss_fused: true`），前向里算完梯度，反向不留 log-prob，也不重算。其余配置默认保留每块的 log-prob 供反向用，省一次词表投影的重算；16GB 卡上用 `loss_checkpoint: true` 换回重算。散度始终用 activation checkpointing。
4. **一个固定的 ChatML 格式贯穿 SFT、OPD、评测。** 不调 `apply_chat_template`，prompt 和 completion 的边界由我们自己定，不随 tokenizer 版本漂移。
5. **每个阶段是独立进程，产物是目录。** 阶段之间只通过 `ckpt.pt`、HF 目录、jsonl 传递，任何一步都能单独重跑。

### 1.3 数据流

```
HF 数据集 / 本地 jsonl                     admitted release（已用完整 Qwen3.8 词表切好）
   │  prepare_pretrain.py（流式、去污染、     │  repack_shards.py（挑 shard、去污染、
   │  用学生 tokenizer 分词、uint32 shard）   │  查表换成学生 id，不重新分词）
   ▼                                         ▼
data/pretrain/<source>/{val.bin, train_*.bin, meta.json}
   │  loader.MixtureLoader（按权重混合、打乱的不重叠窗口）
   ▼
train/pretrain.py  ──ckpt.pt──▶  train/pretrain.py（midtrain：换 mixture，LR 衰减）──▶ out/midtrain/hf
                                                                                         │
teacher ──gen_teacher_solutions.py──▶ data/sft/train.jsonl ──▶ train/sft.py ──▶ out/sft  │
                                                                      │                   │
make_prompt_sets.py ──▶ data/sft/prompts_train.jsonl ──▶ train/opd.py ◀───────────────────┘
                                                              │
                                                              ▼
                                               eval/run_eval.py ──▶ results/summary.jsonl
```

预训练、midtrain 和 SFT 跑在自写的模型上（`CausalLM`，主学生是 `model35.py` 的 `CausalLM35`）；OPD 和评测跑在导出的 HF 模型上。导出发生在 `pretrain.py` 和 `sft.py` 结尾（`save_hf`），`tests/test_model_matches_hf.py` 和 `tests/test_model35_matches_hf.py` 保证两边数值一致。

## 2. 模块与函数

### 2.1 `mathlm/model.py`：模型

常量 `QWEN_VOCAB=248320`、`QWEN_EOS=248044`（`<|endoftext|>`，文档分隔符）、`QWEN_IM_END=248046` 是完整 Qwen3.5 / 3.6 / 3.8 分词器（教师和 admitted release）的值。学生的 id 不一样，一律从学生 tokenizer 读，不用这些常量（`generate` 的 `eos_id` 默认 None）。Qwen3 的权重（151,936）照样能加载：`from_hf` 从 config.json 读词表，对拍测试靠这一点。

**`ModelConfig`** dataclass。字段与 HF 的 Qwen3Config 一一对应。两个开关决定风格：`qk_norm=True, attention_bias=False` 是 Qwen3；反过来是 Qwen2.5。
- `from_dict(d)`：忽略未知键，方便从 YAML 构造。
- `from_hf_config(hf)`：从 HF `config.json` 推断，`head_dim` 缺省时用 `hidden_size // heads`。
- `to_hf_config(eos_token_id)`：生成 HF 能加载的 `config.json` 内容，`architectures` 按 `qk_norm` 选 Qwen3 或 Qwen2，bos/eos 写成传入的 `<|endoftext|>` id。

**`RMSNorm`**：fp32 里算 `x * rsqrt(mean(x²)+eps)`，再转回输入 dtype 后乘 weight。顺序和 HF 完全一致，这是对拍逐位相等的原因之一。

**`rope_cos_sin(seq_len, head_dim, theta, device)`**：返回 `[T, D]` 的 cos/sin 表。频率 `1/theta^(2i/D)`，`cat([freqs, freqs])` 是 rotate_half 风格（非交错）。
**`rotate_half(x)`**、**`apply_rope(q, k, cos, sin)`**：标准 `q·cos + rotate_half(q)·sin`。cos/sin 先转到 q 的 dtype。

**`Attention`**：`q_proj/k_proj/v_proj/o_proj` 命名与 HF 相同。
- forward 顺序：投影 → reshape 成 `[B,T,H,D]` → QK-norm（每个 head 独立的 RMSNorm，在 RoPE **之前**）→ transpose → RoPE → SDPA。
- GQA：CUDA 上用 `enable_gqa=True`；CPU/MPS 上用 `repeat_interleave` 展开 KV head（部分后端不支持 enable_gqa）。
- 不支持 padding mask 和 KV cache：预训练不需要；需要的场景都走 HF 模型。

**`MLP`**：`down(silu(gate(x)) * up(x))`。
**`Block`**：pre-norm 残差，`input_layernorm` → attn，`post_attention_layernorm` → mlp。
**`Transformer`**：对应 HF 的 `model` 子模块，`embed_tokens` / `layers` / `norm`，RoPE 表注册为非持久 buffer。forward 返回最终 hidden states，不含 lm_head。

**`CausalLM`**：
- 结构 `model` + `lm_head`，`tie_word_embeddings` 时 `lm_head.weight` 指向 `embed_tokens.weight`。
- 初始化：所有 Linear/Embedding N(0, 0.02)；`o_proj`、`down_proj` 用 `0.02/sqrt(2L)`（GPT-2 深度缩放）。
- `forward(ids)` 返回 hidden，`logits(h)`、`forward_logits(ids)` 是便捷方法。训练循环只用 `forward` + 分块损失。
- `num_params(non_embedding)`：绑定权重只数一次。
- `flops_per_token(T)`：`6·(非embedding参数 + V·H) + 12·L·H_heads·D·T`。lm_head 的矩阵乘是真实计算，所以算进去。
- `generate(...)`：无 KV cache 的采样器，每步整段前向，只用于训练中打印样本。
- `hf_state_dict()`：绑定权重时去掉 `lm_head.weight`（safetensors 不允许共享张量，HF 也只存一份）。
- `save_hf(dir, tokenizer)`：写 `config.json`、`model.safetensors`（bf16）、`mathlm_config.json`，并复制 tokenizer。给了 tokenizer 时，bos/eos 取它的 `<|endoftext|>`，并断言 `len(tokenizer) <= vocab_size`；没给时只有完整词表的模型才用 `QWEN_EOS`，否则写 None。
- `from_hf(path_or_repo)`：读 HF 目录或 hub 仓库（支持分片 index），`strict=False` 加载后手动断言"除绑定的 lm_head 外无缺失、无多余"。

**`build_model(cfg)`**：接受 ModelConfig、dict 或 YAML/JSON 路径。

### 2.1.1 `mathlm/model35.py`：混合结构（主学生）

模块名和 HF 的 `Qwen3_5ForCausalLM` 一致，`CausalLM35` 继承 `CausalLM` 的接口（`forward` 返回隐藏状态，`generate`、`save_hf`、`num_params` 都复用），所以 `train/pretrain.py` 不用区分结构。配置里 `arch: qwen3_5` 决定走这个文件，见 `model.py` 的 `model_from_dict`。

- `gated_delta_rule`：线性注意力的分块核，读写每个头的记忆 S。没有参数，但占线性层大部分训练时间。
- `unit_lower_solve`：只用矩阵乘法解块内的三角方程，因为 `solve_triangular` 不支持 bf16。
- `compute_dtype`：autocast 下主干是 fp32（嵌入不是 autocast 操作），所以不能只看输入的 dtype 来决定用不用 bf16。`tests/test_model35_matches_hf.py` 有一项专门检查核确实跑在 bf16 上。
- `precision`：训练用 `fla_fused`。它的核来自 flash-linear-attention，公式相同，前向和反向是手写的 Triton；q、k、v 和 beta 用 autocast 给出的 bf16，衰减累计和核内状态是 fp32。归一化和短卷积也用 `fla` 的融合实现，公式和权重不变。`fla_bf16` 是同一个核加上 torch 的 fp32 归一化和卷积，没有 autocast 时等于 `fla`。在 A100 上测的主模型速度：`bf16` 8,398 tok/s（batch 6），`fp32` 10,257 tok/s（batch 6），`fla` 13,863 tok/s（batch 8），这三个是 2026-11-05 测的；`fla_bf16` 18,031 tok/s（batch 8，开着损失 checkpoint），`fla_fused` 29,122 tok/s（batch 8，关掉损失 checkpoint），这两个是 2026-11-06 用 `profile_step` 测的。`bf16` 最慢，因为 `unit_lower_solve` 是递归的矩阵乘法。`fla` 把 q、k、v 转成 fp32，衰减参数的梯度和 fp32 核对不上（初始权重上 `A_log`、`dt_bias` 的余弦 0.72–0.93，`fla_bf16` 和 `fla_fused` 不低于 0.9987），不要用它训练；原因可能是 TF32 截断带来的偏差，没有单独验证。Mac 上的测试用 `fp32` 和 `bf16` 两条路径，模型文件也不写死 `fla_fused`，它写在训练配置的 `model_overrides` 里。
- `HybridBlock`：每个归一化的输出只转一次 bf16，再交给读它的各个投影，否则 autocast 会为每个投影各转一次。两个归一化的输入不同，所以每层转两次。
- `RMSNormGated`：eps 1e-6 不只是防除零。读出值的 rms 约 1e-3，接近 sqrt(eps)，所以弱的读出不会被放大，重写时不能去掉。

**结构为什么这样定**（测量都在训好的 Qwen3.5-0.8B 上做，模型来不及适应，见 `experiments/arch35/results/`）：
- key 维度从 128 降到 64：省 37.9M，KL 0.04–0.07。降到 32 能再省 18.9M，估计快 8–10%，但 KL 升到 0.14–0.18，18 项任务最大下降 0.04，用户选了 64。同样降 value 维度，复制任务从 0.98 掉到 0.07。key 是地址，value 是内容，长距离回忆靠全注意力，线性记忆不需要很大的地址空间。这一点还要靠重训确认。
- 不加宽：用户决定。宽度从 1024 切到 768 只损失 0.31–0.54，说明 1024 本身有富余。
- 保留全注意力的逐维门和 RoPE：门换成常数后 3 位加法从 0.79 掉到 0.10，关掉 RoPE 掉到 0.54。
- `max_position_embeddings` 131,072：它没有参数，只决定 RoPE 表的大小（64 MiB）、超长时报错和 `generate` 的截断。模型实际练过多长的上下文，由 `seq_len` 决定。

### 2.2 `mathlm/losses.py`：损失

**`chunked_cross_entropy(hidden[N,H], W[V,H], targets[N], chunk_size, ignore_index, checkpointed=False, fused=False)`** → `(loss_sum, n_tokens)`。
按 `chunk_size` 行切 hidden，每块内 `F.linear` 得 logits 再 `cross_entropy(reduction="sum")`。默认反向要留下每块的 log-prob（每个 token 占词表大小 × 4 字节，12,288 token 时约 4.7 GiB），不用重算词表投影。`checkpointed=True` 时整块包在 `checkpoint(use_reentrant=False)` 里，反向时重算 logits，两种方式的梯度完全相同。`fused=True` 且需要梯度时交给 torch 的 `F.linear_cross_entropy`，它在前向里逐块算出 softmax 减 one-hot，接着做两次词表矩阵乘，只留 dL/dh 和 dL/dW，反向时乘上系数就结束，所以不留 log-prob，矩阵乘还是 3 次。bf16 下它返回的和只有 bf16 的精度，够写训练日志；评估不需要梯度，走普通的分块循环，和是 fp32 的。`checkpointed` 和 `fused` 同时设置时用 `checkpointed`。返回和而不是均值，调用方自己除以总 token 数，这样梯度累积下归一化是精确的。`requires_grad` 为 False 时不走 checkpoint。

**`token_divergence(s_logits, t_logits, kind, jsd_beta, temperature, sampled_tokens)`** → 每个位置一个标量：
- `reverse_kl`：`Σ p_s (log p_s − log p_t)`，KL(学生‖教师)，mode-seeking，OPD 默认。
- `forward_kl`：`Σ p_t (log p_t − log p_s)`，经典蒸馏。
- `jsd`：GKD 的广义 JSD，`M = β·p_t + (1−β)·p_s`，`β·KL(t‖M) + (1−β)·KL(s‖M)`。β=0.5 对称。
- `sampled_reverse_kl`：只看采样到的 token x，值是 `log p_s(x) − log p_t(x)`，梯度是 `value.detach() · ∇log p_s(x)`（score function 估计）。实现用 `value + value·lsx − (value·lsx).detach()` 这个技巧让前向值等于 value、反向等于 REINFORCE 梯度。
梯度只流向学生侧；教师 logits 在调用处已 `no_grad`。

**`chunked_divergence(hs, Ws, ht, Wt, kind, chunk_size, ...)`** → 位置之和。
和 CE 一样分块，但始终用 checkpoint，块内分别用学生和教师的 lm_head 算 logits。输入已经是被选出来的位置（只含 completion token），所以不需要 mask。

### 2.3 `mathlm/chat.py`：对话格式

- `format_prompt(problem, instruction)` → `<|im_start|>user\n{problem}\n{instruction}<|im_end|>\n<|im_start|>assistant\n`
- `format_example(problem, solution)` → `(prompt, solution + "<|im_end|>\n")`
- `end_token_ids(tok)` → `[<|im_end|>, <|endoftext|>]` 的 id，生成时作为终止符。

### 2.4 `mathlm/data/problem_sets.py`：题库与判分

- `last_boxed(text)`：括号配平地取最后一个 `\boxed{}` 的内容。
- `gsm8k_answer(sol)`：`####` 后的数，去逗号。
- `load_problems(name, split, limit)`：`gsm8k` / `math`（EleutherAI/hendrycks_math 七个科目）/ `math500`。统一返回 `{problem, solution, answer, source, ...}`。
- `extract_prediction(text)`：优先 `\boxed{}`，其次 "answer is X"，最后取最后一个数字。
- `is_correct(pred, gold)`：`math_verify` 符号比较，失败则数值比较，再失败则字符串相等。

### 2.5 `mathlm/data/decontam.py`：去污染

- `normalize(text)`：小写、去标点、按空白切词。
- `Decontaminator(n=13, eval_sets)`：把评测集题目的所有 13-gram 放进集合（短于 13 词的整句入集）。`is_contaminated(text)` 任一 13-gram 命中即为污染。
- CLI：`--in --out --fields` 逐行过滤 jsonl，打印丢弃数。`prepare_pretrain --decontam` 和 `repack_shards --decontam` 在 worker 里用同一个类。

### 2.6 `mathlm/data/prepare_pretrain.py`：分词与分片

- `SOURCES`：数据集注册表（fineweb_edu / finemath / finemath3 / infiwebmath / openwebmath）。
- `stream_hf(spec)`、`stream_jsonl(path)`：产出文本的生成器。
- `batched(it, size)`：通用分组生成器。
- `_init_worker` / `_tokenize_batch`：每个 worker 进程各加载一次 tokenizer（和可选的 Decontaminator），一批文本返回 `(拼接后的 uint32 数组, 文档数, 丢弃数)`，每篇文档末尾加 EOS。
- `ShardWriter`：先攒够 `val_tokens` 写 `val.bin`，之后每 `shard_tokens` 写一个 `train_*.bin`，`close()` 写 `meta.json`。
- `process_source(name, texts, target, args)`：主线程是流的唯一消费者，每次取 `2·workers` 批用 `map_async` 交给池，同时去取下一组。达到目标 token 数就停止取流，`close()/join()` 池，再显式 `close()` 生成器链。之前用 `Pool.imap` 让池的内部线程去迭代网络流，会把整个语料预取并在提前停止时卡死，已改掉。
- `main()`：`--source name=tokens`、`--jsonl name=path[:tokens]`。结尾用 `os._exit(0)` 退出：中途放弃的 parquet 流会留下一个卡住的 Arrow I/O 线程，Arrow 线程池的静态析构会在解释器退出时永远等它（macOS 上实测卡死 1.5 小时）。所有 shard 和 `meta.json` 在那之前已经写完关闭，跳过析构没有副作用。

### 2.6.1 学生词表：`mathlm/vocab.py`、`data/build_vocab.py`、`data/repack_shards.py`

- `build_vocab`：从 Qwen3.8 分词器裁出学生词表 `tokenizer/qwen38-math96k`（101,702 个 token，模型 `vocab_size` 补到 128 的倍数 101,760）。保留：admitted release 108 亿 token 里频率前 98,304 的 id；SFT / OPD / 评测数据用到的 id 和全部 33 个特殊 token；Qwen3.5-0.8B 在 64 篇数学解答上给过 ≥1e-4 概率的 id（主要是 `" **-"` 这类 markdown 组合）；所有不由 merge 产生的 token（256 个字节在内，保证任何文本可编码）；最后按 merge 关系补齐父 token，保证每个保留的 token 仍能由 BPE 拼出。学生 id 按源 id 的顺序编号，特殊 token 仍在末尾。被裁 token 占语料 0.047%。
- 写出的 `tokenizer_config.json` 把 `tokenizer_class` 设为 `PreTrainedTokenizerFast`：源仓库靠 config.json 加载成 `Qwen3_5Tokenizer`，没有 config.json 时 transformers 会退回 `Qwen2Tokenizer`，它的 `__init__` 用 Qwen2 的正则重建预切分（没有 `\p{M}`，组合附标切法不同）。通用类原样加载 tokenizer.json。`build_vocab` 结尾断言 normalizer / pre_tokenizer / decoder 与源 tokenizer.json 一致。
- `VocabMap`：`new_to_old`（OPD 取教师 logits 的行）、`old_to_new`（被裁为 -1）、`remap(old_ids)`：保留的 token 直接换号，被裁的沿 merge 树拆成保留的父 token（平均 2.5 段），解码后的文本不变。对不含被裁 token 的文本，裁剪后的 tokenizer 和 `remap` 逐 token 相同（6,895 篇抽样全部一致，`tests/test_vocab.py`）。
- `repack_shards`：把已切好的池子（源 id）按种子随机挑整 shard 到 `--tokens`，`--decontam` 解码后丢掉污染文档，`remap` 换成学生 id，一个源 shard 写一个输出 shard（文档不跨 shard）；val 取源的 `val.bin`，按文档边界截到 `--val-tokens`，只换号不去污染。`meta.json` 记录学生 tokenizer 的 sha256、来源、丢弃数和拆分的 token 数。`scripts/build_pretrain_data.sh` 是实际用的命令。
- 不裁剪的对照方案和裁剪方案并存：`tokenizer/qwen38-full` 由同一个 `build_vocab` 建出（`--top-k 248077 --pad-to 256`，不补任务词和教师词），id 与源相同，`VocabMap` 是恒等映射，模型 `vocab_size` 248,320 与教师一致，所以现在的 `opd.py` 直接能用。配套的是 `configs/model/*_fullvocab.yaml`、`configs/{pretrain,midtrain}_100m_fullvocab.yaml` 和 `data/pretrain_fullvocab/`。两套数据是同一批文档（同样的种子、分片和去污染），只有 id 不同，可以直接对比两种方案。

### 2.7 `mathlm/data/loader.py`：混合采样

- `Source(dir, split, seq_len, seed)`：memmap 该源的所有 shard，丢掉短于 `seq_len+1` 的。`start_pass(n)` 给每个 shard 一个随机起点，切成不重叠的窗口（每个 `seq_len+1` 个 token），再打乱全部窗口。同样的 seed、源和遍数在每个进程里得到同样的顺序。`read(n, rank, world)` 取这个进程接下来的 n 个窗口，读完一遍就开始下一遍。
- `MixtureLoader(data_dir, mixture, seq_len, batch_size, split, seed, device, rank, world)`：每个 batch 用多项分布决定各源的条数，拼起来打乱；返回 `(x, y)`，y 是 x 右移一位。所有进程共用决定条数的随机流，再轮流取各源的窗口，所以不会读到同一个窗口。`state_dict()/load_state_dict()` 存这个随机流和各源读到哪里，续训完全一致，换卡数也一样。
- 同样的 token 数下，有放回采样读完一遍只能覆盖 63%，所以用不放回。`mixture` 按各源大小取权重时，各源差不多同时读完。没有文档间 attention mask（nanoGPT 惯例）。
- `preread()`：把用到的分片顺序读一遍，让系统留在内存里。采样器按打乱的顺序读，在网络文件系统上每页一次往返，系统不会提前多读，每个窗口又只读一次，所以不预读就一直是首次读取。NSCC 的 scratch 上每页约 12.5 ms，12 × 1024 时单卡一步 44% 的时间都在读数据。`pretrain.py` 在开始训练前调用（`preread_data`，默认打开），每个进程都读，同一节点上它们共用页缓存。它不改变采样序列。NSCC 的 scratch 留不住这些缓存，主训练开始后 16–30 分钟读数据就开始变慢（2026-11-07），所以 `scripts/nscc_pretrain.pbs` 把数据复制到 `/dev/shm`，设好 `data_dir` 并关掉预读；只有复制失败才用 `preread()`。各源的顺序只取决于目录名和分片排序，换父目录后续训仍然一致。

### 2.8 `mathlm/data/make_prompt_sets.py`、`gen_teacher_solutions.py`

- `make_prompt_sets`：GSM8K + MATH train 的 `{problem, answer}`，3% 分出 `problems_val.jsonl`，其余是 `prompts_train.jsonl`。
- `gen_teacher_solutions`：用教师自己的 chat template（Qwen3 / Qwen3.5+ 关闭 thinking）生成，`_THINK` 正则去掉残留的 think 块，`is_correct` 判分，默认只保留正确样本（拒绝采样）。HF 后端批量采样；vLLM 后端用 `n` 参数。每个教师各生成一份，SFT arm 必须用对应教师的数据。

### 2.9 `mathlm/train/common.py`：公共件

- `load_config(cls, yaml_path, overrides)`：YAML → dataclass，`--set k=v` 按字段类型转换（dict/list 用 JSON），未知键报错。
- `pick_device` / `pick_dtype` / `autocast_ctx`：CUDA 用 bf16 autocast，CPU/MPS 用 fp32。没有 bf16 tensor core 的卡（T4 / V100，compute capability < 8）直接报错，否则会退化成很慢的模拟。
- `configure_optimizer`：AdamW，二维以上参数（矩阵、embedding）衰减，norm gain 不衰减；CUDA 上 fused。
- `lr_at(step, max_steps, lr, warmup, decay_start_frac, min_lr_ratio, decay_type)`：WSD。`decay_start_frac=1.0` 永不衰减（预训练停在 stable 段），`0.0` 从第 0 步开始衰减（midtrain）。衰减形状 `linear` / `1-sqrt` / `cosine`，衰减到 `min_lr_ratio·lr`。
- `save_checkpoint` / `load_checkpoint`：原子写（先 `.tmp` 再 `os.replace`），内容含模型、优化器、step、tokens、两个 config、loader 状态。
- `unwrap(model)`：取 `DistributedDataParallel` 和 `torch.compile` 里面的原模型。
- `RunLogger`：`log.jsonl` + stdout，可选 wandb，启动时把 config 写成 `config.json`。

### 2.10 `mathlm/train/pretrain.py`：预训练与 midtrain

`PretrainConfig` 的关键字段：`init_from`（`scratch` / `resume` / ckpt 路径）、`auto_resume`（`out_dir` 里已有 `ckpt.pt` 就续训，否则按 `init_from` 启动；Colab 断线、PBS 超 walltime 后重跑同一条命令即可，续训结果与不中断逐位相同）、`load_optimizer`（从 ckpt 路径启动时是否带 Adam 状态，midtrain 要带）、`mixture`、`total_tokens`、`decay_start_frac`、`lm_head_autocast`。

开训前对 mixture 里每个源读一遍 `val.bin`：最大 token id 不小于模型的 `vocab_size` 就直接报错，说明数据是用更大的词表切的；数据 `meta.json` 和配置的 tokenizer 都有 sha256 时，不同就报错（同名不同内容的词表会让 id 指向别的 token）；没有 sha256 时退回比较名字并打印警告。不做这个检查，词表不匹配会在嵌入层里变成一个看不懂的越界错误（CUDA 上是 device-side assert）。

一步的解剖：
1. `lr_at` 设学习率。
2. `grad_accum` 次：`loader.next_batch()` → `lm_loss`：autocast 下 `model(x)` 得 hidden，`chunked_cross_entropy` 也在 autocast 里，lm_head 的矩阵乘走 bf16（hidden 出模型时是 fp32，放在 autocast 外会变成 TF32，速度约减半；`lm_head_autocast=false` 保留旧路径用来测速）→ `loss_sum / tokens_per_step` → `backward`。除以整步 token 数而不是微批 token 数，累积后恰好是均值。
3. 裁梯度、`optimizer.step()`、清梯度。单卡用 `set_to_none=True`；多卡时梯度留在 DDP 的 bucket 里，只清零，否则累积期间要多占一份梯度的显存。
4. 定期记录 `train/loss`、`lr`、`grad_norm`、`tok_per_s`、估计 TFLOPS，以及 rank 0 每个 micro-batch 的耗时：`data_ms` 是读数据，`batch_ms` 是不同步的 micro-batch，`last_batch_ms` 是一步里最后一个，多卡时还包括平均梯度和等其他卡。每个 micro-batch 结束时的 `loss.item()` 会等 GPU 算完，所以这些是实际耗时，不需要额外同步。
5. `eval_interval`：`evaluate()` 对 mixture 里每个源单独算 val loss（固定 seed 的 val loader）；`sample()` 用自写 `generate` 打印两条样本，遇到 tokenizer 的 `<|endoftext|>` 停。
6. `save_interval`：存 `ckpt.pt`。结束时 `save_hf` 导出。

多卡用 `torchrun` 启动，`setup_distributed` 从环境变量读 rank，单卡跑法不变。`DistributedDataParallel` 平均梯度，累积时只有一步的最后一次 backward 在同步，其余在 `no_sync` 里。配置写 `tokens_per_step` 时，`grad_accum_for` 按卡数算出累积次数（主学生是 3 × 4096，每步 196,608 token，所以 1、2、4 卡分别累积 16、8、4 次），每步 token 数、学习率日程都不随卡数变，checkpoint 也能换卡数续训。`micro_batch_size` 是每张卡的。B 变大不会减少同步次数，每步始终同步一次。评估和采样只在 rank 0 上跑，用的是没包 DDP 的模型。所有 rank 的 loader 状态相同，所以 rank 0 的 checkpoint 能恢复全部 rank。保存时 `check_replicas` 检查各卡权重一致。

midtrain 就是同一个脚本换配置：`init_from=out/pretrain/ckpt.pt`、`warmup_steps=0`、`decay_start_frac=0.0`、mixture 换成数学为主。主学生的预训练在同一次训练的最后 20% 衰减（`decay_start_frac=0.8`），因为发布数据的 midtrain 清单就是全部数据，已经都进了预训练。2026-11-08 又从预训练结束的 checkpoint 加了一次短 midtrain，只用高质量的 textbook 池（30%）和 finemath（70%），共 2.5 亿 token，学习率 8e-5 按 1-sqrt 降到 8e-6（`configs/midtrain_545m.yaml`），结果见 README 的「midtrain 结果」。这些数据里都没有 `<|im_end|>`，主学生要到 SFT 才第一次见到聊天格式。

### 2.11 `mathlm/train/sft.py`

- `load_model`：按 checkpoint 的 `model_type` 读进自写的实现。Qwen3.5 进 `CausalLM35`，`precision` 默认在 CUDA 上是 `fla_fused`、其他设备上是 fp32；Qwen3 / Qwen2 进 `CausalLM`；别的架构才退回 transformers。主学生的 SFT 因此和预训练用同一个核，它的梯度核对过（`tests/test_fla_kernel.py`）。
- 两种数据格式可以混在一个文件里。`{problem, solution}` 由 `chat.format_example` 在题目后加 `instruction`（默认 boxed 指令）。`{messages}` 由 `chat.format_conversation` 原样拼成 ChatML：系统提示照留，不加指令，每一轮助手回答（含 `<|im_end|>\n`）都算 loss。
- `encode_rows`：每段分别编码再拼接。ChatML 的特殊 token 让分段编码和整段编码完全相同（`tests/test_sft.py` 核对）。截断到 `max_len` 后没有可训练 token 的行丢掉。可选的 `source` 字段把验证 loss 拆成 `val/<source>`。
- 取数据：每步取 `rows_per_step` 行，来自打乱的顺序，每个 epoch 重新打乱，跨 epoch 时不丢行。
- `micro_batches`：一步的行按长度排序后切开。`micro_batch_tokens` > 0 时，每个 micro-batch 最多这么多补齐后的 token；否则每个 `micro_batch_size` 行。整步的 loss 是所有训练 token 的总和除以它们的个数，所以梯度和怎么切无关，排序只去掉补齐。
- 右侧补齐，不用 attention mask：每一层都是因果的，补在一行后面的 token 影响不到这一行，补齐位置也不算 loss。只有退回 transformers 时才传 mask。
- 损失：`chunked_cross_entropy`。有 `F.linear_cross_entropy` 时用融合版本，没有就分块算并在反向重算。cosine 衰减，`warmup_frac` 预热，fp32 主权重 + bf16 autocast。
- 续训：每 `save_interval` 步和结束时，把权重、Adam 状态、数据顺序和随机数状态写进 `out_dir/ckpt.pt`。`auto_resume` 从那里接着训，结果和一次跑完逐位相同（`tests/test_sft.py`）。
- 导出：`out_dir/hf`，bf16。`config.json` 的 `eos_token_id` 是 `<|im_end|>`，`generation_config.json` 是 `[<|im_end|>, <|endoftext|>]`，生成到助手这一轮结束就停。

### 2.12 `mathlm/train/opd.py`

- `completion_mask(comp, end_ids)`：对生成段，第一个终止符（含）之前为 1，之后为 0。用 `cumsum − is_end` 实现，无循环。
- `divergence_pass(student, teacher, seqs, attn, train_mask, cfg, device, dtype, n_norm)`：
  - `position_ids = cumsum(attn) − 1`，左 padding 下位置正确。
  - 按 `micro_batch_size` 切序列；教师 `no_grad` 前向取 hidden，学生前向取 hidden。
  - 选位：`train_mask[:, 1:]` 为 True 的位置，取 `hidden[:, :-1]`（t 时刻的 hidden 预测 t+1 的 token）和 `seqs[:, 1:]`（采样到的 token，给 sampled 估计用）。
  - `chunked_divergence` → `/ n_norm` → `backward`。返回散度总和用于日志。
- 一步的解剖（on-policy 分支）：
  1. 有放回抽 `prompts_per_step` 个题，每题重复 `samples_per_prompt` 次。
  2. 左 padding 编码，`student.generate(do_sample=True)`。
  3. `completion_mask` 得到有效生成段，拼出 `attn` 和 `train_mask`（prompt 段为 0）。
  4. 日志：平均生成长度、以终止符结束的比例、若题有 `answer` 则解码后判分得 `sample_acc`。
  5. `divergence_pass` → 裁梯度 → step。
- off-policy 分支（`on_policy_fraction < 1` 且给了 `offpolicy_jsonl`）：用教师写的解答代替学生采样，右 padding，同一个 `divergence_pass`。这就是 GKD 的 λ。
- 目前仍断言教师与学生词表相同，所以学生换成裁剪词表后 `opd.py` 会直接报错，待改为查映射表：教师的 logits 只取 `VocabMap.new_to_old` 那些行再 log_softmax（等于在学生词表上重新归一化，0.8B 教师在数学文本上平均只有 0.005% 的概率落在外面），教师的输入是学生序列经 `new_to_old` 换回的源 id。Qwen3.5 / 3.6 / 3.8 之间可以互换。这些教师是线性注意力混合结构，`AutoModelForCausalLM` 加载成纯文本的 `Qwen3_5ForCausalLM`；左 padding 加 2D `position_ids` 的打分和不 padding 的单条前向对过，log-prob 差在 1e-4 以内。
- `_save`：bf16 保存 + tokenizer + 终止符配置。

### 2.13 `mathlm/train/export_hf.py`

`ckpt.pt` → `CausalLM` → `save_hf`。给中途的 checkpoint 做评测用。

### 2.14 `mathlm/eval/run_eval.py`

- `build_prompts(task, rows, mode, shots)`：`chat` 模式用 `format_prompt`；`base` 模式拼少样本，GSM8K 用 "Question/Answer ... The answer is X."，MATH 用 "Problem/Solution"。
- `HFGenerator`：左 padding 批量贪心生成，`stop_strings` 截断（base 模式），`truncate_at` 清理。`nll(rows)` 用 `format_example` + `chunked_cross_entropy` 算 completion 的逐 token NLL。
- `VLLMGenerator`：同接口，temperature 0。
- `main`：每个任务写 `results/<tag>/<task>_<mode>.json`（含逐题记录）并向 `results/summary.jsonl` 追加一行 `{tag, task, mode, n, accuracy, stderr, ...}`。stderr 是二项标准误。

## 3. 关键决策与取舍

| 决策 | 原因 | 代价 |
|---|---|---|
| 学生词表 = 教师词表裁剪成 101,702 个 token（id 映射回 Qwen3.5 / 3.6 / 3.8 的 248,077） | 逐 token OPD 仍成立；全词表时 100m 配置 85% 参数在 embedding、lm_head 占 76% 计算量，裁剪后 100m / 200m / 500m 每 token 算力是全词表的 0.52 / 0.59 / 0.75 | OPD 要查映射表；被裁 token（语料的 0.047%）被拆成小段，学生拼出的切法对教师来说少见 |
| OPD / 评测跑在 HF 模型上，SFT 跑在自写模型上 | 生成免费获得 KV cache、generate、vLLM、padding 处理；SFT 只要前向和反向，用自写模型就能和预训练共用梯度核对过的 `fla_fused` 核和融合 CE | 训练和生成是两套模型类，靠 `save_hf` + 对拍测试衔接 |
| 损失分块，主学生的 CE 用 torch 的 `F.linear_cross_entropy`，默认不用 checkpoint | 训练主要在 A100 上。前向算完梯度，反向不留 log-prob，也不重算词表投影，不用手写梯度、Triton 或 Liger 这类外部 kernel。2026-11-06 在 A100 的 5 × 2048 上，显存峰值从 32.69 降到 26.95 GiB，快 2.6%，梯度和 fp32 的余弦不低于 0.99996 | 需要有这个函数的 torch（2.14.1 有），不支持二阶梯度，`torch.compile` 下退回 eager，bf16 下返回的 loss 精度低（训练刚开始时偏高约 0.12，只影响训练日志）。其余配置反向要留每块的 log-prob，12,288 token 时约 4.7 GiB。100M 的配置为 16GB 卡打开 `loss_checkpoint`，代价是每块多一次重算：按 `flops_per_token`，100m 多 19%、200m 多 14%、500m 多 6%（裁剪词表下） |
| 自定义 ChatML 而非 `apply_chat_template` | 边界确定、不随 tokenizer 版本变 | 导出模型的 chat_template 与训练格式不完全相同（都是 ChatML，user/assistant 两轮下一致） |
| 预训练停在 stable 段，midtrain 单独衰减 | 可以从同一个 stable ckpt 分支出多个 midtrain 配方做 ablation | 多一次启动；midtrain 需要带 Adam 状态 |
| 默认 reverse KL、全词表 | GKD 和 OPD 文章的推荐；方差小于采样估计 | 每个位置要算完整 log_softmax，由分块控制内存 |
| 打乱的不重叠窗口，不放回 | 同样的 token 数能读完全部数据（有放回只覆盖 63%）；续训只需存随机流和各源进度，也能换卡数 | 每个窗口只读一次，所以数据要留在内存里；同一遍里窗口边界固定，下一遍才换 |

## 4. 测试

### 4.1 层级

| 层 | 文件 / 命令 | 验证什么 | 耗时 |
|---|---|---|---|
| 单元 | `python -m tests.test_losses` | 分块 CE 与整块相等（值和梯度）；`fused` 与普通分块 CE 的值和梯度一致，且不留 log-prob；散度非负、同分布为零、reverse KL 与 torch 参考一致、JSD 对称、采样估计的值与梯度 | 秒 |
| 单元 | `python -m tests.test_units` | LR 调度、completion_mask、去污染、loader 续训确定性和每个窗口只读一次、config 覆盖、chat 格式 | 秒 |
| 词表 | `python -m tests.test_vocab` | 裁剪 tokenizer 与 `remap` 逐 token 一致、预切分与源相同、被裁 token 拆分后文本不变、`repack_shards` 丢污染文档并换号 | 十几秒（需要缓存的 Qwen3.8 tokenizer 和 GSM8K / MATH-500） |
| 对拍 | `python -m tests.test_model_matches_hf [repo]` | 自写模型加载官方权重后 logits 与 HF 逐位一致；`save_hf` 导出能被 HF 加载且一致 | 首次下载 1.2GB |
| 对拍 | `python -m tests.test_model35_matches_hf [--slow]` | 混合结构的核、logits、梯度和 HF 一致，含真实 Qwen3.5-0.8B 权重；导出能被标准类加载；bf16 核确实在跑且梯度接近 fp32 | 约半分钟，`--slow` 几分钟 |
| 训练循环 | `python -m tests.test_pretrain35` | 混合结构上 loss 下降、续训完全一致；DDP 下两个进程同一批数据的结果和单进程相同（含累积和共享的 token 表）；两个进程不同数据时各卡保持同步，rank 0 评估不会卡住；能换进程数续训 | 约半分钟（需要 `data/smoke`） |
| `fla` 核 | `python -m tests.test_fla_kernel` | `fla_bf16` 和 `fla_fused` 分别和 `fp32` 核比较相同权重和输入上的 loss、各组参数的梯度余弦（主模型和小模型的形状），余弦下限都是 0.99 | 约 2 分钟，需要 CUDA 和该包，否则跳过；换核之后在 GPU 上跑 |
| 融合 CE | `python -m tests.test_fused_ce` | `F.linear_cross_entropy` 在 GPU 上走的路径和 CPU 不同，这里按主训练的尺寸比较它和 fp32 的两个梯度（余弦下限 0.99），普通分块 CE 列在旁边作为舍入误差的参照，并打印两者的显存峰值 | 秒级，需要 CUDA，否则跳过 |
| 冒烟 | `bash scripts/smoke_cpu.sh` | 10M 模型在 CPU 上跑完数据→预训练→midtrain→导出→base 评测→SFT→OPD→chat 评测→NLL→教师生成 | 5-10 分钟 |
| 收敛 | 见 4.3 | 训练循环能把一个固定 batch 的 loss 压到接近 0 | 1 分钟 |
| 阶段验收 | 看 `log.jsonl` / `results/summary.jsonl` | 数值落在健康区间（README "怎么判断训练正常"） | 随阶段 |

### 4.2 每次改代码后

```bash
python -m tests.test_losses && python -m tests.test_units
```
改了 `model.py` 再加 `python -m tests.test_model_matches_hf`，改了 `model35.py` 加 `python -m tests.test_model35_matches_hf`，改了 `train/pretrain.py` 加 `python -m tests.test_pretrain35`。改了任何训练脚本或数据脚本再跑 `bash scripts/smoke_cpu.sh`。

### 4.3 收敛性检查（改了训练循环必做）

固定一个 batch 反复训练，loss 应该在几十步内接近 0：

```bash
python -m mathlm.train.pretrain configs/smoke/pretrain.yaml --set out_dir=out/overfit \
    --set total_tokens=20480 --set lr=3e-3 --set eval_interval=0 --set save_interval=0 \
    --set micro_batch_size=2 --set grad_accum=1 --set seq_len=64
```
（`tests/test_units.py::test_overfit_one_batch` 用随机 token 直接验证了这一点，不需要数据。）

### 4.4 阶段验收

- 预训练：`train/loss` 从约 11.5（ln 101,760）单调下降；`grad_norm` 不持续大于 1；`val/*` 每次评测都下降；`sample:` 输出从乱码变成通顺英文。
- midtrain：`val/finemath` 明显下降，`val/fineweb_edu` 微升正常；base 模式 GSM8K 分数高于预训练模型。
- SFT：`val/loss` 下降后持平；chat 评测中 `ended`（以 `<|im_end|>` 结束）接近 100%；`\boxed{}` 出现率高。
- OPD：`reverse_kl/token` 下降；`sample_acc` 缓慢上升；`comp_len` 不暴涨；评测准确率不低于 SFT 模型。
- 评测本身：先用 `--limit 20` 看 `results/<tag>/*.json` 里的 `pred` 和 `gold` 是否合理，再跑全量。

### 4.5 研究网格前的 sanity

- 同一配置换 `seed` 跑两次 100M 的 SFT 和 OPD，看准确率波动。GSM8K 1319 题的二项标准误约 1.3 个百分点，差异小于两倍标准误的结论不要写。
- 每个 arm 的学生看过的 token 数记进 `results/summary.jsonl` 的 tag 里（例如 `opd_100m_t4b_8Mtok`），画图时按 token 对齐。

### 4.6 自己重写练习的验证方法

- 重写 `Attention.forward`：`test_model_matches_hf` 必须仍然逐位一致。
- 重写 `chunked_cross_entropy`：`test_losses` 的值和梯度断言。
- 重写 `token_divergence`：`test_losses::test_divergences`，加上和 `F.kl_div` 的对照。
- 重写 `divergence_pass`：先用 `teacher = student` 跑一步，散度应为 0 且梯度为 0。

## 5. 已知限制与待办

- 没有文档间 attention mask，没有 SFT packing。
- OPD 采样走 HF `generate`，500M 学生在 NSCC 上应改成 vLLM 采样（`opd.py` 的生成段替换即可，其余不变）。
- `opd.py` 还没接映射表（见 2.12）；冒烟流程（`configs/model/smoke.yaml`、`smoke_cpu.sh`）因此仍用完整词表和 Qwen3.5-0.8B 分词。
- `pretrain.py` 支持单节点多卡（DDP），`sft.py` 和 `opd.py` 仍是单卡。2026-11-06 在 2 张 A100 上跑通了 `torchrun`、NCCL、评估、保存和续训。数据读过之后，key 32、12 × 1024 下 2 卡是 62,472 tok/s，约是单卡估算值的 1.95 倍，同步每步只多约 10 ms，走的是 NVLink。如果有一个 rank 在首次读取数据，另一个 rank 会在同步处等它，日志里表现为 `last_batch_ms` 变大。NUMA 绑定没有作用（`batch_ms` 384.6 和 385.0）。同一天进 `gdev` 的 4 卡作业启动 1 秒就退出（退出码 28，日志为空），1 卡和 2 卡正常，原因不清楚，所以 `scripts/nscc_probe_ddp.pbs` 只用 2 卡。长 walltime 的 4 卡主训练没有这个问题，3 × 4096 下 116,497 tok/s，同步每步只多约 7 ms。
- `fla` 系列的 `precision` 只能在 Linux 加 CUDA 上跑（Triton 没有 macOS 版）。`fla_bf16` 和 `fla_fused` 的速度在 A100 上测过，梯度只在初始权重上比较过。key 64、3 × 4096 的速度和显存、`preread`、不放回采样和 `F.linear_cross_entropy` 都在 2.1B 数据上短跑过（2026-11-06）。全部数据从 2026-11-06 开始在 4 卡上跑，到第 22,500 步一直读 scratch。2026-11-07 从第 22,501 步的 checkpoint 续训并改读 `/dev/shm`，之后一直约 116,000 tok/s，续训后的 val 接得上，续训第一步的显存峰值是 32.35 GiB。2026-11-08 训练正常结束，HF 导出在 Mac 上核对过，结果见 README 的「主训练结果」。
- `prepare_pretrain` 的目标 token 数按批粒度停止，会多出最多一批。
