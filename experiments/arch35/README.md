# arch35：Qwen3.5 结构测试包

这个包只跑前向分析和短时间的速度测试，不做长训练，也不会改动 `E:\llm_train` 里已有的文件。测试输入已经打包在 `testdata.json.gz` 里，所以 PC 上不需要数据集和 tokenizer。

## 第 1 步：解压

把 `arch35_5070ti.zip` 放到 `E:\llm_train`，然后打开 PowerShell：

```powershell
cd E:\llm_train
Expand-Archive .\arch35_5070ti.zip -DestinationPath .
cd .\arch35
```

## 第 2 步：建独立环境

先看 Python 版本，需要 3.11 到 3.15：

```powershell
python --version
```

版本不对时，把下面的 `python -m venv .venv` 换成 `py -3.12 -m venv .venv`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

torch 大约要下载 3 GB。

## 第 3 步：确认显卡可用

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

正常输出里应该有 `True` 和 `NVIDIA GeForce RTX 5070 Ti`。

- 如果提示驱动太旧，先更新 NVIDIA 驱动。不想更新时，改装旧版 torch：`.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`
- RTX 50 系至少需要 CUDA 12.8 的 torch 版本。

## 第 4 步：运行

运行前关掉其他占用显卡的程序，否则速度数字不准。

```powershell
.\.venv\Scripts\python.exe run.py all
```

第一次运行会下载 1.75 GB 的 `Qwen/Qwen3.5-0.8B` 权重。如果下载不动，先执行下面这行，再重新运行：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

也可以把权重文件夹拷到 PC 上，用 `--model` 指向它：

```powershell
.\.venv\Scripts\python.exe run.py all --model E:\llm_train\Qwen3.5-0.8B
```

预计 `bench` 需要 20 到 30 分钟，全部 1 到 2 小时。这是估算，没有在 CUDA 上实测过。中断后用同一条命令重新运行，已完成的部分会自动跳过。

## 第 5 步：把结果发回来

运行结束时会打印 `summary`，并在 `arch35` 文件夹里生成 `results.zip`。把它放到 Mac 仓库的 `experiments/arch35/` 下面。

如果某一部分失败，`summary` 里会显示 `FAILED`。把 `results.zip` 照样发回来，报错就在 `results` 里对应的 txt 文件中。其他部分不受影响。

## 各部分的内容

| 名称 | 回答的问题 | 需要权重 |
|---|---|---|
| `check` | 插桩后的模型和原模型输出一致吗？干预生效吗？ | 是 |
| `bench` | 各种块、记忆核、softmax 宽度的真实训练速度和显存 | 否 |
| `memory` | 每个头记多久、记多少、读取时靠内容还是只靠时间衰减 | 是 |
| `probe` | 关掉一个结构后，复制、绑定、改写、算术、括号各掉多少 | 是 |
| `carry` | 位值和进位从第几层开始能被线性读出 | 是 |
| `stream` | 每层对最终输出的直接贡献，前面的层是否被稀释 | 是 |
| `price` | 每省 10M 参数要付多少 KL | 是 |

只想跑其中几项时，把名称写在 `run.py` 后面，例如 `run.py bench`。加 `--redo` 可以强制重跑已完成的部分。

## 怎么读结果

`price` 和 `probe` 都是在已训练好的模型上做切除，模型来不及适应，所以数字只能相互比较，不能当成重新训练后的真实损失。`bench` 用的是 PyTorch 参考核，Windows 上没有 `flash-linear-attention` 的加速核，Linux 上的速度可能不同。

## 不在 PC 上运行的文件

Mac 仓库里还有两个文件，没有放进压缩包：`make_testdata.py` 用来生成 `testdata.json.gz`，`gdn2_kernel.py` 用来验证通道级擦除和写入门的分块算法。
