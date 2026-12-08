# 从语料训练基座模型

中文 · [English](pretraining.en.md) · [项目首页](../README.md)

Atman 用因果语言建模训练 S 和 M。模型读取一段文本，逐位置预测下一个 token。两种规格共用分词器和编码语料，从各自的随机初始权重开始训练。下文命令均在仓库根目录执行。

## 安装环境

项目在 Python 3.12 上验证。已有 `atman` 环境时可跳过第一行。GPU 训练需要与设备匹配的 CUDA 版 PyTorch。

```bash
conda create -n atman python=3.12 -y
conda activate atman
python -m pip install -r requirements.txt
```

要在下载语料前验证模型，可以在 CPU 上运行 `python -m unittest discover -s tests -p 'test_model.py'`。

## 1. 下载语料

在已安装项目依赖的 Python 环境中运行以下命令。下载脚本需要 Bash、curl 和 SHA-256 校验工具。

```bash
bash scripts/download_data.sh
```

脚本下载 TinyBrain 固定版本的预训练和配套数据，逐个校验大小与 SHA-256。预训练读取 `data/raw/pretrain_mini.parquet` 的 `text` 列，文件约 10.3 GB。下载中断后重跑同一命令可复用已校验文件并继续下载。[下载清单与来源](../scripts/download_data.sh)

完整处理这份语料时，清洗后的 SQLite 数据库约占 22.3 GB，三个编码文件合计约 11.5 GB。这三部分合计约 44 GB，另需为日志、检查点及写入时的临时文件预留空间。

## 2. 训练分词器并编码

```bash
bash scripts/train_tokenizer.sh
```

这是后台命令。跟随它打印的 `tail -f` 命令查看进度，等日志出现“分词完成”再启动预训练。清洗、划分和词表参数均来自同一份配置。[分词配置](../configs/tokenizer.json)

1. 统一换行、去首尾空白、过滤空文档和超长文档，剔除含保留标记的正文，对规范化后完全相同的文档去重。
2. 按文档 SHA-256 稳定划分训练、验证和测试集，目标比例为 98%、1%、1%。
3. 用训练集开头最多 100 MB 的 UTF-8 文本训练 byte-level BPE，生成包含特殊标记的 8,192 项词表。
4. 在每篇文档首尾加入 BOS 和 EOS，按集合拼接成连续 token 流，写入小端 uint16 文件。

| 产物 | 内容 |
| --- | --- |
| `data/processed/pretrain/` | 清洗后的文档数据库和处理报告 |
| `outputs/tokenizer/tokenizer.json` | 编码和推理共用的分词器 |
| `data/tokenized/pretrain/` | `train.bin`、`validation.bin`、`test.bin` 及记录数量与指纹的 `manifest.json` |

S 和 M 预训练直接读取已有词表和编码。再次运行分词命令会按配置从头清洗、训练词表和编码。构建期间仍可使用旧产物。成功后旧的三个目录会改名为带相同 `.previous-时间戳` 后缀的同级目录，新产物发布到配置中的路径。重建时请预留容纳新一份处理结果和编码的空间。

## 3. 选择模型并训练

| 模型 | 层数 | 隐藏维度 | 前馈维度 | 注意力头 | 参数量 | 训练窗口 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 8 | 512 | 1,408 | 8 | 29,893,120 | 512 token |
| M | 12 | 768 | 2,048 | 12 | 91,245,312 | 512 token |

两个模型都使用多头因果自注意力、RoPE、RMSNorm 和 SwiGLU。输入词嵌入与输出投影共享权重，表中只计一次。[模型实现](../src/model.py) · [S 配置](../configs/pretrain_s.json) · [M 配置](../configs/pretrain_m.json)

选择模型规格后，用同一个脚本启动训练。下面以 S 为例，训练 M 时把 `MODEL=s` 换成 `MODEL=m`。脚本使用当前环境的 CUDA 版 PyTorch，多卡通过单机 DDP 训练同一个模型。

```bash
MODEL=s
bash scripts/pretrain.sh "$MODEL" 0,1
```

只用一张卡时把 `0,1` 换为卡号，如 `0`。若要在同一组 GPU 上先训练 S，再训练 M，运行 `bash scripts/pretrain.sh both 0,1`。

每次运行都从第 0 步、随机初始化的权重开始，轮数由所选模型配置中的 `epochs` 决定。默认是 2。设为 3 后，本次运行会完整训练三轮。每次参数更新最多使用 16 个窗口（`batch_size=8` × `gradient_accumulation=2`），即 8,192 个目标 token。训练器先选全局窗口，再分给各卡。AdamW 学习率经 1% 预热升至 `3e-4`，随后余弦衰减至 `3e-5`。[训练循环](../src/pretraining/training.py)

脚本返回后台 PID 和查看日志的命令。详细指标写入 `outputs/logs/pretrain_s/` 或 `outputs/logs/pretrain_m/` 的 JSONL。两轮计划在起点和总进度 10%、25%、50%、75%、100% 写入 `latest.pt`，每 10,000 步另做一次验证。

| 检查点 | 用途 |
| --- | --- |
| `outputs/checkpoints/pretrain_{s,m}/latest.pt` | 本次训练最近一次保存的模型和步数 |
| 同目录的 `best.pt` | 保存点中验证损失最低的模型权重，供续写和通用 SFT 加载 |

要停止训练，运行 `kill PID`，将 PID 换成脚本打印的数字。下次启动同一规格时，训练器会将已有的非空检查点目录就地改名为 `<原目录名>.previous-<时间戳>`，并在配置指定的目录写入本次结果。两次训练可共用已编码的数据。

## 4. 检查续写和验证结果

```bash
bash scripts/generate.sh "$MODEL" --prompt "春天到了，" --max-new-tokens 64
```

省略 `--prompt` 会进入交互续写。每次输入作为独立的文本开头，生成到 EOS 或达到 token 上限即停止。需要训练对话角色和指令回答时，接下来进行指令微调。[SFT 指南](sft.md)

下表是两轮结束时日志记录的一次结果。本次编码的语料含 5,622,394,206 个训练 token，两种规格均更新了 1,372,656 步。每次验证从验证集等间距取 40 个窗口（20,480 个目标 token），用交叉熵及其指数 PPL 衡量文本预测。

| 模型 | 验证损失 | 验证 PPL |
| --- | ---: | ---: |
| S | 2.7975 | 16.40 |
| M | 2.5396 | 12.67 |
