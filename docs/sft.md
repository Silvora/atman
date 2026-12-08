# 指令微调、偏好优化与评测

中文 · [English](sft.en.md) · [项目首页](../README.md)

S 和 M 共用训练数据、步骤与评测题，各自从自己的基座权重开始。先在仓库根目录选择规格，在同一个终端依次执行下文命令，每个训练阶段完成后再启动下一阶段。[预训练指南](pretraining.md)

```bash
MODEL=s
```

训练 M 时设为 `MODEL=m`。每次启动一个训练阶段，都会读取配置指定的起始模型，从本阶段的第 0 步开始。下表中的 `{size}` 表示所选规格的小写字母，路径均相对于 `outputs/checkpoints/`。

| 阶段 | 初始权重 | 默认训练量 | 输出目录 |
| --- | --- | --- | --- |
| 通用监督微调（SFT） | `pretrain_{size}/best.pt` | 3 轮 | `sft_{size}/` |
| 多任务专项 SFT | `sft_{size}/best.pt` | 按实际专项窗口训练 1 遍 | `sft_multitask_{size}/` |
| 直接偏好优化（DPO） | `sft_multitask_{size}/best.pt` | 3 轮 | `dpo_{size}/` |

## 1. 通用 SFT

```bash
bash scripts/sft.sh prepare
bash scripts/sft.sh "$MODEL" 0,1
```

`prepare` 在前台编码 TinyBrain 的 `data/raw/sft_small.parquet`。两档共用编码缓存和预训练词表。每个完整对话按内容哈希分到训练集或约占 2% 的验证集，工具对话会被跳过。每个训练窗口最多 512 token，损失覆盖当前助手回复及结束符。对话数、窗口数和监督 token 数记录在 `data/processed/sft/manifest.json`。

```text
<|bos|><|user|>你好<|end|><|assistant|>你好，有什么可以帮你？<|end|>
```

`0,1` 指定双卡，单卡可填 `0`。双卡训练时每卡每批 8 条，全局批量为 16。学习率经过 3% 的预热达到 `5e-5`。训练在进度 10%、25%、50%、75%、100% 时验证并保存。[S 配置](../configs/sft_s.json) · [M 配置](../configs/sft_m.json)

## 2. 多任务专项 SFT

数据指南说明如何构建 `data/raw/sft_multitask_full_zh.parquet`。当前语料覆盖 22 类任务，包含 1,157,928 条样本。训练时用 `parent_checkpoint` 指定的通用 SFT 权重初始化专项模型。默认读取本规格的 `best.pt`，也可改为同目录的 `latest.pt`。专项训练重新初始化 AdamW。专项训练交替使用通用对话和专项批次。专项批次保留对话历史，训练目标为最后一个助手回复和结束符。默认全局批量为 16，峰值学习率为 `2e-5`。[数据下载与构建](sft_sources.md)

```bash
bash scripts/sft.sh "multitask-$MODEL" 0,1
```

默认 `target_passes=1`。每 2 次更新用 1 批专项样本，全局批量为 16，总步数为专项窗口数除以 16、向上取整后乘以 2。最后一批如有空位，会用新一遍开头的样本补齐。两档模型共用按 Parquet、词表和窗口长度生成的磁盘缓存。

专项训练按 25%、50%、75%、100% 验证并保存。训练器按**通用 SFT 验证损失**选择 `best.pt`。要看模型是否按任务要求回答，请使用后面的生成评测。[S 配置](../configs/sft_multitask_s.json) · [M 配置](../configs/sft_multitask_m.json)

## 3. DPO

策略模型和冻结参考模型都从对应规格的专项 SFT `best.pt` 初始化。每对数据在同一段对话历史下比较优选和劣选回答，训练只对最后一条回答及结束符计分。全局批量为 16，学习率为 `1e-6`，`beta` 为 0.1。[S 配置](../configs/dpo_s.json) · [M 配置](../configs/dpo_m.json)

首次构建前，先完成 M 的专项 SFT。构建脚本下载固定版本的 MiniMind、COIG-P、HH-RLHF 中文 helpful 训练集，并用专项 M 从 TableQA 和 RiSAWOZ 标注材料中收集可核验的错答。两个回答分支各自连同历史都须能放入 512 token，训练和验证按对话历史或已标注的原材料分组隔离。[来源与校验值](../src/alignment/dpo_public.py) · [错答生成脚本](../src/alignment/dpo_model_errors.py)

```bash
bash scripts/dpo.sh prepare
```

S 和 M 共用 `data/processed/dpo_expanded/`。当前数据包含 **322,920 个训练对**、**6,123 个验证对**。已有数据时可以从下面的检查开始。`check` 读取数据并跑一批前向，`m` 或 `s` 启动后台训练。按当前配置，每轮 20,183 步，三轮共 60,549 步，训练器在 25%、50%、75%、100% 验证并保存。

```bash
bash scripts/dpo.sh check "$MODEL" cpu
bash scripts/dpo.sh "$MODEL" 0,1
```

## 重复运行

后台命令会打印 PID 和查看日志的命令。运行 `kill PID` 可停止训练，将 PID 换成脚本打印的数字。再次启动同一阶段时，训练器会将已有的非空检查点目录就地改名为 `<原目录名>.previous-<时间戳>`。新训练从表中列出的起始模型开始，并在配置指定的目录保存结果。

## 评测

用同一份 66 题中文题集比较 DPO 前后的回答。脚本按贪心策略生成，每题默认最多 128 个新 token。27 道客观题自动评分，另有 39 道开放题附人工判据。[22 类留出题](../data/eval/multitask_22_zh.jsonl)

```bash
python -m src.alignment.multitask_eval \
  --checkpoint "outputs/checkpoints/sft_multitask_${MODEL}/best.pt" \
  --suite data/eval/multitask_22_zh.jsonl \
  --device cuda \
  --output "outputs/experiments/dpo_${MODEL}/before_dpo.json"

bash scripts/dpo.sh eval "$MODEL" 0
```

第二条命令将结果写入同目录的 `after_dpo.json`。两份报告均包含严格答对数、主动结束数和逐题回答。省略 Python 评测命令的 `--suite` 参数时，默认使用 40 道题的简测集。[40 题简测](../data/eval/multitask_zh.jsonl)

当前多任务专项 M 与它的通用 SFT 起点在同一解码设置下实测如下。主动结束指在上限内生成结束标记。

| 评测 | 通用 SFT M | 多任务专项 SFT M |
| --- | ---: | ---: |
| 66 题中客观题严格答对 | 0/27 | 8/27 |
| 66 题中主动结束 | 5/66 | 54/66 |
| 40 题中客观题严格答对 | 0/20 | 3/20 |
| 40 题中主动结束 | 6/40 | 31/40 |

## 浏览器对话

从源码包开始时，先在仓库根目录安装导出依赖，再导出已有的 `best.pt`。以下命令按 `MODEL` 选择 S 或 M，导出文件写入 `web/models/`。已导出的模型可以直接打开网页使用。

```bash
python -m pip install -r requirements-web.txt
bash scripts/export_web.sh "$MODEL" --stage pretrain
bash scripts/export_web.sh "$MODEL" --stage sft
bash scripts/export_web.sh "$MODEL" --stage targeted_sft
```

```bash
cd web
serve .
```

打开终端显示的网址。模型菜单分为「专项 SFT」「通用 SFT」「预训练基座」三组，只显示已经导出的模型。前两组用于对话，基座用于文本续写。

点击「加载模型」或首次发送问题时，浏览器读取所选 ONNX 权重，并通过 WebAssembly 在本机 CPU 上初始化推理。页面分别显示读取和初始化用时。同一页面选中同一个模型时，新对话会复用已加载的会话。
