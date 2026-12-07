# 指令微调、偏好优化与评测

中文 · [English](sft.en.md) · [项目首页](../README.md)

S 和 M 共用训练数据、步骤与评测题，各自从自己的基座权重开始。先在仓库根目录选择规格，在同一个终端依次执行下文命令，每个训练阶段完成后再启动下一阶段。[预训练指南](pretraining.md)

```bash
MODEL=s
```

训练 M 时设为 `MODEL=m`。每次启动一个训练阶段，都会读取配置指定的起始模型，从本阶段的第 0 步开始。下表中的 `{size}` 表示所选规格的小写字母，路径均相对于 `outputs/checkpoints/`。

| 阶段 | 初始权重 | 默认训练量 | 输出目录 |
| --- | --- | --- | --- |
| 通用监督微调（SFT） | `pretrain_{size}/best.pt` | 2 轮 | `sft_{size}/` |
| 多任务专项 SFT | `sft_{size}/best.pt` | 16,226 次更新 | `sft_multitask_{size}/` |
| 直接偏好优化（DPO） | `sft_multitask_{size}/best.pt` | 2 轮 | `dpo_{size}/` |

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

按数据指南构建一次 `data/raw/sft_multitask_zh.parquet`，然后用 `parent_checkpoint` 指定的通用 SFT 权重初始化专项模型。默认读取本规格的 `best.pt`，也可改为同目录的 `latest.pt`。专项训练重新初始化 AdamW。专项训练交替使用通用对话和专项批次。专项批次保留对话历史，训练目标为最后一个助手回复和结束符。默认全局批量为 16，峰值学习率为 `2e-5`。[数据下载与构建](sft_sources.md)

```bash
bash scripts/sft.sh "multitask-$MODEL" 0,1
```

专项训练按 25%、50%、75%、100% 验证并保存。训练器按**通用 SFT 验证损失**选择 `best.pt`。要看模型是否按任务要求回答，请使用后面的生成评测。[S 配置](../configs/sft_multitask_s.json) · [M 配置](../configs/sft_multitask_m.json)

## 3. DPO

偏好数据包含同一段对话历史下的优选回答（`chosen`）与劣选回答（`rejected`）。策略模型和冻结的参考模型都从专项 SFT 的 `best.pt` 初始化。训练仅对最后一个回答及结束符计分，每次更新使用 16 对回答，学习率为 `1e-6`，`beta` 为 0.1。[S 配置](../configs/dpo_s.json) · [M 配置](../configs/dpo_m.json)

```bash
bash scripts/dpo.sh prepare
bash scripts/dpo.sh check "$MODEL" 0,1
bash scripts/dpo.sh "$MODEL" 0,1
```

`prepare` 下载并校验 MiniMind 偏好数据，在 `data/processed/dpo/` 生成两档模型共用的训练集和验证集。准备过程排除重复提示、命中评测集的提示、超长样本和部分算术错误。第二条命令在前台执行一次前向检查。第三条在后台启动训练，进度达到 25%、50%、75%、100% 时验证并保存。[上游偏好数据](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/312afb4f76391145c6902f765bb51691c09a12f5/dpo.jsonl)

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

下表列出一次 M 规格实测。两份检查点使用同一套 66 题和上述解码设置。`主动结束` 表示在生成上限内输出结束标记。

| M 检查点 | 客观题严格答对 | 主动结束 |
| --- | ---: | ---: |
| 专项 SFT，最佳检查点 | 0/27 | 55/66 |
| 两轮 DPO，最佳检查点 | 0/27 | 49/66 |

## 浏览器对话

安装导出依赖，导出希望比较的 SFT 检查点，再启动静态服务。下面两种导出分别读取所选规格的通用和专项 `best.pt`。

```bash
python -m pip install -r requirements-web.txt
bash scripts/export_web.sh "$MODEL" --stage sft
bash scripts/export_web.sh "$MODEL" --stage targeted_sft
cd web
serve .
```

打开终端显示的网址，在模型菜单中选择已导出的规格和阶段即可对话。DPO 的逐题回答可在上一节生成的评测报告中查看。
