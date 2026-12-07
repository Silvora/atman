# Instruction tuning, preference tuning and evaluation

[中文](sft.md) · English · [Project home](../README.en.md)

S and M use the same data, training stages and evaluation sets. Each starts from its own pretrained weights. From the repository root, set the model size once and run the commands below in the same shell. Wait for each training stage to finish before starting the next. [Pretraining guide](pretraining.en.md)

```bash
MODEL=s
```

Use `MODEL=m` to train M. Each time you launch a training stage, it loads the configured input model and starts at step zero for that stage. In the table, `{size}` is the lowercase model size. All paths are relative to `outputs/checkpoints/`.

| Stage | Initial weights | Default budget | Output directory |
| --- | --- | --- | --- |
| General supervised fine-tuning (SFT) | `pretrain_{size}/best.pt` | 2 epochs | `sft_{size}/` |
| Multitask SFT | `sft_{size}/best.pt` | 16,226 updates | `sft_multitask_{size}/` |
| Direct preference optimization (DPO) | `sft_multitask_{size}/best.pt` | 2 epochs | `dpo_{size}/` |

## 1. General SFT

```bash
bash scripts/sft.sh prepare
bash scripts/sft.sh "$MODEL" 0,1
```

`prepare` encodes TinyBrain's `data/raw/sft_small.parquet` in the foreground. Both sizes share the cache and pretrained tokenizer. A hash of each complete conversation assigns it to training or to a validation split of about 2%. The encoder skips conversations with tool calls. Each window holds up to 512 tokens. Loss covers the current assistant reply and its end marker. Conversation, window and supervised token counts are recorded in `data/processed/sft/manifest.json`.

```text
<|bos|><|user|>你好<|end|><|assistant|>你好，有什么可以帮你？<|end|>
```

`0,1` selects two GPUs. Use `0` for a single GPU. A two-GPU run uses eight examples per GPU for a global batch of 16. The learning rate reaches `5e-5` after a 3% warmup. The trainer validates and saves at 10%, 25%, 50%, 75% and 100% of the run. [S config](../configs/sft_s.json) · [M config](../configs/sft_m.json)

## 2. Multitask SFT

Build `data/raw/sft_multitask_zh.parquet` once, then initialize the model from the general SFT weights specified by `parent_checkpoint`. The default is the selected size’s `best.pt`. To use the last saved weights, select `latest.pt` in the same directory. Multitask training initializes a fresh AdamW optimizer. Training alternates general and task-specific batches. In a task-specific batch the conversation history supplies context, and only the final assistant reply and its end marker contribute to loss. The default global batch is 16 and the peak learning rate is `2e-5`. [Dataset build guide](sft_sources.en.md)

```bash
bash scripts/sft.sh "multitask-$MODEL" 0,1
```

This stage validates and saves at 25%, 50%, 75% and 100%, and selects `best.pt` by **general SFT validation loss**. Use the generation evaluation below to measure how well the model follows task instructions. [S config](../configs/sft_multitask_s.json) · [M config](../configs/sft_multitask_m.json)

## 3. DPO

Each preference pair contains a `chosen` and a `rejected` answer for the same conversation history. Both the policy and the frozen reference model start from the multitask SFT `best.pt`. Training scores only the final reply and its end marker. Each update uses 16 pairs with a learning rate of `1e-6` and `beta` of 0.1. [S config](../configs/dpo_s.json) · [M config](../configs/dpo_m.json)

```bash
bash scripts/dpo.sh prepare
bash scripts/dpo.sh check "$MODEL" 0,1
bash scripts/dpo.sh "$MODEL" 0,1
```

`prepare` downloads and verifies MiniMind preference pairs and writes shared training and validation splits under `data/processed/dpo/`. Preparation filters duplicate prompts, matches to the evaluation prompts, overlength examples and some incorrect arithmetic. The second command runs a forward check in the foreground. The third starts training in the background, with validation and checkpoints at 25%, 50%, 75% and 100%. [Upstream preference data](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/312afb4f76391145c6902f765bb51691c09a12f5/dpo.jsonl)

## Repeat a run

Background commands print a PID and a command for following the log. To stop training, run `kill PID` with the printed PID. Starting the same stage again renames its existing nonempty checkpoint directory to `<original-name>.previous-<timestamp>` alongside the new run. Training starts from the input model listed in the table and writes results to the configured output directory.

## Evaluation

Compare the models before and after DPO on the same 66 Chinese prompts. Evaluation uses greedy decoding and defaults to 128 new tokens per answer. Twenty-seven questions have automatically scored answers, and 39 open-ended questions have rubrics for human review. [Held-out suite covering 22 categories](../data/eval/multitask_22_zh.jsonl)

```bash
python -m src.alignment.multitask_eval \
  --checkpoint "outputs/checkpoints/sft_multitask_${MODEL}/best.pt" \
  --suite data/eval/multitask_22_zh.jsonl \
  --device cuda \
  --output "outputs/experiments/dpo_${MODEL}/before_dpo.json"

bash scripts/dpo.sh eval "$MODEL" 0
```

The second command writes `after_dpo.json` in the same directory. Both reports include exact-match counts, the number of answers that ended on a stop token, and the generated text for each question. Omit `--suite` from the Python command to use the default 40-question set. [40-question suite](../data/eval/multitask_zh.jsonl)

These results come from one run of M. Both checkpoints were evaluated on the same 66 prompts with the decoding settings above. An answer counts as stopped when the model generates an end marker within the token budget.

| M checkpoint | Objective questions answered exactly | Answers stopped |
| --- | ---: | ---: |
| Best multitask SFT checkpoint | 0/27 | 55/66 |
| Best checkpoint from two epochs of DPO | 0/27 | 49/66 |

## Browser chat

Install the export dependencies, export the SFT checkpoints you want to compare, and start a static server. These exports read the best general and multitask SFT checkpoints for the selected size.

```bash
python -m pip install -r requirements-web.txt
bash scripts/export_web.sh "$MODEL" --stage sft
bash scripts/export_web.sh "$MODEL" --stage targeted_sft
cd web
serve .
```

Open the address printed in the terminal, then select an exported model size and stage to chat. The evaluation reports above contain the answers generated by the DPO checkpoint.
