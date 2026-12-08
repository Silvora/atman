# Instruction tuning, preference tuning and evaluation

[中文](sft.md) · English · [Project home](../README.en.md)

S and M use the same data, training stages and evaluation sets. Each starts from its own pretrained weights. From the repository root, set the model size once and run the commands below in the same shell. Wait for each training stage to finish before starting the next. [Pretraining guide](pretraining.en.md)

```bash
MODEL=s
```

Use `MODEL=m` to train M. Each time you launch a training stage, it loads the configured input model and starts at step zero for that stage. In the table, `{size}` is the lowercase model size. All paths are relative to `outputs/checkpoints/`.

| Stage | Initial weights | Default budget | Output directory |
| --- | --- | --- | --- |
| General supervised fine-tuning (SFT) | `pretrain_{size}/best.pt` | 3 epochs | `sft_{size}/` |
| Multitask SFT | `sft_{size}/best.pt` | One pass over the available multitask windows | `sft_multitask_{size}/` |
| Direct preference optimization (DPO) | `sft_multitask_{size}/best.pt` | 3 epochs | `dpo_{size}/` |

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

The data guide shows how to build `data/raw/sft_multitask_full_zh.parquet`, which contains 1,157,928 examples across 22 task categories. Initialize the model from the general SFT weights specified by `parent_checkpoint`. The default is the selected size’s `best.pt`. To use the last saved weights, select `latest.pt` in the same directory. Multitask training initializes a fresh AdamW optimizer. Training alternates general and task-specific batches. In a task-specific batch the conversation history supplies context, and only the final assistant reply and its end marker contribute to loss. The default global batch is 16 and the peak learning rate is `2e-5`. [Dataset build guide](sft_sources.en.md)

```bash
bash scripts/sft.sh "multitask-$MODEL" 0,1
```

With `target_passes=1`, the total number of updates is twice the number of multitask windows divided by 16 and rounded up to a whole batch (2 × ceil(windows / 16)). The final batch is filled from the next shuffle if needed. Both sizes share a disk cache keyed by the corpus, tokenizer and window length.

This stage validates and saves at 25%, 50%, 75% and 100%, and selects `best.pt` by **general SFT validation loss**. Use the generation evaluation below to measure how well the model follows task instructions. [S config](../configs/sft_multitask_s.json) · [M config](../configs/sft_multitask_m.json)

## 3. DPO

The policy and frozen reference model both start from the multitask SFT `best.pt` for the selected size. Each preference pair compares two answers to the same history. Training scores only the final reply and its end marker. The global batch size is 16, the learning rate is `1e-6`, and `beta` is 0.1. [S config](../configs/dpo_s.json) · [M config](../configs/dpo_m.json)

Finish multitask SFT for M before building the preference dataset for the first time. The builder downloads pinned releases of MiniMind, COIG-P, and the Chinese HH-RLHF helpful training split. It also collects verifiable errors from multitask M on annotated TableQA and RiSAWOZ examples. Each answer branch must fit within 512 tokens with its conversation history. The builder separates training and validation by conversation history or annotated source group. [Pinned sources and checksums](../src/alignment/dpo_public.py) · [Error collection script](../src/alignment/dpo_model_errors.py)

```bash
bash scripts/dpo.sh prepare
```

S and M share `data/processed/dpo_expanded/`. The current dataset has **322,920 training pairs** and **6,123 validation pairs**. If the dataset already exists, start with the check below. The `check` command loads the data and runs a single forward pass. Use `m` or `s` to start training in the background. The current configuration takes 20,183 updates per epoch and 60,549 over three epochs. The trainer validates and saves at 25%, 50%, 75% and 100% of the run.

```bash
bash scripts/dpo.sh check "$MODEL" cpu
bash scripts/dpo.sh "$MODEL" 0,1
```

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

The table compares the current multitask M checkpoint with its general SFT parent under the same decoding settings. A reply stops when it emits an end marker within the token limit.

| Evaluation | General SFT M | Multitask SFT M |
| --- | ---: | ---: |
| Exact matches on the 66-question suite | 0/27 | 8/27 |
| Replies that stopped on the 66-question suite | 5/66 | 54/66 |
| Exact matches on the 40-question suite | 0/20 | 3/20 |
| Replies that stopped on the 40-question suite | 6/40 | 31/40 |

## Browser chat

From the repository root, install the export dependencies and export the available `best.pt` checkpoints. The commands select S or M through `MODEL` and write to `web/models/`. If the models are already exported, start the static server directly.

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

Open the address printed in the terminal. The menu shows exported checkpoints in three groups. Multitask SFT and General SFT support chat. Pretrained base models continue text prompts.

Click the load button or send the first prompt to read the selected ONNX weights and initialize WebAssembly inference on the browser's CPU. The page shows the read and initialization times separately. A new conversation reuses the loaded session while the same model and page remain open.
