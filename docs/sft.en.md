# Instruction tuning, preference tuning and evaluation

[中文](sft.md) · English · [Project home](../README.en.md)

Run these steps for a new model. Set `MODEL=m` for M or `MODEL=s` for S. Each stage loads the starting checkpoint specified in its configuration. [Pretraining guide](pretraining.en.md)

| Stage | Input | Training objective |
| --- | --- | --- |
| Pretraining | Random weights | Predict the next token |
| SFT | `pretrain_{size}/best.pt` | Train on general instructions and task-specific dialogues in one run |
| Optional DPO | `sft_{size}/best.pt` | Learn preferences from paired answers |
| Reinforcement learning | SFT or DPO `best.pt`, as configured | Sample answers online and reward verifiable answers that stop |
| Optional domain fine-tuning | Aligned weights | Adapt to a defined use case, for example with LoRA. Trainer pending |

Download the pinned sources once. Run SFT after the corresponding pretraining job finishes.

```bash
MODEL=m
bash scripts/download_data.sh --sft
bash scripts/download_data.sh --dpo
bash scripts/sft.sh "$MODEL" 0,1
```

Wait for SFT to finish. The optional command collects naturally terminated wrong answers from this model. The default build works with public sources alone.

```bash
# bash scripts/dpo.sh collect "$MODEL" cuda
bash scripts/dpo.sh prepare
bash scripts/dpo.sh check "$MODEL" 0,1
bash scripts/dpo.sh "$MODEL" 0,1
```

The two sizes share one preference dataset. MiniMind and COIG-P provide ranked answers. Other pairs use training annotations and deterministic distractors such as a different option, another entity’s attribute, an incorrect operand or a repeated answer. These derived pairs are labeled separately from model errors and upstream rankings.

The ten target loss shares are multi-turn context 20%, arithmetic and factual QA 15% each, logic, instruction following and reading 10% each, concise completion 8%, clarification and structured output 5% each, and everyday conversation 2%. After filtering and deduplication, the trainer weights examples without duplicating them. The weight cap is three times the mean, so actual shares may differ. See `data/processed/dpo_shared/manifest.json` for source counts, exclusions and file hashes. The validation split covers reserved records and upstream preferences. Use independent task tests for capability comparisons.

The DPO validation loss selects a checkpoint. The split is concentrated in structured tasks and may omit entire categories, including arithmetic and logic. For a capability comparison, evaluate the SFT and DPO checkpoints on the same independent questions. Some DPO training questions reuse SFT or pretraining material. Results on these questions cannot establish generalization. A distractor from another reading question is a candidate negative and may still be plausible.

SFT trains on general and multitask batches with one optimizer. Each stage has its own config file, and its script selects the `s` or `m` settings. SFT uses `epochs` to count passes through the multitask examples while interleaving general batches. DPO counts epochs through the preference data. [SFT config](../configs/sft.json) · [DPO config](../configs/dpo.json) · [SFT data sources](sft_sources.en.md)

The DPO policy and frozen reference both start from the SFT weights. Wait for each background stage to finish before starting the next. Pass one GPU ID to use one card.

Console logs use fixed names under `outputs/logs/`, such as `sft_m.log`, `dpo_s.log` and `rl_both.log`. The `both` profile shares one console log and keeps separate checkpoints for each model. Reruns overwrite logs and checkpoints with the same names.

For M, SFT loads `outputs/checkpoints/pretrain_m/best.pt` and updates `outputs/checkpoints/sft_m/best.pt` during validation. S and M use `dpo_shared` for DPO.

Set each stage's dataset, objective and budget before training. Evaluate the finished checkpoint on held-out prompts before handing it to the next stage. Domain fine-tuning serves a defined customization task.

[MiniMind post-training](https://github.com/jingyaogong/minimind) · [TinyBrain online RL](https://github.com/logitcai/tinybrain) · [How to Train Your GPT fine-tuning guides](https://github.com/l0K1ngg/how-to-train-your-gpt-zh/tree/main/fine-tuning)

## Reinforcement learning

```bash
bash scripts/rl.sh prepare
bash scripts/rl.sh check "$MODEL" 0,1
bash scripts/rl.sh "$MODEL" 0,1
```

S and M start from their own SFT `best.pt` and share the training and validation files in `data/processed/rl/`. Run `prepare` once to verify the [downloads](../scripts/download_data.sh). Each `source_ref` identifies the original file and one-based row. ZIP references include a member name and C3 also records the question index. See `manifest.json` for filter counts, file hashes and split sizes.

| Task | Training source and conversion |
| --- | --- |
| Arithmetic and number comparison | [DeepMind Mathematics](https://github.com/google-deepmind/mathematics_dataset) [pre-generated training splits](https://huggingface.co/datasets/deepmind/math_dataset). Convert supported two-operand questions to Chinese and check the original answer by exact calculation. |
| Short word problems | Chinese questions from the original training split of [Calc-ape210k](https://huggingface.co/datasets/MU-NLPC/Calc-ape210k). Require matching operands, one or two operations and a verified integer answer. |
| Logical reasoning | [OCNLI](https://github.com/CLUEbenchmark/OCNLI) labels with at least four agreeing annotators and [CLUE WSC](https://github.com/CLUEbenchmark/CLUE) coreference judgments. |
| Extraction and structured JSON | [People’s Daily NER](https://huggingface.co/datasets/peoples-daily-ner/peoples_daily_ner) and [ULNER](https://github.com/Xu-913/ULNER). Check annotated spans and return one entity or ordered arrays. |
| Reading and multi-turn dialogue comprehension | [C3](https://github.com/nlpdata/c3) passages and dialogues. Preserve the original turns and score the final choice letter. |
| Instruction following | [ChnSentiCorp](https://huggingface.co/datasets/seamew/ChnSentiCorp) sentiment labels. This covers constrained classification only. |

Only upstream training splits supply examples. Hold out about 10% by passage, dialogue, premise, number-masked word problem or operand pair within task. Filter matches against SFT, local evaluation and available DPO data. When pretraining text is present, check for verbatim reuse of complete materials of at least 12 characters. Paraphrases and incorrect upstream labels can remain.

Use this mix for non-commercial research. [C3 terms](https://github.com/nlpdata/c3/blob/master/license.txt) limit usage to non-commercial research and [OCNLI](https://github.com/CLUEbenchmark/OCNLI#license) uses CC BY-NC 2.0. Some sources lack explicit dataset terms. Review each before releasing weights or using them for other purposes.

[Defaults](../configs/rl.json) cover one full epoch with four questions per step and six samples per question. Compare numeric values exactly, check JSON fields, types and array contents, and require exact matches elsewhere. A correct answer that stops earns 1. Other outcomes earn 0. Select `best.pt` by total correct answers that stop on a fixed sample of 32 validation questions per task. The mixed-reward fraction counts questions with both successful and unsuccessful samples.

## Evaluation

Each README update evaluates the validation-selected `best.pt` from the most recent completed run on the same suites.

Dialogue evaluation uses greedy decoding and allows up to 128 new tokens per turn. The Chinese multitask score covers 47 questions with reference answers across two suites. Open-ended outputs are saved for human review. Structured tasks use exact string or JSON-value matching. Each dialogue turn sees the model's own prior answers, and a dialogue passes when every turn is correct and ends naturally. The historical README math scores use the earlier project validation split of Ape210K. The 256 questions used to select `best.pt` and the remaining 127 questions are reported separately. Each question allows up to 48 new tokens and is scored by numeric match. [Held-out suite covering 22 categories](../data/eval/multitask_22_zh.jsonl) · [Additional multitask suite](../data/eval/multitask_zh.jsonl)

To rerun the 66-question Chinese suite on the current reinforcement learning checkpoint, use the command below. The full local report is in `outputs/experiments/rl_m.json`.

```bash
MODEL=m
RESULT_DIR=$(mktemp -d)
python -m src.benchmarks.model \
  --checkpoint "outputs/checkpoints/rl_${MODEL}/best.pt" \
  --suite data/eval/multitask_22_zh.jsonl \
  --device cuda \
  --output "$RESULT_DIR/rl_${MODEL}.json"
```

Use the same suite to compare answers before and after DPO.

```bash
python -m src.benchmarks.model \
  --checkpoint "outputs/checkpoints/sft_${MODEL}/best.pt" \
  --suite data/eval/multitask_22_zh.jsonl \
  --device cuda \
  --output "outputs/experiments/sft_${MODEL}.json"

bash scripts/dpo.sh eval "$MODEL" 0
```

Keep one report per stage and model size. For M, the paths are `outputs/experiments/sft_m.json` and `outputs/experiments/dpo_m.json`. Evaluating again overwrites the corresponding report. Each report records the checkpoint step, exact matches, correct answers that stopped within the limit, and generated text.

### M DPO comparisons across experiments

The checkpoints and data for earlier experiments are listed below.

| Experiment | Dataset under `data/processed/` | Completed epochs | Checkpoint under `outputs/checkpoints/` |
| --- | --- | ---: | --- |
| DPO experiment 1 · Expanded preferences | `dpo_expanded/` | 3 | `dpo_m/best.pt`, step 15,138 |
| DPO experiment 2 · Short answers | `dpo_short/` | 1 | `dpo_m_short/best.pt`, step 3,298 |
| DPO experiment 3 · Multi-turn | `dpo_short_multiturn/` | 1 | `dpo_m_multiturn/best.pt`, step 4,711 |
| DPO experiment 4 · Field updates and identifiers | `dpo_short_field_updates/` | 1 | `dpo_m_field_updates/best.pt`, step 6,115 |

Use the same 66-question, 40-question, 24-question field and multi-turn, and 12-question receipt suites with greedy decoding and a 128-token generation limit. Report strict matches that stop within the limit, overall stop counts, multi-field JSON updates, and locker identifier extraction. When evaluating at 512 tokens, record that limit and the differences in results.

The table below shows the two M SFT baselines. A reply stops when it emits an end marker within the token limit.

| Evaluation | General SFT M | Multitask SFT M |
| --- | ---: | ---: |
| Exact matches on the 66-question suite | 0/27 | 8/27 |
| Replies that stopped on the 66-question suite | 5/66 | 54/66 |
| Exact matches on the 40-question suite | 0/20 | 3/20 |
| Replies that stopped on the 40-question suite | 6/40 | 31/40 |

## Public post-training data

Both sizes use the expanded multitask data in `data/processed/sft_specialty/train.parquet`. An earlier build added 20,780 examples. MiniMind contributes 15,811 arithmetic problems with recomputed answers. TinyBrain contributes 4,958 poetry completion questions and 11 short extractive questions cross-checked against the CMRC2018 training split. Reading questions are deduplicated using the original question. Holdout checks also compare passages and poem titles. The review found off-topic answers in SFT Medium, and the build excludes those open-ended conversations. Each addition records its source and row number and fits within 512 tokens. The adjacent `manifest.json` records the counts and file hashes. [MiniMind data](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5) · [TinyBrain data](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset) · [CMRC2018](https://github.com/ymcui/cmrc2018)

## Multi-turn training and evaluation

The training additions come from an official school directory and annotated retail service dialogues. The school directory supplies real field values for constructed form edits. Whole parking and library data sources are reserved for evaluation. Each dialogue uses a distinct source entity and carries forward the model's own replies. [School directory](https://data.gov.hk/sc-data/dataset/hk-edb-schinfo-school-location-and-information/resource/ac24fc01-d0ed-4cf5-b100-b85cb4aced8f) · [Retail dialogues](https://aclanthology.org/2024.sigdial-1.25/) · [Parking data](https://data.gov.hk/en-data/dataset/hk-td-tis_5-real-time-parking-vacancy-data/resource/c3164192-ff93-4538-9643-e9b7cd4abef6) · [Library data](https://www.hkpl.gov.hk/en/common/others/gov-data/data-dictionaries/Data_Dictionary_for_AOC_EN_v1.0.pdf)

The build adds eligible records to the shared SFT corpus. Independent evaluation dialogues are stored in `data/processed/sft_dialogues/evaluation.jsonl`.

## Browser chat

From the repository root, install the export dependencies and export the available `best.pt` checkpoints. The commands select S or M through `MODEL` and write to `web/models/`. If the models are already exported, start the static server directly.

```bash
python -m pip install -r requirements.txt
bash scripts/export_web.sh "$MODEL" --stage pretrain
bash scripts/export_web.sh "$MODEL" --stage sft
bash scripts/export_web.sh "$MODEL" --stage rl
bash scripts/export_web.sh "$MODEL" --stage distill
```

```bash
cd web
serve .
```

Open the address printed in the terminal. With Agent off, choose a distilled, RL or SFT model for chat or a pretrained base model for text completion. Local mode does not execute tools. Run only the export commands for checkpoints you have yet to export.

Selecting a model loads its ONNX weights and initializes WebAssembly inference automatically. Switching back to a model on the same page reuses its inference session. When browser storage is available, a refreshed page can reuse cached weights and initialize a new session.
