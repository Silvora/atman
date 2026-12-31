# Pretrain a base model

[中文](pretraining.md) · English · [Project home](../README.en.md)

Atman trains S and M from random weights by predicting the next token at each position. Both sizes use the same tokenizer and encoded corpus. Run the commands below from the repository root.

## Set up the environment

The project has been tested with Python 3.12. Skip the first line if you already have the `atman` environment. GPU training requires a CUDA build of PyTorch compatible with your hardware.

```bash
conda create -n atman python=3.12 -y
conda activate atman
python -m pip install -r requirements.txt
```

To check the model implementation on CPU before downloading the corpus, run `python -m unittest discover -s tests -p 'test_model.py'`.

## 1. Download the corpus

The download script requires Bash, curl and a SHA-256 utility.

```bash
bash scripts/download_data.sh
```

The [download script](../scripts/download_data.sh) verifies file sizes and SHA-256 digests, then checks the supplements against TinyBrain and the evaluation prompts. The initial download is about 14.9 GB. Allow extra space for the audit index, the cleaned SQLite database, encoded tokens and checkpoints. Rerun the command to resume downloads and reuse an unchanged audit.

| Input | Use |
| --- | --- |
| [TinyBrain mini](https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset/files) | Main corpus. Keep the first normalized copy and exclude evaluation matches. |
| [CMID](https://huggingface.co/datasets/Mxode/CMID-Chinese_Math_Instruct_Dataset) | Chinese math questions and solutions. Exclude missing diagrams, malformed formulas and detected arithmetic errors. |
| [LogiQA](https://github.com/lgw863/LogiQA-dataset) | Chinese training split only. The test and validation sets are used for exclusion. |
| [Chinese Cosmopedia](https://www.modelscope.cn/datasets/opencsg/Chinese-Cosmopedia/files) | Shards 00000–00002. Select textbook-style synthetic texts with scores of at least 0.84. Science labels are keyword estimates. |

The audit writes `supplement.parquet` and `report.json` in `data/processed/pretrain_zh/`. It checks normalized text, questions, numeric variants of long questions and reused sentences. It excludes matches to project prompts, TinyBrain held-out data, LogiQA validation/test and APE210K validation. Prompts with at least 16 normalized characters are also matched inside documents. Heuristics can miss paraphrases and factual errors. Only simple standalone arithmetic equalities are recalculated. Source licenses vary. Review the upstream terms before redistribution.

## 2. Train the tokenizer and encode the corpus

```bash
bash scripts/train_tokenizer.sh
```

The script runs in the background and prints a `tail -f` command. Wait until the log shows `分词完成` (tokenization complete) before starting pretraining. The tokenizer configuration controls these four steps. [Tokenizer configuration](../configs/tokenizer.json)

1. Interleave both sources in proportion to their remaining rows. Normalize line endings and trim leading and trailing whitespace. Filter empty documents, overlong documents and text containing reserved markers. Remove exact duplicates after normalization.
2. Split documents by SHA-256, targeting 98% for training, 1% for validation and 1% for testing.
3. Train a byte-level BPE tokenizer on up to 100 MB of UTF-8 training text sampled in document SHA-256 order. The vocabulary includes 8,192 entries counting the special tokens.
4. Add BOS and EOS to each document, concatenate documents within each split, and write little-endian uint16 token IDs.

| Output | Contents |
| --- | --- |
| `data/processed/pretrain/` | Cleaned document database and processing report |
| `outputs/tokenizer/tokenizer.json` | Tokenizer for encoding and inference |
| `data/tokenized/pretrain/` | `train.bin`, `validation.bin`, `test.bin` and a `manifest.json` with counts and checksums |

S and M share the tokenizer and encoded corpus. A rerun overwrites `outputs/logs/tokenizer.log` and rebuilds the corpus. The script replaces the files listed above after the build succeeds. Allow temporary space for the new files during the build.

## 3. Pick a model and train it

| Model | Layers | Hidden size | Feed-forward size | Attention heads | Parameters | Training window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 8 | 512 | 1,408 | 8 | 29,893,120 | 1,024 tokens |
| M | 12 | 768 | 2,048 | 12 | 91,245,312 | 1,024 tokens |

Both sizes use causal multi-head self-attention, RoPE, RMSNorm and SwiGLU. The input embedding and output projection share weights, counted once in the table. [Model implementation](../src/model/transformer.py) · [Model specifications](../src/model/config.py) · [Pretraining configuration](../configs/pretrain.json)

Set `MODEL=s` or `MODEL=m` in your shell. The script uses the active environment’s CUDA build of PyTorch and single-node distributed data parallel training when multiple GPUs are selected.

```bash
MODEL=s
bash scripts/pretrain.sh "$MODEL" 0,1
```

Replace `0,1` with a single GPU ID such as `0` for single-GPU training. To train S and then M on the same GPUs, run `bash scripts/pretrain.sh both 0,1`.

Each run starts at step zero with randomly initialized weights. The selected configuration’s `epochs` field defaults to 2. Set it to 3 to train for three full epochs in the new run. Each update uses up to 8 windows (`batch_size=4` × `gradient_accumulation=2`), or 8,192 target tokens across all GPUs. AdamW warms up to `3e-4` over the first 1% of updates, then follows a cosine schedule ending at `3e-5`. [Training loop](../src/pretraining/training.py)

The script prints the background PID and a command to follow the log. Detailed metrics go to JSONL files under `outputs/logs/pretrain_s/` or `outputs/logs/pretrain_m/`. Training saves `latest.pt` at the start and at 10%, 25%, 50%, 75% and 100% of the budget. Validation also runs every 10,000 steps on 256 windows totaling 262,144 target tokens.

| Checkpoint | Purpose |
| --- | --- |
| `outputs/checkpoints/pretrain_{s,m}/latest.pt` | Most recent model and update count saved during this run |
| `best.pt` in the same directory | Weights with the lowest validation loss among saved checkpoints, used for text completion and general SFT |

Use `kill PID` to stop training. The selected profile sets the console log name under `outputs/logs/` to `pretrain_s.log`, `pretrain_m.log` or `pretrain_both.log`. Each model writes checkpoints and metrics directly to fixed paths such as `outputs/checkpoints/pretrain_s/` and `outputs/logs/pretrain_s/pretrain_s.jsonl`. Back up any logs and checkpoints you want to keep before a rerun replaces them.

## 4. Test text completion and read validation metrics

```bash
bash scripts/generate.sh "$MODEL" --prompt "春天到了，" --max-new-tokens 64
```

Omit `--prompt` to enter interactive text completion. Each input starts a separate text. Generation stops at EOS or the new-token limit. Continue with supervised fine-tuning to train role-based dialogue and instruction following. [SFT guide](sft.en.md)

The previous 512-token runs used TinyBrain alone. Both two-epoch runs each completed 1,372,656 updates on a corpus containing 5,622,394,206 training tokens. Each validation sampled 40 evenly spaced windows, or 20,480 target tokens. The table reports the final cross-entropy loss and its exponential, perplexity (PPL).

| Model | Validation loss | Validation PPL |
| --- | ---: | ---: |
| S | 2.7975 | 16.40 |
| M | 2.5396 | 12.67 |
