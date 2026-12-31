# Tool-use distillation

[中文](distillation.md) · English · [Roadmap](roadmap.en.md)

Step 09 uses a local **Qwen3-4B-Instruct-2507** teacher to screen tool traces. In step 10, each student starts from its own RL weights and learns the next `/auto` action: select a tool, fill arguments, retry or stop. S and M share the same dataset. External MCP services are out of scope.

## Train with existing data

Run at the repository root. Skip `mix` if the verified `distill_mixed` snapshot already exists. Wait for the background queue to finish before evaluation.

```bash
bash scripts/distill.sh mix
bash scripts/distill.sh dry-run both 0,1
bash scripts/distill.sh both 0,1
tail -f outputs/logs/distill_both.log
```

Use `both` (S then M), `s` or `m`. Replace `0,1` with `0`, `cpu` or `mps` for one device. `dry-run` does not update weights.

- [Defaults](../configs/distill.json): one epoch, learning rate `3e-6`, global batch 16, up to 8 examples per device. Runs start fresh from `outputs/checkpoints/rl_{s,m}/best.pt` without modifying RL.
- At 25%, 50%, 75% and 100%, average the per-token losses on tool validation and retained chat with equal weight. The lowest average selects `best.pt`. `latest.pt` also stores the optimizer. Rerunning replaces files in `outputs/checkpoints/distill_{s,m}/`.

## Expanded one-epoch run · 2026-12-31

S and M each start from their own RL checkpoint: **159,572 rows and 9,974 updates per student**. The 3,122 tool validation rows, 512 retention examples and 122 unseen-tool cases are byte-identical to the previous split. The `mixed-v2` protocol is unchanged; use the manifest hashes to identify the snapshot.

| Training data | Previous | Current |
| --- | ---: | ---: |
| Distinct dynamic tool / argument names | 27 / 30 | 1,007 / 607 |
| Dynamic single calls | 9,447 | 13,637 |
| Local multi-step decisions | 5,736 | 7,395 |
| Teacher-verified repairs | 2,282 | 4,586 |
| Missing information / tool unavailable | 272 / 479 | 2,077 / 483 |
| SFT conversation replay | 30,000 | 49,650 |

The additional 553 calculate-then-convert tasks contribute 1,659 decisions; 136 tasks include multiplication. We use 2,227 verified xLAM translations, 1,432 original English examples and 535 ToolACE rows. Offline tool names do not imply live integrations. Clarifications and limitations are still text-only tasks.

### Before and after expansion

Both runs used **one epoch**. We evaluated `best.pt` on identical suites with greedy FP32 decoding and a 128-token limit. For both new students, `best.pt` and `latest.pt` contain identical model parameters at step 9,974.

| Metric | S before → after | M before → after |
| --- | ---: | ---: |
| End-to-end local tasks /32 | 19 → 18 | 23 → 27 |
| Multi-step subset /6 | 2 → 2 | 3 → 5 |
| Unseen tool name /122 | 75 → 95 | 90 → 112 |
| Unseen name and arguments /122 | 8 → 35 | 13 → 42 |
| Exact matches with distractors /28 | 0 → 5 | 4 → 11 |
| Structured /600 | 550 → 542 | 571 → 575 |
| Correct turns /427 | 111 → 100 | 176 → 179 |
| Complete dialogues /160 | 7 → 1 | 18 → 19 |
| Chinese objective /47 | 11 → 8 | 12 → 13 |

M improved on local and unseen tools. S improved mainly on unfamiliar interfaces. M now converts 18 × 250 mL to 4.5 L but can still stop early on a three-step task. There are only six multi-step cases. The unseen suite scores the first call, not execution against live services. Keep RL for chat.

## Dynamic tool signatures · 2026-12-30

`mixed-v2` contains **129,960 training rows (8,123 updates per student)**, 3,122 validation rows and 512 chat retention examples. Rows count decisions or responses, not independent tasks.

| Training target | Rows |
| --- | ---: |
| Dynamic single calls / multi-call decisions / finish | 9,447 / 53,854 / 14,916 |
| Existing local traces / additional clock decisions | 12,277 / 344 |
| Teacher-verified missing-argument and incompatible-unit repairs | 2,282 |
| Summaries / unavailable tools / clarifications | 6,089 / 479 / 272 |
| SFT conversation replay | 30,000 |

The pipeline deduplicates MiniMind goals and checks schema, arguments and observation pairing. It uses offline observations, not live services. Across training and validation, 15,288 dynamic traces fit in full; for another 23,448, only complete individual decisions or responses fit. Labels are never truncated. A local validator rejects deliberately broken actions before the teacher independently proposes a repair.

New checkpoints use compact signatures for authorized tools. Chat, clarification and summary examples do not add execution permissions or change the `/auto` action parser. The additional benchmark measures the first call on 122 held-out Chinese Glaive examples (47 unseen target names, 94 single-candidate cases and 28 with distractors). This test never selects checkpoints.

### Same-suite results (`best.pt`)

| Metric | S previous → new | M previous → new |
| --- | ---: | ---: |
| End-to-end local tools /32 | 14 → 19 | 17 → 23 |
| Multi-step subset /6 | 1 → 2 | 1 → 3 |
| Unseen tool name /122 | 0 → 75 | 0 → 90 |
| Unseen name and arguments /122 | 0 → 8 | 0 → 13 |
| Structured /600 | 548 → 550 | 566 → 571 |
| Correct turns /427 | 128 → 111 | 181 → 176 |
| Complete dialogues /160 | 2 → 7 | 21 → 18 |
| Chinese objective /47 | 12 → 11 | 14 → 12 |

Both versions received the same external prompts. Of 28 cases with distractors, the new S and M selected 11 and 19 correct names but matched all arguments in just 0 and 4 cases. The previous models had not trained on this prompt format. Local tool performance improved, but unfamiliar interfaces remain unreliable. Keep RL for chat.

## Previous mixed data and evaluation · 2026-12-29

`mixed-v1` contained 27,281 training rows: 10,120 teacher decisions, 2,157 decisions derived from public APE annotations and 15,004 SFT conversations. The extra calculations were verified against original answers and replayed locally. They are labeled `ape_reference`, not teacher output. Only the final reply and its stop token are supervised.

| Single step | Multi-step | Recovery | Chat and knowledge | Dialogue | Instructions and structure | Direct answers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,974 | 5,736 | 2,567 | 4,092 | 4,092 | 4,092 | 2,728 |

Entire retry traces count as recovery. Direct answers are chat examples, not `/auto` abstentions. Validation uses 1,075 tool decisions and 512 SFT conversations. The latter are held out from this distillation run only; they are not independent tests of the entire pipeline.

```bash
bash scripts/benchmark.sh distill both 0,1
```

Reports: `outputs/experiments/distill/`. Each row uses one checkpoint, identical tests, greedy decoding and a 128-token limit. Dialogue history contains actual model replies.

| Weights | Tools /32 | Structured /600 | Correct turns /427 | Complete dialogues /160 | Chinese objective /47 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S · RL | 0 | 564 | 109 | 2 | 13 |
| S · Tools only | 8 | 446 | 105 | 4 | 13 |
| S · Mixed | 14 | 548 | 128 | 2 | 12 |
| M · RL | 0 | 575 | 201 | 34 | 15 |
| M · Tools only | 16 | 524 | 127 | 4 | 12 |
| M · Mixed | 17 | 566 | 181 | 21 | 14 |

Both mixed models produced valid first calls on 32/32, chose the right tool on 25/32 and passed only 1/6 multi-step cases. Neither universally beats RL. The data, learning rate and epoch count all changed, so these differences cannot be attributed to one factor.

## Teacher traces before mixing

Of 8,755 candidates, 5,594 passed full trace verification. Each tool call, retry or explicit finish is one decision row.

| Split | Tasks | Multi-step | With retries | Decisions |
| --- | ---: | ---: | ---: | ---: |
| Training | 5,052 | 1,927 | 783 | 10,120 |
| Validation | 542 | 186 | 91 | 1,075 |

Multi-step tasks include 1,161 chained calculations and 952 calculations followed by conversion. Only 19 date and time tasks survived (14 training, 5 validation), all for Beijing. They cannot establish cross-time-zone performance. These are dataset counts, not student scores.

## Prepare or verify data separately

From the repository root, verify an existing dataset without teacher weights or a GPU:

```bash
bash scripts/distill.sh check
```

To rebuild, keep the student tokenizer, SFT holdouts, RL splits and `data/eval/`. Missing exclusion files stop the build.

```bash
python -m pip install -r requirements.txt
bash scripts/download_data.sh --distill
bash scripts/distill.sh prepare 0
bash scripts/distill.sh expand 0
bash scripts/distill.sh mix
```

Replace `0` with another single GPU index or `cpu`. Preparation runs in the foreground and rebuilds and checks the data. The teacher takes about 8 GB under `outputs/teachers/`. No remote inference or student weight changes are involved.

## Sources

Additional training sources (the independent Glaive test remains excluded):

- [Salesforce xLAM / APIGen](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0 ([paper](https://arxiv.org/abs/2406.18518)). The pinned ModelScope snapshot is normalized to compact signatures. Use at most one grounded call per source, preferring a Qwen translation independently verified against the original call, otherwise the English original.
- [Team-ACE / ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE), Apache 2.0. Normalize tool names and statically parse single read-only calls and explicit unavailability replies. Do not execute dataset code or fabricate observations.
- RiSAWOZ DST train: use annotated first-turn clarification requests, excluding questions about a field already supplied. Math23K and Calc-ape210k train: verify source operands, conversion factors and original answers, then replay the entire local trajectory.

| Public dataset | Processing |
| --- | --- |
| MiniMind `sft_t2t`, `agent_rl_math` | Rerun local calculations and clock queries. Use external calls as offline records. Short summaries are conditioned on the observed results. |
| LLaMA Factory `glaive_toolcall_zh` | First-call testing only. Remove target names present in the dynamic training or validation tool catalogs. |
| Calc-ape210k train | Check quantities, equations and answers. Use the first result in two-step problems. |
| DeepMind Mathematics · `measurement__conversion` train | Translate three templates without changing quantities or units. Compute fractions first and reject inexact conversions. |

Public sources include synthetic tasks. The local executor simulates one temporary failure on selected tasks; these are not user incident logs.

## Checks for local teacher traces

1. **Isolation:** exclude known holdout text, RL source rows, normalized agent templates and equivalent numerical calls. Group related templates, physical quantities and full numerical action sequences before splitting. Rules cannot detect every paraphrase.
2. **Teacher agreement:** the teacher sees the goal, tool list, completed actions and errors. Multi-step prompts ask for an intermediate result first and show existing fractional observations as exact decimals. Each action must match the reference, allowing equivalent expression formatting and commutative addition or multiplication. Reject entire traces on errors, truncation or premature stops.
3. **Replay:** execute canonical actions through `/auto` with isolated tools and a fixed clock. Verify every input, result and final answer. Allow 384 student prompt tokens and 128 target tokens including the stop token.

Under `data/processed/distill/`, `train.parquet` and `validation.parquet` contain one decision per row. Train only on `messages` with assistant-only supervision. `teacher_reply` preserves the original reply and `source_ref` points to the source file and row. `candidates.json` and `manifest.json` are for auditing only, never for prompting.
