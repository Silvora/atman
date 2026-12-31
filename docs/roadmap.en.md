# Atman Model Training and Agent Development Roadmap

[中文](roadmap.md) · English · [Project home](../README.en.md)

> 📍 **Current focus · Agent, harness, MCP and RAG**
>
> Both sizes default to RL in Agent mode. The web app also supports direct chat with distilled models. Hybrid retrieval, limited replanning, personal preferences and external actions with confirmation are available locally.

## 1. Development progress

| Step | Stage | Main task | S | M | Status |
| :--: | --- | --- | :--: | :--: | --- |
| 01 | Data preparation | Download, clean, deduplicate and split the corpus | ✅ | ✅ | Complete |
| 02 | Tokenization | Train a shared tokenizer and encode the data | ✅ | ✅ | Complete |
| 03 | Pretraining | Train both base models from scratch | ✅ | ✅ | Complete |
| 04 | Instruction tuning (SFT) | Mix general and task-specific examples | ✅ 3 epochs | ✅ 3 epochs | Complete |
| 05 | Preference tuning (DPO) | Optional. This run went straight from SFT to RL | ⏭️ | ⏭️ | Skipped |
| 06 | Reinforcement learning (RL) | Reward correct answers that stop naturally across nine tasks | ✅ 3 epochs | ✅ 3 epochs | Complete |
| 07 | Model evaluation | Compare answers, multi-turn dialogue and browser inference | ✅ | ✅ | Complete |
| 08 | Agent benchmark | Test autonomous tool use with trained models | 0/32 | 0/32 | ✅ Measured |
| 09 | [Distillation data](distillation.en.md) | Generate teacher actions locally, exclude test items and replay traces | ✅ Shared | ✅ Shared | Complete |
| 10 | Mixed distillation | Train on conversations and actions starting from RL | 9,974 steps | 9,974 steps | ✅ 1 epoch |
| 11 | [Student evaluation](distillation.en.md) | End-to-end autonomous tool tasks | 18/32 | 27/32 | ✅ Measured |
| 12 | Agent | Route tasks, clarify inputs and replan dependent calculations and conversions | ✅ | ✅ | Tested locally |
| 13 | Harness | Permissions, budgets, result checks, recovery and one-time approvals | ✅ | ✅ | Tested locally |
| 14 | Tool calling | Successful autonomous multi-step tasks | 2/6 | 5/6 | 🟡 Small multi-step sample |
| 15 | MCP | Read authorized documents and confirm external actions (to-do example) | ✅ | ✅ | Tested locally |
| 16 | Retrieval (RAG) | Combine keyword and vector search, rerank, deduplicate and verify excerpts | ✅ | ✅ | Tested locally |
| 17 | Memory | Edit notes and manage response preferences per user | ✅ | ✅ | Verified |
| 18 | Multi-role coordination | Pass and verify calculations and unit conversions | ✅ | ✅ | Verified |
| 19 | System benchmark | Measure features, latency and resource use | 20/20 | 20/20 | ✅ Local checks |
| 20 | Optimization and deployment | KV cache, CPU INT8 comparison and API | ✅ | ✅ | 📍 Local only; not deployed publicly |

## 2. Development phases

| Phase | Steps | Goal | Progress |
| --- | :--: | --- | --- |
| 1. Base models | 01–03 | Generate text | ✅ Complete |
| 2. Alignment | 04–07 | Follow instructions and answer questions | ✅ Complete |
| 3. Capability development | 08–11 | Compare RL and distilled weights | ✅ Evaluated |
| 4. Agents | 12–14 | Call tools and perform multi-step tasks | 🟡 Unseen tool arguments remain unreliable |
| 5. Integrations | 15–18 | Connect retrieval, memory and role coordination | ✅ Tested locally |
| 6. Deployment | 19–20 | Evaluate, optimize and try the system | Available locally |

## 3. Which steps still require training?

| Work | Training required | GPU needs |
| --- | :--: | --- |
| Agent, distillation and system evaluations | No | CPU works. A GPU speeds up batch evaluation |
| Distillation data | No | A local teacher may need a GPU |
| **Distillation (step 10)** | **Yes** | **GPU recommended** |
| Agent, harness, tools and integrations | No | Optional for model inference |
| Optimization and deployment | No | Depends on the target device |

System checks include rules, permissions and session isolation. They do not measure autonomous completion alone. INT8 regressed on some cases, so floating point remains the default.

## 4. Current and next steps

```bash
bash scripts/agent_web.sh --distilled-tools --device cuda --memory --knowledge docs --mcp-root docs --mcp-config configs/mcp.example.json
```

Enable Agent and try `/rag /read pretraining.md | 词表有多少项？` or `/prefer 风格=简洁`. With `/auto`, check the numbers and units in the trace. The sample to-do list is shared by the service and requires confirmation for writes. Omit `--mcp-config configs/mcp.example.json` if you do not need it.

<details>
<summary>Try one example: compare tool calls from S and M</summary>

Run from the repository root. `/auto` asks the model to choose a tool. `--json` shows the execution record.

```bash
bash scripts/agent.sh s --distilled-tools --prompt '/auto 19+27' --json
bash scripts/agent.sh m --distilled-tools --prompt '/auto 19+27' --json
```

Check for `source: model` in the steps and an answer of `46`.

</details>

[Pretraining](pretraining.en.md) · [Alignment and evaluation](sft.en.md) · [Agent guide](agents.en.md) · Updated 2026-12-31
