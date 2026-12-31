# Atman Agent Architecture

[中文](agents.md) · English · [Project home](../README.en.md)

S and M share an agent runtime. Both the CLI and the web app support model-directed tool use, role coordination, search, document retrieval and saved notes.

## Quick start

### Web

```bash
bash scripts/agent_web.sh --distilled-tools --device cuda
```

The CLI listens on `0.0.0.0:8765` by default. From a trusted LAN, open `http://<server-IP>:8765`, enable **Agent** and select S or M. No token is required by default. Do not use `0.0.0.0` as the browser address. For local use or SSH forwarding, add `--host 127.0.0.1` and open [Atman](http://127.0.0.1:8765).

Expand a tool record to inspect its arguments and result. Use `--device cpu` or `--device cuda` to select a device. Changing modes or model sizes resets the conversation. The service reuses loaded weights and keeps at most 64 in-memory sessions for 30 minutes of inactivity.

Chat defaults to RL. Choose **M · 蒸馏** or **S · 蒸馏** to use the selected distilled model for chat, RAG and `/auto`. No extra flag is required. Agent reads `outputs/checkpoints/distill_{m,s}/best.pt` directly, without an ONNX export.

`--distilled-tools` also routes `/auto` and its resumed tasks to the matching distilled model when chatting with RL. Explicit local tools need no weights. Single requests use isolated KV caches.

Without `ATMAN_API_TOKEN`, interactive and background launches only accept direct connections from loopback and private IPv4 addresses (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`). Any device with access can use inference and enabled tools. MCP writes still require confirmation each time. Restrict access to trusted devices with a firewall. Do not expose this service through a public reverse proxy or port forwarding.

Optional authentication: set `ATMAN_API_TOKEN` (24–256 printable non-space ASCII characters) before starting to require `Authorization: Bearer <token>` for all `/api/` requests. The page prompts when needed and keeps the token in memory. Run `unset ATMAN_API_TOKEN` and restart to restore token-free LAN access. The token does not protect static assets or encrypt HTTP. `GET /api/health` checks weights without running inference.

You can also run `serve .` from `web/`. The page connects to port 8765 on the host in the browser address bar. If the static page uses a port other than 3000, pass that port to the Agent server with `--web-port`. With Agent off, the browser runs exported ONNX models independently.

Try `现在几点？` (Beijing time by default), `纽约现在几点？` or `2.5 公里等于多少米？`. The local tools cover arithmetic, dates, time and conversions for length, mass, duration and volume. Agent chat uses greedy decoding with a default of 128 new tokens and a Web limit of 448. Stopping ordinary chat discards the current turn. Committed memory changes persist.

### Optional read-only MCP tools

Run these commands from the project root. The last two lines are separate entry points for the terminal and browser.

```bash
python -m pip install -r requirements.txt
bash scripts/agent.sh s --mcp-root docs --prompt '/files'
bash scripts/agent_web.sh --mcp-root docs --mcp-fetch
```

Switch on **Agent** in the browser. S and M share the same tools. Enter one command per turn.

| Command | Result |
| --- | --- |
| `/mcp` | Show the local allowlist |
| `/files` or `列出文件` | List folders and documents under the selected root |
| `/read agents.md` or `读取文件 agents.md` | Display the document verbatim |
| `/mcp files.read_file {"path":"agents.md"}` | Invoke the same tool with explicit JSON arguments |
| `/fetch https://example.com/` or `读取网页 https://example.com/` | Read the title, final URL and text of a public page |

Web access is off by default. Enable it independently with `--mcp-fetch`. For a terminal check, run `bash scripts/agent.sh m --mcp-fetch --prompt '/fetch https://example.com/'`. The equivalent tool command is `/mcp web.fetch {"url":"https://example.com/"}`.

The server fetches only the supplied URL, without cookies, login or JavaScript. Use a public HTTPS hostname on port 443. The client checks DNS results for each of up to three redirects. HTML and plain text responses are limited to 1 MiB before and after decompression. Output over 24 KiB is marked and shortened. The URL appears in the tool record, so keep credentials out of it. Page content is displayed directly and excluded from subsequent prompts.

File access is off by default. The bundled Linux/macOS server accepts relative paths to UTF-8 Markdown and plain text files up to 24 KiB. Hidden entries, links and parent traversal are rejected. Only share a dedicated directory. Everyone who can reach the unauthenticated web service can use the enabled tools. MCP output stays out of model history and cannot trigger further calls.

To connect another trusted [stdio service](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports), pass `--mcp-config .local/mcp.json` to either script. This example exposes only the directory listing from a second service.

```json
{"manuals":{"command":["python","-B","-m","src.harness.mcp.filesystem","docs"],"read_only_tools":["list_files"]}}
```

Try `/mcp manuals.list_files {"path":"."}`. The names `files`, `web` and `search` are reserved. Each call starts a process in the project root, initializes the session, checks the [tool definition](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) and calls the tool once. The client requires an explicit read-only hint and checks arguments against the schema. It accepts text up to 24 KiB. The protocol deadline is 14 seconds for search, 12 seconds for web pages and 5 seconds for other tools with up to 3 extra seconds for cleanup. Only configure trusted programs. They run with your account permissions and the tool hints provide no sandbox.

### Approving MCP actions

This command enables local features without web search:

```bash
bash scripts/agent_web.sh --distilled-tools --device cuda --memory --knowledge docs --mcp-root docs --mcp-config configs/mcp.example.json
```

The [example configuration](../configs/mcp.example.json) launches a separate local to-do service. `--all` does not enable it. `read_only_tools` and `approval_tools` must be disjoint. Approved tools must explicitly declare `destructiveHint=false`. These declarations do not sandbox the service; configure trusted programs only.

| Input | Behavior |
| --- | --- |
| `/mcp todo.list_tasks` | List the 50 most recent tasks |
| `/mcp todo.add_task {"title":"核对资料"}` | Create a task after confirmation |
| `/mcp todo.complete_task {"task_id":1}` | Mark the task complete after confirmation |

Use the Web buttons or reply `/approve ID` or `/deny ID` in the same interactive CLI session, not with one-shot `--prompt`. A ticket is valid only on the next turn for 120 seconds. No automatic retries. Check external state before retrying `outcome_unknown`. Clients share `.local/todo.sqlite3`; this is not personal memory.

### Search, retrieval, memory and planning

After installing the MCP dependencies, run `bash scripts/agent_web.sh --all` or `bash scripts/agent.sh m --all`. The default document and knowledge folder is `docs/`. Use `--mcp-root` for the shared folder and `--knowledge` for a separate knowledge base. `--all` does not switch weights; add `--distilled-tools` separately. Share only public documents on trusted networks.

| Input | Behavior |
| --- | --- |
| `/search PyTorch` | Return up to five results, with titles, links and available snippets |
| `/rag 词表有多少项` | Look up relevant passages and cite the file and line |
| `/rag /read pretraining.md \| 词表有多少项？` | Read one authorized file through MCP and answer from its current contents |
| `/remember 我的代号是海星` | Save one note explicitly |
| `/edit 1 我的代号是海风` | Update your note with ID 1 |
| `/prefer 风格=简洁` · `/preferences` · `/unprefer 风格` | Save, list or remove a response preference |
| `/memory` · `/recall 代号` · `/forget 1` | List, filter or delete by ID |
| `/plan 搜索 PyTorch` | Search, fetch the first project's website or result URL, then extract key sentences |
| `/plan 12*3 \| 上一步+4` | Chain two calculations to get 40 |

**Search**. With `--mcp-search`, keywords go to GitHub repository search and Crossref title search. Each provider may time out or rate-limit requests. Partial results name the unavailable provider. For general web results, use `--searxng https://search.example.org/search` with your own public HTTPS [SearXNG JSON endpoint](https://docs.searxng.org/dev/search_api.html). This replaces both providers. Avoid private queries.

**Hybrid retrieval**. `--knowledge docs` indexes UTF-8 Markdown and TXT files at startup. Restart after edits. Limits: 1 MiB per file, 4 MiB total, 5,000 entries and 20,000 passages. BM25 and TF-IDF cosine search each return up to 24 candidates. Rank fusion, phrase and number checks, reranking and deduplication leave up to three. Inspect `retrieval` in JSON or the Web trace. Unverified model quotes fall back to original excerpts. A citation alone does not prove the answer is correct.

Optionally replace TF-IDF with mean-pooled Atman token embeddings on CPU using `--rag-embeddings outputs/checkpoints/rl_s/best.pt`. This is not a dedicated sentence encoder. Compare both modes on your own documents. No weights are downloaded and no documents are sent to external services.

**Single-file questions** only require `--mcp-root docs`. List files with `/files`, then ask `/rag /read relative-path | question`. The request reads up to 24 KiB without falling back to other documents or adding content to chat history or the shared index. Put names in double quotes to require an exact match. API `citations` contain only displayed excerpts and their sources. A miss returns `no_evidence`.

**Memory**. `--memory` requires explicit save, edit or delete commands. Up to two relevant notes can accompany chat. Tools and RAG receive neither notes nor preferences. Each space holds up to 64 notes of 200 characters in plaintext `.local/memory.sqlite3`. The CLI has its own space. S and M share a browser credential across conversations. Clearing browser storage does not erase server records. Avoid secrets.

Preference options: 语言 (中文, 英文, 中英双语), 风格 (简洁, 详细, 通俗, 正式), 格式 (段落, 列表, 表格). Updating a key replaces its previous value. Preferences are prompt guidance, not guaranteed formatting.

**Planning** accepts steps separated by spaces and a pipe, as in `/plan 搜索 PyTorch | 读取第2条 | 摘要`. When given only a search goal, the planner can try another candidate after a fetch failure. Explicit ranks are binding. Retrieved content cannot create more steps.

### Command line and Python

Run the [CLI](../scripts/agent.sh) from the project root. The router recognizes Chinese requests and plain arithmetic expressions.

```bash
bash scripts/agent.sh m --prompt '计算 17×23，只写数字' --json
bash scripts/agent.sh s --device cpu
```

Use `/reset` to clear the session and `/quit` to exit. Chat loads `outputs/checkpoints/rl_{s,m}/best.pt` on the first model request. Override it with `--checkpoint` for a matching model size. Device selection prefers CUDA, then MPS, then CPU. Use `--max-new-tokens` to adjust the default of 128.

Each Python instance owns one session. The following example runs without weights.

```python
from src.agents.agent import Agent

agent = Agent("s")
print(agent.ask("算总价，每件 12 元")["answer"])  # 需要买几件？
print(agent.ask("3 件")["answer"])              # 36 元
print(agent.ask("上一题的结果是什么？")["answer"])  # 36 元
```

An immediate request to repeat the result returns the last verified value without a new call. Built-in tools have a two-second timeout. A running read-only handler may finish later and its result is discarded.

## Tasks and coordination

Run these examples from the repository root with either model size. The local examples work without weights.

```bash
bash scripts/agent.sh m --prompt '/team 12*3 | 上一步米换算成厘米' --json
bash scripts/agent.sh m --prompt '/pause 12*3 | 上一步+4'
bash scripts/agent.sh m --prompt '/resume'
```

| Input | Behavior |
| --- | --- |
| `/team 12*3 \| 上一步米换算成厘米` | The math agent obtains 36. After review, the units agent converts 36 meters to 3600 centimeters. |
| `/auto 三盒各有十二支笔，一共有几支？` | The model selects a local tool based on the goal, observations and errors. Requires weights. |
| `/auto 全程是1.25，换成米是多少？` | The agent asks for the source unit. Reply `千米` in the same session to get `1250 米`. |
| `/auto 先算8乘90，再减去120，最后把结果从秒换算成分钟` | Run the explicit local steps in sequence. The result is `10 分钟`. |
| `/pause 12*3 \| 上一步+4` | Execute one step and save. You can also put `/team` or `/auto` after `/pause`. |
| `/tasks` | List tasks for this client and model size. |
| `/resume ID` | Continue from the latest saved step. Omit the ID when only one task exists. |
| `/discard ID` | Delete the specified task. |

**Coordination** uses rule-based math, units, clock and review agents. A coordinator assigns each subtask. Review checks the arithmetic, unit relationship or date format before handoff. All roles share one budget and require no extra model weights. Conversions require an integer or a terminating decimal. Review cannot establish that the goal was interpreted correctly.

**Model decisions** are enabled by `/auto`. Each turn accepts one complete JSON action such as `{"tool":"calculator","arguments":{"expression":"12*3"}}`. Explicit single-step requests end after checking the arguments and running the tool. Ordinary chat never executes generated JSON. Even with `--all`, the model can select only the calculator, clock and converter. Files, network, MCP and memory require explicit commands.

**Task checks**. Fully parsed explicit sequences use a local plan (`source: rule`). Otherwise the model proposes actions (`source: model`). On `finish`, the runtime checks recognizable step counts, numeric handoffs and target units. These checks can reject an incomplete run, but cannot prove that the model understood the task. Standalone model evaluation and teacher replay omit these new planning and completion checks, with the same permissions and budgets.

**Execution and recovery** allow 35 seconds per run, four completed steps, two corrections, six tool attempts and six model decisions per task. Decisions share a 512-token generation budget. Each turn is capped at 128 tokens or the lower user limit. Truncated and unauthorized requests stop immediately. Recoverable argument errors are fed back to the model. Repeated completed calls are blocked.

Press Ctrl+C in the CLI or Stop in the browser to pause a local task. An in-flight read-only handler can still finish. Resuming skips saved steps and retains the counters and token budget. The time limit restarts. File, web and search plans support cancellation only. External results stay out of the task database.

The CLI and browser store local goals, steps and counters in plaintext in `.local/tasks.sqlite3`. The browser uses a random local credential. Clients and model sizes have separate task spaces. Resetting the chat preserves unfinished tasks. Each space holds up to eight tasks. Completed tasks are removed and records inactive for 24 hours expire on the next access. After a process crash, allow up to 90 seconds for the lease to expire. With browser storage disabled or a default Python instance, recovery is limited to the current session. Avoid sensitive inputs.

**Dynamic replanning**. Try `/auto 每箱有8瓶，3箱共有多少瓶，再减去5，最后乘2`. The model extracts the first action. If it stops early or proposes mismatched arguments, the runtime can take over only when the remaining operations depend explicitly on prior numeric results (`source: replan`). It preserves completed steps and the budget. It cannot bypass permissions, approve external tools or guarantee the first action was correct.

## Agent Benchmark

```bash
bash scripts/benchmark.sh agent both 0,1   # One GPU per model
bash scripts/benchmark.sh agent m 0        # M on GPU 0
bash scripts/benchmark.sh agent both cpu   # S then M on CPU
bash scripts/benchmark.sh model both 0,1   # Separate 22-category chat benchmark
```

The foreground runner reads RL `best.pt` paths from [benchmark.json](../configs/benchmark.json) and never updates weights. On one GPU, CPU or MPS, `both` runs sequentially. Each completed run replaces only its `outputs/experiments/{agent,model}_{s,m}.json`. Change `output_dir` to keep a baseline when comparing checkpoints.

The [32 local tasks](../data/eval/agent_zh.jsonl) cover arithmetic (8), conversion (8), time (6), multi-step work (6) and recovery (4). `/auto` receives the user request without reference actions or answers. The clock is fixed at 2026-01-15 16:30 UTC. Recovery cases inject `tool_failed` on the first valid execution. No network, MCP or persistent memory is enabled.

| Metric | Scoring |
| --- | --- |
| First decision | Score JSON objects, call format, tool selection and arguments separately. Retries never change first scores. |
| Task success | Require completion, the correct result and the requested sequence of actions and arguments. Addition and multiplication allow swapped operands. |
| Finishing and recovery | Exclude 14 rule-ended tasks from model `finish` scores. Rates are `null` when no execution or injected failure occurred. |
| Efficiency | Report latency excluding model loading, generated tokens, decisions and tool attempts. |

**2026-12-29 baseline:** S and M produced JSON objects on 28/32 and 31/32 first attempts, respectively. These repeated request fields; neither model produced a valid `tool` and `arguments` call (0/32). No tool ran, so these results do not measure tool reliability. Ordinary rule-based calls do not count toward autonomous scores.

```bash
bash scripts/benchmark.sh distill both 0,1  # Same tool and chat tests on distilled weights
bash scripts/benchmark.sh system both 0,1   # Local integration checks, including MCP tools
bash scripts/benchmark.sh int8 both cpu     # Compare FP32 and selective CPU INT8
```

**Dynamic tool distillation:** [S scored 18/32; M scored 27/32](distillation.en.md). Separately, both sizes passed 20 local system checks including mixed planning, hybrid retrieval, preference isolation and one-time MCP approvals. P50/P95 cover these heterogeneous checks, not concurrent throughput.

`--int8` dynamically quantizes only the feed-forward gate and up projections per channel, on CPU and in memory. S dropped from 4/8 to 2/8 on the tool sample; M stayed at 6/8. Both lost one correct answer on nine chat items. Keep floating point by default. Reports are under `outputs/experiments/{distill,system,int8}/`.

## Code layout

| Directory | Responsibility |
| --- | --- |
| [src/model](../src/model/) | S and M architecture, model settings and validation |
| [src/pretraining](../src/pretraining/) | Tokenization, encoding, pretraining and text completion |
| [src/alignment](../src/alignment/) | SFT and DPO data preparation and training |
| [src/benchmarks](../src/benchmarks/) | Dialogue and agent benchmarks, scoring and reports |
| [src/reasoning](../src/reasoning/) | Reinforcement learning data, rewards and training |
| [src/agents](../src/agents/) | Routing, planning, delegation, review, knowledge retrieval and prompts |
| [src/harness](../src/harness/) | Inference, context, sessions, recovery, permissions, budgets, traces, tools and MCP |
| [src/api](../src/api/) | CLI, HTTP, model reuse and cancellation |
| [src/utils](../src/utils/) | Dialogue encoding, generation, training configuration, background jobs and output management |
| [src/web](../src/web/) | Export trained checkpoints to ONNX for browser inference |
| [web](../web/) | Static page, browser runtime and exported models. Run `serve .` here |

Use `--json` or expand the execution record in the browser. Single calls appear in `tool_call`. For multi-step responses, `steps` includes roles, sources, arguments and results, `events` records completions, reviews, errors and timing, and `usage` tracks consumption. Paused tasks return `status=paused` and `task_id`.

[Runtime tests](../tests/test_harness.py) use scripted model replies to exercise protocol handling, recovery and rejection paths. Measuring actual tool selection accuracy requires the corresponding model weights.
