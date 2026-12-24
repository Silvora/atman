# Atman Agent Architecture

[中文](agents.md) · English · [Project home](../README.en.md)

S and M share an agent runtime. Both the CLI and the web app support model-directed tool use, role coordination, search, document retrieval and saved notes.

## Quick start

### Web

```bash
bash scripts/agent_web.sh
```

Open [Atman](http://127.0.0.1:8765), enable **Agent**, then select S or M. Expand a tool record to inspect its arguments and result. For a remote host, forward port 8765 over SSH. The service binds to loopback by default. Use `--device cpu` or `--device cuda` to select a device. Changing modes or model sizes resets the conversation. The service reuses loaded weights and keeps at most 64 in-memory sessions for 30 minutes of inactivity.

On a trusted LAN, run `bash scripts/agent_web.sh --host 192.168.1.10` and open `http://192.168.1.10:8765`. Replace the example IP with the server’s LAN address. The service has no authentication. Keep it off the public internet.

You can also run `serve .` from `web/`. The page connects to port 8765 on the host in the browser address bar. If the static page uses a port other than 3000, pass that port to the Agent server with `--web-port`. With Agent off, the browser runs exported ONNX models independently.

Try `现在几点？` (Beijing time by default), `纽约现在几点？` or `2.5 公里等于多少米？`. The local tools cover arithmetic, dates, time and conversions for length, mass, duration and volume. Agent chat uses greedy decoding with a default of 128 new tokens and a Web limit of 448. Stopping ordinary chat discards the current turn. Committed memory changes persist.

### Optional read-only MCP tools

Run these commands from the project root. The last two lines are separate entry points for the terminal and browser.

```bash
python -m pip install -r requirements-mcp.txt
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

### Search, retrieval, memory and planning

After installing the MCP dependencies, run `bash scripts/agent_web.sh --all` or `bash scripts/agent.sh m --all`. The default document and knowledge folder is `docs/`. Use `--mcp-root` for the shared folder and `--knowledge` for a separate knowledge base. The web API has no login. Share only public documents on trusted networks.

| Input | Behavior |
| --- | --- |
| `/search PyTorch` | Return up to five results, with titles, links and available snippets |
| `/rag 词表有多少项` | Look up relevant passages and cite the file and line |
| `/remember 我的代号是海星` | Save one note explicitly |
| `/memory` · `/recall 代号` · `/forget 1` | List, filter or delete by ID |
| `/plan 搜索 PyTorch` | Search, fetch the first project's website or result URL, then extract key sentences |
| `/plan 12*3 \| 上一步+4` | Chain two calculations to get 40 |

**Search**. With `--mcp-search`, keywords go to GitHub repository search and Crossref title search. Each provider may time out or rate-limit requests. Partial results name the unavailable provider. For general web results, use `--searxng https://search.example.org/search` with your own public HTTPS [SearXNG JSON endpoint](https://docs.searxng.org/dev/search_api.html). This replaces both providers. Avoid private queries.

**Retrieval**. With `--knowledge docs`, startup indexes UTF-8 Markdown and TXT documents in memory. Restart after edits. The limits are 1 MiB per document, 4 MiB total, 5,000 entries and 20,000 passages. A binary term-frequency BM25 variant ranks up to three passages. The runtime trims reference text to the token budget and accepts a model quote only when it occurs in a passage and shares query terms. Otherwise it shows original passages. No match yields a notice. Text matching alone cannot establish factual accuracy.

**Memory**. With `--memory`, only explicit save and delete commands modify notes. Up to two relevant notes can accompany ordinary chat. Tool requests never receive saved notes. Each space holds 64 notes of up to 200 characters in the local plaintext SQLite database `.local/memory.sqlite3`. The CLI has its own space. The browser stores a random credential per page origin and API URL. S and M reuse it across new chats. Delete notes before clearing browser storage. Losing the credential loses access, while the records remain on disk. Avoid secrets.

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
| `/pause 12*3 \| 上一步+4` | Execute one step and save. You can also put `/team` or `/auto` after `/pause`. |
| `/tasks` | List tasks for this client and model size. |
| `/resume ID` | Continue from the latest saved step. Omit the ID when only one task exists. |
| `/discard ID` | Delete the specified task. |

**Coordination** uses rule-based math, units, clock and review agents. A coordinator assigns each subtask. Review checks the arithmetic, unit relationship or date format before handoff. All roles share one budget and require no extra model weights. Conversions require an integer or a terminating decimal. Review cannot establish that the goal was interpreted correctly.

**Model decisions** are enabled by `/auto`. Each turn accepts one complete JSON action such as `{"tool":"calculator","arguments":{"expression":"12*3"}}`. The model signals completion with `{"finish":true}`, and the runtime returns the last tool result. Explicit single-step requests end after checking the arguments and running the tool. Ordinary chat never executes generated JSON. Even with `--all`, the model can select only the calculator, clock and converter. Files, network, MCP and memory require explicit commands. Evaluate model tool selection and argument accuracy separately.

**Execution and recovery** allow 35 seconds per run, four completed steps, two corrections, six tool attempts and six model decisions per task. Decisions share a 512-token generation budget. Each turn is capped at 128 tokens or the lower user limit. Truncated and unauthorized requests stop immediately. Recoverable argument errors are fed back to the model. Repeated completed calls are blocked.

Press Ctrl+C in the CLI or Stop in the browser to pause a local task. An in-flight read-only handler can still finish. Resuming skips saved steps and retains the counters and token budget. The time limit restarts. File, web and search plans support cancellation only. External results stay out of the task database.

The CLI and browser store local goals, steps and counters in plaintext in `.local/tasks.sqlite3`. The browser uses a random local credential. Clients and model sizes have separate task spaces. Resetting the chat preserves unfinished tasks. Each space holds up to eight tasks. Completed tasks are removed and records inactive for 24 hours expire on the next access. After a process crash, allow up to 90 seconds for the lease to expire. With browser storage disabled or a default Python instance, recovery is limited to the current session. Avoid sensitive inputs.

## Code layout

| Directory | Responsibility |
| --- | --- |
| [src/agents](../src/agents/) | Routing, planning, delegation, review, knowledge retrieval and prompts |
| [src/harness](../src/harness/) | Inference, context, sessions, recovery, permissions, budgets, traces, tools and MCP |
| [src/api](../src/api/) | CLI, HTTP, model reuse and cancellation |

Use `--json` or expand the execution record in the browser. Single calls appear in `tool_call`. For multi-step responses, `steps` includes roles, sources, arguments and results, `events` records completions, reviews, errors and timing, and `usage` tracks consumption. Paused tasks return `status=paused` and `task_id`.

[Runtime tests](../tests/test_harness.py) use scripted model replies to exercise protocol handling, recovery and rejection paths. Measuring actual tool selection accuracy requires the corresponding model weights.
