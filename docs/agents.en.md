# Atman Agent Architecture

[中文](agents.md) · English · [Project home](../README.en.md)

S and M share a Python runtime. The first release handles ordinary conversation, explicit arithmetic, and requests with missing arguments. Each user turn can invoke at most one local read-only tool. No retraining is required.

## Quick start

### Web

```bash
bash scripts/agent_web.sh
```

Open [Atman](http://127.0.0.1:8765), enable **Agent**, then select S or M. Expand a tool record to inspect its arguments and result. For a remote host, forward port 8765 over SSH. The service binds to loopback by default. Use `--device cpu` or `--device cuda` to select a device. Changing modes or model sizes resets the conversation. The service reuses loaded weights and keeps at most 64 in-memory sessions for 30 minutes of inactivity.

On a trusted LAN, run `bash scripts/agent_web.sh --host 192.168.1.10` and open `http://192.168.1.10:8765`. Replace the example IP with the server’s LAN address. The service has no authentication. Keep it off the public internet.

You can also run `serve .` from `web/`. The page connects to port 8765 on the host in the browser address bar. If the static page uses a port other than 3000, pass that port to the Agent server with `--web-port`. With Agent off, the browser runs exported ONNX models independently.

Try `现在几点？` (Beijing time by default), `纽约现在几点？` or `2.5 公里等于多少米？`. The local tools cover arithmetic, dates, time and conversions for length, mass, duration and volume. Agent chat uses greedy decoding with a default of 128 new tokens and a Web limit of 448. Stopping generation discards the current turn.

### Command line and Python

Run the [CLI](../scripts/agent.sh) from the project root. The router recognizes Chinese requests and plain arithmetic expressions.

```bash
bash scripts/agent.sh m --prompt '计算 17×23，只写数字' --json
bash scripts/agent.sh s --device cpu
```

Use `/reset` to clear the session and `/quit` to exit. Chat loads `outputs/checkpoints/rl_{s,m}/best.pt` on the first model request. Override it with `--checkpoint` for a matching model size. Device selection prefers CUDA, then MPS, then CPU. Use `--max-new-tokens` to adjust the default of 128.

Each Python instance owns one session. The following example runs without weights.

```python
from src.agents.runtime import Agent

agent = Agent("s")
print(agent.ask("算总价，每件 12 元")["answer"])  # 需要买几件？
print(agent.ask("3 件")["answer"])              # 36 元
print(agent.ask("上一题的结果是什么？")["answer"])  # 36 元
```

An immediate request to repeat the result returns the last verified value without a new call. The two-second tool timeout limits waiting. A running read-only handler may finish later and its result is discarded.

## Design rationale

The existing [calculator](../src/agents/calculator.py) parses a model-generated JSON call, evaluates an arithmetic expression, and passes the result back to the model. The [test](../tests/test_calculator.py) exercises this flow with scripted replies. In a small trial with four arithmetic prompts, each model produced zero valid calls. This motivates a path that can handle explicit calculations independently of model-generated calls.

The first release uses rules to recognize explicit expressions and return the calculated value directly. Ordinary chat keeps its existing prompt. Autonomous tool selection will be evaluated separately.

## Request flow

```mermaid
flowchart TD
    A["CLI / application"] --> B["Runtime · read session"]
    B --> C{"Router"}
    C -->|Chat| D["Context budget → S or M"]
    C -->|Missing arguments or unclear intent| E["Ask for clarification or explain scope"]
    C -->|Explicit tool request| F["Registry · validate name, arguments and permissions"]
    F -->|Allowed| G["Executor · enforce deadline"]
    F -->|Denied| H["Return error"]
    G -->|Success| I["Validate and format result"]
    G -->|Failure or timeout| H
    D --> J["Return response and update session"]
    E --> J
    H --> J
    I --> J
```

| Input | Decision | Response |
| --- | --- | --- |
| 计算 17×23，只写数字 | Extract the entire expression and call the calculator | `391` |
| 订单号 017，取餐号 023，只写取餐号。 | Chat, preserving the leading zero | Model reply without a calculator call |
| 算总价，每件 12 元 | Keep the unit price and ask for the quantity | 需要买几件？ |
| Next turn in the same session, “3 件” | Use the pending price and supplied quantity | `36 元`, then clear pending arguments |
| 计算 1÷0 | Reject invalid arithmetic | Explain that the divisor cannot be zero |

The router accepts complete expressions and explicitly supported templates. The total-price template handles unit price times quantity. Detected discounts, mixed units or complex word problems prompt a clarification. Unrecognized requests go to chat. Dates, identifiers, quoted expressions and pasted JSON do not trigger automatic execution.

## Modules and dependencies

The initial design uses one process with lazy model loading. Choosing S or M affects only the inference adapter. Deterministic calculations can skip model loading. The implementation lives in [src/agents/](../src/agents/).

| Module | Responsibility |
| --- | --- |
| `runtime.py` | Handle one request, session state, call limits, deadlines and the final response |
| `router.py` | Use the current input and pending arguments to choose chat, clarification or a tool request |
| `registry.py` | Store tool names, input and output constraints, permissions and handlers. Reject duplicate registrations and unknown names |
| `inference.py` | Adapt tokenizer, checkpoint and generation interfaces. Return text, completion status and stop reason |
| `calculator.py` | Reuse the [rational arithmetic evaluator](../src/alignment/sources/math.py) and separate computation from dialogue handling |
| `tools/` | Local clock and unit conversion tools |
| `server.py` | Serve the page and API, manage sessions and cancel requests |

### Call contract

Calls retain the calculator's existing JSON format. The runtime generates request IDs and records the origin of each call. External input cannot grant permissions.

```json
{"tool":"calculator","arguments":{"expression":"17*23"}}
```

The tool returns `{"result":"391"}`. The runtime validates the result and returns a response that separates the displayed answer from the execution record.

```json
{"request_id":"b8f25630320d4f1f99062a5bf305c9d1","status":"ok","answer":"391","route":"rule","tool_call":{"tool":"calculator","arguments":{"expression":"17*23"},"result":"391"},"stop_reason":"tool_result"}
```

- `status` is one of `ok`, `clarify`, `error` or `truncated`. Responses without a tool call set `tool_call` to `null`.
- `route` distinguishes rule-based calls (`rule`), conversation (`chat`), clarification (`clarify`) and future model-selected calls (`model`). JSON in a normal chat reply never triggers execution.
- Tool failures end the turn with an explanation and an error code such as `invalid_arguments` or `timeout`. The model cannot invent a replacement result. Generation at the token limit returns `truncated` and incomplete calls are discarded.

## Session and execution boundaries

- **Session state** keeps recent complete exchanges and one pending request per session. Accept a matching clarification only on the next turn. Clear pending arguments on cancellation, topic change, completion or reset.
- **Context** includes role tokens and uses the actual tokenizer. Initially reserve 128 of the 512 tokens for generation, leaving 384 for input. Preserve system instructions, the current question and required results. Remove the oldest complete exchanges first. If the input still exceeds the limit, ask for a shorter request. Rule-based replies consume no generation tokens.
- **Tools** run only when allowed by the registry. The calculator retains the 160-character limit and rejects duplicate keys, extra fields, unsupported operators and division by zero. Tool outputs are data and cannot initiate another call. Default logs capture only request ID, model, route, tool, latency and status.

## Extension plan

| Stage | Capability | Integration point |
| --- | --- | --- |
| MCP | A client adapter for allowed external tools, with names scoped by service, deadlines and response size limits | Registry and executor |
| Retrieval and memory | Fit source-attributed passages into the remaining token budget. Require separate consent for persistent memory and support inspection and deletion | Context management |
| Model selection of tools and multi-step tasks | Validate model proposals through the same checks. Bound total steps and elapsed time, and detect repeated calls | Router and runtime |

External writes are disabled by default. Future write operations require confirmation of the target and arguments. Consider tool-specific fine-tuning only if autonomous calling evaluations show a need.

## Acceptance tests

1. **Rule tests** cover parentheses, fractions, negative numbers, division by zero, oversized expressions, missing arguments, session isolation and false triggers on identifiers. [Automated tests](../tests/test_agents.py) cover expected results and rejected calls. Invalid arguments are blocked before invocation. Division by zero detected during evaluation returns an error.
2. **End-to-end tests** compare the model alone, rule-assisted operation and future autonomous calling on the same held-out prompts. Report tool selection accuracy, argument accuracy, false invocation rate, final answer accuracy and latency separately. Score explicit arithmetic and word problems separately.
3. **Chat regression tests** reuse the [existing suites](sft.en.md#evaluation) with fixed weights and decoding settings for each model. Check greetings, extraction, follow-up questions and natural stopping. Inspect every new unintended call. Credit rule-assisted answers only to the system.
