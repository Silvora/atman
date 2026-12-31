# Atman Agent 技术架构

中文 · [English](agents.en.md) · [项目首页](../README.md)

S 和 M 共用一套 Agent 与执行环境。通过命令行或网页发起任务，按需开启模型选工具、角色协作、搜索、知识库与长期记忆。

## 快速开始

### 网页

```bash
bash scripts/agent_web.sh --distilled-tools --device cuda
```

默认监听 `0.0.0.0:8765`。在可信内网打开 `http://服务器内网IP:8765`，开启 **Agent**，直接选择 S 或 M，无需令牌。`0.0.0.0` 是监听地址，不是浏览器访问地址。仅本机使用或通过 SSH 转发时加 `--host 127.0.0.1`，打开 [Atman](http://127.0.0.1:8765)。

展开“已调用”查看工具参数和结果。可用 `--device cpu` 或 `--device cuda` 指定设备。切换模式或模型时开始新对话，已加载的权重由服务复用。服务最多保留 64 个内存会话，空闲 30 分钟后失效。

默认用强化学习模型对话。选择 **M · 蒸馏** 或 **S · 蒸馏**，普通对话、RAG 和 `/auto` 都使用所选蒸馏模型，无需额外参数。Agent 直接读取 `outputs/checkpoints/distill_{m,s}/best.pt`，无需导出 ONNX。

`--distilled-tools` 让使用强化学习模型的会话也能用同规格蒸馏模型执行 `/auto` 及其恢复任务。显式工具命令不加载模型。单请求使用独立 KV 缓存，不跨会话复用。

未设置 `ATMAN_API_TOKEN` 时，前后台启动均免令牌，仅接受本机和私网 IPv4（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`）的直接连接。能连上的设备都可以使用推理和已授权工具，MCP 写入仍需逐次确认。请用防火墙限制可信设备，不要通过反向代理或端口映射对公网开放。

可选认证：启动前设置 `ATMAN_API_TOKEN`（24–256 个非空白可见 ASCII 字符），所有 `/api/` 请求都需要 `Authorization: Bearer <令牌>`。网页按需提示输入，仅在内存中保留。`unset ATMAN_API_TOKEN` 后重启可恢复免令牌模式。令牌不保护静态文件，也不加密 HTTP。`GET /api/health` 检查权重状态，不触发推理。

也可在 `web/` 下继续运行 `serve .`。网页会用地址栏中的主机名连接同一台服务器的 8765 端口。静态页面默认使用 3000 端口，其他端口需在启动 Agent 时用 `--web-port` 指定。关闭 Agent 后，浏览器独立运行已导出的 ONNX 模型。

可以试试 `现在几点？`（默认北京时间）、`纽约现在几点？` 和 `2.5 公里等于多少米？`。本地工具支持四则运算、日期时间以及长度、质量、时长和容量换算。Agent 对话使用贪心解码，默认最多生成 128 个 token，网页可设上限为 448。停止普通对话会丢弃本轮输入和回答。已经提交的记忆修改仍会保留。

### 可选的 MCP 只读工具

在项目根目录安装依赖。后两条命令分别用于命令行测试和启动网页。

```bash
python -m pip install -r requirements.txt
bash scripts/agent.sh s --mcp-root docs --prompt '/files'
bash scripts/agent_web.sh --mcp-root docs --mcp-fetch
```

在网页开启 **Agent**，S 和 M 均可使用。每轮输入一条命令。

| 输入 | 作用 |
| --- | --- |
| `/mcp` | 查看本地已授权的工具 |
| `/files` 或 `列出文件` | 列出授权目录中的子目录和文档 |
| `/read agents.md` 或 `读取文件 agents.md` | 显示文档原文 |
| `/mcp files.read_file {"path":"agents.md"}` | 通过工具名和 JSON 参数读取同一文档 |
| `/fetch https://example.com/` 或 `读取网页 https://example.com/` | 读取公开网页的标题、最终网址和正文 |

网页获取默认关闭。单独启用时加上 `--mcp-fetch` 即可。命令行可运行 `bash scripts/agent.sh m --mcp-fetch --prompt '/fetch https://example.com/'`，对话中也可输入 `/mcp web.fetch {"url":"https://example.com/"}`。

服务器只读取指定网址，支持公网 HTTPS 域名的 443 端口，最多跳转 3 次，每次重新校验解析地址。请求不携带 Cookie，不登录、不执行 JavaScript。仅接受 HTML 和纯文本，下载和解压后的大小均限 1 MiB。正文超过 24 KiB 时截取前段并标注。网址会显示在调用记录中，请勿传入带密钥的链接。网页内容直接展示，不进入后续模型对话。

默认关闭文件访问。内置服务支持 Linux 和 macOS，接受相对路径，只读 UTF-8 的 `.md` 和 `.txt` 文档，单份上限 24 KiB。隐藏文件、链接和上级目录均不可访问。未设置令牌时，能访问服务的人都能调用已启用的工具，请只共享专用文档目录。MCP 结果只在本轮展示，不写入模型历史，也不会触发后续调用。

接入其他可信的 [stdio 服务](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)时，两个脚本都支持 `--mcp-config .local/mcp.json`。下面的配置示例只开放第二个服务的目录查询。

```json
{"manuals":{"command":["python","-B","-m","src.harness.mcp.filesystem","docs"],"read_only_tools":["list_files"]}}
```

输入 `/mcp manuals.list_files {"path":"."}` 即可验证。`files`、`web` 和 `search` 是内置服务保留名。每次调用在项目根目录启动独立进程，初始化后获取[工具定义](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)，检查只读声明和参数，再执行一次。只接收不超过 24 KiB 的文本，搜索限时 14 秒，网页获取限时 12 秒，其他 MCP 调用限时 5 秒，额外预留 3 秒回收进程。外部程序拥有启动账号的权限，只读声明无法限制程序本身的行为，请仅配置可信程序。

### MCP 逐次审批

下面的命令启用本地功能，不开放联网搜索：

```bash
bash scripts/agent_web.sh --distilled-tools --device cuda --memory --knowledge docs --mcp-root docs --mcp-config configs/mcp.example.json
```

[示例配置](../configs/mcp.example.json)启用独立待办服务，`--all` 不会自动启用它。`read_only_tools` 直接读取，`approval_tools` 每次确认，两份名单不得重复。审批工具必须声明 `destructiveHint=false`。声明不是安全沙箱，只配置可信程序。

| 输入 | 行为 |
| --- | --- |
| `/mcp todo.list_tasks` | 查看最近 50 条待办 |
| `/mcp todo.add_task {"title":"核对资料"}` | 确认后创建 |
| `/mcp todo.complete_task {"task_id":1}` | 确认后标记完成 |

网页点击确认或拒绝；交互命令行回复 `/approve 编号` 或 `/deny 编号`，不使用单次 `--prompt`。编号只在原会话下一轮有效，120 秒后失效；不会自动重试。返回 `outcome_unknown` 时先查询外部状态。`.local/todo.sqlite3` 由使用该配置的客户端共享，不是个人记忆。

### 搜索、知识库、记忆与多步任务

安装 MCP 依赖后，运行 `bash scripts/agent_web.sh --all` 或 `bash scripts/agent.sh m --all`。默认文档和知识库均使用 `docs/`。可通过 `--mcp-root` 更换共享目录，通过 `--knowledge` 单独指定知识库。`--all` 不会切换模型，需要时另加 `--distilled-tools`。只在可信网络中共享可公开的资料。

| 输入 | 作用 |
| --- | --- |
| `/search PyTorch` 或 `搜索 PyTorch` | 最多返回五条结果，包含标题、链接及可用摘要 |
| `/rag 词表有多少项` 或 `知识库 词表有多少项` | 检索相关原文，标明文件和行号 |
| `/rag /read pretraining.md \| 词表有多少项？` | 通过 MCP 只读这一份文档，按当次内容回答 |
| `/remember 我的代号是海星` 或 `记住 我的代号是海星` | 显式保存一条记忆 |
| `/edit 1 我的代号是海风` | 更新本人编号 1 的记忆 |
| `/prefer 风格=简洁` · `/preferences` · `/unprefer 风格` | 设置、查看、移除默认回答偏好 |
| `/memory` · `/recall 代号` · `/forget 1` | 列表、按关键词查找、按编号删除 |
| `/plan 搜索 PyTorch` | 搜索、读取首条结果的项目官网或结果链接、摘录关键句 |
| `/plan 12*3 \| 上一步+4` | 连续计算，结果为 40 |

**联网搜索**。开启 `--mcp-search` 后，关键词会发送给 GitHub 仓库搜索和 Crossref 论文标题搜索。服务超时或限流时，保留可用结果并说明失败来源。通用网页搜索可使用 `--searxng https://search.example.org/search`，将示例地址换成自己的公网 HTTPS [SearXNG JSON 接口](https://docs.searxng.org/dev/search_api.html)，此时只向该接口发送查询。请勿搜索私密内容。

**混合检索**。`--knowledge docs` 启动时索引 UTF-8 Markdown 和 TXT。单文件最多 1 MiB，合计最多 4 MiB、5000 个目录项、20000 个片段；文件修改后重启。BM25 和 TF-IDF 余弦检索各取前 24 段，融合排名，按短语、数值和相关度重排去重，最多返回 3 段。网页或 JSON 的 `retrieval` 可查看来源和排名。生成内容不能核实为连续原文时显示原始片段，引用不保证理解正确。

可加 `--rag-embeddings outputs/checkpoints/rl_s/best.pt` 将 TF-IDF 换为本机 Atman 词向量均值，在 CPU 上计算。它不是专用句向量模型，建议先用自己的资料对比两种模式。不会下载权重或把文档发给外部服务。

**单文件问答**只需 `--mcp-root docs`。先用 `/files` 查看文件，再用 `/rag /read 相对路径 | 问题`。每次读取最多 24 KiB，不扩展到其他文件，不写入会话或长期索引。可用双引号限定名称。API 的 `citations` 仅包含实际展示的原文和出处；`no_evidence` 表示没有匹配依据。

**长期记忆**。`--memory` 仅按显式命令保存、修改或删除。普通对话最多使用两条相关记忆，工具和 RAG 不读取记忆或偏好。每个空间最多 64 条，每条 200 字，明文存放在 `.local/memory.sqlite3`。命令行独立；网页按浏览器凭证隔离，S 和 M 共享。清理浏览器存储后服务器记录仍保留。请勿保存密钥。

偏好选项为语言（中文、英文、中英双语）、风格（简洁、详细、通俗、正式）、格式（段落、列表、表格）。同一项再次设置会覆盖。偏好通过提示词生效，不保证模型严格遵循。

**多步任务**支持用空格和竖线分隔步骤，例如 `/plan 搜索 PyTorch | 读取第2条 | 摘要`。只给出搜索目标时，读取失败可改选下一条候选链接。指定名次时严格遵守该选择。文档和网页内容只能用作数据。

### 命令行与 Python

在项目根目录运行[命令行脚本](../scripts/agent.sh)。路由支持中文请求和纯算式。

```bash
bash scripts/agent.sh m --prompt '计算 17×23，只写数字' --json
bash scripts/agent.sh s --device cpu
```

交互模式下输入 `/reset` 清空会话，`/quit` 退出。首次普通对话会按规格加载 `outputs/checkpoints/rl_{s,m}/best.pt`，也可以用 `--checkpoint` 指定同规格权重。设备默认依次选择 CUDA、MPS、CPU。生成上限默认为 128，可用 `--max-new-tokens` 调整。

每个 Python 实例对应一个会话。以下示例无需模型权重。

```python
from src.agents.agent import Agent

agent = Agent("s")
print(agent.ask("算总价，每件 12 元")["answer"])  # 需要买几件？
print(agent.ask("3 件")["answer"])              # 36 元
print(agent.ask("上一题的结果是什么？")["answer"])  # 36 元
```

紧接计算的结果追问直接复用上一轮工具值。内置计算与换算工具默认等待 2 秒，超时后丢弃迟到结果，已经运行的只读函数可能稍后才结束。

## 任务与协作

在项目根目录执行下列命令即可验证协作与断点恢复。S、M 都能使用这组命令。

```bash
bash scripts/agent.sh m --prompt '/team 12*3 | 上一步米换算成厘米' --json
bash scripts/agent.sh m --prompt '/pause 12*3 | 上一步+4'
bash scripts/agent.sh m --prompt '/resume'
```

| 输入 | 行为 |
| --- | --- |
| `/team 12*3 \| 上一步米换算成厘米` | 计算角色给出 36，复核后交给换算角色，得到 3600 厘米 |
| `/auto 三盒各有十二支笔，一共有几支？` | 模型根据目标、工具结果与错误反馈逐步选择本地工具，需要模型权重 |
| `/auto 全程是1.25，换成米是多少？` | 先追问原单位，在同一会话回复 `千米` 得到 `1250 米` |
| `/auto 先算8乘90，再减去120，最后把结果从秒换算成分钟` | 明确的本地步骤按顺序执行，结果为 `10 分钟` |
| `/pause 12*3 \| 上一步+4` | 执行第一步并保存任务。也可在 `/pause` 后接 `/team` 或 `/auto` |
| `/tasks` | 列出当前客户端和规格下的任务 |
| `/resume 编号` | 从最近一次保存的步骤继续。只有一个任务时可省略编号 |
| `/discard 编号` | 删除指定任务 |

**协作**使用规则驱动的计算、换算、日期时间和复核角色。协调器分派子任务，复核算式、单位关系或日期格式后再交接。角色共享执行预算，无需额外加载权重。换算只接收整数或有限小数。复核能检查工具返回值，无法保证题意理解正确。

**自主决策**仅在 `/auto` 中解析模型调用。每次接受一个完整 JSON 动作，例如 `{"tool":"calculator","arguments":{"expression":"12*3"}}`。明确的单步请求会核对参数并直接结束。普通对话中出现的 JSON 不会触发工具。模型仅能选择计算、时间和换算，即使启用了 `--all` 也无权访问文件、网络、MCP 或记忆。

**任务检查**：能逐段解析的明确步骤走本地计划（`source: rule`）；其余由模型提议（`source: model`）。收到 `finish` 时检查可识别的步骤数、数值交接和目标单位，缺步骤或交接错误会返回错误。检查不能证明题意理解正确。模型单独评测和教师回放不使用新增的规则计划或完成检查，权限和预算不变。

**执行与恢复**每次运行限时 35 秒，每个任务最多完成 4 步、纠错 2 次、调用工具 6 次、请求模型决策 6 次。决策生成总预算为 512 token，每次上限为 128，并受用户设置的更小上限约束。截断或越权的请求直接停止。对可纠正的参数错误，模型可以根据错误码重新选择动作。重复的已完成调用会被拦截。

在命令行按 Ctrl+C 或在网页点击“停止”可暂停正在执行的本地任务。执行未结束的只读调用可能仍在运行，恢复时只跳过已保存的步骤。任务次数和 token 预算随任务保留。恢复时重新计时。涉及文件、网页或搜索的计划仅支持取消，外部结果不保存到任务库。

CLI 和网页把本地任务的目标、步骤和预算以明文保存到 `.local/tasks.sqlite3`。浏览器使用本地随机凭证，与 CLI 和另一种模型规格隔离。清空对话会保留未完成的任务。每个空间最多 8 项，完成后移除，超过 24 小时未更新的记录在下次访问时清理。进程意外退出后，最长等待 90 秒即可重新接管。浏览器禁用存储或直接使用默认 Python 实例时，恢复仅限当前会话。请勿输入敏感信息。

**动态重规划**。试试 `/auto 每箱有8瓶，3箱共有多少瓶，再减去5，最后乘2`。首段由模型提参，后续步骤按真实结果核对。提前结束或参数不符时，仅在剩余步骤能明确解析为依赖上一步的本地运算时接管（`source: replan`）。保留已成功步骤与原预算，不重试越权请求，不自动批准外部工具。第一步理解错误仍可能影响后续结果。

## Agent Benchmark

```bash
bash scripts/benchmark.sh agent both 0,1   # 两张卡分别评测 S、M
bash scripts/benchmark.sh agent m 0        # 单卡评测 M
bash scripts/benchmark.sh agent both cpu   # CPU 顺序评测
bash scripts/benchmark.sh model both 0,1   # 单独测 22 类基础对话任务
bash scripts/benchmark.sh distill both 0,1 # 同题复测工具与对话
bash scripts/benchmark.sh system both 0,1  # 本地系统验收，包含 MCP 工具测试
bash scripts/benchmark.sh int8 both cpu    # CPU 浮点与部分 INT8 对比
```

默认从 [benchmark.json](../configs/benchmark.json) 读取 RL 的 `best.pt`，前台运行，不更新权重。单卡、CPU 或 MPS 下 `both` 依次运行。报告写入 `outputs/experiments/{agent,model}_{s,m}.json`，成功后才替换同名文件。对比其他权重前可更改 `output_dir` 保留基线。

[32 道本地工具题](../data/eval/agent_zh.jsonl)包括计算 8 题、换算 8 题、时间 6 题、多步 6 题和故障恢复 4 题。每题向 `/auto` 传入用户问题，不提供参考动作或答案。时钟固定为 UTC 2026-01-15 16:30；故障题首次合法执行会返回 `tool_failed`。不启用网络、MCP 或长期记忆。

| 指标 | 如何计分 |
| --- | --- |
| 首轮决策 | 分开统计 JSON 对象、调用格式、工具选择和参数正确率，重试不改首轮成绩。 |
| 任务成功 | 正常结束、结果正确且实际调用顺序及参数符合参考轨迹。加法、乘法允许交换两项。 |
| 主动结束与恢复 | 14 道规则自动结束题不计模型 `finish`。未实际执行或未触发故障时，对应比率为 `null`。 |
| 效率 | 记录耗时、生成 token、模型决策次数和工具尝试次数，耗时不含加载权重。 |

**2026-12-29 基线：** S、M 首轮分别有 28/32、31/32 条 JSON 对象，均沿用了请求字段，符合 `tool` 和 `arguments` 调用格式的都是 0/32。没有进入工具执行阶段，不能由此判断工具本身的正确率。普通规则路由不计入自主调用成绩。

**动态工具蒸馏：** [本地完整任务](distillation.md)为 S 18/32、M 27/32。`system` 另测 20 项本地功能，包括混合规划、混合检索、偏好隔离和 MCP 逐次审批；两种规格均通过。P50/P95 为这组任务的延迟，不是并发吞吐量。

`--int8` 仅支持 CPU，按通道动态量化前馈层的门控与上投影，不改写磁盘权重。抽测 S 的工具题从 4/8 降至 2/8，M 保持 6/8；两款模型的 9 道对话题均少答对 1 道，建议保留默认浮点。三种新报告分别保存在 `outputs/experiments/{distill,system,int8}/`。

## 代码结构

| 目录 | 职责 |
| --- | --- |
| [src/model](../src/model/) | S、M 的模型结构、规格与参数校验 |
| [src/pretraining](../src/pretraining/) | 分词、编码、预训练与文本续写 |
| [src/alignment](../src/alignment/) | SFT 和 DPO 数据处理与训练 |
| [src/benchmarks](../src/benchmarks/) | 对话与 Agent 评测、评分和报告 |
| [src/reasoning](../src/reasoning/) | 强化学习数据、奖励计算与训练 |
| [src/agents](../src/agents/) | 识别意图、规划下一步、分派角色、复核结果、检索知识与维护提示词 |
| [src/harness](../src/harness/) | 推理、上下文、会话与任务管理、权限、预算、执行记录、工具与 MCP |
| [src/api](../src/api/) | 命令行、HTTP 接口、模型复用与请求取消 |
| [src/utils](../src/utils/) | 对话编码、批量生成、训练配置、后台任务与输出目录管理 |
| [src/web](../src/web/) | 将训练权重导出为浏览器可加载的 ONNX 模型 |
| [web](../web/) | 静态页面、浏览器推理库和已导出模型。在这里运行 `serve .` |

使用 `--json` 或展开网页中的执行记录。单次工具调用见 `tool_call`，多步响应的 `steps` 包含角色、来源、参数和结果，`events` 记录完成、复核、错误和耗时，`usage` 给出调用及预算消耗。暂停时返回 `status=paused` 和 `task_id`。

[运行时测试](../tests/test_harness.py)使用预设模型回复验证协议、恢复与拒绝路径。真实模型的工具选择准确率需使用对应的权重另行测量。
