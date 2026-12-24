# Atman Agent 技术架构

中文 · [English](agents.en.md) · [项目首页](../README.md)

S 和 M 共用一套 Agent 与执行环境。通过命令行或网页发起任务，按需开启模型选工具、角色协作、搜索、知识库与长期记忆。

## 快速开始

### 网页

```bash
bash scripts/agent_web.sh
```

打开 [Atman](http://127.0.0.1:8765)，开启 **Agent**，选择 S 或 M。展开“已调用”查看工具参数和结果。服务默认监听本机，可通过 SSH 转发 8765 端口。可用 `--device cpu` 或 `--device cuda` 指定设备。切换模式或模型时开始新对话，已加载的权重由服务复用。服务最多保留 64 个内存会话，空闲 30 分钟后失效。

在可信局域网中，可运行 `bash scripts/agent_web.sh --host 192.168.1.10`，将示例 IP 换成服务器的内网地址，然后访问 `http://192.168.1.10:8765`。服务没有登录验证，请勿开放到公网。

也可在 `web/` 下继续运行 `serve .`。网页会用地址栏中的主机名连接同一台服务器的 8765 端口。静态页面默认使用 3000 端口，其他端口需在启动 Agent 时用 `--web-port` 指定。关闭 Agent 后，浏览器独立运行已导出的 ONNX 模型。

可以试试 `现在几点？`（默认北京时间）、`纽约现在几点？` 和 `2.5 公里等于多少米？`。本地工具支持四则运算、日期时间以及长度、质量、时长和容量换算。Agent 对话使用贪心解码，默认最多生成 128 个 token，网页可设上限为 448。停止普通对话会丢弃本轮输入和回答。已经提交的记忆修改仍会保留。

### 可选的 MCP 只读工具

在项目根目录安装依赖。后两条命令分别用于命令行测试和启动网页。

```bash
python -m pip install -r requirements-mcp.txt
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

默认关闭文件访问。内置服务支持 Linux 和 macOS，接受相对路径，只读 UTF-8 的 `.md` 和 `.txt` 文档，单份上限 24 KiB。隐藏文件、链接和上级目录均不可访问。网页没有登录验证，所有能访问服务的人都能调用已启用的工具，请只共享专用文档目录。MCP 结果只在本轮展示，不写入模型历史，也不会触发后续调用。

接入其他可信的 [stdio 服务](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)时，两个脚本都支持 `--mcp-config .local/mcp.json`。下面的配置示例只开放第二个服务的目录查询。

```json
{"manuals":{"command":["python","-B","-m","src.harness.mcp.filesystem","docs"],"read_only_tools":["list_files"]}}
```

输入 `/mcp manuals.list_files {"path":"."}` 即可验证。`files`、`web` 和 `search` 是内置服务保留名。每次调用在项目根目录启动独立进程，初始化后获取[工具定义](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)，检查只读声明和参数，再执行一次。只接收不超过 24 KiB 的文本，搜索限时 14 秒，网页获取限时 12 秒，其他 MCP 调用限时 5 秒，额外预留 3 秒回收进程。外部程序拥有启动账号的权限，只读声明无法限制程序本身的行为，请仅配置可信程序。

### 搜索、知识库、记忆与多步任务

安装 MCP 依赖后，运行 `bash scripts/agent_web.sh --all` 或 `bash scripts/agent.sh m --all`。默认文档和知识库均使用 `docs/`。可通过 `--mcp-root` 更换共享目录，通过 `--knowledge` 单独指定知识库。网页没有登录验证，只在可信网络中共享可公开的资料。

| 输入 | 作用 |
| --- | --- |
| `/search PyTorch` 或 `搜索 PyTorch` | 最多返回五条结果，包含标题、链接及可用摘要 |
| `/rag 词表有多少项` 或 `知识库 词表有多少项` | 检索相关原文，标明文件和行号 |
| `/remember 我的代号是海星` 或 `记住 我的代号是海星` | 显式保存一条记忆 |
| `/memory` · `/recall 代号` · `/forget 1` | 列表、按关键词查找、按编号删除 |
| `/plan 搜索 PyTorch` | 搜索、读取首条结果的项目官网或结果链接、摘录关键句 |
| `/plan 12*3 \| 上一步+4` | 连续计算，结果为 40 |

**联网搜索**。开启 `--mcp-search` 后，关键词会发送给 GitHub 仓库搜索和 Crossref 论文标题搜索。服务超时或限流时，保留可用结果并说明失败来源。通用网页搜索可使用 `--searxng https://search.example.org/search`，将示例地址换成自己的公网 HTTPS [SearXNG JSON 接口](https://docs.searxng.org/dev/search_api.html)，此时只向该接口发送查询。请勿搜索私密内容。

**本地知识库**。使用 `--knowledge docs` 在启动时索引 UTF-8 的 Markdown 和 TXT 文档。修改后重启生效。单文件最多 1 MiB，合计最多 4 MiB、5000 个目录项、20000 个片段。使用二值词频的 BM25 变体检索至多三段原文，按实际 token 预算裁剪参考资料。模型摘录必须能在原文中连续匹配并包含相关词，否则展示原始片段。没有命中时明确提示。原文匹配只能核对出处，仍需判断内容是否回答了问题。

**长期记忆**。开启 `--memory` 后，仅通过明确的保存和删除命令修改记忆。普通对话最多使用两条相关记忆，工具请求不会附加记忆。记录以明文存放在 `.local/memory.sqlite3`，每个空间最多 64 条，每条 200 个字符。命令行独立存储。浏览器按页面来源与接口地址保存随机访问凭证，S 和 M 跨新对话共享。清理浏览器存储前请先删除不需要的记忆，丢失凭证后无法通过网页找回，但记录仍留在服务器。请勿保存密钥。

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
| `/pause 12*3 \| 上一步+4` | 执行第一步并保存任务。也可在 `/pause` 后接 `/team` 或 `/auto` |
| `/tasks` | 列出当前客户端和规格下的任务 |
| `/resume 编号` | 从最近一次保存的步骤继续。只有一个任务时可省略编号 |
| `/discard 编号` | 删除指定任务 |

**协作**使用规则驱动的计算、换算、日期时间和复核角色。协调器分派子任务，复核算式、单位关系或日期格式后再交接。角色共享执行预算，无需额外加载权重。换算只接收整数或有限小数。复核能检查工具返回值，无法保证题意理解正确。

**自主决策**仅在 `/auto` 中解析模型调用。每次接受一个完整 JSON 动作，例如 `{"tool":"calculator","arguments":{"expression":"12*3"}}`。完成时模型发出 `{"finish":true}`，程序返回最后一项工具结果。明确的单步请求会核对参数并直接结束。普通对话中出现的 JSON 不会触发工具。模型仅能选择计算、时间和换算，即使启用了 `--all` 也无权访问文件、网络、MCP 或记忆。建议单独评测模型选工具和参数的准确率。

**执行与恢复**每次运行限时 35 秒，每个任务最多完成 4 步、纠错 2 次、调用工具 6 次、请求模型决策 6 次。决策生成总预算为 512 token，每次上限为 128，并受用户设置的更小上限约束。截断或越权的请求直接停止。对可纠正的参数错误，模型可以根据错误码重新选择动作。重复的已完成调用会被拦截。

在命令行按 Ctrl+C 或在网页点击“停止”可暂停正在执行的本地任务。执行未结束的只读调用可能仍在运行，恢复时只跳过已保存的步骤。任务次数和 token 预算随任务保留。恢复时重新计时。涉及文件、网页或搜索的计划仅支持取消，外部结果不保存到任务库。

CLI 和网页把本地任务的目标、步骤和预算以明文保存到 `.local/tasks.sqlite3`。浏览器使用本地随机凭证，与 CLI 和另一种模型规格隔离。清空对话会保留未完成的任务。每个空间最多 8 项，完成后移除，超过 24 小时未更新的记录在下次访问时清理。进程意外退出后，最长等待 90 秒即可重新接管。浏览器禁用存储或直接使用默认 Python 实例时，恢复仅限当前会话。请勿输入敏感信息。

## 代码结构

| 目录 | 职责 |
| --- | --- |
| [src/agents](../src/agents/) | 识别意图、规划下一步、分派角色、复核结果、检索知识与维护提示词 |
| [src/harness](../src/harness/) | 推理、上下文、会话与任务管理、权限、预算、执行记录、工具与 MCP |
| [src/api](../src/api/) | 命令行、HTTP 接口、模型复用与请求取消 |

使用 `--json` 或展开网页中的执行记录。单次工具调用见 `tool_call`，多步响应的 `steps` 包含角色、来源、参数和结果，`events` 记录完成、复核、错误和耗时，`usage` 给出调用及预算消耗。暂停时返回 `status=paused` 和 `task_id`。

[运行时测试](../tests/test_harness.py)使用预设模型回复验证协议、恢复与拒绝路径。真实模型的工具选择准确率需使用对应的权重另行测量。
