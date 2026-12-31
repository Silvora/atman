"""MCP stdio：只读白名单与逐次审批白名单独立，默认不启用任何写操作。"""

import asyncio
from dataclasses import dataclass, field
from functools import partial
import json
import os
from pathlib import Path
import re
import sys

from ..inference import ROOT
from ..registry import Tool, ToolError


NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_BYTES = 24 * 1024
DEADLINE = 5


@dataclass(frozen=True)
class Service:
    name: str
    command: tuple[str, ...]
    tools: tuple[str, ...]
    deadline: float = field(default_factory=lambda: DEADLINE)
    approval_tools: tuple[str, ...] = ()


def add_options(parser):
    parser.add_argument("--all", action="store_true", help="启用文档、网页、搜索、知识库和长期记忆")
    parser.add_argument("--mcp-search", action="store_true", help="启用 GitHub 和 Crossref 搜索")
    parser.add_argument("--searxng", help="改用指定的公网 HTTPS SearXNG JSON 搜索接口")
    parser.add_argument("--knowledge", type=Path, help="本地知识库目录")
    parser.add_argument("--rag-embeddings", type=Path, help="用本地 Atman best.pt 的词向量替换默认 TF-IDF 向量")
    parser.add_argument("--memory", action="store_true", help="允许显式保存和召回长期记忆")
    parser.add_argument("--mcp-fetch", action="store_true", help="启用公开 HTTPS 网页读取，默认关闭")
    parser.add_argument("--mcp-root", type=Path, help="允许只读访问的文档目录，默认关闭")
    parser.add_argument("--mcp-config", type=Path, help="受信任的本地 MCP stdio 服务配置")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 字段重复")
    return obj


def services(root=None, config=None, *, fetch=False, search=False, searxng=None):
    if root is None and config is None and not fetch and not search and searxng is None:
        return ()
    try:
        import mcp.client.stdio  # 仅在显式启用 MCP 时才依赖 SDK。
    except ImportError:
        raise ValueError("请先执行 python -m pip install -r requirements.txt") from None

    result = {}
    if search or searxng is not None:
        command = (sys.executable, "-B", "-m", "src.harness.mcp.search")
        if searxng is not None:
            from .fetch import parse_url
            parse_url(searxng)
            if "?" in searxng or "#" in searxng:
                raise ValueError("SearXNG 接口地址不能包含查询参数或片段。")
            command += (searxng,)
        result["search"] = Service("search", command, ("search_web",), deadline=14)
    if fetch:
        command = (sys.executable, "-B", "-m", "src.harness.mcp.fetch")
        result["web"] = Service("web", command, ("fetch",), deadline=12)
    if root is not None:
        path = Path(root).resolve()
        if not path.is_dir() or path == path.parent or not hasattr(os, "O_NOFOLLOW"):
            raise ValueError("请指定有效的文档子目录，内置服务需要 Linux 或 macOS。")
        info = path.stat()
        command = (sys.executable, "-B", "-m", "src.harness.mcp.filesystem",
                   str(path), str(info.st_dev), str(info.st_ino))
        result["files"] = Service("files", command, ("list_files", "read_file"))
    if config is not None:
        data = json.loads(Path(config).read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        if not isinstance(data, dict) or not data:
            raise ValueError("MCP 配置应为非空服务映射。")
        for name, entry in data.items():
            if (not NAME.fullmatch(name) or name in ("files", "web", "search") or not isinstance(entry, dict)
                    or "command" not in entry or set(entry) - {"command", "read_only_tools", "approval_tools"}):
                raise ValueError("MCP 服务名称重复或配置字段无效。")
            command = entry["command"]
            tools, gated = entry.get("read_only_tools", []), entry.get("approval_tools", [])
            if (not isinstance(command, list) or not command or not isinstance(tools, list) or not isinstance(gated, list)
                    or not (tools or gated)
                    or not all(isinstance(v, str) and v.strip() and "\x00" not in v for v in command)
                    or not all(isinstance(v, str) and NAME.fullmatch(v) for v in tools + gated)
                    or len(tools + gated) != len(set(tools + gated))):
                raise ValueError("请检查 MCP 服务启动命令；只读与审批白名单不得重复。")
            # 避免通过 shell 或其他 Python 环境运行示例服务。
            if command[0] == "python":
                command[0] = sys.executable
            result[name] = Service(name, tuple(command), tuple(tools), approval_tools=tuple(gated))
    return tuple(result.values())


def validate(args):
    if len(json.dumps(args, ensure_ascii=False, allow_nan=False).encode()) > 4096:
        raise ToolError("invalid_arguments", "MCP 参数过长。")


async def discover(session, name, args, *, approved=False):
    from jsonschema import Draft202012Validator
    from referencing import Registry

    cursor = None
    for _ in range(8):
        page = await session.list_tools(cursor=cursor)
        for tool in page.tools:
            if tool.name != name:
                continue
            # 只读声明不能代替本地白名单。拒绝缺失或矛盾的声明。
            hint = tool.annotations
            if approved:
                if not hint or hint.destructiveHint is not False:
                    raise ToolError("permission_denied", "审批工具必须显式声明为非破坏性操作。")
            elif not hint or hint.readOnlyHint is not True or hint.destructiveHint is True:
                raise ToolError("permission_denied", "服务未声明该工具为只读。")
            schema = tool.inputSchema
            validator = Draft202012Validator(schema, registry=Registry())
            if set(args) - schema.get("properties", {}).keys() or not validator.is_valid(args):
                raise ToolError("invalid_arguments", "参数与 MCP 工具定义不匹配。")
            return
        cursor = page.nextCursor
        if not cursor:
            break
    raise ToolError("unknown_tool", "服务未提供该工具。")


async def request(service, name, args, *, approved=False, cancel=None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=service.command[0], args=list(service.command[1:]), cwd=ROOT)
    # 每次调用独立初始化，退出上下文时 SDK 关闭管道并回收服务进程。
    async with asyncio.timeout(service.deadline):
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            info = await session.initialize()
            if info.capabilities.tools is None:
                raise ToolError("unknown_tool", "该服务未提供 MCP 工具。")
            await discover(session, name, args, approved=approved)
            if cancel and cancel.is_set():
                raise ToolError("cancelled", "操作已取消，未发送给工具。")
            return await session.call_tool(name, args)


def invoke(service, name, args, *, approved=False, cancel=None):
    if name not in (service.approval_tools if approved else service.tools):
        raise ToolError("permission_denied", "工具未获授权。")
    try:
        response = asyncio.run(request(service, name, args, approved=approved, cancel=cancel))
    except TimeoutError:
        raise ToolError("timeout", "MCP 服务响应超时。") from None
    except ExceptionGroup as exc:
        # SDK 的异步任务组会包装校验异常，保留可读提示，屏蔽底层服务错误。
        error = exc
        while isinstance(error, ExceptionGroup):
            error = error.exceptions[0]
        if isinstance(error, ToolError):
            raise error from None
        raise ToolError("tool_failed", "MCP 服务连接或调用失败。") from None
    except OSError:
        raise ToolError("tool_failed", "无法启动 MCP 服务，请检查服务配置。") from None
    if response.isError:
        if (service.name in ("web", "search") and len(response.content) == 1 and response.content[0].type == "text"
                and len(response.content[0].text) <= 150 and valid_result(response.content[0].text)):
            raise ToolError("fetch_failed" if service.name == "web" else "search_failed", response.content[0].text)
        if service.name == "files":
            raise ToolError("tool_failed", "读取失败，请检查相对路径、访问权限及文档格式（UTF-8、.md 或 .txt、最多 24 KiB）。")
        raise ToolError("tool_failed", "MCP 调用失败，请检查工具参数和服务状态。")
    if not response.content or any(item.type != "text" for item in response.content):
        raise ToolError("invalid_result", "仅接受 MCP 文本结果。")
    return "\n".join(item.text for item in response.content)


def valid_result(text):
    return (0 < len(text.encode()) <= MAX_BYTES
            and all(c.isprintable() or c in "\r\n\t" for c in text))


def register(registry, servers):
    for server in servers:
        for name in server.approval_tools:
            full = f"mcp.{server.name}.{name}"
            if full in registry.approval_tools or full in registry.names() or name in server.tools:
                raise ValueError("审批工具与其他工具重复。")
            registry.approval_tools[full] = server
        for name in server.tools:
            registry.register(Tool(f"mcp.{server.name}.{name}", validate, partial(invoke, server, name),
                                   valid_result, read_only=True, timeout=server.deadline + 3))
