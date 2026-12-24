"""权限来自宿主的执行模式，模型输出不能指定权限、来源或角色。"""

from .executor import ToolError


LOCAL = frozenset(("calculator", "datetime", "convert"))
READ = frozenset(("mcp.files.list_files", "mcp.files.read_file", "mcp.search.search_web", "mcp.web.fetch"))
POLICIES = {"auto": LOCAL, "team": LOCAL, "plan": LOCAL | READ | {"extract"}}


def authorize(mode, tool, registry):
    if tool not in POLICIES[mode]:
        raise ToolError("forbidden", "此任务没有使用该工具的权限。")
    if tool != "extract" and tool not in registry.names():
        raise ToolError("unknown_tool", f"请先启用 {tool}。")
