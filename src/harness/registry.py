"""本地只读工具的注册与调用边界。注册由应用完成，输入不能更改权限。"""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

from .executor import ToolError, execute


@dataclass(frozen=True)
class Tool:
    name: str
    validate: Callable[[dict], None]
    handle: Callable[[dict], str]
    valid_result: Callable[[str], bool]
    read_only: bool
    timeout: float | None = None


class Registry:
    def __init__(self, timeout=2.0):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("工具超时必须为有限正数")
        self.timeout = timeout
        self._tools = {}
        # 待审批的 MCP 服务不属于可执行工具集，Runtime 和模型均不可直接调用。
        self.approval_tools = {}

    def register(self, tool: Tool):
        if not tool.name or tool.name in self._tools or tool.name in self.approval_tools:
            raise ValueError("工具名为空或已注册")
        if tool.read_only is not True:
            raise ValueError("仅允许注册只读工具")
        if tool.timeout is not None and (not isfinite(tool.timeout) or tool.timeout <= 0):
            raise ValueError("工具超时必须为有限正数")
        self._tools[tool.name] = tool

    def names(self):
        return tuple(self._tools)

    def execute(self, name, arguments, *, budget=None, cancel=None):
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError("unknown_tool", "工具未注册。")
        if not isinstance(arguments, dict):
            raise ToolError("invalid_arguments", "工具参数必须是对象。")
        args = arguments.copy()
        tool.validate(args)
        return execute(tool, args, self.timeout, budget, cancel)


def build_registry(servers=()):
    # 在注册时才加载工具实现，避免注册表与工具定义互相导入。
    from .mcp import client
    from .tools.calculator import CALCULATOR
    from .tools.clock import CLOCK
    from .tools.converter import CONVERTER

    registry = Registry()
    for tool in (CALCULATOR, CLOCK, CONVERTER):
        registry.register(tool)
    client.register(registry, servers)
    return registry
