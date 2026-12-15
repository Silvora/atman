"""本地只读工具的注册与调用边界。注册由应用完成，输入不能更改权限。"""

from dataclasses import dataclass
from math import isfinite
from threading import Event, Thread
from typing import Callable


class ToolError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Tool:
    name: str
    validate: Callable[[dict], None]
    handle: Callable[[dict], str]
    valid_result: Callable[[str], bool]
    read_only: bool


class Registry:
    def __init__(self, timeout=2.0):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("工具超时必须为有限正数")
        self.timeout = timeout
        self._tools = {}

    def register(self, tool: Tool):
        if not tool.name or tool.name in self._tools:
            raise ValueError("工具名为空或已注册")
        if tool.read_only is not True:
            raise ValueError("仅允许注册只读工具")
        self._tools[tool.name] = tool

    def execute(self, name, arguments):
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError("unknown_tool", "工具未注册。")
        if not isinstance(arguments, dict):
            raise ToolError("invalid_arguments", "工具参数必须是对象。")
        args = arguments.copy()
        tool.validate(args)

        # 仅接受本地可信、执行量有限的只读函数。超时后丢弃迟到结果，不重试。
        done = Event()
        result = error = None

        def run():
            nonlocal result, error
            try:
                result = tool.handle(args)
                if not isinstance(result, str) or not tool.valid_result(result):
                    error = ToolError("invalid_result", "工具返回的数据格式无效。")
            except ToolError as exc:
                error = exc
            except Exception:
                error = ToolError("tool_failed", "工具执行失败。")
            finally:
                done.set()

        Thread(target=run, daemon=True).start()
        if not done.wait(self.timeout):
            raise ToolError("timeout", "工具调用超时。")
        if error is not None:
            raise error
        return result
