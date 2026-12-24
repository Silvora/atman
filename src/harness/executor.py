"""限时执行只读工具，支持在等待时取消。"""

from threading import Event, Thread
from time import monotonic


class ToolError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def execute(tool, args, timeout, budget, cancel):
    if cancel and cancel.is_set():
        raise ToolError("cancelled", "已取消工具调用。")
    # MCP 启动子进程需要额外时间。超时后丢弃迟到结果，不重试。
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

    timeout = tool.timeout or timeout
    deadline = monotonic() + (timeout if budget is None else min(timeout, budget))
    if budget is not None and budget <= 0:
        raise ToolError("timeout", "工具调用超时。")
    Thread(target=run, daemon=True).start()
    while not done.is_set():
        if cancel and cancel.is_set():
            raise ToolError("cancelled", "已取消工具调用。")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ToolError("timeout", "工具调用超时。")
        done.wait(min(0.1, remaining) if cancel else remaining)
    if monotonic() > deadline:
        raise ToolError("timeout", "工具调用超时。")
    if error is not None:
        raise error
    return result
