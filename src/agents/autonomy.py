"""模型每轮只提议一个本地动作。最终答案取自工具，模型文本没有执行权限。"""

import json

from ..harness.mcp.client import unique_object
from ..harness.permissions import LOCAL
from ..harness.registry import ToolError
from ..harness.runtime import Action
from ..harness.tools.calculator import format_number
from .prompts import AUTO, message
from .router import route


def parse_action(reply):
    if not reply["stopped"]:
        raise ToolError("truncated_call", "模型未完整生成工具调用。")
    try:
        data = json.loads(reply["answer"], object_pairs_hook=unique_object)
        if not isinstance(data, dict):
            raise ValueError
        if set(data) == {"finish"} and data["finish"] is True:
            return None
        if set(data) != {"tool", "arguments"} or not isinstance(data["tool"], str):
            raise ValueError
        args = data["arguments"]
        if not isinstance(args, dict) or not all(isinstance(v, str) and len(v) <= 160 for v in args.values()):
            raise ValueError
        json.dumps(data, ensure_ascii=False).encode()
    except (ValueError, TypeError, RecursionError):
        raise ToolError("invalid_call", "模型没有生成有效的工具请求。") from None
    return Action(data["tool"], args, role="planner", source="model")


class AutoPlanner:
    local = True

    def __init__(self, generate, registry):
        self.generate = generate
        self.tools = sorted(LOCAL.intersection(registry.names()))

    def done(self, state):
        return state.get("finished", False)

    def next(self, state, budget):
        previous = [{k: step[k] for k in ("tool", "arguments", "result")} for step in state["steps"]]
        request = {"目标": state["goal"], "可用工具": self.tools, "已完成": previous, "错误": state["error"]}
        if state.get("failed_action"):
            request["待修正"] = state["failed_action"]
        prompt = json.dumps(request, ensure_ascii=False, separators=(",", ":")).replace("<|", "＜|")
        reply = budget.generate(self.generate, [message("system", AUTO), message("user", prompt)])
        action = parse_action(reply)
        if action is None and not previous:
            raise ToolError("invalid_call", "缺少可用的工具结果。")
        # 能精确解析的单步任务由规则交叉检查，防止模型擅自改写数字或单位。
        expected = route(state["goal"])
        if (expected.tool in LOCAL and action is not None and action.tool in LOCAL
                and (action.tool != expected.tool or action.arguments != expected.arguments)):
            raise ToolError("mismatched_call", "工具调用和原问题不一致。")
        return action

    def observe(self, state, action, raw):
        if route(state["goal"]).tool in LOCAL:
            state["finished"] = True
        return raw

    def recover(self, state, code):
        return code in {"invalid_arguments", "incompatible_units", "invalid_call", "mismatched_call",
                        "division_by_zero", "tool_failed", "repeated_call"}

    def answer(self, state):
        step = state["steps"][-1]
        value = step["result"]
        if step["tool"] == "calculator":
            return format_number(value) + route(state["goal"]).unit
        return value
