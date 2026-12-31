"""模型每轮只提议一个本地动作。最终答案取自工具，模型文本没有执行权限。"""

import json

from ..harness.mcp.client import unique_object
from ..harness.permissions import LOCAL
from ..harness.registry import ToolError
from ..harness.runtime import Action
from ..harness.tools.calculator import format_number
from ..harness.tools.verification import matches
from .goals import bind_result, SEQUENCE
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

    def __init__(self, generate, registry, completion=None, tail=()):
        self.generate = generate
        self.tools = sorted(LOCAL.intersection(registry.names()))
        self.completion = completion
        self.tail = tail

    def done(self, state):
        return state.get("finished", False)

    def next(self, state, budget):
        previous = [{k: step[k] for k in ("tool", "arguments", "result")} for step in state["steps"]]
        goal = state["goal"]
        bound = None
        if self.tail:
            if not previous:
                # 首步只给出当前子目标，避免模型把后面待用的数字混进第一步。
                goal = SEQUENCE.split(goal, maxsplit=1)[0]
            else:
                bound = route(bind_result(self.tail[len(previous)-1], previous[-1]))
                if bound.tool not in ("calculator", "convert"):
                    raise ToolError("invalid_plan", "无法安全代入上一步的结果。")
                if state.get("replanned"):
                    return Action(bound.tool, bound.arguments, source="replan")
        request = {"目标": goal, "可用工具": self.tools, "已完成": previous, "错误": state["error"]}
        if state.get("failed_action"):
            request["待修正"] = state["failed_action"]
        prompt = json.dumps(request, ensure_ascii=False, separators=(",", ":")).replace("<|", "＜|")
        reply = budget.generate(self.generate, [message("system", AUTO), message("user", prompt)])
        action = parse_action(reply)
        if bound:
            expected = {"tool": bound.tool, "arguments": bound.arguments}
            if action is None:
                raise ToolError("incomplete_task", "还有未执行的子目标。")
            if action.tool in LOCAL and not matches(action.tool, action.arguments, expected):
                raise ToolError("mismatched_call", "提议与当前子目标不符。")
        if self.tail and not previous and action and action.tool == "datetime":
            raise ToolError("mismatched_call", "后续计算需要数值结果。")
        if action is None and not previous:
            raise ToolError("invalid_call", "缺少可用的工具结果。")
        if action is None and self.completion:
            self.completion.verify(previous)
        # 能精确解析的单步任务由规则交叉检查，防止模型擅自改写数字或单位。
        expected = route(state["goal"])
        if (expected.tool in LOCAL and action is not None and action.tool in LOCAL
                and (action.tool != expected.tool or action.arguments != expected.arguments)):
            raise ToolError("mismatched_call", "工具调用和原问题不一致。")
        return action

    def observe(self, state, action, raw):
        if self.tail and len(state["steps"]) == len(self.tail):
            self.completion.verify([*state["steps"], {"tool": action.tool, "arguments": action.arguments, "result": raw}])
            state["finished"] = True
        elif route(state["goal"]).tool in LOCAL:
            state["finished"] = True
        return raw

    def recover(self, state, code):
        if (self.tail and state["steps"] and not state.get("replanned") and
                code in {"incomplete_task", "mismatched_call", "invalid_call", "repeated_call", "tool_failed"}):
            # 只改未完成的后缀，复用原预算与检查点；权限错误和超时绝不触发替代执行。
            state["replanned"] = True
            return True
        return code in {"invalid_arguments", "incompatible_units", "invalid_call", "mismatched_call",
                        "division_by_zero", "tool_failed", "repeated_call"}

    def answer(self, state):
        step = state["steps"][-1]
        value = step["result"]
        if step["tool"] == "calculator":
            return format_number(value) + route(state["goal"]).unit
        return value
