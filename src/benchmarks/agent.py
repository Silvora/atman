"""通过真实 /auto 路径评测本地工具调用。参考动作和答案只用于题集校验与评分。"""

from datetime import datetime, timedelta
import json
from time import monotonic

from ..agents.agent import Agent
from ..agents.planning import MAX_STEPS, TIME_BUDGET
from ..agents.router import route
from ..harness.inference import Inference
from ..harness.mcp.client import unique_object
from ..harness.permissions import LOCAL
from ..harness.registry import ToolError
from ..harness.tools.calculator import format_number
from ..harness.tools.verification import LocalTools
from .metrics import decision, score, summarize
from .report import metadata, write_report


class RecordedInference(Inference):
    """保留 Inference 类型，沿用 Harness 的逐次生成预算与取消机制。"""

    last_only = False

    def __call__(self, messages, **kwargs):
        reply = super().__call__(messages, **kwargs)
        self.decisions.append(decision(reply))
        return reply


def validate_case(case, tools):
    if not all(isinstance(case[key], str) and case[key].strip() for key in ("id", "category", "expected")):
        raise ValueError("缺少题号、类别或答案")
    message, = case["messages"]
    goal = message["content"]
    if (message["role"] != "user" or not isinstance(goal, str) or not goal.strip()
            or goal != goal.strip() or len(goal) > 4096 or "\n" in goal or "\r" in goal):
        raise ValueError("必须提供一条单行用户请求")
    actions = case["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_STEPS or type(case.get("fail_once", False)) is not bool:
        raise ValueError("无效的动作数量或故障选项")
    rule = route(goal)
    if rule.tool in LOCAL and actions != [{"tool": rule.tool, "arguments": rule.arguments}]:
        raise ValueError("参考动作与明确单步请求冲突")
    for i, action in enumerate(actions):
        if set(action) != {"tool", "arguments"} or action in actions[:i]:
            raise ValueError("动作格式错误或重复")
        value = tools.execute(action["tool"], action["arguments"])
    if actions[-1]["tool"] == "calculator":
        value = format_number(value) + rule.unit
    if value != case["expected"]:
        raise ValueError(f"参考轨迹返回 {value!r}，与预期答案不一致")
    return goal


def load_cases(suite, instant):
    cases, ids, goals = [], set(), set()
    tools = LocalTools(instant)
    for number, line in enumerate(suite.read_text(encoding="utf-8").splitlines(), 1):
        try:
            case = json.loads(line, object_pairs_hook=unique_object)
            goal = validate_case(case, tools)
            if case["id"] in ids or goal in goals:
                raise ValueError("题号或问题重复")
        except (TypeError, ValueError, KeyError, ToolError) as exc:
            raise ValueError(f"{suite}:{number} 无效的 Agent 评测题：{exc}") from exc
        ids.add(case["id"])
        goals.add(goal)
        cases.append(case)
    if not cases:
        raise ValueError("Agent 评测题集为空")
    return cases


def evaluate_case(case, model, instant):
    goal = case["messages"][0]["content"]
    tools = LocalTools(instant, case.get("fail_once", False))
    model.decisions = []
    agent = Agent(size=model.size, generate=model, registry=tools, model_only=True)
    started = monotonic()
    result = agent.ask("/auto " + goal)
    elapsed = round((monotonic() - started) * 1000, 1)
    if result["status"] == "paused" or result["stop_reason"] == "cancelled":
        raise KeyboardInterrupt
    if result["route"] != "auto" or result["stop_reason"] in {"inference_error", "task_store", "memory_error"}:
        raise RuntimeError(f'{case["id"]}: {result["answer"]}')
    # 超出上下文时 Agent 返回错误而没有执行报告，仍计作失败，不能从分母剔除。
    usage = result.get("usage", {"attempts": 0, "decisions": len(model.decisions), "recoveries": 0,
                                  "tokens": sum(d["generated_tokens"] for d in model.decisions)})
    rule_stop = route(goal).tool in LOCAL
    scores = score(case, result, model.decisions, rule_stop=rule_stop, fault_triggered=tools.fault_triggered)
    return {
        **case, "scores": scores, "rule_stop": rule_stop, "fault_triggered": tools.fault_triggered,
        "decisions": model.decisions, "elapsed_ms": elapsed, "usage": usage,
        "answer": result["answer"], "status": result["status"], "stop_reason": result["stop_reason"],
        "steps": result.get("steps", []), "events": result.get("events", []),
    }


def run(*, size, checkpoint, suite, output, device, max_new_tokens, clock_utc):
    instant = datetime.fromisoformat(clock_utc)
    if instant.utcoffset() != timedelta(0):
        raise ValueError("clock_utc 必须是带 UTC 时区的固定时间")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 128:
        raise ValueError("Agent 每次决策的生成上限应在 1 到 128 之间")
    cases = load_cases(suite, instant)
    model = RecordedInference(size, checkpoint, device, max_new_tokens)
    model.load()
    meta = {
        **metadata(checkpoint, suite, max_new_tokens, model.device), **model.metadata,
        "size": size, "mode": "auto", "clock_utc": clock_utc, "max_steps": MAX_STEPS,
        "timeout_seconds": TIME_BUDGET,
    }
    rows = []
    for i, case in enumerate(cases, 1):
        row = evaluate_case(case, model, instant)
        rows.append(row)
        print(f'[{size.upper()} {i}/{len(cases)}] {case["id"]}  {row["stop_reason"]}  {row["elapsed_ms"]} ms', flush=True)
    summary = write_report(output, meta, rows, summarize)
    for key, label in (("first_json_object", "首轮 JSON 对象"), ("first_call_valid", "首轮调用格式正确"),
                       ("first_tool_correct", "首轮选对工具"),
                       ("first_arguments_correct", "首轮参数正确"), ("answer_correct", "最终答对"),
                       ("task_success", "完整任务成功")):
        metric = summary[key]
        print(f'[{size.upper()}] {label}：{metric["passed"]}/{metric["total"]} ({metric["rate"]:.1%})')
    print(output)
