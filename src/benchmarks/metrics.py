"""只在生成结束后核对参考轨迹。首次决策、实际执行和最终答案分别计分。"""

from collections import Counter
import json

from ..agents.autonomy import parse_action
from ..harness.mcp.client import unique_object
from ..harness.permissions import LOCAL
from ..harness.registry import ToolError
from ..harness.tools.verification import matches


def decision(reply):
    """解析模型原始决策，不把重试后的成功调用当成首轮选择。"""
    info = {k: reply[k] for k in ("generated_tokens", "stopped", "stop_reason")}
    try:
        action = parse_action(reply)
    except ToolError as exc:
        # 能写 JSON 不代表会调用工具。仅保留可诊断的格式特征，不执行或落盘原始错答。
        info.update(error=exc.code, format="invalid_json" if reply["stopped"] else "truncated")
        if reply["stopped"]:
            try:
                obj = json.loads(reply["answer"], object_pairs_hook=unique_object)
                json.dumps(obj, allow_nan=False)
            except (ValueError, RecursionError):
                return info
            if isinstance(obj, dict):
                info["format"] = "request_fields" if {"目标", "可用工具"}.intersection(obj) else "other_object"
                if isinstance(obj.get("tool"), str) and obj["tool"] in LOCAL:
                    info["tool"] = obj["tool"]
            else:
                info["format"] = "non_object"
        return info
    if action is None:
        return {**info, "format": "finish", "finish": True}
    return {**info, "format": "call", "tool": action.tool, "arguments": action.arguments}


def score(case, result, decisions, *, rule_stop, fault_triggered):
    actions, steps = case["actions"], result.get("steps", [])
    first = decisions[0] if decisions else {}
    ok = result["status"] == "ok" and result["stop_reason"] == "auto_complete"
    correct = ok and result["answer"] == case["expected"]
    path = len(steps) == len(actions) and all(
        step["source"] == "model" and matches(step["tool"], step["arguments"], action)
        for step, action in zip(steps, actions)
    )
    finish = bool(ok and decisions and decisions[-1].get("finish"))
    success = correct and path and (rule_stop or finish) and (not case.get("fail_once") or fault_triggered)
    valid = first.get("format") == "call" and first["tool"] in LOCAL
    return {
        "first_json_object": first.get("format") in {"call", "finish", "other_object", "request_fields"},
        "first_call_valid": valid,
        "first_tool_correct": first.get("tool") == actions[0]["tool"],
        "first_arguments_correct": valid and matches(first["tool"], first["arguments"], actions[0]),
        "path_correct": path, "answer_correct": correct, "task_success": success,
        # 明确的单步任务由规则自动结束，不给模型记分，也不计入分母。
        "model_finish": None if rule_stop else finish,
        "recovered": success if result.get("usage", {}).get("recoveries") else None,
        "fault_recovered": success if fault_triggered else None,
    }


def rate(passed, total):
    return {"passed": passed, "total": total, "rate": round(passed / total, 4) if total else None}


def summarize(rows):
    metrics = {}
    for name in rows[0]["scores"]:
        values = [row["scores"][name] for row in rows if row["scores"][name] is not None]
        metrics[name] = rate(sum(values), len(values))
    calls = sum(row["usage"]["attempts"] for row in rows)
    metrics["tool_execution"] = rate(sum(len(row["steps"]) for row in rows), calls)
    return {
        "cases": len(rows), **metrics,
        "faults_triggered": sum(row["fault_triggered"] for row in rows),
        "first_formats": dict(Counter(row["decisions"][0]["format"] if row["decisions"] else "none" for row in rows)),
        "stop_reasons": dict(Counter(row["stop_reason"] for row in rows)),
        "mean_ms": round(sum(row["elapsed_ms"] for row in rows) / len(rows), 1),
        "mean_generated_tokens": round(sum(row["usage"]["tokens"] for row in rows) / len(rows), 2),
        "tool_attempts": calls, "model_decisions": sum(row["usage"]["decisions"] for row in rows),
    }
