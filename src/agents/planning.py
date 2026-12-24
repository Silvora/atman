"""从明确的用户目标生成有界计划。工具输出只能用作已确定步骤的数据。"""

import json
import re
from time import monotonic

from ..harness.context import terms
from ..harness.mcp.fetch import FetchError, parse_url
from ..harness.permissions import LOCAL, READ
from ..harness.registry import ToolError
from ..harness.runtime import Action, Runtime
from ..harness.session import TaskStore
from ..harness.tools.calculator import format_number
from ..harness.trace import record
from .autonomy import AutoPlanner
from .router import route
from .team import Team


SEARCH = "mcp.search.search_web"
FETCH = "mcp.web.fetch"
MAX_STEPS = 4
TIME_BUDGET = 35


def search_result(raw):
    data = json.loads(raw)
    items = data["items"]
    lines = []
    for idx, item in enumerate(items, 1):
        site = "\n项目官网 " + item["site"] if item.get("site") else ""
        lines.append(f"{idx}. [{item['source']}] {item['title']}\n{item['url']}{site}\n{item['snippet']}")
    if not lines:
        lines.append("没有找到符合条件的公开结果。")
    if data["failed"]:
        lines.append("暂不可用的搜索源  " + "、".join(data["failed"]))
    return items, "\n\n".join(lines)


def summarize(text, query):
    """按查询相关性抽取原句，避免将外部页面当作模型指令。"""
    header, _, body = text.partition("\n\n")
    if len(header) > 300:
        header, body = "", text
    if not body:
        header, body = "", text
    keys = terms(query)
    chunks = [line.strip()[:240] for line in re.split(r"\n|(?<=[。！？])|(?<=\.)\s+", body) if len(line.strip()) >= 8]
    unique = list(dict.fromkeys(chunks))
    unique.sort(key=lambda line: -len(terms(line) & keys))
    return (header + "\n\n" if header else "") + "正文摘录\n" + "\n".join(unique[:3] or [body[:240]])


def steps(goal, *, team=False):
    parts = [p.strip() for p in re.split(r"\s+\|\s+|，然后|，再", goal)]
    if len(parts) == 1:
        first = route(parts[0])
        if first.tool == SEARCH:
            parts.extend(["读取第1条", "摘要"])
        elif first.tool in (FETCH, "mcp.files.read_file"):
            parts.append("摘要")
        elif first.route == "chat":
            raise ToolError("invalid_plan", "请指定任务，例如 /plan 搜索 PyTorch 或 /plan 12*3 | 上一步+4")
    if not all(parts) or len(parts) > MAX_STEPS or len(set(parts)) != len(parts):
        raise ToolError("invalid_plan", "计划最多 4 步，不能有空步骤或重复步骤。")
    # 在网络访问前预检整个计划。禁止上一步的计算值进入搜索、URL 或外部服务参数。
    previous = ""
    for index, step in enumerate(parts, 1):
        if step == "摘要" and previous in (FETCH, "mcp.files.read_file"):
            previous = "extract"
        elif re.fullmatch(r"读取第[1-5]条", step) and previous == SEARCH:
            previous = FETCH
        else:
            name = route(step.replace("上一步", "1" if team else "(1)")).tool
            if "上一步" in step:
                if previous != "calculator" or not (name == "calculator" or team and name == "convert"):
                    raise ToolError("invalid_plan", "上一步应为数值，且只能用于计算或协作换算。")
            if name not in READ and name not in LOCAL:
                raise ToolError("invalid_plan", f"第 {index} 步不支持，请使用明确的只读工具命令。")
            previous = name
    return parts


class Plan:
    def __init__(self, state):
        self.team = Team() if state["mode"] == "team" else None
        self.parts = steps(state["goal"], team=bool(self.team))
        placeholder = "1" if self.team else "(1)"
        self.local = all(route(part.replace("上一步", placeholder)).tool in LOCAL for part in self.parts)
        if self.team and not self.local:
            raise ToolError("forbidden", "协作仅支持本地计算、换算和日期时间。")
        # 仅单一搜索目标允许改选候选页。显式指定的名次必须严格遵守。
        self.auto_search = route(state["goal"]).tool == SEARCH and not re.search(r"\s\|\s|，然后|，再", state["goal"])
        self.rank = 0
        self.query = self.raw = ""
        self.items = []

    def done(self, state):
        return len(state["steps"]) == len(self.parts)

    def next(self, state, budget):
        completed = state["steps"]
        step = self.parts[len(completed)]
        if step == "摘要":
            return Action("extract", {})
        pick = re.fullmatch(r"读取第([1-5])条", step)
        if pick:
            rank = int(pick[1]) - 1 + self.rank
            if rank >= len(self.items):
                raise ToolError("no_result", "没有对应序号的搜索结果。")
            item = self.items[rank]
            url = item.get("site") or item["url"]
            try:
                parse_url(url)
            except FetchError as exc:
                raise ToolError("fetch_failed", str(exc)) from None
            return Action(FETCH, {"url": url})
        if "上一步" in step:
            previous = completed[-1]
            value = previous["result"]
            if previous["tool"] != "calculator" or not re.fullmatch(r"-?\d+(?:/\d+)?", value):
                raise ToolError("invalid_plan", "上一步需要是计算结果。")
            if self.team and route(step.replace("上一步", "1")).tool == "convert":
                value = format_number(value)
                if "/" in value:
                    raise ToolError("invalid_plan", "换算需要有限小数或整数。")
                step = step.replace("上一步", value)
            else:
                step = step.replace("上一步", f"({value})")
        decision = route(step)
        if not decision.tool:
            raise ToolError("invalid_plan", "无法解析该步骤。")
        if self.team:
            return self.team.delegate(decision.tool, step)
        return Action(decision.tool, decision.arguments)

    def observe(self, state, action, raw):
        self.raw = raw
        if self.team:
            start = monotonic()
            self.team.reviewer.verify(action, raw)
            record(state, "verified", start, role="reviewer", tool=action.tool)
        if action.tool == SEARCH:
            self.query = action.arguments["query"]
            self.items, self.raw = search_result(raw)
        return self.raw

    def extract(self):
        return summarize(self.raw, self.query)

    def recover(self, state, code):
        if self.auto_search and code == "fetch_failed" and self.rank + 1 < len(self.items):
            self.rank += 1
            return True
        return self.local and code == "tool_failed" and not state["error"]

    def answer(self, state):
        if self.team:
            return self.team.answer(state["steps"])
        last = state["steps"][-1]
        if last["tool"] == "calculator":
            return format_number(last["result"])
        return self.raw or last["result"]


def execute(runtime, mode, value, generate, cancel):
    def factory(state):
        return AutoPlanner(generate, runtime.registry) if state["mode"] == "auto" else Plan(state)

    return runtime.run(mode, value, factory, seconds=TIME_BUDGET, max_steps=MAX_STEPS, cancel=cancel)


def run(goal, registry, trace, cancel=None):
    """保留原先的计划调用接口。"""
    reply = execute(Runtime(registry, TaskStore("m")), "plan", goal, None, cancel)
    trace.extend(reply.get("steps", []))
    if reply["status"] != "ok":
        raise ToolError(reply["stop_reason"], reply["answer"])
    return reply["answer"]
