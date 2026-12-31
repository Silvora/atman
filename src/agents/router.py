"""只匹配整条请求，避免从订单、日期、代码或引用中截取算式。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from ..harness.tools.calculator import normalize_expression
from ..harness.mcp.client import NAME, unique_object
from ..harness.tools import clock, converter


@dataclass(frozen=True)
class Decision:
    route: str
    answer: str = ""
    tool: str = ""
    arguments: dict | None = None
    price: str | None = None
    unit: str = ""
    # 只保留换算所缺的槽位，不把整段聊天或模型猜测带到下一轮。
    conversion: tuple[str, str] | None = None


def calculation(expression, unit=""):
    return Decision("rule", tool="calculator", arguments={"expression": expression}, unit=unit)


TASK_COMMANDS = frozenset(("plan", "auto", "team", "pause", "resume", "tasks", "discard"))
PREFIX = re.compile(r"^(?:请)?(?:帮我)?(?:用计算器(?:计算|算)?|计算(?!机)|算一算|算算|算(?!法)|求值)(?:一下)?\s*[:：]?\s*")
SUFFIX = re.compile(r"(?:等于多少|是多少|等于几|得多少|[=＝])?\s*[?？。!！]?\s*(?:[,，]?\s*只(?:写|输出|给)(?:数字|结果|答案))?[。！]?$")
DATE = re.compile(r"(?:[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}|[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{4})")
QUANTITY = r"(?:买了?|要|共|数量为?)?([1-9][0-9]{0,8})([件个本盒袋瓶支包])?"
PRICE = re.compile(
    r"(?:(?:请)?(?:帮我)?(?:计算|算)(?:一下)?总价[,，:：]?)?"
    r"(?:每([件个本盒袋瓶支包])(?:[\u4e00-\u9fff]{1,8}?)?|单价)(?:为|是)?"
    r"((?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,2})?)元"
    rf"(?:[,，]?{QUANTITY})?"
    r"(?:[,，]?(?:一共|总共|合计|总价|总价是|总价为|需付|共)?(?:多少(?:元|钱)?|多少钱|几元|总价))?"
)
ASK_EXPRESSION = Decision("clarify", "请提供完整的四则运算式，例如 (35+7)÷6。")


def mcp_route(text):
    """只接受用户主动发出的整行命令，避免将引用或普通 JSON 当作调用。"""
    match = re.fullmatch(r"(/files|/read|/fetch|/mcp|列出文件|读取文件|读取网页)(?:[ \t:：]+([^\r\n]+))?", text)
    if not match:
        return None
    command, value = match.groups()
    if command in ("/fetch", "读取网页"):
        if not value or not re.fullmatch(r"https://\S+", value, re.I):
            return Decision("clarify", "请提供一个完整的 HTTPS 网址，例如 /fetch https://example.com/")
        return Decision("mcp", tool="mcp.web.fetch", arguments={"url": value})
    if command == "/mcp":
        if not value:
            return Decision("mcp")
        target, _, raw = value.partition(" ")
        try:
            service, name = target.split(".")
            args = json.loads(raw or "{}", object_pairs_hook=unique_object)
            if not NAME.fullmatch(service) or not NAME.fullmatch(name) or not isinstance(args, dict):
                raise ValueError
            json.dumps(args, ensure_ascii=False, allow_nan=False).encode()
        except (ValueError, RecursionError):
            return Decision("clarify", '用法示例 /mcp files.read_file {"path":"agents.md"}')
        return Decision("mcp", tool="mcp." + target, arguments=args)
    if command in ("/files", "列出文件"):
        return Decision("mcp", tool="mcp.files.list_files", arguments={"path": value or "."})
    if not value:
        return Decision("clarify", "请提供相对路径，例如 /read agents.md")
    return Decision("mcp", tool="mcp.files.read_file", arguments={"path": value})


def route(prompt, pending=None, last_result=None):
    text = prompt.strip()
    if approval := re.fullmatch(r"/(approve|deny)(?:[ \t]+(.*))?", text):
        return Decision("approval", arguments={"action": approval[1], "token": approval[2] or ""})
    command = re.fullmatch(
        r"(/auto|/team|/tasks|/pause|/resume|/discard|/search|搜索|联网搜索|/rag|知识库|/remember|记住|/memory|查看记忆|/recall|回忆|/forget|忘记|/edit|/prefer|/preferences|/unprefer|/plan|规划)"
        r"(?:[ \t:：]+([^\r\n]+))?", text)
    if command:
        name, value = command.groups()
        name = {"搜索": "search", "联网搜索": "search", "知识库": "rag", "记住": "remember",
                "查看记忆": "memory", "回忆": "recall", "忘记": "forget", "规划": "plan"}.get(name, name.lstrip("/"))
        if not value and name not in ("memory", "recall", "tasks", "resume", "preferences"):
            return Decision("clarify", "请在命令后输入内容。")
        if name == "search":
            return Decision("mcp", tool="mcp.search.search_web", arguments={"query": value})
        if name == "rag" and re.match(r"/read(?:\s|$)", value):
            path, _, query = value[5:].partition("|")
            if not path.strip() or not query.strip():
                return Decision("clarify", "用法：/rag /read 文件名.md | 你的问题")
            return Decision("rag", arguments={"path": path.strip(), "value": query.strip()})
        target = name if name in TASK_COMMANDS or name == "rag" else "memory"
        return Decision(target, arguments={"action": name, "value": value or ""})
    if command := mcp_route(text):
        return command
    if len(text) > 2048:
        return ASK_EXPRESSION if PREFIX.match(text) or re.fullmatch(r"[0-9+*/(). ×÷−（）-]+", text) else Decision("chat")
    if text.startswith(("{", "[", '"', "“", "‘", "「", "『", "`")):
        return Decision("chat")
    # 数字内部的空白不能直接合并，避免将两个数误认成一个数。
    if re.search(r"[0-9]\s+[0-9]", text):
        return ASK_EXPRESSION if PREFIX.match(text) or "总价" in text else Decision("chat")
    compact = re.sub(r"[ \t]+", "", text).rstrip("。?？！!")
    if last_result and re.fullmatch(r"(?:上一题|上次计算|刚才计算|刚才|上次换算)(?:的)?结果(?:是)?(?:多少|什么|几)", compact):
        return Decision("rule", answer=last_result)
    for name, match in (("datetime", clock.match), ("convert", converter.match)):
        arguments = match(compact)
        if arguments:
            return Decision("rule", tool=name, arguments=arguments)
    if pending is not None:
        if compact in {"取消", "算了", "不用了", "/cancel"}:
            return Decision("clarify", "已取消上一次计算。")
        if pending.conversion and compact.lower() in converter.UNITS:
            value, target = pending.conversion
            return Decision("rule", tool="convert", arguments={"value": value, "from": compact, "to": target})
        match = pending.price is not None and re.fullmatch(QUANTITY, compact)
        if match:
            count, unit = match.groups()
            if unit and pending.unit and unit != pending.unit:
                return ASK_EXPRESSION
            return calculation(f"{pending.price}*{count}", " 元")

    # 总价仅接受明确的单价和同单位的数量。优惠、运费等不能被默默忽略。
    price = PRICE.fullmatch(compact)
    if price and re.search(r"折|优惠|立减|运费|满减|赠|加收|抵扣", compact):
        return ASK_EXPRESSION
    if price and ("总价" in compact or price[3] or "多少" in compact or "几元" in compact):
        unit, amount, count, bought_unit = price.groups()
        if not count:
            return Decision("clarify", f"需要买几{unit or '件'}？", price=amount, unit=unit or "")
        if bought_unit and unit and bought_unit != unit:
            return ASK_EXPRESSION
        return calculation(f"{amount}*{count}", " 元")
    if (re.search(r"每[件个本盒袋瓶支包]|单价", text) and "元" in text
            and re.search(r"总价|多少|几元|折扣|打折|运费", text)):
        return ASK_EXPRESSION

    # 无显式计算意图时，保留日期、电话号码、单独的数字等非算式文本。
    prefix = PREFIX.match(text)
    body = text[prefix.end():] if prefix else text
    body = re.sub(r"\s+", " ", body)
    expr = normalize_expression(SUFFIX.sub("", body))
    if not prefix and (DATE.fullmatch(expr) or re.fullmatch(r"0[0-9]{2,3}-[0-9]{6,8}", expr)):
        return Decision("chat")
    if re.fullmatch(r"[0-9+*/(). %^\-]+", expr) and re.search(r"[0-9]", expr):
        if re.search(r"[0-9)] *[+*/%^\-]", expr):
            return calculation(expr)
        if prefix:
            return ASK_EXPRESSION
    if prefix and (not expr or re.search(r"[0-9]|总价|一下|器", expr)):
        return ASK_EXPRESSION
    # 应用题需要数量关系。仅有“还有几个”也可能是抄录现成字段的指令。
    if (re.search(r"[0-9一二三四五六七八九十]", text)
            and re.search(r"均分|平均|总额|一共|总共|总价|求和|借走|拿出|送给|取走|退回|又[收买]|持续|还剩", text)
            and re.search(r"多少|几[个元件套本支张颗分]|求和", text)):
        return ASK_EXPRESSION
    return Decision("chat")
