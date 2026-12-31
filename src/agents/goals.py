"""从用户原话提取可核对的约束。这里不读题库，也不从模型回答补参数。"""

import re

from ..harness.completion import Completion
from ..harness.permissions import LOCAL
from ..harness.registry import ToolError
from ..harness.tools import converter
from ..harness.tools.calculator import format_number
from .router import Decision, route


SEQUENCE = re.compile(r"\s+\|\s+|[，,；;。]\s*(?:(?:然后|接着|最后)再?|再)[，,]?\s*")
ORDINAL = re.compile(r"第([一二三四五六七八九十]|[1-9][0-9]?)步")
CHANGE = r"(?:换算成|换算为|换成|转换成|转换为|转为|改用)"
TARGET = re.compile(rf"{CHANGE}(?:多少)?({converter.UNIT})(?![a-z])(?:表示|是多少|是多少呢|输出)?$", re.I)
SOURCE = re.compile(rf"(?:[0-9]|从)({converter.UNIT})(?![a-z])", re.I)
PRICE = re.compile(r"(?:每|一)([件个本盒袋瓶支包])[\u4e00-\u9fff]{0,8}?(\d{1,9}(?:\.\d{1,2})?)元")
OPERATORS = {"加上": "+", "加": "+", "减去": "-", "减": "-", "乘以": "*", "乘": "*", "除以": "/"}


def normalized_step(part, index):
    step = part.strip().rstrip("。?？！!")
    step = re.sub(r"^(?:请)?先", "", step) if not index else re.sub(
        r"^(?:把|将)?(?:上一步(?:的结果)?|结果|所得数值)(?:从)?", "上一步", step)
    for word, symbol in OPERATORS.items():
        step = step.replace(word, symbol)
    if index and re.fullmatch(r"[+*/\-×÷]\s*\d+(?:\.\d+)?", step):
        step = "上一步" + step
    return step


def bind_result(step, previous):
    """只允许将已执行工具的精确数值代入本地算式或换算，不拼接工具名和任意文本。"""
    target = route(step.replace("上一步", "1"))
    if (previous["tool"] not in ("calculator", "convert") or target.tool not in ("calculator", "convert")
            or re.search(r"[\d.]上一步|上一步[\d.]", step)):
        raise ToolError("invalid_plan", "上一步应为独立数值，且只能用于计算或换算。")
    value = previous["result"]
    if previous["tool"] == "convert":
        value, _, unit = value.partition(" ")
        if unit != previous["arguments"]["to"]:
            raise ToolError("review_failed", "上一步返回的单位不一致。")
        if target.tool == "convert" and converter.UNITS[unit.lower()] != converter.UNITS[target.arguments["from"].lower()]:
            raise ToolError("invalid_plan", "换算起始单位必须与上一步的输出单位一致。")
    if not re.fullmatch(r"-?\d+(?:/\d+|\.\d+)?", value):
        raise ToolError("invalid_plan", "上一步需要是计算结果。")
    if target.tool == "convert":
        value = format_number(value)
        if "/" in value:
            raise ToolError("invalid_plan", "换算需要有限小数或整数。")
    else:
        value = f"({value})"
    return step.replace("上一步", value)


def continuation(goal):
    """首段需模型提参时，只为完整、明确依赖上一步的后续子目标保留模板。"""
    parts = SEQUENCE.split(goal)
    if len(parts) < 2 or not parts[0].strip():
        return ()
    tail = tuple(normalized_step(part, i) for i, part in enumerate(parts[1:], 1))
    for step in tail:
        if ("上一步" not in step or re.search(r"[\d.]上一步|上一步[\d.]", step)
                or route(step.replace("上一步", "1")).tool not in ("calculator", "convert")):
            return ()
    return tail


def explicit_steps(goal):
    """只有每一段都能完整解析为本地动作时才走规则计划，不对自然语言片段猜参数。"""
    parts = SEQUENCE.split(goal)
    if len(parts) < 2:
        return None
    result = []
    for index, part in enumerate(parts):
        step = normalized_step(part, index)
        if route(step.replace("上一步", "1")).tool not in LOCAL:
            if "|" in goal:
                raise ToolError("invalid_plan", "请逐步列出本地计算、换算或时间查询；/auto 不能调用外部工具。")
            return None
        result.append(step)
    return " | ".join(result)


def missing_input(goal):
    """只在能确定问题类型且恰好缺一项时，保存可续答的参数。"""
    direct = route(goal)
    if direct.price is not None:
        return direct
    text = re.sub(r"[ \t]", "", goal).rstrip("。?？！!")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    price = PRICE.search(text)
    if (price and numbers == [price[2]] and re.search(r"总价|一共多少钱|总共多少钱", text)
            and not re.search(r"折|优惠|立减|运费|赠|加收|抵扣", text)
            and not re.search(r"[一二两三四五六七八九十百]+" + price[1], text[:price.start()] + text[price.end():])):
        return Decision("clarify", f"需要买几{price[1]}？", price=price[2], unit=price[1])
    target = TARGET.search(text)
    if target:
        before = text[:target.start()].rstrip("，,")
        if not numbers and not re.search(r"[零一二两三四五六七八九十百千万半]", before):
            return Decision("clarify", "请提供要换算的数值和原单位，例如 2.5 米。")
        if (len(numbers) == 1 and not re.search(r"\d\s+\d", goal)
                and (value := re.search(rf"(?<![\d./])({converter.NUMBER})$", before))):
            return Decision("clarify", f"{value[1]} 的原单位是什么？", conversion=(value[1], target[1]))


def requirements(goal, max_steps):
    """只检查明确表达的限制，不能由一次成功的无关工具调用替代目标。"""
    text = re.sub(r"[ \t]", "", goal).rstrip("。?？！!")
    if (text.startswith("/") or re.search(r"天气|气温|降水|航班|余票|票务|股价|实时行情|联网搜索|读取文件", text)
            or re.search(r"[车机船]票.*(?:还有|剩|余|能买)", text)
            or not re.search(r"[0-9一二两三四五六七八九十百千万]|算|加|减|乘|除|时间|几点|日期|几月|几号|星期|周几", text)):
        raise ToolError("unsupported_goal", "/auto 只支持本地计算、单位换算和日期时间，无法查询外部信息。")
    if re.search(r"(?:除以|÷|/)零(?:$|[，,。])", text):
        raise ToolError("division_by_zero", "除数不能为零。")
    direct = route(goal)
    if direct.tool == "convert":
        converter.validate(direct.arguments)
    minimum = len(SEQUENCE.split(goal))
    for ordinal in ORDINAL.findall(text):
        minimum = max(minimum, int(ordinal) if ordinal.isdigit() else "一二三四五六七八九十".index(ordinal) + 1)
    if minimum > max_steps:
        raise ToolError("step_limit", f"任务最多 {max_steps} 步，请拆分后执行。")
    target = TARGET.search(text)
    sources = set(SOURCE.findall(text[:target.start()])) if target else set()
    return Completion(minimum, target[1] if target else None, sources.pop() if len(sources) == 1 else None)
