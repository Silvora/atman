"""协调器只向专职 Agent 传递当前子任务及必要的数值。各角色不共享对话历史。"""

from datetime import date
from fractions import Fraction
import re

from ..harness.registry import ToolError
from ..harness.runtime import Action
from ..harness.tools import calculator, converter
from .router import route


class Specialist:
    def __init__(self, role, tool):
        self.role = role
        self.tool = tool

    def propose(self, task):
        decision = route(task)
        if decision.tool != self.tool:
            raise ToolError("invalid_plan", f"{self.role} 无法处理该子任务。")
        return Action(self.tool, decision.arguments, self.role, "team")


class Reviewer:
    """检查算式结果、量纲守恒与日期格式，任何失败均禁止向下一位 Agent 交付。"""

    def verify(self, action, value):
        args = action.arguments
        try:
            if action.tool == "calculator":
                valid = Fraction(value) == Fraction(calculator.calculate(args))
            elif action.tool == "convert":
                number, unit = value.split()
                source = converter.UNITS[args["from"].lower()]
                target = converter.UNITS[args["to"].lower()]
                valid = (unit == args["to"] and source[0] == target[0] and
                         Fraction(number) * target[1] == Fraction(args["value"]) * source[1])
            elif args["kind"] == "weekday":
                valid = bool(re.fullmatch("星期[一二三四五六日]", value))
            else:
                day = re.search(r"(\d{4})[-年](\d{2})[-月](\d{2})", value)
                valid = bool(day and value.endswith("星期" + "一二三四五六日"[date(*map(int, day.groups())).weekday()]))
                if args["kind"] == "time":
                    valid = valid and value.startswith(args["zone"] + "时间 ")
                else:
                    valid = valid and "年" in value
        except (ValueError, ZeroDivisionError):
            valid = False
        if not valid:
            raise ToolError("review_failed", "工具结果未通过复核，已停止任务。")


class Team:
    def __init__(self):
        self.agents = {name: Specialist(role, name) for name, role in
                       (("calculator", "math"), ("convert", "units"), ("datetime", "clock"))}
        self.reviewer = Reviewer()

    def delegate(self, name, task):
        if name not in self.agents:
            raise ToolError("forbidden", "协作仅支持计算、换算和日期时间。")
        return self.agents[name].propose(task)

    def answer(self, steps):
        lines = []
        for step in steps:
            value = step["result"]
            if step["tool"] == "calculator":
                value = calculator.format_number(value)
            lines.append(f"{len(lines)+1}. {value}")
        return "\n".join(lines)
