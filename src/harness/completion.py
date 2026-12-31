"""校验已执行的轨迹。模型的 finish 只是结束请求，不是成功凭证。"""

from dataclasses import dataclass
from fractions import Fraction
import re

from .registry import ToolError
from .tools.calculator import normalize_expression
from .tools.converter import UNITS


def uses_result(previous, current):
    """按数值而非子串检查交接，例如 1/4 与 0.25 相等，但 2 不是 12。"""
    value = Fraction(previous["result"].split()[0])
    if current["tool"] == "convert":
        return value == Fraction(current["arguments"]["value"])
    expr = normalize_expression(current["arguments"]["expression"]).replace(" ", "")
    if value.denominator != 1 and re.search(rf"(?<![\d.]){value}(?![\d.])", expr):
        return True
    return any(value == Fraction(part) for part in re.findall(r"(?<![\d.)])-?(?:\d+(?:\.\d*)?|\.\d+)", expr))


@dataclass(frozen=True)
class Completion:
    minimum_steps: int
    target: str | None
    source: str | None

    def verify(self, steps):
        if len(steps) < self.minimum_steps:
            raise ToolError("incomplete_task", f"只完成了 {len(steps)}/{self.minimum_steps} 步，请用 /plan 明确列出各步。")
        for previous, current in zip(steps, steps[1:]):
            if previous["tool"] == "datetime" or current["tool"] == "datetime":
                continue
            if (self.minimum_steps > 1 or current["tool"] == "convert") and not uses_result(previous, current):
                raise ToolError("broken_handoff", "后续计算没有使用上一步的真实结果，请用 /plan 指定步骤。")
            if previous["tool"] == current["tool"] == "convert":
                if UNITS[previous["arguments"]["to"].lower()] != UNITS[current["arguments"]["from"].lower()]:
                    raise ToolError("wrong_unit", "连续换算的前后单位不一致。")
        if not self.target:
            return
        last = steps[-1]
        if last["tool"] != "convert":
            raise ToolError("incomplete_task", f"尚未完成到{self.target}的换算。")
        args = last["arguments"]
        if UNITS[args["to"].lower()] != UNITS[self.target.lower()]:
            raise ToolError("wrong_unit", "最终结果的单位与请求不符。")
        first = next(s for s in steps if s["tool"] == "convert")
        if self.source and UNITS[first["arguments"]["from"].lower()] != UNITS[self.source.lower()]:
            raise ToolError("wrong_unit", "换算的原单位与输入不符。")
