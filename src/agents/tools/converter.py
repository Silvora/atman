"""单位换算按维度分组，使用精确分数，避免引入浮点误差。"""

from fractions import Fraction
import re

from ..calculator import format_number
from ..registry import Tool, ToolError


UNITS = {}
for dimension, scales in {
    "length": {"千米|公里|km": 1000, "米|m": 1, "厘米|cm": "1/100", "毫米|mm": "1/1000"},
    "mass": {"吨|t": 1000, "千克|公斤|kg": 1, "斤": "1/2", "克|g": "1/1000", "毫克|mg": "1/1000000"},
    "duration": {"天": 86400, "小时|时|h": 3600, "分钟|分|min": 60, "秒|s": 1},
    "volume": {"升|l": 1, "毫升|ml": "1/1000"},
}.items():
    for aliases, factor in scales.items():
        for alias in aliases.split("|"):
            UNITS[alias] = (dimension, Fraction(factor))

NUMBER = r"-?[0-9]{1,16}(?:\.[0-9]{1,10})?"
UNIT = "|".join(sorted(UNITS, key=len, reverse=True))
QUERY = re.compile(rf"(?:请问|请|帮我)?(?:把|将)?({NUMBER})({UNIT})"
                   rf"(?:等于|是|转换为|转换成|换算成|换算为|换成|转为|转|=|多少|几)(?:多少|几)?({UNIT})", re.I)


def match(text):
    found = QUERY.fullmatch(text)
    if found:
        return {"value": found[1], "from": found[2], "to": found[3]}


def validate(args):
    if (set(args) != {"value", "from", "to"} or not all(isinstance(v, str) for v in args.values())
            or not re.fullmatch(NUMBER, args["value"])
            or any(args[k].lower() not in UNITS for k in ("from", "to"))):
        raise ToolError("invalid_arguments", "不支持该数值或单位。")
    if UNITS[args["from"].lower()][0] != UNITS[args["to"].lower()][0]:
        raise ToolError("incompatible_units", "请使用同一类单位，例如千米和米。")


def convert(args):
    source = UNITS[args["from"].lower()][1]
    target = UNITS[args["to"].lower()][1]
    value = Fraction(args["value"]) * source / target
    return format_number(str(value)) + " " + args["to"]


CONVERTER = Tool("convert", validate, convert, lambda s: bool(re.fullmatch(
    rf"-?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)? ({UNIT})", s, re.I)), True)
