"""只读四则运算，内部使用精确分数。"""

import ast
from fractions import Fraction
import re

from ...alignment.sources.math import equation_value
from ..registry import Tool, ToolError


def normalize_expression(expression):
    return expression.translate(str.maketrans("×÷−（）＋－＊／", "*/-()+-*/")).strip()


def validate(arguments):
    expression = arguments.get("expression")
    if set(arguments) != {"expression"} or not isinstance(expression, str) or len(expression) > 160:
        raise ToolError("invalid_arguments", "请提供一个不超过 160 个字符的算式。")
    expr = normalize_expression(expression)
    if not re.fullmatch(r"[0-9+*/(). -]+", expr):
        raise ToolError("invalid_arguments", "只支持数字、括号和四则运算。")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ToolError("invalid_arguments", "请检查算式中的数字、括号和运算符。") from None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub)):
            raise ToolError("invalid_arguments", "只支持加、减、乘、除。")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if isinstance(node.right, ast.Constant) and node.right.value == 0:
                raise ToolError("division_by_zero", "除数不能为零。")


def calculate(arguments):
    try:
        value = equation_value("x=" + normalize_expression(arguments["expression"]))
    except ZeroDivisionError:
        raise ToolError("division_by_zero", "除数不能为零。") from None
    except (ValueError, SyntaxError):
        raise ToolError("invalid_arguments", "算式无效。") from None
    return str(value)


def valid_number(text):
    return bool(re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", text))


CALCULATOR = Tool("calculator", validate, calculate, valid_number, read_only=True)


def format_number(result):
    """有限小数精确显示，循环小数保留分数，避免浮点舍入。"""
    value = Fraction(result)
    denominator = value.denominator
    if denominator == 1:
        return result
    places = 0
    for factor in (2, 5):
        count = 0
        while denominator % factor == 0:
            denominator //= factor
            count += 1
        places = max(places, count)
    if denominator != 1:
        return result
    digits = str(abs(value.numerator) * 10**places // value.denominator).zfill(places + 1)
    return ("-" if value < 0 else "") + digits[:-places] + "." + digits[-places:]
