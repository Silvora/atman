"""供离线评测和蒸馏复用：固定时钟、一次性故障和动作等价判定。"""

import ast
from dataclasses import replace
from functools import partial

from ..registry import Registry, ToolError
from .calculator import CALCULATOR, normalize_expression, validate
from .clock import CLOCK, read_clock
from .converter import CONVERTER


class LocalTools(Registry):
    """每题一个本地工具集，不访问外网、文件、MCP 或用户会话。"""

    def __init__(self, instant, fail_once=False):
        super().__init__()
        self.fail_once = fail_once
        self.fault_triggered = False
        clock = replace(CLOCK, handle=partial(read_clock, instant=instant))
        for tool in (CALCULATOR, CONVERTER, clock):
            self.register(replace(tool, handle=partial(self.handle, tool)))

    def handle(self, tool, args):
        # 只有合法调用进入执行器后才注入一次故障，参数错误仍由工具自己报告。
        if self.fail_once and not self.fault_triggered:
            self.fault_triggered = True
            raise ToolError("tool_failed", "本次调用暂时失败。")
        return tool.handle(args)


def expression_key(node):
    """允许加法、乘法交换左右项，不把碰巧得到相同结果的算式当作正确提参。"""
    if isinstance(node, ast.BinOp):
        parts = expression_key(node.left), expression_key(node.right)
        if isinstance(node.op, (ast.Add, ast.Mult)):
            parts = tuple(sorted(parts))
        return type(node.op).__name__, *parts
    return (ast.dump(node),)


def calculation_key(args):
    validate(args)
    return expression_key(ast.parse(normalize_expression(args['expression']), mode='eval').body)


def matches(tool, arguments, reference):
    if tool != reference['tool']:
        return False
    expected = reference['arguments']
    if tool != 'calculator':
        return arguments == expected
    try:
        return calculation_key(arguments) == calculation_key(expected)
    except (ToolError, SyntaxError, ValueError, RecursionError):
        return False
