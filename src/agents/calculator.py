"""本地精确四则运算，保留独立的模型自主调用测试入口。"""

import argparse
import ast
import re
import json
from fractions import Fraction
from pathlib import Path

from ..alignment.sources.math import equation_value
from .registry import Tool, ToolError


SYSTEM = (
    '需要计算时，先只输出 {"tool":"calculator","arguments":{"expression":"算式"}}。'
    '收到工具结果后再回答。缺少数字先询问。其他请求直接回答。'
)


def message(role, content):
    return {"role": role, "content": content}


def call_text(expression):
    return json.dumps({"tool": "calculator", "arguments": {"expression": expression}},
                      ensure_ascii=False, separators=(",", ":"))


def parse_call(text):
    from ..alignment.evaluate import unique_object

    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or value.get("tool") != "calculator" or set(value) != {"tool", "arguments"}:
        return None
    arguments = value["arguments"]
    if not isinstance(arguments, dict) or set(arguments) != {"expression"}:
        return None
    expression = arguments["expression"]
    return expression if isinstance(expression, str) and 0 < len(expression) <= 160 else None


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


def result_text(expression):
    """保留原有单次模型调用协议，工具结果使用精确分数。"""
    arguments = {"expression": expression}
    try:
        validate(arguments)
        payload = {"result": calculate(arguments)}
    except ToolError:
        payload = {"error": "算式无效"}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def respond(prompt, generate):
    """只有生成完整结束的合法调用才会执行，每次请求最多执行一次。"""
    history = [message("system", SYSTEM), message("user", prompt)]
    first = generate(history)
    expression = parse_call(first["answer"]) if first["stopped"] else None
    if expression is None:
        return first
    result = result_text(expression)
    observation = json.loads(result)
    call = {"expression": expression, **observation}
    if "error" in observation:
        return {"answer": "算式无效，请提供完整的四则运算式。", "stopped": True,
                "stop_reason": "invalid_expression", "tool_call": call}
    history += [message("assistant", first["answer"]), message("tool", result)]
    final = generate(history)
    return {**final, "tool_call": call}


def main():
    import torch

    from ..alignment.data import load_sft_tokenizer
    from ..alignment.evaluate import TOKENIZER, evaluate_batch
    from ..model import AtmanLM, ModelConfig
    from ..pretraining.data import sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="支持计算器调用协议的模型检查点")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="每次助手生成的上限")
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 1:
        parser.error("请提供非空提示文本和正数生成上限")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if state["tokenizer_sha256"] != sha256_file(TOKENIZER):
        parser.error("检查点和分词器指纹不符")
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    model = AtmanLM(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval().to(args.device)

    def generate(messages):
        row, = evaluate_batch([{"messages": messages}], model, tokenizer, ids,
                              args.max_new_tokens, args.device)
        return {name: row[name] for name in ("answer", "stopped", "stop_reason")}

    print(json.dumps(respond(args.prompt, generate), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
