"""每个 Agent 实例拥有独立会话。多个会话可以复用同一推理适配器。"""

import argparse
from collections import deque
import json
import logging
import sys
from time import monotonic
from uuid import uuid4

from .calculator import CALCULATOR, format_number, message
from .inference import ContextOverflow, Inference, SYSTEM
from .registry import Registry, ToolError
from .router import route
from .tools.clock import CLOCK
from .tools.converter import CONVERTER


LOGGER = logging.getLogger(__name__)


class Agent:
    def __init__(self, size="m", *, checkpoint=None, device=None, max_new_tokens=128,
                 generate=None, registry=None):
        self.size = size
        self.generate = generate if generate is not None else Inference(size, checkpoint, device, max_new_tokens)
        self.registry = registry if registry is not None else Registry()
        if registry is None:
            for tool in (CALCULATOR, CLOCK, CONVERTER):
                self.registry.register(tool)
        # 会话内存也设上限。送入模型前还要按实际 token 数裁剪。
        self.history = deque(maxlen=32)
        self.pending = None
        self.last_result = None

    def reset(self):
        self.history.clear()
        self.pending = None
        self.last_result = None

    def ask(self, prompt):
        """处理一轮输入。只有决策为 rule 时执行工具，绝不解析普通回复中的调用。"""
        started = monotonic()
        request_id = uuid4().hex
        previous, self.pending = self.pending, None
        text = prompt.strip()
        decision = route(text, previous, self.last_result)
        self.last_result = None
        call = None
        status = "ok"
        try:
            if not text:
                raise ToolError("empty_prompt", "请输入问题。")
            if decision.tool:
                result = self.registry.execute(decision.tool, decision.arguments)
                call = {"tool": decision.tool, "arguments": decision.arguments, "result": result}
                rendered = format_number(result) if decision.tool == "calculator" else result
                answer, reason = rendered + decision.unit, "tool_result"
                if decision.tool in ("calculator", "convert"):
                    self.last_result = answer
            elif decision.route == "rule":
                # 仅允许复述上一轮真实工具结果，不重新计算，也不采信模型编造的数字。
                answer, reason = decision.answer, "previous_result"
            elif decision.route == "clarify":
                if decision.price is not None:
                    self.pending = decision
                status, answer, reason = "clarify", decision.answer, "clarification"
            else:
                messages = [message("system", SYSTEM)]
                for question, reply in self.history:
                    messages.extend([message("user", question), message("assistant", reply)])
                messages.append(message("user", text))
                reply = self.generate(messages)
                answer, reason = reply["answer"], reply["stop_reason"]
                if not reply["stopped"]:
                    status = "truncated"
        except ToolError as exc:
            status, answer, reason = "error", str(exc), exc.code
        except ContextOverflow as exc:
            status, answer, reason = "error", str(exc), "context_overflow"
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            status, answer, reason = "error", f"推理失败，{exc}", "inference_error"

        # 避免把截断输出、错误或已失效的询价请求带入后续推理。
        if status == "ok" and answer:
            if previous and decision.unit and "元" not in text:
                # 只在补全上一轮单价时合并，避免历史中出现孤立的数量。
                text = f"单价{previous.price}元，数量{text}"
            self.history.append((text, answer))
        LOGGER.info("id=%s model=%s route=%s tool=%s ms=%.1f status=%s", request_id, self.size,
                    decision.route, decision.tool or "-",
                    (monotonic() - started) * 1000, status)
        return {"request_id": request_id, "status": status, "answer": answer, "route": decision.route,
                "tool_call": call, "stop_reason": reason}


def main():
    parser = argparse.ArgumentParser(description="Atman 本地对话、计算器、日期时间和单位换算")
    parser.add_argument("size", nargs="?", choices=("s", "m"), default="m")
    parser.add_argument("--prompt", help="只处理一条请求，省略时进入交互模式")
    parser.add_argument("--checkpoint", help="默认使用所选规格的 rl 权重 best.pt")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--json", action="store_true", help="每轮输出一行完整 JSON")
    args = parser.parse_args()
    try:
        agent = Agent(args.size, checkpoint=args.checkpoint, device=args.device,
                      max_new_tokens=args.max_new_tokens)
    except ValueError as exc:
        parser.error(str(exc))

    def display(text):
        response = agent.ask(text)
        if args.json:
            print(json.dumps(response, ensure_ascii=False), flush=True)
        else:
            print(response["answer"], flush=True)
            if response["status"] == "truncated":
                print("已达到生成上限。", file=sys.stderr)
        return response["status"]

    if args.prompt is not None:
        return 1 if display(args.prompt) == "error" else 0
    interactive = sys.stdin.isatty() and not args.json
    if interactive:
        print("Atman · /reset 清空会话 · /quit 退出")
    while True:
        try:
            text = input("你 > " if interactive else "").strip()
            if text in ("/quit", "/exit"):
                break
            if text == "/reset":
                agent.reset()
                if interactive:
                    print("已清空会话。")
            elif text:
                display(text)
        except UnicodeDecodeError:
            print("输入编码异常，请使用 UTF-8 重新输入。", file=sys.stderr)
        except (EOFError, KeyboardInterrupt):
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
