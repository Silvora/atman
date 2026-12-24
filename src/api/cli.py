"""Atman 命令行入口。"""

import argparse
import json
import sys

from ..agents.agent import Agent, build_registry, features
from ..harness.mcp import client
from ..harness.memory import Memory
from ..harness.session import TASKS, TaskStore


def main():
    parser = argparse.ArgumentParser(description="Atman 对话、工具、搜索、知识库、长期记忆与多步任务")
    parser.add_argument("size", nargs="?", choices=("s", "m"), default="m")
    parser.add_argument("--prompt", help="只处理一条请求，省略时进入交互模式")
    parser.add_argument("--checkpoint", help="默认使用所选规格的 rl 权重 best.pt")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--json", action="store_true", help="每轮输出一行完整 JSON")
    client.add_options(parser)
    args = parser.parse_args()
    try:
        servers, knowledge, database = features(args)
        agent = Agent(args.size, checkpoint=args.checkpoint, device=args.device,
                      max_new_tokens=args.max_new_tokens, tasks=TaskStore(args.size, path=TASKS),
                      registry=build_registry(servers), knowledge=knowledge,
                      memory=Memory(database) if database else None)
    except (ValueError, OSError) as exc:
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
        print("Atman · /auto 自动选工具 · /team 协作 · /tasks 任务 · /reset 清空会话 · /quit 退出")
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
