"""每个 Agent 实例拥有独立会话。多个会话可以复用同一推理适配器。"""

import logging
from collections.abc import Mapping
import sqlite3
from time import monotonic
from uuid import uuid4

from ..harness.approval import Approval, decide
from ..harness.context import ContextOverflow
from ..harness.inference import Inference, ROOT
from ..harness.mcp import client
from ..harness.memory import DATABASE
from ..harness.registry import ToolError, build_registry
from ..harness.runtime import Runtime
from ..harness.session import Conversation, TaskStore
from ..harness.tools.calculator import format_number
from . import planning
from .goals import missing_input
from .knowledge import Knowledge, PassageIndex, grounded, passages
from .prompts import SYSTEM, message
from .router import TASK_COMMANDS, route


LOGGER = logging.getLogger(__name__)


def features(args):
    root = args.mcp_root or (ROOT / "docs" if args.all else None)
    knowledge = args.knowledge or (root if args.all else None)
    embeddings = getattr(args, "rag_embeddings", None)
    if embeddings and not knowledge:
        raise ValueError("--rag-embeddings 需要 --knowledge 或 --all。")
    servers = client.services(root, args.mcp_config, fetch=args.mcp_fetch or args.all,
                              search=args.mcp_search or args.all, searxng=args.searxng)
    return servers, Knowledge(knowledge, embeddings=embeddings) if knowledge else None, DATABASE if args.all or args.memory else None


class Agent(Conversation):
    def __init__(self, size="m", *, checkpoint=None, device=None, max_new_tokens=128,
                 generate=None, registry=None, knowledge=None, memory=None, tasks=None, tool_generate=None,
                 model_only=False):
        super().__init__()
        self.size = size
        self.generate = generate if generate is not None else Inference(size, checkpoint, device, max_new_tokens)
        # 仅自动规划器读取工具权重；普通对话、RAG 和显式规则命令不走工具模型。
        self.tool_generate = tool_generate
        self.model_only = model_only
        self.registry = registry if registry is not None else build_registry()
        gated = getattr(self.registry, "approval_tools", None)
        self.approval_tools = gated if isinstance(gated, Mapping) else {}
        self.knowledge = knowledge
        self.memory = memory
        self.runtime = Runtime(self.registry, tasks if tasks is not None else TaskStore(size))

    def ask(self, prompt, *, cancel=None):
        """模型选工具只在显式 /auto 任务中启用。"""
        started = monotonic()
        request_id = uuid4().hex
        previous, self.pending = self.pending, None
        ticket, self.approval = self.approval, None
        text = prompt.strip()
        decision = route(text, previous, self.last_result)
        self.last_result = None
        call = None
        details = {}
        status = "ok"
        try:
            if not text:
                raise ToolError("empty_prompt", "请输入问题。")
            if decision.route == "auto" and not self.model_only:
                decision = missing_input(decision.arguments["value"]) or decision
            if decision.route in TASK_COMMANDS:
                details = planning.execute(self.runtime, decision.route, decision.arguments["value"],
                                           self.tool_generate if self.tool_generate is not None else self.generate,
                                           cancel, model_only=self.model_only)
                status = details.pop("status")
                answer = details.pop("answer")
                reason = details.pop("stop_reason")
            elif decision.route == "memory":
                if not self.memory:
                    raise ToolError("disabled", "长期记忆未启用，请在启动时添加 --memory。")
                if cancel and cancel.is_set():
                    raise ToolError("cancelled", "本轮已取消。")
                reason = decision.arguments["action"]
                answer = self.memory.run(reason, decision.arguments["value"])
            elif decision.route == "rag":
                question = decision.arguments["value"]
                if cancel and cancel.is_set():
                    raise ToolError("cancelled", "本轮已取消。")
                if "path" in decision.arguments:
                    # 仅显式 /rag /read 可读取用户指定的一份文档，不能退回目录或写入长期索引。
                    reader = "mcp.files.read_file"
                    if reader not in self.registry.names():
                        raise ToolError("disabled", "请在启动时用 --mcp-root 指定只读文档目录。")
                    path = decision.arguments["path"]
                    content = self.registry.execute(reader, {"path": path}, cancel=cancel)
                    index = PassageIndex(passages(path, content), self.knowledge.encoder if self.knowledge else None)
                    call = {"tool": reader, "arguments": {"path": path}}
                else:
                    if not self.knowledge:
                        raise ToolError("disabled", "请在启动时用 --knowledge 指定知识库目录。")
                    index = self.knowledge.index
                    call = {"tool": "knowledge", "arguments": {"query": question}}
                rows, details["retrieval"] = index.search(question)
                call["result"] = [row.source for row in rows]
                answer, reason, details["citations"] = grounded(question, rows, self.generate)
            elif decision.route == "approval":
                answer, call = decide(ticket, **decision.arguments, cancel=cancel)
                reason = "approved" if call else "denied"
            elif decision.route == "mcp" and not decision.tool:
                allowed = [name[4:] for name in self.registry.names() if name.startswith("mcp.")]
                allowed.extend(name[4:] + "（逐次确认）" for name in self.approval_tools)
                answer = "已授权的 MCP 工具\n" + "\n".join(allowed) if allowed else "未启用 MCP 工具。"
                reason = "tool_list"
            elif decision.route == "mcp" and decision.tool in self.approval_tools:
                if cancel and cancel.is_set():
                    raise ToolError("cancelled", "本轮已取消。")
                self.approval = Approval.create(decision.tool, decision.arguments, self.approval_tools[decision.tool])
                details["approval"] = self.approval.preview()
                status, reason, answer = "confirmation", "approval_required", self.approval.message()
            elif decision.tool:
                if decision.tool == planning.SEARCH and decision.tool not in self.registry.names():
                    raise ToolError("unknown_tool", "联网搜索未启用，请在启动时添加 --mcp-search。")
                if decision.tool == "mcp.web.fetch" and decision.tool not in self.registry.names():
                    raise ToolError("unknown_tool", "网页获取未启用，请在启动 Agent 时添加 --mcp-fetch。")
                result = self.registry.execute(decision.tool, decision.arguments, cancel=cancel)
                if decision.tool == planning.SEARCH:
                    _, result = planning.search_result(result)
                call = {"tool": decision.tool, "arguments": decision.arguments, "result": result}
                rendered = format_number(result) if decision.tool == "calculator" else result
                answer, reason = rendered + decision.unit, "tool_result"
                if decision.tool in ("calculator", "convert"):
                    self.last_result = answer
            elif decision.route == "rule":
                # 仅允许复述上一轮真实工具结果，不重新计算，也不采信模型编造的数字。
                answer, reason = decision.answer, "previous_result"
            elif decision.route == "clarify":
                if decision.price is not None or decision.conversion:
                    self.pending = decision
                status, answer, reason = "clarify", decision.answer, "clarification"
            else:
                messages = [message("system", SYSTEM)]
                for question, reply in self.history:
                    messages.extend([message("user", question), message("assistant", reply)])
                messages.append(message("user", text))
                if self.memory:
                    preferences, messages[-1]["context"] = self.memory.run("chat", text)
                    if preferences:
                        messages[0]["content"] += "默认回答偏好（本轮要求优先）：" + preferences + "。"
                reply = self.generate(messages)
                answer, reason = reply["answer"], reply["stop_reason"]
                if not reply["stopped"]:
                    status = "truncated"
        except ToolError as exc:
            status, answer, reason = "error", str(exc), exc.code
        except InterruptedError:
            status, answer, reason = "error", "本轮已取消。", "cancelled"
        except sqlite3.Error:
            status, answer, reason = "error", "记忆数据库暂不可用。", "memory_error"
        except ContextOverflow as exc:
            status, answer, reason = "error", str(exc), "context_overflow"
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            status, answer, reason = "error", f"推理失败，{exc}", "inference_error"

        # 避免把截断输出、错误或已失效的询价请求带入后续推理。
        # 外部文档只在本轮显示，避免文档内容作为指令混入下一轮提示词。
        if status == "ok" and answer and decision.route in ("chat", "rule"):
            if previous and previous.price is not None and decision.unit and "元" not in text:
                # 只在补全上一轮单价时合并，避免历史中出现孤立的数量。
                text = f"单价{previous.price}元，数量{text}"
            elif previous and previous.conversion and decision.tool == "convert":
                args = decision.arguments
                text = f"{args['value']}{args['from']}换算成{args['to']}"
            self.history.append((text, answer))
        LOGGER.info("id=%s model=%s route=%s tool=%s ms=%.1f status=%s", request_id, self.size,
                    decision.route, decision.tool or "-",
                    (monotonic() - started) * 1000, status)
        return {"request_id": request_id, "status": status, "answer": answer, "route": decision.route,
                "tool_call": call, "stop_reason": reason, **details}
