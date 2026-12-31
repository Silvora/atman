"""只接受本会话下一轮用户确认。票据、参数和服务绑定，不落盘、不重试。"""

from dataclasses import dataclass
import json
import secrets
from time import monotonic

from .mcp import client
from .registry import ToolError


TTL = 120


@dataclass(frozen=True)
class Approval:
    token: str
    tool: str
    payload: str
    service: client.Service
    expires: float

    @classmethod
    def create(cls, tool, args, service):
        client.validate(args)
        payload = json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return cls(secrets.token_hex(12), tool, payload, service, monotonic() + TTL)

    def preview(self):
        return {"id": self.token, "tool": self.tool, "arguments": json.loads(self.payload), "ttl": TTL}

    def message(self):
        return (f"待确认：{self.tool[4:]}\n参数：{self.payload}\n尚未执行。请在 {TTL} 秒内回复\n"
                f"/approve {self.token}\n或 /deny {self.token}。其他消息会取消本次申请。")


def decide(ticket, action, token, cancel):
    if (not ticket or not token.isascii() or not secrets.compare_digest(ticket.token, token)
            or monotonic() >= ticket.expires):
        raise ToolError("approval_invalid", "审批编号无效或已过期，请重新发起请求。")
    if action == "deny":
        return "已拒绝，未执行工具。", None
    if action != "approve" or (cancel and cancel.is_set()):
        raise ToolError("cancelled", "未执行工具。")
    args = json.loads(ticket.payload)
    try:
        result = client.invoke(ticket.service, ticket.tool.split(".")[-1], args, approved=True, cancel=cancel)
        if not client.valid_result(result):
            raise ToolError("invalid_result", "返回值格式无效。")
    except ToolError as exc:
        if exc.code in ("timeout", "tool_failed", "invalid_result"):
            raise ToolError("outcome_unknown", "未能确认执行结果。请先核对外部状态，系统不会自动重试。") from None
        raise
    return result, {"tool": ticket.tool, "arguments": args, "result": result, "source": "approved"}
