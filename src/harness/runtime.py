"""执行策略给出的单步动作。所有角色共用权限检查、预算、检查点和追踪。"""

from dataclasses import dataclass
from time import monotonic

from .budget import Budget
from .executor import ToolError
from .permissions import authorize
from .trace import record, report


@dataclass(frozen=True)
class Action:
    tool: str
    arguments: dict
    role: str = "planner"
    source: str = "rule"


def new_task(mode, goal):
    return {"mode": mode, "goal": goal, "steps": [], "events": [], "error": "",
            "usage": {"attempts": 0, "decisions": 0, "tokens": 0, "recoveries": 0}}


class Runtime:
    def __init__(self, registry, store):
        self.registry = registry
        self.store = store

    def run(self, mode, value, factory, *, seconds=35, max_steps=4, cancel=None):
        if mode in ("tasks", "discard"):
            return {"status": "ok", "answer": self.store.manage(mode, value), "stop_reason": mode}
        if cancel and cancel.is_set():
            raise ToolError("cancelled", "任务已取消。")
        pause = mode == "pause"
        key = lease = None
        if mode == "resume":
            key, lease, state = self.store.acquire(value)
        else:
            if len(value) > 4096:
                raise ToolError("invalid_arguments", "任务过长，请缩短输入。")
            if pause:
                prefix, _, rest = value.partition(" ")
                if prefix in ("/auto", "/team", "/plan") and rest.strip():
                    state = new_task(prefix[1:], rest.strip())
                else:
                    state = new_task("plan", value)
            else:
                state = new_task(mode, value)

        budget = Budget(state["usage"], seconds, cancel, max_steps)
        try:
            policy = factory(state)
            if pause and not policy.local:
                raise ToolError("invalid_plan", "暂停仅适用于本地计算、时间和单位换算。")
            if not key and policy.local:
                key, lease, state = self.store.acquire(state=state)
            while True:
                budget.check()
                if policy.done(state):
                    answer = policy.answer(state)
                    break
                if pause and state["steps"]:
                    return self.pause(key, lease, state)
                self.step(policy, state, budget)
                if key:
                    self.store.save(key, lease, state)
        except (KeyboardInterrupt, InterruptedError, ToolError) as exc:
            code = exc.code if isinstance(exc, ToolError) else "cancelled"
            if budget.remaining() <= 0 and code == "cancelled":
                code = "timeout"
            if key and code == "cancelled":
                return self.pause(key, lease, state)
            if key and code not in ("task_store", "task_busy"):
                self.store.save(key, lease)
            message = str(exc) if isinstance(exc, ToolError) else "任务已取消。"
            if code == "timeout":
                message = "任务已超时。"
            if state["steps"] and code not in {"incomplete_task", "wrong_unit", "broken_handoff"}:
                message += "\n\n上一步结果\n" + state["steps"][-1]["result"]
            return {"status": "error", "answer": message, "stop_reason": code, **report(state)}
        except Exception:
            if key:
                # 权重缺失等故障发生在续跑时，应保留此前已完成的步骤。
                self.store.save(key, lease, state if mode == "resume" else None, pause=True)
            raise
        if key:
            self.store.save(key, lease)
        return {"status": "ok", "answer": answer, "stop_reason": state["mode"] + "_complete", **report(state)}

    def pause(self, key, lease, state):
        self.store.save(key, lease, state, pause=True)
        text = f"已暂停，完成 {len(state['steps'])} 步。继续执行请发送 /resume {key}"
        return {"status": "paused", "answer": text, "task_id": key, "stop_reason": "paused", **report(state)}

    def step(self, policy, state, budget):
        start = monotonic()
        action = None
        try:
            action = policy.next(state, budget)
            if action is None:  # 策略确认已有足够的结果
                state["finished"] = True
                return
            authorize(state["mode"], action.tool, self.registry)
            if any(s["tool"] == action.tool and s["arguments"] == action.arguments for s in state["steps"]):
                raise ToolError("repeated_call", "已阻止重复调用。")
            budget.authorize_step(len(state["steps"]))
            if action.tool == "extract":
                raw = policy.extract()
            else:
                raw = self.registry.execute(action.tool, action.arguments, budget=budget.remaining(), cancel=budget)
            result = policy.observe(state, action, raw)
            # 慢工具即使返回了值，也必须遵守同一份步骤截止时间和取消信号。
            budget.check()
        except ToolError as exc:
            budget.check()
            record(state, "error", start, code=exc.code)
            replanned = state.get("replanned")
            if state["usage"]["recoveries"] >= 2 or not policy.recover(state, exc.code):
                raise
            if state.get("replanned") and not replanned:
                record(state, "replanned", start, code=exc.code, preserved=len(state["steps"]))
            state["usage"]["recoveries"] += 1
            state["error"] = exc.code
            # 不保存未解析的模型文本。仅回传已获授权的本地动作，供下一轮纠错。
            if state["mode"] == "auto" and action is not None:
                state["failed_action"] = {"tool": action.tool, "arguments": action.arguments}
            return
        record(state, "completed", start, role=action.role, source=action.source, tool=action.tool)
        state["steps"].append({"tool": action.tool, "arguments": action.arguments, "result": result[:1200],
                               "role": action.role, "source": action.source})
        state["error"] = ""
        state.pop("failed_action", None)
