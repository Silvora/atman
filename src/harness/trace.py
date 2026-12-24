"""仅记录执行元数据。原始模型输出和异常正文均不进入事件记录。"""

from time import monotonic


def record(state, event, start, **fields):
    state["events"].append({"event": event, "step": len(state["steps"]) + 1,
                            "elapsed_ms": round((monotonic() - start) * 1000, 1), **fields})


def report(state):
    return {"steps": state["steps"], "events": state["events"], "usage": state["usage"].copy()}
