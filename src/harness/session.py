"""普通会话保存在内存中。可恢复的本地任务按客户端和模型隔离。"""

from collections import OrderedDict, deque
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import monotonic, time
from uuid import uuid4

from .executor import ToolError
from .inference import ROOT


TASKS = ROOT / ".local" / "tasks.sqlite3"


class Conversation:
    def __init__(self):
        self.history = deque(maxlen=32)
        self.reset()

    def reset(self):
        self.history.clear()
        self.pending = None
        self.last_result = None
        # 取消或超时后也不能复活已经消费的审批票据，故不进入 snapshot。
        self.approval = None

    def snapshot(self):
        return self.history.copy(), self.pending, self.last_result

    def restore(self, snapshot):
        self.history, self.pending, self.last_result = snapshot


class SessionCache:
    """由调用方持锁访问。最近一次请求完成时续期，回收空闲会话。"""

    def __init__(self, capacity=64, ttl=1800):
        self.items = OrderedDict()
        self.capacity = capacity
        self.ttl = ttl

    def expire(self):
        threshold = monotonic() - self.ttl
        while self.items and next(iter(self.items.values()))[0] < threshold:
            self.items.popitem(last=False)

    def find(self, key, size):
        entry = self.items.get(key)
        return entry[1] if entry and entry[1].size == size else None

    def keep(self, key, agent):
        self.items[key] = monotonic(), agent
        self.items.move_to_end(key)
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)

    def remove(self, key):
        self.items.pop(key, None)


class TaskStore:
    """CLI 和 Web 可跨进程恢复。未提供持久化目录时仅在当前实例保存。"""

    def __init__(self, size, owner="cli", path=None):
        self.scope = sha256(f"{size}:{owner}".encode()).hexdigest()
        self.path = Path(path) if path else None
        self.memory = None

    def matches(self, size, owner):
        return self.scope == sha256(f"{size}:{owner}".encode()).hexdigest()

    @contextmanager
    def transaction(self):
        db = None
        try:
            if self.path:
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                self.path.touch(mode=0o600, exist_ok=True)
                db = sqlite3.connect(self.path)
            else:
                if self.memory is None:
                    self.memory = sqlite3.connect(":memory:", check_same_thread=False)
                db = self.memory
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, updated REAL NOT NULL,
                    lease TEXT, payload TEXT NOT NULL)""")
                db.execute("DELETE FROM tasks WHERE updated < ?", (time() - 86400,))
                yield db
        except (OSError, sqlite3.Error) as exc:
            raise ToolError("task_store", "无法读写任务，请检查本地任务库。") from exc
        finally:
            if self.path and db is not None:
                db.close()

    def list(self):
        with self.transaction() as db:
            rows = db.execute("SELECT id, payload, lease, updated FROM tasks WHERE scope=? ORDER BY updated DESC",
                              (self.scope,))
            return [(key, json.loads(payload), bool(lease and updated > time() - 90))
                    for key, payload, lease, updated in rows]

    def acquire(self, key="", state=None):
        # 租约只覆盖一次执行。进程意外退出后，租约到期即可从最近成功步骤恢复。
        lease = uuid4().hex
        with self.transaction() as db:
            if state is not None:
                if db.execute("SELECT count(*) FROM tasks WHERE scope=?", (self.scope,)).fetchone()[0] >= 8:
                    raise ToolError("task_limit", "最多保留 8 个任务，请先用 /discard 编号 删除旧任务。")
                key = uuid4().hex[:16]
                db.execute("INSERT INTO tasks VALUES (?,?,?,?,?)",
                           (key, self.scope, time(), lease, json.dumps(state)))
            else:
                rows = db.execute("SELECT id, payload, lease, updated FROM tasks WHERE scope=? AND (?='' OR id=?)",
                                  (self.scope, key, key)).fetchall()
                if not rows:
                    raise ToolError("task_missing", "没有找到可恢复的任务。")
                if len(rows) != 1:
                    raise ToolError("task_selection", "请先用 /tasks 查看编号，再用 /resume 编号 继续。")
                key, payload, active, updated = rows[0]
                if active and updated > time() - 90:
                    raise ToolError("task_busy", "该任务正在执行。")
                state = json.loads(payload)
                db.execute("UPDATE tasks SET lease=?, updated=? WHERE id=?", (lease, time(), key))
        return key, lease, state

    def save(self, key, lease, state=None, *, pause=False):
        with self.transaction() as db:
            params = (key, self.scope, lease)
            if state is None:
                changed = db.execute("DELETE FROM tasks WHERE id=? AND scope=? AND lease=?", params)
            else:
                changed = db.execute("""UPDATE tasks SET updated=?, lease=?, payload=?
                                        WHERE id=? AND scope=? AND lease=?""",
                                     (time(), None if pause else lease, json.dumps(state), *params))
            if not changed.rowcount:
                raise ToolError("task_busy", "任务已被其他客户端接管。")

    def manage(self, command, key):
        if command == "discard":
            if not key:
                raise ToolError("invalid_arguments", "请指定要删除的任务编号。")
            key, lease, _ = self.acquire(key)
            self.save(key, lease)
            return "已删除该任务。"
        rows = self.list()
        return "\n".join(f"{key}  /{s['mode']}  {len(s['steps'])} 步  "
                         f"{'执行中' if busy else '可恢复'}  {s['goal'][:60]}" for key, s, busy in rows) or "暂无任务。"
