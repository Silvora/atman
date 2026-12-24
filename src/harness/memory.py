"""仅显式写入的长期记忆。网页使用随机持有凭证，命令行使用独立的本地空间。"""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from .inference import ROOT
from .context import terms
from .registry import ToolError


DATABASE = ROOT / ".local" / "memory.sqlite3"


class Memory:
    def __init__(self, path=DATABASE, owner="cli"):
        self.owner = sha256(owner.encode()).hexdigest()
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS notes(
                id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL, note TEXT NOT NULL,
                UNIQUE(owner, note))""")

    def matches(self, owner):
        return bool(owner) and sha256(owner.encode()).hexdigest() == self.owner

    def run(self, command, value):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE" if command in ("remember", "forget") else "BEGIN")
            if command == "forget":
                if not value.isascii() or not value.isdigit() or len(value) > 18:
                    raise ToolError("invalid_arguments", "请提供记忆编号，例如 /forget 1")
                deleted = db.execute("DELETE FROM notes WHERE owner=? AND id=?", (self.owner, int(value)))
                return "已删除该条记忆。" if deleted.rowcount else "未找到该编号。"
            rows = db.execute("SELECT id,note FROM notes WHERE owner=? ORDER BY id DESC", (self.owner,)).fetchall()
            if command == "remember":
                if not value or not value.isprintable() or len(value) > 200:
                    raise ToolError("invalid_arguments", "请提供 1 到 200 个字符的单行记忆。")
                for key, note in rows:
                    if note == value:
                        return f"已保存过，编号 {key}。"
                if len(rows) >= 64:
                    raise ToolError("memory_full", "最多保存 64 条记忆，请先删除不需要的记录。")
                saved = db.execute("INSERT INTO notes(owner,note) VALUES(?,?)", (self.owner, value))
                return f"已记住，编号 {saved.lastrowid}。"
        if value:
            keys = terms(value)
            rows.sort(key=lambda row: len(keys & terms(row[1])), reverse=True)
            rows = [r for r in rows if value.casefold() in r[1].casefold() or keys & terms(r[1])]
        if command == "context":
            return "\n".join(note for _, note in rows[:2]) if value else ""
        return "\n".join(f"{key}. {note}" for key, note in rows) or "没有匹配的记忆。"
