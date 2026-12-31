"""仅显式写入的长期记忆。网页使用随机持有凭证，命令行使用独立的本地空间。"""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from .inference import ROOT
from .context import terms
from .registry import ToolError


DATABASE = ROOT / ".local" / "memory.sqlite3"
PREFERENCES = {
    "语言": ("中文", "英文", "中英双语"),
    "风格": ("简洁", "详细", "通俗", "正式"),
    "格式": ("段落", "列表", "表格"),
}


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
            db.execute("""CREATE TABLE IF NOT EXISTS preferences(
                owner TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL,
                PRIMARY KEY(owner, name))""")

    def matches(self, owner):
        return bool(owner) and sha256(owner.encode()).hexdigest() == self.owner

    def preferences(self, db):
        pairs = dict(db.execute("SELECT name,value FROM preferences WHERE owner=?", (self.owner,)))
        # 仅允许固定选项进入系统消息，任意文本笔记始终作为不受信任的参考资料。
        return "；".join(f"{k}={pairs[k]}" for k, choices in PREFERENCES.items() if pairs.get(k) in choices)

    def set_preference(self, db, command, value):
        name, sep, choice = (part.strip() for part in value.partition("="))
        if command == "unprefer" and not sep and name in PREFERENCES:
            row = db.execute("DELETE FROM preferences WHERE owner=? AND name=?", (self.owner, name))
            return "已删除该项偏好。" if row.rowcount else "此项偏好尚未设置。"
        if command != "prefer" or choice not in PREFERENCES.get(name, ()):
            choices = "；".join(k + "=" + "/".join(values) for k, values in PREFERENCES.items())
            raise ToolError("invalid_arguments", "用法：/prefer 风格=简洁 或 /unprefer 风格。可选：" + choices)
        db.execute("""INSERT INTO preferences VALUES (?,?,?) ON CONFLICT(owner,name)
                      DO UPDATE SET value=excluded.value""", (self.owner, name, choice))
        return f"已设置偏好：{name}={choice}。"

    def run(self, command, value):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE" if command in ("remember", "forget", "edit", "prefer", "unprefer") else "BEGIN")
            if command in ("prefer", "unprefer"):
                return self.set_preference(db, command, value)
            if command == "preferences":
                return self.preferences(db) or "尚未设置偏好。可用 /prefer 风格=简洁 设置。"
            if command == "edit":
                key, _, note = value.partition(" ")
                note = note.strip()
                if not (key.isascii() and key.isdigit() and len(key) <= 18 and note and note.isprintable() and len(note) <= 200):
                    raise ToolError("invalid_arguments", "用法：/edit 编号 新内容（1 到 200 字）")
                try:
                    row = db.execute("UPDATE notes SET note=? WHERE owner=? AND id=?", (note, self.owner, int(key)))
                except sqlite3.IntegrityError:
                    raise ToolError("duplicate_note", "已存在相同记忆。") from None
                return "已更新该条记忆。" if row.rowcount else "未找到该编号。"
            if command == "forget":
                if not value.isascii() or not value.isdigit() or len(value) > 18:
                    raise ToolError("invalid_arguments", "请提供记忆编号，例如 /forget 1")
                deleted = db.execute("DELETE FROM notes WHERE owner=? AND id=?", (self.owner, int(value)))
                return "已删除该条记忆。" if deleted.rowcount else "未找到该编号。"
            rows = db.execute("SELECT id,note FROM notes WHERE owner=? ORDER BY id DESC", (self.owner,)).fetchall()
            prefs = self.preferences(db) if command == "chat" else ""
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
        if command in ("context", "chat"):
            context = "\n".join(note for _, note in rows[:2]) if value else ""
            return (prefs, context) if command == "chat" else context
        return "\n".join(f"{key}. {note}" for key, note in rows) or "没有匹配的记忆。"
