"""独立的本地待办 MCP 示例。数据库由启动配置指定，不接受用户传入路径。"""

from contextlib import closing
from pathlib import Path
import sqlite3
import sys


def serve(path):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP("atman-todo", log_level="ERROR")
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    change = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=read, structured_output=False)
    def list_tasks() -> str:
        """查看最近 50 条待办。"""
        if not path.exists():
            return "没有待办。"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT id,title,done FROM todos ORDER BY id DESC LIMIT 50")
            return "\n".join(f"{i}. {'已完成' if done else '待处理'} · {title}" for i, title, done in rows) or "没有待办。"

    @server.tool(annotations=change, structured_output=False)
    def add_task(title: str) -> str:
        """添加一条待办，已有同名未完成任务时直接返回其编号。"""
        title = title.strip()
        if not title or len(title) > 100 or not title.isprintable():
            raise ValueError("请输入 1–100 个可打印字符。")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS todos(id INTEGER PRIMARY KEY, title TEXT NOT NULL, done INTEGER DEFAULT 0)")
            existing = db.execute("SELECT id FROM todos WHERE title=? AND done=0", (title,)).fetchone()
            if existing:
                return f"已存在待办 #{existing[0]}。"
            row = db.execute("INSERT INTO todos(title) VALUES (?)", (title,))
            return f"已添加待办 #{row.lastrowid}：{title}"

    @server.tool(annotations=change, structured_output=False)
    def complete_task(task_id: int) -> str:
        """将指定编号的待办标为已完成。"""
        if not path.exists() or not 1 <= task_id < 2**63:
            return "没有该待办。"
        with closing(sqlite3.connect(path)) as db, db:
            row = db.execute("UPDATE todos SET done=1 WHERE id=?", (task_id,))
            return f"待办 #{task_id} 已完成。" if row.rowcount else "没有该待办。"

    server.run(transport="stdio")


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
