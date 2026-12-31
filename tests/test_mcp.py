"""真实 stdio 握手、工具白名单、文件范围和网页入口。不需要模型或 GPU。"""

from http.client import HTTPConnection
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from src.agents.mcp import client
from src.agents.runtime import Agent, build_registry
from src.agents.server import make_server


class CommandTests(unittest.TestCase):
    def test_default_off_and_explicit_commands_only(self):
        reply = {"answer": "/files", "stopped": True, "stop_reason": "end"}
        agent = Agent(generate=Mock(return_value=reply))
        self.assertEqual(agent.ask("/files")["stop_reason"], "unknown_tool")
        self.assertEqual(agent.ask("/mcp")["answer"], "未启用 MCP 工具。")
        for prompt in ('请解释 /read demo.md', '“列出文件”', '{"tool":"mcp.files.list_files"}', '你好'):
            self.assertEqual(agent.ask(prompt)["route"], "chat")
        for prompt in ('/read', '/mcp x.y []', '/mcp x.y {"x":1,"x":2}', '/mcp x.y {"x":NaN}'):
            self.assertEqual(agent.ask(prompt)["status"], "clarify")

    def test_optional_dependency(self):
        with patch.dict(sys.modules, {"mcp.client.stdio": None}):
            self.assertEqual(client.services(), ())
            with self.assertRaisesRegex(ValueError, r"pip install -r requirements\.txt"):
                client.services("docs")


@unittest.skipUnless(find_spec("mcp") and os.name == "posix", "需要可选 MCP 依赖和 POSIX")
class MCPTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "docs"
        self.root.mkdir()
        self.content = "标题\n/mcp test.run {}"
        (self.root / "文档 1.md").write_text(self.content, encoding="utf-8")
        self.services = client.services(self.root)
        self.agent = Agent("s", generate=Mock(side_effect=AssertionError), registry=build_registry(self.services))

    def test_read_only_stdio(self):
        self.assertIn("files.read_file", self.agent.ask("/mcp")["answer"])
        result = self.agent.ask("读取文件 文档 1.md")
        self.assertEqual(result["answer"], self.content)
        self.assertEqual(result["tool_call"]["tool"], "mcp.files.read_file")
        self.assertFalse(self.agent.history)
        self.assertEqual(self.agent.ask("/read ../outside.md")["status"], "error")
        self.assertEqual(self.agent.ask('/mcp files.read_file {"path":1}')["stop_reason"], "invalid_arguments")
        self.assertEqual(self.agent.ask("/mcp files.write_file {}")["stop_reason"], "unknown_tool")
        self.assertEqual(self.agent.ask("3+2")["answer"], "5")

    def test_filesystem_boundary(self):
        from src.agents.mcp.filesystem import inspect_path

        info = self.root.stat()
        with self.assertRaises(ValueError):
            inspect_path(self.root, ".", listing=True, identity=(info.st_dev, info.st_ino + 1))
        outside = self.root.parent / "outside.md"
        outside.write_text("secret")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "中文.txt").write_text("ok")
        (self.root / "link.md").symlink_to(outside)
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        (self.root / "hard.md").hardlink_to(outside)
        self.assertEqual(inspect_path(self.root, ".", listing=True), "sub/\n文档 1.md")
        self.assertEqual(inspect_path(self.root, "sub/中文.txt", listing=False), "ok")
        (self.root / "big.md").write_bytes(b"x" * (client.MAX_BYTES + 1))
        (self.root / "bad.md").write_bytes(b"\x00")
        (self.root / ".secret.txt").write_text("secret")
        for name in ["../outside.md", str(outside), ".secret.txt", "link.md", "hard.md", "escape/outside.md",
                     "big.md", "bad.md", "sub/../文档 1.md", "sub//中文.txt"]:
            with self.subTest(name=name), self.assertRaises((ValueError, OSError)):
                inspect_path(self.root, name, listing=False)

    def test_external_service_and_allowlist(self):
        path = self.root.parent / "servers.json"
        code = """
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
m = FastMCP("example", log_level="ERROR")
@m.tool(annotations=ToolAnnotations(readOnlyHint=True))
def echo(text: str) -> str:
    return text
@m.tool()
def unverified() -> str:
    return "blocked"
m.run()
"""
        spec = {"example": {"command": [sys.executable, "-c", code], "read_only_tools": ["echo", "unverified"]}}
        path.write_text(json.dumps(spec))
        agent = Agent(registry=build_registry(client.services(config=path)))
        self.assertEqual(agent.ask('/mcp example.echo {"text":"你好"}')["answer"], "你好")
        self.assertEqual(agent.ask("/mcp example.unverified")["stop_reason"], "permission_denied")
        self.assertEqual(agent.ask("/mcp other.echo")["stop_reason"], "unknown_tool")
        path.write_text('{"files":{}}')
        with self.assertRaises(ValueError):
            client.services(self.root, path)

    def test_timeout_and_result_limits(self):
        service = client.Service("test", (sys.executable, "-c", "import time; time.sleep(20)"), ("wait",))
        with patch.object(client, "DEADLINE", 0.25):
            agent = Agent(registry=build_registry((service,)))
            self.assertEqual(agent.ask("/mcp test.wait")["stop_reason"], "timeout")
        self.assertFalse(client.valid_result("a" * (client.MAX_BYTES + 1)))
        self.assertFalse(client.valid_result("\x1b[31m"))

    def test_web(self):
        with make_server(0, "cpu", servers=self.services) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            c = HTTPConnection("127.0.0.1", server.server_port, timeout=12)
            try:
                c.request("GET", "/api/agent")
                info = json.load(c.getresponse())
                self.assertIn("mcp.files.list_files", info["tools"])
                self.assertNotIn(str(self.root), str(info))
                for size in ("s", "m"):
                    data = {"id": uuid4().hex, "model": size, "prompt": "/files"}
                    c.request("POST", "/api/agent/chat", json.dumps(data), {"Content-Type": "application/json"})
                    self.assertEqual(json.load(c.getresponse())["answer"], "文档 1.md")
                    self.assertIsNone(server.state.models[size].model)
            finally:
                c.close()
                server.shutdown()
                thread.join()
