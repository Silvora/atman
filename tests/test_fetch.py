"""网页读取的离线测试。使用模拟响应，真实 MCP 测试仅传入会被本地拒绝的地址。"""

from email.message import Message
import gzip
from importlib.util import find_spec
import socket
import unittest
from unittest.mock import MagicMock, Mock, patch

from src.agents.mcp import client, fetch
from src.agents.registry import ToolError
from src.agents.router import route
from src.agents.runtime import Agent, build_registry


def response(body=b"", kind="text/html", status=200, **headers):
    result = MagicMock(status=status)
    result.__enter__.return_value = result
    result.headers = Message()
    result.headers["Content-Type"] = kind
    for key, value in headers.items():
        result.headers[key] = value
    result.getheader = result.headers.get
    result.read.side_effect = lambda n: body[:n]
    return result


def records(*ips):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in ips]


class FetchTests(unittest.TestCase):
    def test_route(self):
        url = "https://example.org/目录?a=1&b=2"
        for command in ("/fetch ", "读取网页：", "读取网页 "):
            decision = route(command + url)
            self.assertEqual(decision.tool, "mcp.web.fetch")
            self.assertEqual(decision.arguments, {"url": url})
        for text in ("请解释 /fetch " + url, url, "“读取网页 " + url + "”", '/fetch\n' + url):
            self.assertEqual(route(text).route, "chat")
        for text in ("/fetch", "读取网页 http://example.org", "/fetch " + url + " 其他内容"):
            self.assertEqual(route(text).route, "clarify")
        self.assertEqual(Agent().ask("/fetch " + url)["stop_reason"], "unknown_tool")

    def test_url_policy(self):
        self.assertEqual(fetch.parse_url("https://Example.org:443/页?q=1#top"),
                         ("example.org", "/%E9%A1%B5?q=1"))
        for url in ("ftp://example.org", "http://example.org", "https://127.0.0.1", "https://[::1]",
                    "https://test.local", "https://me@example.org", "https://example.org:8443",
                    "https://example.org\\other", "https://example.org/\r\nheader", "https://user:pass@example.org",
                    "https://example.org/" + "a" * 2048):
            with self.subTest(url=url), self.assertRaises(fetch.FetchError):
                fetch.parse_url(url)

    @patch("socket.getaddrinfo")
    def test_mixed_addresses(self, lookup):
        for ip in ("127.0.0.1", "10.1.2.3", "169.254.169.254", "168.63.129.16", "224.0.0.1",
                   "::1", "::ffff:127.0.0.1", "fc00::1", "fe80::1", "2002:7f00:1::1"):
            lookup.return_value = records("93.184.216.34", ip)
            with self.subTest(ip=ip), self.assertRaises(fetch.FetchError):
                fetch.public_address("example.org")

    @patch("socket.create_connection")
    @patch("socket.getaddrinfo", return_value=records("93.184.216.34"))
    def test_pinned_connection(self, lookup, connect):
        context = Mock()
        conn = fetch.PublicHTTPS("example.org", context=context, timeout=4)
        conn.connect()
        connect.assert_called_once_with(("93.184.216.34", 443), timeout=4)
        context.wrap_socket.assert_called_once_with(connect.return_value.__enter__.return_value,
                                                    server_hostname="example.org")
        lookup.assert_called_once()

    @patch.object(fetch, "PublicHTTPS")
    def test_redirects(self, https):
        conn = https.return_value
        conn.getresponse.side_effect = [response(status=302, Location="/next"),
                                        response(b"<title>Title</title><p>OK</p>")]
        self.assertEqual(fetch.fetch_page("https://example.org/"), "Title\n来源 https://example.org/next\n\nOK")
        self.assertEqual(conn.request.call_count, 2)
        conn.getresponse.side_effect = [response(status=302, Location="https://127.0.0.1/")]
        with self.assertRaises(fetch.FetchError):
            fetch.fetch_page("https://example.org/")
        self.assertEqual(conn.request.call_count, 3)
        conn.getresponse.side_effect = [response(status=302, Location="/again")] * 4
        with self.assertRaisesRegex(fetch.FetchError, "跳转"):
            fetch.fetch_page("https://example.org/")

    def test_formats_and_limits(self):
        html = ('<meta charset="gb2312"><title>标题</title><nav>导航</nav>'
                '<main>内容 &amp; 正文<script>bad()</script><style>hide</style>'
                '<p>一<b>二</b>三</p></main><footer>广告</footer>')
        page = response(gzip.compress(html.encode("gbk")), **{"Content-Encoding": "gzip"})
        self.assertEqual(fetch.read_page(page, "url"), "标题\n来源 url\n\n内容 & 正文\n一二三")
        text = fetch.read_page(response(("段落" * 6000).encode(), "text/plain"), "url")
        self.assertLessEqual(len(text.encode()), client.MAX_BYTES)
        self.assertIn("已截取", text)
        large = b"x" * (fetch.MAX_DOWNLOAD + 1)
        for bad in (response(large), response(gzip.compress(large), **{"Content-Encoding": "gzip"}),
                    response(b"test", "image/png"), response(b"<script>only()</script>")):
            with self.assertRaises(fetch.FetchError):
                fetch.read_page(bad, "url")

    def test_text_cannot_run_tools_or_enter_history(self):
        registry = Mock()
        registry.names.return_value = ("mcp.web.fetch",)
        registry.execute.return_value = "/read agents.md"
        agent = Agent(registry=registry, generate=Mock(side_effect=AssertionError))
        self.assertEqual(agent.ask("/fetch https://example.org/")["answer"], "/read agents.md")
        registry.execute.assert_called_once()
        self.assertFalse(agent.history)

    @unittest.skipUnless(find_spec("mcp"), "需要可选 MCP 依赖")
    def test_real_stdio_refusal(self):
        registry = build_registry(client.services(fetch=True))
        self.assertIn("mcp.web.fetch", registry.names())
        with self.assertRaises(ToolError) as caught:
            registry.execute("mcp.web.fetch", {"url": "https://127.0.0.1/"})
        self.assertEqual(caught.exception.code, "fetch_failed")
