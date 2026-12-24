"""只读 HTTPS 网页获取。网络访问只发生在显式的 MCP 调用中。"""

from contextlib import closing
import gzip
from html.parser import HTMLParser
import http.client
import io
import ipaddress
import re
import socket
import ssl
from urllib.parse import quote, urljoin, urlsplit
import zlib

from .client import MAX_BYTES


MAX_DOWNLOAD = 1024 * 1024
MAX_REDIRECTS = 3
SOCKET_TIMEOUT = 4
LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
BLOCKED = tuple(map(ipaddress.ip_network, (
    "192.0.0.0/24", "192.88.99.0/24", "168.63.129.16/32",
    "2001::/23", "2002::/16", "3fff::/20",
)))


class FetchError(ValueError):
    """可直接显示给用户的错误，不包含第三方响应或内部连接信息。"""


def parse_url(url):
    if (not url or len(url) > 2048 or "\\" in url or not url.isprintable()
            or any(c.isspace() for c in url)):
        raise FetchError("请输入不含空白字符的 HTTPS 网址，最长 2048 个字符。")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").encode("idna").decode().lower()
        port = parts.port
    except ValueError:
        raise FetchError("网址格式无效。") from None
    if (parts.scheme != "https" or port not in (None, 443) or parts.username is not None
            or parts.netloc.endswith(":") or len(host) > 253 or "." not in host
            or not all(LABEL.fullmatch(p) for p in host.split("."))
            or not host.split(".")[-1][0].isalpha()
            or host.endswith((".local", ".localhost", ".internal", ".home.arpa"))):
        raise FetchError("仅支持公网 HTTPS 域名和 443 端口，网址不能包含账号或密码。")
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    if parts.query:
        path += "?" + quote(parts.query, safe="/?%:@!$&'()*+,;=-._~")
    return host, path


def public_address(host):
    # 校验全部解析结果，禁止混有内网地址的域名。优先使用 IPv4。
    records = socket.getaddrinfo(host + ".", 443, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(item[4][0]) for item in records]
    for address in addresses:
        if (not address.is_global or address.is_multicast or address.is_reserved
                or any(address in net for net in BLOCKED)
                or (address.version == 6 and address not in ipaddress.ip_network("2000::/3"))):
            raise FetchError("已拒绝非公开网络地址。")
    if not addresses:
        raise FetchError("域名没有可用地址。")
    return str(min(addresses, key=lambda ip: ip.version))


class PublicHTTPS(http.client.HTTPSConnection):
    def connect(self):
        # 连接已校验的数字地址，TLS 证书验证和 HTTP Host 仍使用原域名。
        address = public_address(self.host)
        with socket.create_connection((address, 443), timeout=self.timeout) as sock:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class PageText(HTMLParser):
    """保留段落，优先选择 main 或 article。忽略脚本、导航及页面样式。"""

    SKIP = {"script", "style", "noscript", "template", "svg", "nav", "footer", "iframe", "aside"}
    BLOCK = {"p", "br", "div", "li", "tr", "section", "article", "main", "pre", "blockquote",
             "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__()
        self.skip = []
        self.in_title = False
        self.main_depth = 0
        self.title, self.body, self.main = [], [], []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip.append(tag)
        if self.skip:
            return
        if tag == "title":
            self.in_title = True
        if tag in ("main", "article"):
            self.main_depth += 1
        if tag in self.BLOCK:
            self.handle_data("\n")

    def handle_endtag(self, tag):
        if self.skip:
            if self.skip[-1] == tag:
                self.skip.pop()
            return
        if tag == "title":
            self.in_title = False
        if tag in self.BLOCK:
            self.handle_data("\n")
        if tag in ("main", "article"):
            self.main_depth = max(0, self.main_depth - 1)

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_title:
            self.title.append(data)
        else:
            self.body.append(data)
            if self.main_depth:
                self.main.append(data)


def clean(text):
    return "".join(c if c.isprintable() or c in "\r\n\t" else " " for c in text)


def render(source, text, html):
    title = ""
    if html:
        page = PageText()
        page.feed(text)
        page.close()
        title = " ".join(clean("".join(page.title)).split())[:200]
        text = "".join(page.main).strip() or "".join(page.body)
        text = "\n".join(" ".join(line.split()) for line in clean(text).splitlines() if line.strip())
    else:
        text = clean(text).strip()
    if not text:
        raise FetchError("未找到可读正文，页面可能需要 JavaScript。")
    result = (title + "\n" if title else "") + "来源 " + source + "\n\n" + text
    data = result.encode()
    if len(data) > MAX_BYTES:
        suffix = "\n\n（正文过长，已截取前段）"
        result = data[:MAX_BYTES - len(suffix.encode())].decode("utf-8", "ignore") + suffix
    return result


def read_page(response, source):
    kind = response.headers.get_content_type()
    if not response.headers.get("Content-Type") or kind not in ("text/html", "application/xhtml+xml", "text/plain"):
        raise FetchError("网页类型不支持，仅可读取 HTML 或纯文本。")
    encoding = response.getheader("Content-Encoding", "identity").lower()
    if encoding not in ("identity", "gzip"):
        raise FetchError("不支持该网页的压缩格式。")
    data = response.read(MAX_DOWNLOAD + 1)
    if encoding == "gzip" and len(data) <= MAX_DOWNLOAD:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(MAX_DOWNLOAD + 1)
    if len(data) > MAX_DOWNLOAD:
        raise FetchError("网页超过 1 MiB，请选择更小的页面。")
    charset = response.headers.get_content_charset()
    if not charset and kind != "text/plain":
        meta = re.search(rb"""<meta\b[^>]*?charset\s*=\s*["']?([\w-]+)""", data[:4096], re.I)
        if meta:
            charset = meta[1].decode().lower()
    codec = {"gbk": "gb18030", "gb2312": "gb18030", "gb18030": "gb18030", "big5": "big5",
             "windows-1252": "cp1252", "iso-8859-1": "latin-1"}.get(charset, "utf-8-sig")
    return render(source, data.decode(codec, errors="replace"), kind != "text/plain")


def fetch_page(url):
    for hop in range(MAX_REDIRECTS + 1):
        host, path = parse_url(url)
        source = "https://" + host + path
        with closing(PublicHTTPS(host, timeout=SOCKET_TIMEOUT, context=ssl.create_default_context())) as conn:
            conn.request("GET", path, headers={"User-Agent": "AtmanFetch/1.0", "Accept-Encoding": "gzip",
                                               "Accept": "text/html, application/xhtml+xml, text/plain"})
            with conn.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.getheader("Location")
                    if not location or hop == MAX_REDIRECTS:
                        raise FetchError("网页跳转次数过多或缺少目标地址。")
                    url = urljoin(source, location)
                    continue
                if response.status != 200:
                    raise FetchError(f"网页返回 HTTP {response.status}，无法读取正文。")
                return read_page(response, source)


def serve():
    from mcp.server.fastmcp import FastMCP
    from mcp.types import CallToolResult, TextContent, ToolAnnotations

    service = FastMCP("atman-web", log_level="ERROR")

    @service.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True),
                  structured_output=False)
    def fetch(url: str) -> CallToolResult:
        """读取公开 HTTPS 网页的标题、来源和正文。"""
        try:
            text = fetch_page(url)
        except FetchError as exc:
            message = str(exc)
        except TimeoutError:
            message = "网页连接或读取超时。"
        except ssl.SSLError:
            message = "无法验证网页的 HTTPS 连接。"
        except (OSError, EOFError, ValueError, zlib.error, http.client.HTTPException):
            message = "网页获取失败，请检查域名和网络。"
        else:
            return CallToolResult(content=[TextContent(type="text", text=text)])
        return CallToolResult(isError=True, content=[TextContent(type="text", text=message)])

    service.run(transport="stdio")


if __name__ == "__main__":
    serve()
