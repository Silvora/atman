"""联网检索。固定服务地址，查询参数只来自用户明确提交的关键词。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from html import unescape
import http.client
import json
import re
import sys
from urllib.parse import urlencode

from .fetch import PublicHTTPS, FetchError, clean, parse_url


def request(endpoint, params):
    host, path = parse_url(endpoint)
    with closing(PublicHTTPS(host, timeout=6)) as conn:
        conn.request("GET", path + "?" + urlencode(params),
                     headers={"Accept": "application/json", "User-Agent": "AtmanSearch/1.0"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise FetchError(f"搜索接口返回 HTTP {response.status}")
            raw = response.read(524289)
            if len(raw) > 524288:
                raise FetchError("搜索结果过大。")
            return json.loads(raw)


def results(provider, query, endpoint):
    if provider == "GitHub":
        data = request("https://api.github.com/search/repositories", {"q": query, "per_page": 5})
        for item in data["items"]:
            yield item["full_name"], item["html_url"], item.get("description"), item.get("homepage")
    elif provider == "Crossref":
        data = request("https://api.crossref.org/works",
                       {"query.title": query, "rows": 5, "select": "title,URL,publisher"})
        for item in data["message"]["items"]:
            if item.get("title"):
                yield item["title"][0], item["URL"], item.get("publisher"), None
    else:
        data = request(endpoint, {"q": query, "format": "json"})
        for item in data["results"][:20]:
            yield item["title"], item["url"], item.get("content"), None


def plain(value):
    return " ".join(clean(unescape(re.sub("<[^>]{0,150}>", "", str(value or "")))).split())


def valid_url(url):
    if not isinstance(url, str) or len(url) > 768:
        return False
    try:
        parse_url(url)
        return True
    except FetchError:
        return False


def search(query, endpoint=None):
    query = query.strip()
    if not 1 <= len(query) <= 160 or not query.isprintable():
        raise FetchError("请输入 1 到 160 个字符的搜索词。")
    providers = ["SearXNG"] if endpoint else ["GitHub", "Crossref"]
    hits, failed, seen = [], [], set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(lambda p: list(results(p, query, endpoint)), name) for name in providers}
        for name, job in jobs.items():
            try:
                rows = job.result()
            except (ValueError, OSError, http.client.HTTPException, KeyError, TypeError, AttributeError, IndexError):
                failed.append(name)
                continue
            for rank, (title, url, snippet, site) in enumerate(rows):
                if not valid_url(url) or url in seen or not plain(title):
                    continue
                seen.add(url)
                hits.append((rank, {"title": plain(title)[:150], "url": url, "source": name,
                                    "snippet": plain(snippet)[:180], "site": site if valid_url(site) else None}))
    if len(failed) == len(providers):
        raise FetchError("搜索服务暂不可用，请检查网络、接口配置或请求限额。")
    return {"items": [r for _, r in sorted(hits, key=lambda x: x[0])[:5]], "failed": failed}


def serve(endpoint):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import CallToolResult, TextContent, ToolAnnotations

    server = FastMCP("atman-search", log_level="ERROR")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True),
                 structured_output=False)
    def search_web(query: str) -> CallToolResult:
        """按关键词搜索，返回来源、标题、摘要及 HTTPS 链接。"""
        try:
            text = json.dumps(search(query, endpoint), ensure_ascii=False)
            return CallToolResult(content=[TextContent(type="text", text=text)])
        except FetchError as exc:
            return CallToolResult(isError=True, content=[TextContent(type="text", text=str(exc))])

    server.run(transport="stdio")


if __name__ == "__main__":
    serve(sys.argv[1] if len(sys.argv) > 1 else None)
