"""网页与 Agent 服务。默认仅监听本机，可用 --host 指定可信内网的地址。"""

import argparse
from collections import OrderedDict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import Event, Lock
from time import monotonic

from .inference import Inference, ROOT
from .runtime import Agent


WEB = ROOT / "web"
MAX_BODY = 32768


class Sessions:
    """每个规格仅加载一次权重。串行执行推理，独立保存各会话的短期状态。"""

    def __init__(self, device=None):
        self.models = {size: Inference(size, device=device) for size in ("s", "m")}
        self.sessions = OrderedDict()
        self.lock = Lock()
        self.active = {}
        self.active_lock = Lock()

    def cancel(self, request_id):
        with self.active_lock:
            event = self.active.get(request_id)
            if event:
                event.set()

    def chat(self, data):
        size, prompt = data.get("model"), data.get("prompt")
        limit = data.get("max_new_tokens", 128)
        session = data.get("session")
        request_id = data.get("id")
        if (size not in ("s", "m") or type(limit) is not int or not 1 <= limit <= 448
                or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096
                or not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{32}", request_id)
                or (session is not None and not isinstance(session, str))):
            raise ValueError("请检查模型、输入和生成长度（1 到 448）。")
        prompt.encode("utf-8")
        event = Event()
        with self.active_lock:
            if request_id in self.active or len(self.active) >= 8:
                return 429, {"error": "请求过多，请稍后再试。"}
            self.active[request_id] = event
        try:
            with self.lock:
                if event.is_set():
                    return 409, {"error": "本轮已取消。"}
                while self.sessions and next(iter(self.sessions.values()))[0] < monotonic() - 1800:
                    self.sessions.popitem(last=False)
                if session is None:
                    session = secrets.token_urlsafe(24)
                    agent = Agent(size, generate=self.models[size])
                elif session in self.sessions and self.sessions[session][1].size == size:
                    agent = self.sessions[session][1]
                else:
                    return 410, {"error": "会话已失效，请开始新对话。"}
                # 取消时丢弃本轮改动，保留此前完整会话。
                previous = agent.history.copy(), agent.pending, agent.last_result
                agent.generate = partial(self.models[size], limit=limit, cancel=event)
                result = agent.ask(prompt)
                if event.is_set() or result["stop_reason"] == "inference_error":
                    agent.history, agent.pending, agent.last_result = previous
                if event.is_set():
                    return 409, {"error": "本轮已取消。"}
                if result["stop_reason"] == "inference_error":
                    return 503, {"error": "模型加载或推理失败，请检查服务端权重、分词器和设备。"}
                self.sessions[session] = (monotonic(), agent)
                self.sessions.move_to_end(session)
                if len(self.sessions) > 64:
                    self.sessions.popitem(last=False)
                return 200, {**result, "session": session}
        finally:
            with self.active_lock:
                self.active.pop(request_id, None)


def allowed_source(host, origin, address, bind_host, web_port):
    # 即使监听所有网卡，也只接受实际接收请求的接口地址或显式配置的主机名。
    names = {address}
    if bind_host != "0.0.0.0":
        names.add(bind_host.lower())
    if address == "127.0.0.1":
        names.add("localhost")
    match = re.fullmatch(r"([a-z0-9.-]+)(?::[0-9]{1,5})?", host.lower())
    if not match or match[1] not in names:
        return False
    if origin is None or origin == "http://" + host.lower():
        return True
    suffix = "" if web_port == 80 else f":{web_port}"
    return any(origin == f"http://{name}{suffix}" for name in names)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def handle(self):
        # 浏览器关闭页面或中止大文件下载时，连接可能在响应发完前关闭。
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, *args):
        # 不记录用户问题、会话标识或请求正文。
        pass

    def allowed(self):
        return allowed_source(self.headers.get("Host", ""), self.headers.get("Origin"),
                              self.connection.getsockname()[0], self.server.bind_host, self.server.web_port)

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        origin = self.headers.get("Origin")
        if origin and self.allowed():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.reply(200 if self.allowed() else 403, {})

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "主机地址或页面来源未获允许。"})
        if self.path == "/api/agent":
            return self.reply(200, {"service": "atman", "models": {
                key: value.path.is_file() and (ROOT / "outputs/tokenizer/tokenizer.json").is_file()
                for key, value in self.server.state.models.items()}})
        super().do_GET()

    def send_head(self):
        # 只提供网页目录中的公开静态资源，阻止目录枚举和越界符号链接。
        path = Path(self.translate_path(self.path)).resolve()
        if path == WEB:
            path = (WEB / "index.html").resolve()
        if not self.allowed() or not path.is_relative_to(WEB) or not path.is_file() or (
                path != WEB / "index.html" and path.relative_to(WEB).parts[0] not in ("vendor", "models")):
            self.send_error(404)
            return None
        return super().send_head()

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "来源未获允许。"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "请发送 JSON。"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.reply(413, {"error": "请求为空或过长。"})
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError
            if self.path == "/api/agent/chat":
                return self.reply(*self.server.state.chat(data))
            if self.path == "/api/agent/cancel":
                if not isinstance(data.get("id"), str):
                    raise ValueError
                self.server.state.cancel(data["id"])
                return self.reply(200, {})
            if self.path == "/api/agent/reset":
                if not isinstance(data.get("session"), str):
                    raise ValueError
                with self.server.state.lock:
                    self.server.state.sessions.pop(data["session"], None)
                return self.reply(200, {})
            self.reply(404, {"error": "接口不存在。"})
        except (ValueError, RecursionError):
            self.reply(400, {"error": "请求无效，请检查模型、输入和生成长度。"})


def make_server(port=8765, device=None, web_port=3000, host="127.0.0.1"):
    server = ThreadingHTTPServer((host, port), Handler)
    server.bind_host = host
    server.web_port = web_port
    server.state = Sessions(device)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="监听的 IPv4 地址或主机名，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--web-port", type=int, default=3000, help="额外允许的同主机静态页面端口")
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"))
    args = parser.parse_args()
    with make_server(args.port, args.device, args.web_port, args.host) as server:
        print(f"Atman · http://{args.host}:{server.server_port}  （Ctrl+C 停止）", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
