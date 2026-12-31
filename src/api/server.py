"""网页与 Agent 服务。默认本机和内网免令牌；设置 ATMAN_API_TOKEN 可启用 API 认证。"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network
import json
import os
from pathlib import Path
import re
import secrets
from threading import Event, Lock

from ..harness.inference import Inference, ROOT, add_inference_options, tool_inference
from ..harness.mcp import client
from ..agents.agent import Agent, build_registry, features
from ..harness.memory import Memory
from ..harness.session import TASKS, SessionCache, TaskStore


WEB = ROOT / "web"
MAX_BODY = 32768
LAN_NETWORKS = tuple(IPv4Network(cidr) for cidr in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'))


class Sessions:
    """按阶段和规格复用权重。串行执行推理，独立保存各会话的短期状态。"""

    def __init__(self, device=None, servers=(), knowledge=None, database=None, *, distilled_tools=False, int8=False):
        self.registry = build_registry(servers)
        self.knowledge = knowledge
        self.database = database
        # 保留原有 s/m 接口。蒸馏对话与 /auto 共享同一个惰性加载的推理实例。
        sizes = ("s", "m")
        self.models = {size: Inference(size, device=device, int8=int8) for size in sizes}
        students = {size: tool_inference(size, device, int8=int8) for size in sizes}
        self.models.update({f"distill-{size}": model for size, model in students.items()})
        self.tool_models = students if distilled_tools else {}
        self.sessions = SessionCache()
        self.lock = Lock()
        self.active = {}
        self.active_lock = Lock()

    def cancel(self, request_id):
        with self.active_lock:
            event = self.active.get(request_id)
            if event:
                event.set()

    def chat(self, data):
        model_id, prompt = data.get("model"), data.get("prompt")
        limit = data.get("max_new_tokens", 128)
        session = data.get("session")
        request_id = data.get("id")
        owner = data.get("memory_key")
        if owner is not None and (not isinstance(owner, str) or not re.fullmatch("[a-f0-9]{64}", owner)):
            raise ValueError("浏览器标识无效。")
        if (not isinstance(model_id, str) or model_id not in self.models
                or type(limit) is not int or not 1 <= limit <= 448
                or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096
                or not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{32}", request_id)
                or (session is not None and not isinstance(session, str))):
            raise ValueError("请检查模型、输入和生成长度（1 到 448）。")
        prompt.encode("utf-8")
        size = model_id.rsplit("-", 1)[-1]
        model = self.models[model_id]
        event = Event()
        with self.active_lock:
            if request_id in self.active or len(self.active) >= 8:
                return 429, {"error": "请求过多，请稍后再试。"}
            self.active[request_id] = event
        try:
            with self.lock:
                if event.is_set():
                    return 409, {"error": "本轮已取消。"}
                self.sessions.expire()
                if session is None:
                    session = secrets.token_urlsafe(24)
                    memory = Memory(self.database, owner) if self.database and owner else None
                    tasks = TaskStore(model_id, "web:" + (owner or ""), path=TASKS if owner else None)
                    agent = Agent(size, generate=model, registry=self.registry,
                                  knowledge=self.knowledge, memory=memory, tasks=tasks)
                else:
                    agent = self.sessions.find(session, size)
                    if agent is None:
                        return 410, {"error": "会话已失效，请开始新对话。"}
                if not agent.runtime.store.matches(model_id, "web:" + (owner or "")):
                    return 410, {"error": "模型或浏览器标识已变更，请开始新对话。"}
                # 取消时丢弃本轮改动，保留此前完整会话。
                previous = agent.snapshot()
                agent.generate = partial(model, limit=limit, cancel=event)
                if self.tool_models:
                    agent.tool_generate = partial(self.tool_models[size], limit=min(128, limit), cancel=event)
                result = agent.ask(prompt, cancel=event)
                # 已发送的审批请求不能撤回；返回真实结果，避免调用方因误以为取消而重复写入。
                if result["stop_reason"] in ("approved", "outcome_unknown"):
                    self.sessions.keep(session, agent)
                    return 200, {**result, "session": session}
                if event.is_set() or result["stop_reason"] == "inference_error":
                    agent.approval = None
                    agent.restore(previous)
                if event.is_set() and result["status"] != "paused":
                    return 409, {"error": "本轮已取消。"}
                if result["stop_reason"] == "inference_error":
                    return 503, {"error": "模型加载或推理失败，请检查服务端权重、分词器和设备。"}
                self.sessions.keep(session, agent)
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
        # 免令牌模式只信任直接连接的本机和私网 IPv4 地址，不采信转发请求头。
        if self.server.api_token is None:
            peer = IPv4Address(self.client_address[0])
            if not peer.is_loopback and not any(peer in network for network in LAN_NETWORKS):
                return False
        return allowed_source(self.headers.get("Host", ""), self.headers.get("Origin"),
                              self.connection.getsockname()[0], self.server.bind_host, self.server.web_port)

    def authorized(self):
        token = self.server.api_token
        if token is None:
            return True
        value = self.headers.get('Authorization', '')
        return value.isascii() and secrets.compare_digest(value, 'Bearer ' + token)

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
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.reply(200 if self.allowed() else 403, {})

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "客户端地址、主机地址或页面来源未获允许。"})
        if self.path.startswith('/api/') and not self.authorized():
            return self.reply(401, {'error': '需要有效的 Agent 访问令牌。'})
        if self.path == '/api/health':
            state = self.server.state
            tokenizer = (ROOT / 'outputs/tokenizer/tokenizer.json').is_file()
            ready = {key: tokenizer and model.path.is_file() and
                     (key not in state.tool_models or state.tool_models[key].path.is_file())
                     for key, model in state.models.items()}
            return self.reply(200 if any(ready.values()) else 503, {
                'files_ready': ready, 'loaded': [s for s, m in state.models.items() if m.model is not None],
                'distilled_tools': bool(state.tool_models), 'int8': state.models['s'].int8,
            })
        if self.path == "/api/agent":
            return self.reply(200, {"service": "atman", "tools": self.server.state.registry.names(),
                                    "approval_tools": sorted(self.server.state.registry.approval_tools),
                                    "distilled_tools": bool(self.server.state.tool_models),
                                    "tool_models": {s: m.path.is_file() for s, m in self.server.state.tool_models.items()},
                                    "context_length": {s: m.context_length for s, m in self.server.state.models.items()},
                                    "knowledge": self.server.state.knowledge is not None,
                                    "memory": self.server.state.database is not None, "planning": True,
                                    "autonomy": True, "team": True, "tasks": True, "models": {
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
        if not self.authorized():
            return self.reply(401, {'error': '需要有效的 Agent 访问令牌。'})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "请发送 JSON。"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.reply(413, {"error": "请求为空或过长。"})
            data = json.loads(self.rfile.read(length), object_pairs_hook=client.unique_object)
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
                    self.server.state.sessions.remove(data["session"])
                return self.reply(200, {})
            self.reply(404, {"error": "接口不存在。"})
        except (ValueError, RecursionError):
            self.reply(400, {"error": "请求无效，请检查模型、输入和生成长度。"})


def make_server(port=8765, device=None, web_port=3000, host="127.0.0.1", *, servers=(), knowledge=None, database=None,
                distilled_tools=False, int8=False, api_token=None):
    if api_token is not None and not re.fullmatch(r'[!-~]{24,256}', api_token):
        raise ValueError('ATMAN_API_TOKEN 必须为 24 到 256 位非空白 ASCII 字符')
    state = Sessions(device, servers, knowledge, database, distilled_tools=distilled_tools, int8=int8)
    server = ThreadingHTTPServer((host, port), Handler)
    server.bind_host = host
    server.web_port = web_port
    server.state = state
    server.api_token = api_token
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="监听的 IPv4 地址或主机名，默认 0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--web-port", type=int, default=3000, help="额外允许的同主机静态页面端口")
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"))
    client.add_options(parser)
    add_inference_options(parser)
    args = parser.parse_args()
    if args.int8 and args.device not in (None, 'cpu'):
        parser.error('--int8 只能用于 CPU')
    try:
        servers, knowledge, database = features(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    token = os.environ.get('ATMAN_API_TOKEN')
    if token is not None and not re.fullmatch(r'[!-~]{24,256}', token):
        parser.error('ATMAN_API_TOKEN 必须为 24 到 256 位非空白 ASCII 字符')
    with make_server(args.port, args.device, args.web_port, args.host, servers=servers,
                     knowledge=knowledge, database=database, distilled_tools=args.distilled_tools,
                     int8=args.int8, api_token=token) as server:
        if args.host == "0.0.0.0":
            print(f"Atman · 监听 0.0.0.0:{server.server_port}  （Ctrl+C 停止）", flush=True)
            print(f"浏览器访问：http://<服务器内网IP>:{server.server_port}", flush=True)
        else:
            print(f"Atman · http://{args.host}:{server.server_port}  （Ctrl+C 停止）", flush=True)
        if token is None and args.host not in ('localhost', '127.0.0.1'):
            print('已开启内网免令牌访问。请仅向可信设备开放此端口，勿转发到公网。', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
