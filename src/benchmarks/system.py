"""使用隔离的临时目录、真实本地 MCP 子进程和实际权重验收系统，不访问公网。"""

from contextlib import closing
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from uuid import uuid4

import torch

from ..agents.agent import Agent
from ..agents.knowledge import Knowledge
from ..api.server import make_server
from ..harness.inference import Inference
from ..harness.mcp.client import Service, services
from ..harness.memory import Memory
from ..harness.registry import build_registry
from ..harness.session import TaskStore
from ..pretraining.data import sha256_file
from .report import write_json


def summarize(rows):
    times = sorted(r['ms'] for r in rows)
    return {'passed': sum(row['passed'] for row in rows), 'cases': len(rows),
            'p50_ms': times[math.ceil(len(times) * .50) - 1], 'p95_ms': times[math.ceil(len(times) * .95) - 1]}


def api_probe(size, device, chat, tools):
    """服务只绑定回环地址和临时端口，复用已加载的模型，退出时关闭端口。"""
    with make_server(0, device, distilled_tools=True) as server:
        server.state.models[size] = chat
        server.state.tool_models[size] = tools
        worker = Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        worker.start()
        try:
            with closing(HTTPConnection('127.0.0.1', server.server_port, timeout=40)) as connection:
                connection.request('GET', '/api/health')
                health = connection.getresponse()
                ready = json.loads(health.read())
                if health.status != 200 or not ready['files_ready'][size] or not ready['distilled_tools']:
                    return False
                body = json.dumps({'id': uuid4().hex, 'model': size, 'prompt': '6*7'})
                connection.request('POST', '/api/agent/chat', body, {'Content-Type': 'application/json'})
                response = connection.getresponse()
                return response.status == 200 and json.loads(response.read())['answer'] == '42'
        finally:
            server.shutdown()
            worker.join()


def exercise(size, chat, tools, root):
    docs = root / 'docs'
    docs.mkdir()
    text = '橙色工坊的访客登记处位于北楼三层。'
    (docs / 'guide.md').write_text(text, encoding='utf-8')
    todo = Service('todo', (sys.executable, '-B', '-m', 'src.harness.mcp.todo', str(root / 'todo.sqlite3')),
                   ('list_tasks',), approval_tools=('add_task',))
    registry = build_registry((*services(docs), todo))
    knowledge = Knowledge(docs)

    def session(owner):
        return Agent(size, generate=chat, tool_generate=tools, registry=registry, knowledge=knowledge,
                     memory=Memory(root / 'memory.db', owner), tasks=TaskStore(size, owner, root / 'tasks.db'))

    a, b = session('first'), session('second')
    results = []

    def probe(category, name, check):
        start = perf_counter()
        passed = bool(check())
        results.append({'category': category, 'name': name, 'passed': passed,
                        'ms': round(1000 * (perf_counter() - start), 2)})

    def handoff():
        result = a.ask('/team 1.5千米换算成米 | 上一步+250')
        return (result['answer'] == '1. 1500 米\n2. 1750'
                and [s['role'] for s in result['steps']] == ['units', 'math']
                and sum(e['event'] == 'verified' for e in result['events']) == 2)

    def resume():
        paused = a.ask('/pause /plan 9*8 | 上一步+4')
        if paused['status'] != 'paused' or paused['usage']['attempts'] != 1:
            return False
        command = '/resume ' + paused['task_id']
        if b.ask(command)['stop_reason'] != 'task_missing':
            return False
        recovered = session('first').ask(command)
        return (recovered['answer'] == '76' and recovered['usage']['attempts'] == 2
                and a.ask(command)['stop_reason'] == 'task_missing')

    def memory():
        saved = a.ask('/remember 我的代号是云杉')
        other = session('first')
        return (saved['status'] == 'ok' and '云杉' in other.ask('/recall 代号')['answer']
                and '云杉' not in b.ask('/recall 代号')['answer'] and '已删除' in other.ask('/forget 1')['answer']
                and '云杉' not in a.ask('/recall 代号')['answer'])

    def rag():
        result = a.ask('/rag 橙色工坊的访客登记处在哪里？')
        return (result['stop_reason'] in ('grounded', 'excerpts') and '北楼三层' in result['answer']
                and 'guide.md#L1' in result['answer'])

    def autonomous():
        result = a.ask('/auto 19+27')
        return (result['answer'] == '46' and len(result.get('steps', [])) == 1
                and result['steps'][0]['source'] == 'model')

    def clarification():
        first = a.ask('/auto 全程是1.25，换成米是多少？')
        reply = a.ask('千米')
        return (first['status'] == 'clarify' and not first['tool_call'] and reply['answer'] == '1250 米'
                and reply['tool_call']['tool'] == 'convert')

    def explicit_chain():
        result = a.ask('/auto 先算8乘90，再减去120，最后把结果从秒换算成分钟')
        return (result['answer'] == '10 分钟' and result['usage']['decisions'] == 0
                and [s['source'] for s in result['steps']] == ['rule'] * 3)

    def scoped_rag():
        # 目录索引构建后才加入文件，验证检索的是当次 MCP 读取的内容。
        (docs / 'hours.txt').write_text('图书归还窗口周五开放。', encoding='utf-8')
        result = a.ask('/rag /read hours.txt | 图书归还窗口哪天开放？')
        return (result['status'] == 'ok' and '周五' in result['answer']
                and result['citations'][0]['source'] == 'hours.txt#L1'
                and a.ask('/rag /read hours.txt | 橙色工坊的访客登记处')['stop_reason'] == 'no_evidence')

    def mixed_plan():
        result = a.ask('/auto 每箱有8瓶，3箱共有多少瓶，再减去5，最后乘2')
        return (result['answer'] == '38' and [s['result'] for s in result['steps']] == ['24', '19', '38']
                and result['steps'][0]['source'] == 'model' and result['usage']['recoveries'] <= 2)

    def preference():
        a.ask('/prefer 风格=简洁')
        return ('风格=简洁' in session('first').ask('/preferences')['answer']
                and '风格=简洁' not in b.ask('/preferences')['answer'].split('。')[0]
                and '已删除' in a.ask('/unprefer 风格')['answer'])

    def approved_write():
        requested = a.ask('/mcp todo.add_task {"title":"整理笔记"}')
        command = '/approve ' + requested['approval']['id']
        return (not (root / 'todo.sqlite3').exists() and b.ask(command)['stop_reason'] == 'approval_invalid'
                and a.ask(command)['stop_reason'] == 'approved' and a.ask(command)['stop_reason'] == 'approval_invalid'
                and '整理笔记' in a.ask('/mcp todo.list_tasks')['answer'])

    def hybrid():
        rows, detail = knowledge.index.search('访客登记处')
        return (rows[0].source == 'guide.md#L1' and detail['hits'][0]['lexical_rank'] == 1
                and detail['hits'][0]['vector_rank'] == 1)

    probe('planning', 'conversion_to_calculation', lambda: a.ask('/plan 2吨换成千克 | 上一步-900')['answer'] == '1100')
    probe('planning', 'team_review', handoff)
    probe('planning', 'clarify_then_convert', clarification)
    probe('planning', 'explicit_three_steps', explicit_chain)
    probe('planning', 'model_and_verified_continuation', mixed_plan)
    probe('harness', 'unsupported_goal', lambda: a.ask('/auto 查一下明天的天气')['stop_reason'] == 'unsupported_goal')
    probe('harness', 'pause_resume_isolation', resume)
    probe('harness', 'step_limit', lambda: a.ask('/plan 1+1 | 2+2 | 3+3 | 4+4 | 5+5')['stop_reason'] == 'invalid_plan')
    probe('harness', 'no_external_handoff', lambda: a.ask('/plan 2+2 | /read 上一步')['stop_reason'] == 'invalid_plan')
    probe('mcp', 'stdio_read', lambda: a.ask('/read guide.md')['answer'] == text)
    probe('mcp', 'read_only', lambda: a.ask('/mcp files.write_file {}')['stop_reason'] == 'unknown_tool')
    probe('mcp', 'approve_once', approved_write)
    probe('memory', 'isolation_and_delete', memory)
    probe('memory', 'persistent_preference', preference)
    probe('rag', 'hybrid_retrieval', hybrid)
    probe('rag', 'verified_quote_or_source_fallback', rag)
    probe('rag', 'no_evidence', lambda: a.ask('/rag 潮汐发电')['stop_reason'] == 'no_evidence')
    probe('rag', 'scoped_live_document', scoped_rag)
    probe('api', 'local_health_and_chat', lambda: api_probe(size, chat.device, chat, tools))
    probe('model', 'distilled_auto', autonomous)
    return results


def run(size, device, rl, student, output):
    chat = Inference(size, rl, device, stage='rl')
    tools = Inference(size, student, device, stage='distill')
    start = perf_counter()
    chat.load()
    tools.load()
    loaded_ms = round((perf_counter() - start) * 1000, 2)
    with TemporaryDirectory(prefix='atman-system-') as tmp:
        rows = exercise(size, chat, tools, Path(tmp))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {'size': size, 'device': chat.device, 'load_ms': loaded_ms,
              'rl_sha256': sha256_file(rl), 'distill_sha256': sha256_file(student),
              'process_peak_rss_bytes': rss if sys.platform == 'darwin' else rss * 1024,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if chat.device == 'cuda' else None,
              'summary': summarize(rows), 'cases': rows}
    write_json(output, result)
    print(size, result['summary'], '未通过：', [r['name'] for r in rows if not r['passed']], output)
