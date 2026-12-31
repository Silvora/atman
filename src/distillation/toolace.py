"""ToolACE 只解析公开训练记录的首个单次调用，绝不执行原文中的函数。"""

import ast
from collections import Counter
import json
import re

from ..agents.prompts import message
from ..pretraining.data import sha256_file
from .catalog import decisions, loads, safe, toolset
from .dynamic import within
from .sources import RAW, clean, compact, digest, template
from .xlam import ALLOWED, EXCLUDE, REJECT, eligible, grounded

SOURCE = RAW / 'distill_toolace.json'
HASH = 'ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e'


def identifier(name):
    # 原始名称可含空格，转换成模型可用的静态标识符，定义与标签同时转换。
    return re.sub(r'[^a-zA-Z0-9]+', '_', re.sub('([a-z0-9])([A-Z])', r'\1_\2', name)).strip('_').lower()


def parse_single(text):
    match = re.fullmatch(r'\[([^()\[\]]{1,72})\((.*)\)\]', text)
    if not match:
        raise ValueError('非单次调用')
    node = ast.parse('call(' + match[2] + ')', mode='eval').body
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'call'
            or node.args or not node.keywords or len(node.keywords) > 6):
        raise ValueError('仅接受具名参数')
    args = {}
    for kw in node.keywords:
        if not kw.arg or kw.arg in args or not isinstance(kw.value, ast.Constant):
            raise ValueError('拒绝重复字段或表达式')
        args[kw.arg] = kw.value.value
    return match[1], args


def example(row, forbidden):
    question, response = row['conversations']
    goal, reply = question['value'].strip(), response['value'].strip()
    if (question['from'] != 'user' or response['from'] != 'assistant' or not 6 < len(goal) <= 240
            or not safe(goal) or not safe(reply) or len(reply) > 480 or REJECT.search(goal + reply)):
        return
    tools, _ = json.JSONDecoder().raw_decode(row['system'].split('invoke:', 1)[1].lstrip())
    allowed = {}
    for fn in tools:
        name = identifier(fn['name'])
        if (not ALLOWED.match(name) or name in forbidden or REJECT.search(compact(fn))
                or EXCLUDE.search(compact(fn)) or EXCLUDE.search(name)):
            continue
        if fn['name'] in allowed or name in {f['name'] for f in allowed.values()}:
            return
        allowed[fn['name']] = dict(fn, name=name)
    if reply.lower().startswith(('none of the functions', 'none of the provided functions')):
        if len(allowed) != len(tools) or EXCLUDE.search(goal + reply):
            return
        _, specs = toolset(list(allowed.values()), ALLOWED)
        if len(specs) == len(tools) and len(specs) <= 3:
            return 'unavailable', [message('system', '工具或信息不足时请说明限制或询问缺失信息，不编造结果。可用工具：'
                                           + compact(specs)), message('user', goal), message('assistant', reply)]
        return
    original, args = parse_single(reply)
    fn = allowed[original]
    msgs = decisions(goal, list(allowed.values()), [(fn['name'], args, '')], read_only=ALLOWED)[0][1]
    if eligible(msgs, forbidden) and grounded(goal, loads(msgs[-1]['content'])):
        return 'schema_single', msgs


def verified_rows(blocked, unseen, tokenizer, ids):
    if sha256_file(SOURCE) != HASH:
        raise ValueError('ToolACE 原始文件校验失败')
    forbidden = {identifier(loads(r['messages'][-1]['content'])['tool']) for r in unseen}
    rows = json.loads(SOURCE.read_bytes())
    counts = Counter(clean(row['conversations'][0]['value']) for row in rows)
    for i, row in enumerate(rows, 1):
        goal = row['conversations'][0]['value'].strip()
        ref = f'{SOURCE.name}:{i}'
        if counts[clean(goal)] != 1 or blocked.blocked(goal, [], ref):
            continue
        try:
            item = example(row, forbidden)
        except (SyntaxError, KeyError, TypeError, ValueError, IndexError, AttributeError):
            continue
        if item and within(item[1], tokenizer, ids):
            blocked.prompts.add(clean(goal))
            yield dict(messages=item[1], source_ref=ref, group=digest('toolace:' + template(goal)),
                       kind=item[0], origin='toolace')
