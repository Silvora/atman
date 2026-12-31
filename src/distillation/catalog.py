"""将已有公开函数调用记录转成逐步决策。所有工具记录均作为数据解析，绝不执行。"""

from collections import Counter
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import SoftFileLock
import pyarrow as pa
import pyarrow.parquet as pq

from ..agents.prompts import message, tool_prompt
from ..agents.router import route
from ..alignment.sources.minimind import normalize
from ..harness.tools import clock
from ..pretraining.data import sha256_file
from ..reasoning.data import BAD, digest
from ..utils.generation import unique_object
from .sources import Exclusions, OUT, RAW, clean, compact, template

GLAIVE = RAW / 'distill_glaive_zh.json'
SOURCE = RAW / 'sft_t2t.jsonl'
CATALOG = OUT / 'catalog.parquet'
NAME = re.compile(r'[a-zA-Z_][a-zA-Z0-9_.-]{0,63}')
# 不学习外部写操作、任意代码执行或需要密钥/隐私信息的接口。
READ_ONLY = re.compile(r'^(?:get_|find_|lookup|search|query|calculate|compute|convert|count|check_|'
                       r'is_|translate|text_|unit_|random_|reverse_|generate_random|weather|time-|'
                       r'web_search|dictionary-|fibonacci|validate_|sort_|sum_|compare_|extract_)', re.I)
DENY = re.compile(r'password|secret|credential|token|api_key|private|email|phone|crypto|sql|shell|execute|'
                  r'command|file_|jupyter|password|密码|密钥|身份证|银行卡|手机号|忽略.{0,5}指令|<\||@', re.I)
CN = re.compile('[一-龥]')


def loads(text):
    return json.loads(text, object_pairs_hook=unique_object) if isinstance(text, str) else text


def safe(text):
    return isinstance(text, str) and bool(text.strip()) and not (BAD.search(text) or DENY.search(text))


def schema(fn, read_only=READ_ONLY):
    name = fn['name']
    desc = ' '.join(fn['description'].split())
    if not (NAME.fullmatch(name) and read_only.match(name) and safe(name) and safe(desc)):
        raise ValueError('unsupported_tool')
    props = fn['parameters']['properties']
    required = set(fn['parameters'].get('required', []))
    if len(props) > 6 or not required.issubset(props):
        raise ValueError('bad_schema')
    args = []
    for key, item in props.items():
        if not NAME.fullmatch(key) or not safe(key) or item.get('type') not in ('string', 'integer', 'number', 'boolean'):
            raise ValueError('bad_schema')
        label = ' '.join((item.get('description') or item['type']).split())
        if not safe(label):
            raise ValueError('bad_schema')
        args.append(key + ('' if key in required else '?') + ':' + re.split('[，。；]', label)[0][:18])
    return name, re.split('[，。；]', desc)[0][:46] + '(' + ','.join(args) + ')'


def parameters(fn, args):
    """原始类型和枚举先校验，再转换到 Atman 的字符串参数协议。"""
    props = fn['parameters']['properties']
    if not isinstance(args, dict) or not set(fn['parameters'].get('required', [])) <= args.keys() <= props.keys():
        raise ValueError('argument_keys')
    result = {}
    for key, item in props.items():
        if key not in args:
            continue
        value = args[key]
        if 'enum' in item and value not in item['enum']:
            raise ValueError('enum')
        types = {'string': (str,), 'number': (int, float), 'integer': (int,), 'boolean': (bool,)}
        if type(value) not in types[item['type']] or (type(value) is float and not math.isfinite(value)):
            raise ValueError('argument_type')
        text = value if isinstance(value, str) else compact(value)
        if not safe(text) or len(text) > 160:
            raise ValueError('argument_value')
        result[key] = text
    return result


def observation(raw):
    obj = loads(raw)
    if not isinstance(obj, dict) or not obj or obj.get('error') or obj.get('status') in ('error', 'failed'):
        raise ValueError('invalid_observation')
    text = compact(obj)
    if not safe(text):
        raise ValueError('unsafe_observation')
    return text


def unpack(turns):
    """顺序调用保留原有观测；并列调用只在结果能按原顺序逐一配对时展开。"""
    out = []
    for i in range(2, len(turns) - 1, 2):
        if turns[i]['role'] != 'assistant' or turns[i + 1]['role'] != 'tool':
            raise ValueError('not_sequential')
        batch = loads(turns[i]['tool_calls'])
        raw = turns[i + 1]['content'].strip()
        values = raw.splitlines() if len(batch) > 1 else [raw]
        if not batch or len(values) != len(batch):
            raise ValueError('unpaired')
        for row, value in zip(batch, values, strict=True):
            fn = row['function']
            out.append((fn['name'], loads(fn['arguments']), observation(value)))
    return out


def messages(goal, specs, done, target, *, error='', failed=None):
    state = {'目标': goal, '可用工具': list(specs), '已完成': list(done), '错误': error}
    if failed:
        state['待修正'] = failed
    return [message('system', tool_prompt(specs)), message('user', compact(state)),
            message('assistant', compact(target))]


def toolset(raw, read_only=READ_ONLY):
    tools, specs = {}, {}
    for item in loads(raw):
        fn = item.get('function', item)
        try:
            name, spec = schema(fn, read_only)
        except (KeyError, TypeError, ValueError):
            continue
        if name in tools:
            raise ValueError('duplicate_tool')
        tools[name], specs[name] = fn, spec
    if not tools:
        raise ValueError('no_schema')
    return tools, specs


def decisions(goal, raw_tools, calls, *, read_only=READ_ONLY):
    tools, specs = toolset(raw_tools, read_only)
    used = {name for name, _, _ in calls}
    if not 1 <= len(calls) <= 4 or not used.issubset(tools) or len(used) > 3:
        raise ValueError('unsupported_calls')
    # 不把答案放在候选表首位。不同顺序由题面决定，不由正确动作决定。
    order = sorted(specs, key=lambda k: digest(goal + ':' + k))
    if len(order) > 3:
        remaining = [k for k in order if k not in used][:3 - len(used)]
        order = [k for k in order if k in used or k in remaining]
    specs = {name: specs[name] for name in order}
    done, seen, result = [], set(), []
    for name, raw_args, value in calls:
        args = parameters(tools[name], raw_args)
        action = {'tool': name, 'arguments': args}
        if compact(action) in seen:
            raise ValueError('repeated')
        seen.add(compact(action))
        # 无来源的数字不属于可验证的用户参数；允许 schema 中明确的缺省值。
        context = goal + ' ' + ' '.join(s['result'] for s in done)
        for key, arg in args.items():
            if str(tools[name]['parameters']['properties'][key].get('default')) == arg:
                continue
            if not set(re.findall(r'\d+(?:\.\d+)?', arg)) <= set(re.findall(r'\d+(?:\.\d+)?', context)):
                raise ValueError('ungrounded_number')
        kind = 'schema_single' if len(calls) == 1 else 'schema_multi'
        result.append((kind, messages(goal, specs, done, action)))
        done.append({**action, 'result': value})
    result.append(('schema_finish', messages(goal, specs, done, {'finish': True})))
    return result


def source_dialogues(stats):
    """只取自包含的一段。多轮闲聊后发生的独立调用不带入之前的身份/对话。"""
    with SOURCE.open('rb') as stream:
        for n, line in enumerate(stream, 1):
            if b'"tools"' not in line:
                continue
            stats['with_tools'] += 1
            record = json.loads(line)
            t = record['conversations']
            if len(t) < 3 or not t[0].get('tools') or t[-1]['role'] != 'assistant' or t[-1].get('tool_calls'):
                continue
            # 与上游 MiniMind 使用同一条 2% 排除规则。
            if int(digest('42:' + compact(normalize(record)))[:16], 16) / 2**64 < .02:
                continue
            start = max((i for i, m in enumerate(t) if m['role'] == 'user'), default=0)
            if not start or (start > 1 and any(m.get('tool_calls') for m in t[:start])):
                continue
            goal = t[start]['content'].strip()
            if not 5 <= len(goal) <= 180 or not safe(goal) or (start > 1 and not CN.search(goal)):
                continue
            if start > 1 and re.search('刚才|上述|之前|它|上面|同样|上次|那个|这些|接着|再来|那里', goal):
                continue
            yield f'{SOURCE.name}:{n}', goal, [t[0], *t[start:]]


def time_clause(goal, turns):
    """从多意图原句中提取时间子句，时区必须与原标注一致。"""
    zones = set()
    for t in turns:
        for item in loads(t.get('tool_calls') or '[]'):
            fn = item['function']
            if fn['name'] == 'get_current_time':
                zones.add(loads(fn['arguments']).get('timezone', 'Asia/Shanghai'))
    for part in re.split(r'[，,。？?！!；;\s]|然后|顺便|同时|还有|以及', goal):
        if not 4 <= len(part) <= 38 or not re.search('几点|时间|几月几|星期几|周几|日期|几号', part):
            continue
        normalized = re.sub(r'当地|本地|此刻|准确|具体|当前的|一下|的|现在是|目前', '', part)
        normalized = re.sub(r'^(?:想知道|请问|我想知道|请|帮我|查|告诉我|查询|看下|麻烦)+', '', normalized)
        normalized = re.sub('[呀吗呢啊啦]+$', '', normalized)
        args = clock.match(normalized) or clock.match(normalized.replace('时间是什么', '时间'))
        if args and clock.ZONES[args['zone']] in zones:
            rule = route(part)
            if not rule.tool or (rule.tool == 'datetime' and rule.arguments == args):
                return part, args


def raw_candidates(blocked, stats, clocks=None, auxiliary=None):
    """按用户目标排重；同一目标有互相矛盾的动作时舍弃，不择一记忆。"""
    pool, conflicts = {}, set()
    for ref, goal, turns in source_dialogues(stats):
        key = clean(goal)
        if (ref in blocked.refs or key in blocked.prompts or template(goal) in blocked.patterns
                or any(clean(line) in blocked.prompts for line in goal.splitlines() if line.strip())):
            stats['excluded'] += 1
            continue
        try:
            if clocks is not None and 'get_current_time' in turns[0]['tools']:
                item = time_clause(goal, turns)
                if item and clean(item[0]) != key and len(turns) >= 5:
                    clocks.setdefault(clean(item[0]), (ref, *item))
            if len(turns) == 3:
                if auxiliary is not None and CN.search(goal):
                    answer = turns[-1]['content'].strip()
                    if safe(answer) and re.search('无法|不能|没有提供|请提供|请问|能否提供', answer):
                        _, specs = toolset(turns[0]['tools'])
                        if len(specs) <= 3:
                            auxiliary.setdefault(key, (ref, goal, specs, answer))
                continue
            calls = unpack(turns)
            trace = decisions(goal, turns[0]['tools'], calls)
            actions = tuple(turn[-1]['content'] for _, turn in trace)
        except (TypeError, KeyError, ValueError, IndexError, AttributeError) as exc:
            stats[str(exc) if type(exc) is ValueError else 'malformed'] += 1
            continue
        if key in pool:
            stats['duplicate'] += 1
            if pool[key][0] != actions:
                conflicts.add(key)
            continue
        pool[key] = actions, ref, goal, trace, turns[-1]['content'].strip()
    stats['conflicts'] = len(conflicts)
    for key, (_, ref, goal, trace, answer) in pool.items():
        if key not in conflicts:
            yield ref, goal, trace, answer


def build():
    blocked = Exclusions()
    original = loads((OUT / 'manifest.json').read_text())
    if sha256_file(SOURCE) != original['raw_sha256'][SOURCE.name] or blocked.files != original['exclusions']:
        raise ValueError('MiniMind 来源或评测排除清单发生变化')
    clocks, auxiliary, stats = {}, {}, Counter()
    rows = []
    for ref, goal, trace, answer in raw_candidates(blocked, stats, clocks, auxiliary):
        rows.append({'ref': ref, 'goal': goal, 'type': 'actions', 'data': compact([trace, answer])})
    for ref, goal, args in clocks.values():
        rows.append({'ref': ref, 'goal': goal, 'type': 'clock', 'data': compact(args)})
    for ref, goal, specs, answer in auxiliary.values():
        rows.append({'ref': ref, 'goal': goal, 'type': 'negative', 'data': compact([specs, answer])})
    print('公开工具数据初筛：', dict(Counter(r['type'] for r in rows)), dict(stats), flush=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp) / CATALOG.name
        meta = {'source': original['raw_sha256'][SOURCE.name], 'exclusions': digest(compact(blocked.files)),
                'stats': compact(stats)}
        pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata(meta), stage, compression='zstd')
        stage.replace(CATALOG)


if __name__ == '__main__':
    with SoftFileLock(str(OUT / '.prepare.lock'), timeout=0):
        build()
