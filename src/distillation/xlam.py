"""APIGen 公开单调用标注。教师仅翻译原题，核对实参后再独立预测，不执行第三方接口。"""

from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import SoftFileLock
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ..agents.prompts import message
from ..pretraining.data import sha256_file
from .catalog import CN, READ_ONLY, decisions, loads, safe
from .sources import OUT, RAW, clean, compact, digest, template
from .teacher import Teacher, accepts

SOURCE = RAW / 'distill_xlam.json'
HASH = '4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6'
TRANSLATIONS = OUT / 'xlam_zh.parquet'
TYPES = {'str': 'string', 'float': 'number', 'int': 'integer', 'bool': 'boolean'}
# 额外的只读前缀仅用于离线 xLAM 数据，不改变线上工具权限或旧评测集合。
ALLOWED = re.compile(READ_ONLY.pattern + r'|^(?:list_|fetch_|retrieve_|current_|latest_|weather_|'
                     r'product_|products_|movie_|movies_|books?_|cities_|city_|country_|airport_|'
                     r'place_|places_|timezone_|distance_|forecast_|news_|average_|max_|min_|'
                     r'factorial|area_|volume_|temperature_|currency_|statistics_|mean_|median_|'
                     r'compound_interest|probability_|euclidean_|triangle_|square_|rectangle_|'
                     r'projectile_|v1_(?:city|country|airports|cars|animals|holidays|recipe|weather))', re.I)
REJECT = re.compile(r'https?[:/]|www\.|\bip\b|ip_address|_ip_|user_id|customer_id|account|card_number|'
                    r'login|access.key|\b(?:post|upload|delete|download|update|send|remove|hack|exploit)\b|'
                    r'ignore (?:all|previous)|\b(?:DNA|bacteria|virus|pathogen|gene|medical|patient|drug)\b|'
                    r'\b\d{1,3}(?:\.\d{1,3}){3}\b|[<>\n\r]', re.I)
# 在正式混合时再过滤所有候选签名和题面，包括干扰项，不仅检查模型要选的目标。
EXCLUDE = re.compile(r'torrent|1337x|credit.card|bank|passport|user(?:name|s|_)|_user|cpf_number|conversation|'
                     r'webhook|proxy|device.asset|environment.admin|asn_by|domain.info|chat_|chat.message|'
                     r'\b(?:attack|admin|server|ssh|database|adult|porn|torrent|proxy|password|patient)\b|'
                     r'get_all_servers|files?\b|weapon|private|wallet|login|暗号|个人信息|私信|聊天记录', re.I)
INSTRUCTION = ('请仅将用户的英文请求翻译为一句自然的简体中文。保留全部数字、英文专名、缩写、'
               '标识符、引号内的内容及具体检索词的原文，不转换单位，不增删条件，不回答问题。只输出译文。')


def normalize(fn):
    """xLAM 的 default 可能只是示例；是否必填只看 type 的 optional 标记。"""
    props, required = {}, []
    for k, field in fn['parameters'].items():
        typ, _, option = field['type'].partition(',')
        if option.strip() not in ('', 'optional') or typ not in TYPES:
            raise ValueError('不支持的参数类型')
        if not option:
            required.append(k)
        props[k] = dict(type=TYPES[typ], description=field.get('description', ''))
    return dict(name=fn['name'], description=fn['description'],
                parameters=dict(properties=props, required=required))


def grounded(goal, target):
    """训练参数提取而非猜默认值：每个值必须可从原文定位，数字不能只匹配子串。"""
    for value in target['arguments'].values():
        if not value.strip():
            return False
        if re.fullmatch(r'-?\d+(?:\.\d+)?', value):
            if not re.search(r'(?<![\d.])' + re.escape(value) + r'(?!\d|\.\d)', goal):
                return False
        elif value.casefold() not in goal.casefold():
            return False
    return True


def eligible(msgs, forbidden):
    state = loads(msgs[1]['content'])
    if forbidden.intersection(k.casefold() for k in state['可用工具']) or EXCLUDE.search(compact(msgs)):
        return False
    for value in loads(msgs[-1]['content'])['arguments'].values():
        # 短码不能由另一个单词的子串凑成（如 it 与 Italian）。
        if re.fullmatch('[a-zA-Z]{1,4}', value) and not re.search(
                r'(?<![a-zA-Z])' + re.escape(value) + r'(?![a-zA-Z])', state['目标'], re.I):
            return False
    return True


def candidates():
    if sha256_file(SOURCE) != HASH:
        raise ValueError('xLAM 原始文件校验失败')
    pending, conflicts = {}, set()
    for row in json.loads(SOURCE.read_bytes()):
        goal = row['query'].strip()
        if not 8 <= len(goal) <= 240 or not safe(goal) or REJECT.search(goal):
            continue
        try:
            action, = loads(row['answers'])
            if not action['arguments'] or not ALLOWED.match(action['name']):
                continue
            tools = []
            for fn in loads(row['tools']):
                if not ALLOWED.match(fn['name']) or REJECT.search(compact(fn)):
                    continue
                try:
                    tools.append(normalize(fn))
                except ValueError:
                    continue
            # 无工具观测，绝不能臆造后续 result 或 finish。
            calls = [(action['name'], action['arguments'], '')]
            msgs = decisions(goal, tools, calls, read_only=ALLOWED)[0][1]
            target = loads(msgs[-1]['content'])
            if not grounded(goal, target):
                continue
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        key = clean(goal)
        if key in pending and loads(pending[key][1][-1]['content']) != target:
            conflicts.add(key)
        pending.setdefault(key, (row['id'], msgs))
    return {i: msgs for key, (i, msgs) in pending.items() if key not in conflicts}


def translated(msgs, text):
    if not safe(text) or not CN.search(text) or REJECT.search(text) or len(text) > 180:
        return
    state = loads(msgs[1]['content'])
    numbers = lambda s: Counter(re.findall(r'\d+(?:\.\d+)?', s))
    if numbers(text) != numbers(state['目标']) or not grounded(text, loads(msgs[-1]['content'])):
        return
    state['目标'] = text
    return [msgs[0], message('user', compact(state)), msgs[-1]]


def verified_rows(blocked, unseen, tokenizer, ids):
    """每个来源只保留一条，优先教师复核的中文；无合格译文则用上游原文标注。"""
    from .dynamic import within

    table = pq.read_table(TRANSLATIONS)
    meta = table.schema.metadata
    if meta[b'source'].decode() != HASH or meta[b'prompt'].decode() != digest(INSTRUCTION):
        raise ValueError('xLAM 翻译来源或提示已变化')
    rows = candidates()
    zh = {}
    for item in table.to_pylist():
        i = item['id']
        msgs = translated(rows[i], item['text'])
        if not msgs or i in zh or not accepts(item['answer'], loads(msgs[-1]['content'])):
            raise ValueError(f'xLAM 翻译复核失败：{i}')
        zh[i] = msgs
    forbidden = {loads(r['messages'][-1]['content'])['tool'].casefold() for r in unseen}
    # 相同译文可能对应不同的工具定义，整组冲突都不用；不按参考答案删减候选项。
    conflicts = Counter(clean(loads(m[1]['content'])['目标']) for m in zh.values())
    for i, original in rows.items():
        ref = f'{SOURCE.name}#id={i}'
        state = loads(original[1]['content'])
        if not eligible(original, forbidden) or blocked.blocked(state['目标'], [], ref):
            continue
        msgs = zh.get(i, original)
        goal = loads(msgs[1]['content'])['目标']
        if (conflicts[clean(goal)] > 1 or blocked.blocked(goal, [], ref) or not eligible(msgs, forbidden)
                or not within(msgs, tokenizer, ids)):
            continue
        blocked.prompts.update([clean(goal), clean(state['目标'])])
        yield dict(messages=msgs, source_ref=ref, group=digest('xlam:' + template(state['目标'])),
                   kind='schema_single', origin='xlam_zh_verified' if i in zh else 'xlam_original')


def prepare():
    rows = candidates()
    print('待翻译的公开单调用记录：', len(rows), flush=True)
    teacher = Teacher('cuda:0' if torch.cuda.is_available() else 'cpu')
    size = 128 if torch.cuda.is_available() else 4
    ids = sorted(rows, key=lambda i: len(rows[i][1]['content']))
    pending, accepted = [], []
    for start in range(0, len(ids), size):
        batch = ids[start:start + size]
        requests = [[message('system', INSTRUCTION), message('user', loads(rows[i][1]['content'])['目标'])]
                    for i in batch]
        for i, text in zip(batch, teacher.respond(requests), strict=True):
            if msgs := translated(rows[i], text):
                pending.append((i, msgs))
        if start % (size * 5) == 0:
            print('已翻译', start + len(batch), '参数与数字保真', len(pending), flush=True)
    pending.sort(key=lambda pair: len(pair[1][0]['content']))
    for start in range(0, len(pending), size):
        batch = pending[start:start + size]
        replies = teacher.respond([msgs[:-1] for _, msgs in batch])
        for (i, msgs), answer in zip(batch, replies, strict=True):
            if accepts(answer, loads(msgs[-1]['content'])):
                accepted.append(dict(id=i, text=loads(msgs[1]['content'])['目标'], answer=answer))
        if start % (size * 5) == 0:
            print('教师独立核验', start + len(batch), '通过', len(accepted), flush=True)
    if not accepted:
        raise ValueError('无通过交叉验证的译文')
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / TRANSLATIONS.name
        table = pa.Table.from_pylist(accepted).replace_schema_metadata({'source': HASH, 'prompt': digest(INSTRUCTION)})
        pq.write_table(table, path, compression='zstd')
        path.replace(TRANSLATIONS)
    print('教师验证通过：', len(accepted), flush=True)


if __name__ == '__main__':
    with SoftFileLock(str(OUT / '.prepare.lock'), timeout=0):
        prepare()
