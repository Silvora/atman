"""从公开的市民通知和文化节目档案构建可追溯的短通知。"""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import hashlib
import html
import json
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'data/curated/notice_archive.json'
SOURCE_FILE = 'public_notice_records.jsonl'
MACAO = 'macao_public_notice'
LCSD = 'lcsd_event_notice'
SOURCES = {MACAO, LCSD}
MACAO_API = 'https://www.gov.mo/zh-hans/wp-json/wp/v2/news_post'
LCSD_ARCHIVE = 'https://api.data.gov.hk/v1/historical-archive/get-file'
LCSD_RESOURCE = 'https://www.lcsd.gov.hk/datagovhk/event/events.xml'
EVENT_FIELDS = ('venueid', 'titlec', 'predateC', 'progtimec', 'remarkc', 'presenterorgc', 'pricec')
ACTION = re.compile(r'暂停|开放|封闭|改道|交通安排|临时交通|交通管制|申请|招募|报[名考]|通知|通告|课程|登记|启用|加开|停止|延期|取消|恢复|截止|门票|工作坊|预约|招生|招聘|提早|延长|闭馆|免费|服务时间|服务安排')
FUTURE = re.compile(r'将于|将於|将会|将由|将自|即日|日起|至.{0,8}日|现正|现已|接受报名|可于|可於|请|将.{0,20}(?:暂停|推出|实施|举行|举办|恢复|开放)|欢迎|暂[停缓]|临时|报名|还可')
SKIP = re.compile(r'https?[:：]|www\.|[\w.-]+@[\w.-]+|\d{7}|[<>{}]|(?:疫苗|疫情|新冠|卫生码|病例|病患|确诊|群集性|博彩|自杀|武器|核酸|隔离医学|疑犯|暴力|政治|外交部|军事|解放军|身份证号码|第三方版权|核检|豁免隔离|选举|检疫|隔离观察)')
UNWANTED_TITLE = re.compile(r'圆满|顺利举行|顺利完成|成功举办|已结束|已举行|开幕式|新闻发布会|出席|致辞|回顾|成果|考察|颁奖|接见|会见|代表团|到访|签署|昨日举行|研讨会召开|接获|工作汇报')
FACT_CUT = re.compile(r'[，、；：。！]|(?<=.)将于|(?<=.)定于|(?<=.)将自|(?<=.)将由|(?<=.)将会|(?<=.)将继续')


def plain(value):
    value = re.sub(r'(?i)<(?:br\s*/?|/p|/div|/li)>', '\n', value or '')
    value = html.unescape(re.sub(r'<[^>]+>', '', value))
    return '\n'.join(' '.join(line.split()) for line in value.splitlines() if line.strip())


def macao_record(item):
    return {'source': MACAO, 'id': str(item['id']), 'date': item['date'][:10],
            'title': plain(item['title']['rendered']), 'body': plain(item['content']['rendered'])}


def event_records(data, timestamp):
    for event in ElementTree.fromstring(data):
        yield {'source': LCSD, 'id': event.attrib['id'], 'snapshot': timestamp,
               **{key: plain(event.findtext(key)) for key in EVENT_FIELDS}}


def macao_example(record):
    title, body = record['title'], record['body']
    if not ACTION.search(title) or UNWANTED_TITLE.search(title) or SKIP.search(title) or len(title) > 92:
        return None
    # 仅选公告中可独立阅读、包含具体安排的一句。标题和原句的各个事实都传给提问者。
    for para in body.splitlines():
        for match in re.finditer(r'[^。！？\n]+[。！]', para):
            answer = match[0].strip()
            if not 28 <= len(answer) <= 142 or SKIP.search(answer) or not FUTURE.search(answer):
                continue
            if re.search(r'截至.{0,12}共|共收到|已经收到|已获批|共有.{0,8}人报名|反馈意见|各界好评|昨日举行|圆满结束', answer):
                continue
            if not ACTION.search(answer) or answer.startswith(('而', '同时亦', '此外', '有关详情', '详情', '如欲', '另外', '如有', '两局', '他表示', '她表示', '上述')):
                continue
            facts = [bit.strip() for bit in FACT_CUT.split(answer) if bit.strip()]
            # 至少两项事实才能写成通知；不把原句单独当作提示来抄。
            if len(facts) < 2 or max(map(len, facts)) > len(answer) * .84:
                continue
            facts = sorted(facts, key=lambda bit: hashlib.sha256(bit.encode()).digest())
            prompt = (f'为市民写一条简短的通知，主题是「{title}」。请把以下记录整理为一句通顺的正文。\n'
                      + '\n'.join('· '+fact for fact in facts))
            return prompt, answer, f'https://www.gov.mo/zh-hans/news/{record["id"]}/'
    return None


def event_example(record):
    title = record['titlec']
    dates = record['predateC']
    org = record['presenterorgc']
    if not (4 <= len(title) <= 70 and 8 <= len(dates) <= 86 and 2 <= len(org) <= 46):
        return None
    if not re.search(r'\d', dates) or not re.search('[\u3400-\u9fff]', title):
        return None
    # 只用上游原文字段；日程卡明确要求所需栏目，保留原发布的票务或观众须知。
    venue = record.get('venue', '')
    if not 2 <= len(venue) <= 64:
        return None
    fields = [('主辦', org), ('場次', dates), ('地點', venue)]
    remark = next((s for s in re.split(r'(?<=[。！])|\n', record['remarkc'])
                   if 5 <= len(s) <= 62 and re.search(r'入場|報名|座位|遲到|不設|免費|觀眾|歲|字幕', s)
                   and not SKIP.search(s)), '')
    duration = record['progtimec']
    if remark:
        fields.append(('觀眾須知', remark))
    elif 2 <= len(duration) <= 60 and re.search(r'分鐘|小時|分鍾', duration):
        fields.append(('時長', duration))
    else:
        price = record['pricec']
        if price in {'免費入場', '免費', '全免', 'Free admission 免費入場'}:
            fields.append(('入場', price))
        else:
            return None
    values = '\n'.join(f'{key}：{v}' for key,v in fields)
    if SKIP.search(title+' '+values) or len(title+values) > 185:
        return None
    prompt = f'替主辦方擬一則便於張貼的活動通知，列明活動名稱、場次以及下列資料。\n節目：{title}\n{values}'
    # 活動名、主辦資料與全部時間逐字取自同一節目；無需推測價格、場地或發布者。
    answer = f'{title}\n{dates}\n{venue}\n{org}\n{fields[-1][1]}'
    return prompt, answer, f'{record["snapshot"]}/events.xml#{record["id"]}'


def rows(raw):
    from .structured import record_bucket
    source = Path(raw) / SOURCE_FILE
    expected = json.loads(MANIFEST.read_text(encoding='utf-8'))['sha256']
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'通知档案与固定版本不符：{source}')
    outputs = set()
    with source.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record['source'] == LCSD and record_bucket('event-venue:' + record['venueid']) < 30:
                continue
            example = macao_example(record) if record['source'] == MACAO else event_example(record)
            if example:
                prompt, answer, ref = example
                if answer in outputs:
                    continue
                outputs.add(answer)
                yield {'task': '通知写作', 'source': record['source'], 'source_ref': ref,
                       'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}]}


def serialize(records):
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n'
                   for r in sorted(records, key=lambda r: hashlib.sha256((r['source']+'/'+r['id']).encode()).digest())).encode('utf-8')


def get_bytes(url, params):
    for attempt in range(4):
        endpoint = url
        if url == LCSD_ARCHIVE and attempt % 2:
            endpoint = url.replace('api.data.gov.hk', 'app.data.gov.hk')
        try:
            with urlopen(endpoint+'?'+urlencode(params), timeout=35) as response:
                return response.read()
        except (OSError, HTTPException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def venue_names(data):
    return {v.attrib['id']: plain(v.findtext('venuec')) for v in ElementTree.fromstring(data)}


def retrieve(job):
    source, key, ids, venues = job
    if source == MACAO:
        payload = get_bytes(MACAO_API, {'include': ','.join(ids), 'per_page': len(ids),
                                        '_fields': 'id,date,title,content'})
        records = map(macao_record, json.loads(payload))
    else:
        records = event_records(get_bytes(LCSD_ARCHIVE, {'url': LCSD_RESOURCE, 'time': key}), key)
    selected = set(ids)
    rows = [r for r in records if r['id'] in selected]
    if source == LCSD:
        for row in rows:
            row['venue'] = venues[row['venueid']]
    if len(rows) != len(selected):
        raise ValueError(f'档案缺失记录: {source}, {key}')
    return rows


def download(raw):
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    path = Path(raw)/SOURCE_FILE
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
            raise ValueError(f'现有原文校验失败：{path}')
        print(f'已校验通知档案 {path}')
        return
    ids = manifest['macao_ids']
    venues = {}
    for stamp in manifest['venue_snapshots']:
        data = get_bytes(LCSD_ARCHIVE, {'url': LCSD_RESOURCE.replace('events.xml','venues.xml'), 'time': stamp})
        venues.update(venue_names(data))
    jobs = [(MACAO, '', ids[i:i+60], {}) for i in range(0,len(ids),60)]
    jobs += [(LCSD, stamp, ids, venues) for stamp, ids in manifest['lcsd_ids'].items()]
    with ThreadPoolExecutor(max_workers=4) as ex:
        data = serialize(r for batch in ex.map(retrieve, jobs) for r in batch)
    if hashlib.sha256(data).hexdigest() != manifest['sha256']:
        raise ValueError('通知原始记录与固定快照不同，未发布')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        saved = Path(tmp)/path.name
        saved.write_bytes(data)
        saved.replace(path)
    print(f'已下载并校验通知档案 {path} ({len(data):,} bytes)')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', required=True)
    parser.parse_args()
    download(ROOT/'data/raw')
