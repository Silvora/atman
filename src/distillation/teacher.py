"""本地教师只读当前 /auto 输入。参考动作、答案和评测题不进入教师提示。"""

from collections import Counter
from functools import partial
import json
from pathlib import Path
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ..agents.agent import Agent
from ..agents.autonomy import parse_action
from ..agents.router import route
from ..alignment.data import ROOT, load_sft_tokenizer
from ..harness.permissions import LOCAL
from ..harness.registry import ToolError
from ..harness.tools.calculator import format_number
from ..harness.tools.verification import LocalTools, matches
from ..pretraining.data import sha256_file
from ..utils.generation import TOKENIZER, encode_history
from .sources import INSTANT, compact, validation_groups

TEACHER = ROOT / 'outputs/teachers/Qwen3-4B-Instruct-2507'
PINS = Path(__file__).with_name('teacher.files')
INSTRUCTION = (
    '仅返回一个 JSON 对象，不要 Markdown。所有参数值必须是字符串。计算用原题中的阿拉伯数字和 +-*/()，不写等号。'
    '直接给出的算式完整提交；文字应用题每次只做一个二元运算，下一步用已完成的结果。'
    '分数单位换算先用 calculator 求分数，再把精确小数传给 convert；单位用原题中的中文。'
    '没有指定时区时用北京。遇到 tool_failed 原样重试待修正的动作。最后一个结果已满足目标时只输出 {"finish":true}。'
)
DECOMPOSE = (
    '一次只作一个决定。计算器一次只接受两个数和一个运算符，禁止括号、复合算式和口算。'
    '应用题先找出最先要算的两个数，只提交这一步。分数换算先提交分数除法，不要乘换算系数。'
    '换算必须用 convert，value 用十进制字符串，单位用原文中文。时间默认北京。出错时重试待修正的动作。'
)
FIRST = '请给出第一步工具调用，仅先求中间量！expression 只包含一个运算符，两个数字，无括号。'
CONTINUE = '先检查最后一条 result 是否已经回答了目标。已经回答则仅输出 {"finish":true}。不允许重复已完成的算式，不输出 result 字段。否则用已完成的结果继续。'
FRACTION = '用上一步的十进制结果调用 convert，单位用中文，不要重复计算。'
CHAIN_PROMPT = [DECOMPOSE, FIRST, CONTINUE, FRACTION]


def verify_teacher():
    for line in PINS.read_text().splitlines():
        name, size, sha = line.split('|')
        path = TEACHER / name
        if not path.is_file() or path.stat().st_size != int(size) or sha256_file(path) != sha:
            raise ValueError(f'教师文件缺失或损坏：{path}，请运行 bash scripts/download_data.sh --distill')


def replay(task):
    """在隔离的执行器中回放参考动作，直接捕获线上决策输入，不另写一套状态机。"""
    goal = task['goal']
    actions = list(task['actions'])
    if task['fail_once']:
        actions.insert(0, actions[0])
    if route(goal).tool not in LOCAL:
        actions.append({'finish': True})
    trace = []

    def respond(messages):
        if len(trace) == len(actions):
            raise ValueError('参考动作不足')
        target = actions[len(trace)]
        trace.append((messages, target))
        return {'answer': compact(target), 'stopped': True, 'generated_tokens': 128}

    tools = LocalTools(INSTANT, task['fail_once'])
    agent = Agent(generate=respond, registry=tools, model_only=True)
    try:
        result = agent.ask('/auto ' + goal)
    finally:
        if agent.runtime.store.memory is not None:
            agent.runtime.store.memory.close()
    if (result['stop_reason'] != 'auto_complete' or result['answer'] != task['expected']
            or len(trace) != len(actions) or tools.fault_triggered != task['fail_once']
            or [{'tool': s['tool'], 'arguments': s['arguments']} for s in result['steps']] != task['actions']):
        raise ValueError(f"{task['source_ref']}：参考轨迹与执行结果不一致")
    return trace


def fits(trace, tokenizer, ids):
    for history, target in trace:
        label = compact(target)
        tokens = tokenizer.encode(label, add_special_tokens=False).ids
        if (len(encode_history(history, tokenizer, ids)) > 384 or len(tokens) + 1 > 128
                or tokenizer.decode(tokens, skip_special_tokens=False) != label):
            return False
    return True


def accepts(text, target):
    if not text:
        return False
    try:
        action = parse_action({'answer': text, 'stopped': True})
    except ToolError:
        return False
    if action is None or 'finish' in target:
        return action is None and target == {'finish': True}
    return matches(action.tool, action.arguments, target)


def teacher_prompt(history, *, decompose=False):
    system, user = history
    extra = INSTRUCTION
    if decompose:
        # 分解模式只利用真实工具观测。对教师将精确分数显示为等值十进制，学生仍看到线上原文。
        extra = DECOMPOSE
        state = json.loads(user['content'])
        for step in state['已完成']:
            if step['tool'] == 'calculator':
                step['result'] = format_number(step['result'])
        hint = ''
        if state['已完成']:
            extra += CONTINUE
            if len(state['已完成']) == 1 and '/' in state['目标']:
                hint = '\n' + FRACTION
        elif not state['错误']:
            hint = '\n' + FIRST
        user = {'role': 'user', 'content': compact(state) + hint}
    return [{'role': 'system', 'content': system['content'] + extra}, user]


class Teacher:
    def __init__(self, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        verify_teacher()
        self.tokenizer = AutoTokenizer.from_pretrained(TEACHER, local_files_only=True, padding_side='left')
        dtype = torch.float32 if device == 'cpu' else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(
            TEACHER, local_files_only=True, device_map=device, dtype=dtype).eval()
        stop = self.model.generation_config.eos_token_id
        self.stop = set(stop if isinstance(stop, list) else [stop])

    @torch.inference_mode()
    def __call__(self, histories, *, decompose=False):
        return self.respond([teacher_prompt(h, decompose=decompose) for h in histories])

    @torch.inference_mode()
    def respond(self, histories):
        prompts = [self.tokenizer.apply_chat_template(h, tokenize=False, add_generation_prompt=True)
                   for h in histories]
        inputs = self.tokenizer(prompts, padding=True, return_tensors='pt').to(self.model.device)
        tokens = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        outputs = []
        for ids in tokens[:, inputs.input_ids.shape[1]:].tolist():
            end = next((j for j, token in enumerate(ids) if token in self.stop), None)
            outputs.append(None if end is None else self.tokenizer.decode(ids[:end], skip_special_tokens=False).strip())
        return outputs


def make_row(task, step, history, target, raw):
    state = json.loads(history[1]['content'])
    phase = 'finish' if 'finish' in target else ('retry' if state['错误'] else 'call')
    return {'source_ref': task['source_ref'], 'group': task['group'], 'step': step, 'phase': phase,
            'tool': target.get('tool', ''), 'teacher_reply': raw,
            'messages': [*history, {'role': 'assistant', 'content': compact(target)}]}


def generate(tasks, teacher, batch_size):
    """按步骤批量推理。任何一步缺失终止符、参数错误或提前结束，都丢弃整道题。"""
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    stats, pending = Counter(), []
    splits = {'train': [], 'validation': []}
    for task in tasks:
        try:
            trace = replay(task)
        except ValueError:
            stats['invalid_reference'] += 1
            continue
        if not fits(trace, tokenizer, ids):
            stats['outside_context'] += 1
            continue
        pending.append((task, trace, []))
    print(f'通过回放与长度检查：{len(pending):,}/{len(tasks):,} 道', flush=True)
    while pending:
        following = []
        step = len(pending[0][2]) + 1
        pending.sort(key=lambda item: len(item[1][step-1][0][1]['content']))
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            raw = teacher([trace[step-1][0] for _, trace, _ in batch])
            for (task, trace, rows), text in zip(batch, raw, strict=True):
                history, target = trace[step-1]
                if not accepts(text, target):
                    stats['truncated' if text is None else 'teacher_mismatch'] += 1
                    continue
                rows.append(make_row(task, step, history, target, text))
                if len(trace) == step:
                    splits[task['split']].append(rows)
                    stats['accepted'] += 1
                else:
                    following.append((task, trace, rows))
            print(f'第 {step} 次决策：{start+len(batch):,}/{len(pending):,}，完整通过 {stats["accepted"]:,} 道', flush=True)
        pending = following
    return splits, stats


def infer(folder, device, batch_size):
    path = folder / 'candidates.json'
    candidates = json.loads(path.read_text(encoding='utf-8'))
    meta = {**candidates['meta'], 'candidates_sha256': sha256_file(path),
            'teacher': TEACHER.name, 'teacher_files_sha256': sha256_file(PINS),
            'tokenizer_sha256': sha256_file(TOKENIZER), 'clock_utc': INSTANT.isoformat(),
            'instruction': INSTRUCTION, 'chain_instruction': CHAIN_PROMPT, 'batch_size': batch_size, 'device': device}
    teacher = Teacher(device)
    singles = [t for t in candidates['tasks'] if len(t['actions']) == 1]
    chains = [t for t in candidates['tasks'] if len(t['actions']) > 1]
    splits, stats = generate(singles, teacher, batch_size)
    if chains:
        print('多步题：逐次生成中间动作，独立核验每次调用和结束信号。', flush=True)
        extra, counts = generate(chains, partial(teacher, decompose=True), batch_size)
        stats.update(counts)
        for name in splits:
            splits[name].extend(extra[name])
    print('筛选结果：', dict(stats), flush=True)
    write_dataset(folder, splits, stats, meta)


def write_dataset(folder, splits, stats, meta):
    # 教师筛选可能恰好剔除了某种时间意图的全部验证题，按完整题组补留出。
    path = folder / 'candidates.json'
    source = json.loads(path.read_text(encoding='utf-8'))
    kept = {trace[0]['source_ref'] for traces in splits.values() for trace in traces}
    held = validation_groups(source['tasks'], kept)
    for task in source['tasks']:
        if task['group'] in held:
            task['split'] = 'validation'
    path.write_text(compact(source), encoding='utf-8')
    meta['candidates_sha256'] = sha256_file(path)
    splits['validation'].extend(t for t in splits['train'] if t[0]['group'] in held)
    splits['train'] = [t for t in splits['train'] if t[0]['group'] not in held]
    meta.update(screening=stats, splits={})
    for name, trajectories in splits.items():
        if not trajectories:
            raise ValueError(f'{name} 为空，未发布数据')
        Random(42).shuffle(trajectories)
        rows = [r for trace in trajectories for r in trace]
        file = folder / (name + '.parquet')
        pq.write_table(pa.Table.from_pylist(rows), file, compression='zstd')
        meta['splits'][name] = {'tasks': len(trajectories), 'rows': len(rows), 'sha256': sha256_file(file),
                                'phases': Counter(r['phase'] for r in rows),
                                'tools': Counter(r['tool'] for r in rows if r['phase'] == 'call'),
                                'sources': Counter(t[0]['source_ref'].split(':')[0] for t in trajectories)}
    (folder / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
