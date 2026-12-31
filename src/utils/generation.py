"""训练数据筛选、对话推理和评测共用的提示编码、贪心生成与精确匹配。"""

import json
from pathlib import Path

import torch

TOKENIZER = Path(__file__).resolve().parents[2] / "outputs/tokenizer/tokenizer.json"


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON 对象出现重复字段")
    return result


def exact_answer(case, text):
    """开放题留给人工判读。JSON 比较忽略空白和键顺序，保留值及类型。"""
    if "expected" not in case:
        return None
    expected = case["expected"]
    if isinstance(expected, str):
        return text.strip() == expected
    try:
        actual = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return False
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def encode_history(messages, tokenizer, ids):
    tokens = [ids["<|bos|>"]]
    for message in messages:
        tokens.append(ids[f"<|{message['role']}|>"])
        tokens.extend(tokenizer.encode(message["content"], add_special_tokens=False).ids)
        tokens.append(ids["<|end|>"])
    return tokens + [ids["<|assistant|>"]]


@torch.inference_mode()
def evaluate_batch(cases, model, tokenizer, ids, limit, device, *, rolling_context=False, cancel=None,
                   last_only=False):
    prompts = [encode_history(case["messages"], tokenizer, ids) for case in cases]
    width = max(map(len, prompts))
    capacity = model.config.max_seq_len
    if not rolling_context and width + limit - 1 > capacity:
        raise ValueError("本轮评测超出上下文长度，请缩短生成上限以便完整保留题目")
    lengths = torch.tensor([len(prompt) for prompt in prompts], device=device)
    slots = torch.arange(len(prompts), device=device)
    tokens = torch.full((len(prompts), width + limit), ids["<|pad|>"], device=device)
    for i, prompt in enumerate(prompts):
        tokens[i, :len(prompt)] = torch.tensor(prompt, device=device)
    # 右侧填充只能出现在当前有效前缀之后。逐行读各自末尾的 logits，再原位写入下一 token。
    stop_ids = (ids["<|end|>"], ids["<|eos|>"])
    finished = torch.zeros(len(prompts), device=device, dtype=torch.bool)
    generated = []
    # 单请求、无滑窗时可安全沿用 RoPE 位置。批量右填充和滚动窗口仍走完整前缀。
    cache = ([[] for _ in model.blocks] if last_only and len(cases) == 1 and not rolling_context else None)
    for step in range(limit):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("生成已取消")
        if width + step <= capacity:
            prefix = tokens[:, :width + step]
            last = lengths - 1
        else:
            # 对每条回答单独保留最近的 token，与浏览器滑动窗口一致。
            offsets = (lengths - capacity).clamp_min(0)
            positions = offsets[:, None] + torch.arange(capacity, device=device)
            prefix = tokens[slots[:, None], positions]
            last = lengths - offsets - 1
        # 在线服务仅投影最后一个有效 token；历史基准保留原来的完整投影以便复现。
        if cache is not None:
            logits = model.decode(prefix if step == 0 else prefix[:, -1:], cache)
        elif last_only:
            logits = model.next_token_logits(prefix, last)
        else:
            logits = model(prefix)[slots, last]
        predicted = logits.argmax(dim=-1)
        generated.append(predicted)
        tokens[slots, lengths] = predicted
        lengths += 1
        finished |= predicted.eq(stop_ids[0]) | predicted.eq(stop_ids[1])
        if finished.all().item():
            break

    rows = []
    for case, output_ids in zip(cases, torch.stack(generated, dim=1).tolist()):
        end = next((i for i, token in enumerate(output_ids) if token in stop_ids), len(output_ids))
        stopped = end < len(output_ids)
        text = tokenizer.decode(output_ids[:end], skip_special_tokens=False)
        rows.append({
            **case, "answer": text, "generated_tokens": end, "stopped": stopped,
            "stop_reason": tokenizer.id_to_token(output_ids[end]) if stopped else "limit",
            "correct": exact_answer(case, text),
        })
    return rows
