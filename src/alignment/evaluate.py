"""评测多任务对话的内容、格式和主动结束情况，并保存开放题的原文供人工复核。"""

import argparse
import json
from pathlib import Path

import torch

from src.model import AtmanLM, ModelConfig
from src.pretraining.data import sha256_file
from .data import ROOT, load_sft_tokenizer


SUITE = ROOT / "data/eval/multitask_zh.jsonl"
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"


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
def evaluate_batch(cases, model, tokenizer, ids, limit, device, *, rolling_context=False, cancel=None):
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
    for step in range(limit):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("生成已取消")
        if width + step <= capacity:
            logits = model(tokens[:, :width + step])
            last = lengths - 1
        else:
            # 对每条回答单独保留最近的 token，与浏览器滑动窗口一致。
            offsets = (lengths - capacity).clamp_min(0)
            positions = offsets[:, None] + torch.arange(capacity, device=device)
            logits = model(tokens[slots[:, None], positions])
            last = lengths - offsets - 1
        predicted = logits[slots, last].argmax(dim=-1)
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


def summarize(rows):
    if rows and "turns" in rows[0]:
        turns = [turn for row in rows for turn in row["turns"]]
        return {
            "dialogues": len(rows),
            "all_turns_correct_and_stopped": sum(row["correct"] for row in rows),
            "turns": len(turns),
            "turns_correct": sum(turn["correct"] for turn in turns),
            "turns_stopped": sum(turn["stopped"] for turn in turns),
        }
    scored = [row for row in rows if row["correct"] is not None]
    return {
        "cases": len(rows), "stopped": sum(row["stopped"] for row in rows),
        "objective_cases": len(scored), "correct": sum(row["correct"] for row in scored),
        "correct_and_stopped": sum(row["correct"] and row["stopped"] for row in scored),
        "open_cases_for_review": len(rows) - len(scored),
    }


def evaluate_dialogues(cases, generate):
    """每轮只传入用户消息和模型实答，参考值仅用于评分。"""
    histories = [[] for _ in cases]
    results = [{**case, "turns": []} for case in cases]
    for turn_index in range(max(len(case["turns"]) for case in cases)):
        active = [i for i, case in enumerate(cases) if turn_index < len(case["turns"])]
        requests = []
        for i in active:
            turn = cases[i]["turns"][turn_index]
            histories[i].append({"role": "user", "content": turn["user"]})
            requests.append({"messages": list(histories[i]), "expected": turn["expected"]})
        for i, reply in zip(active, generate(requests), strict=True):
            histories[i].append({"role": "assistant", "content": reply.pop("answer")})
            result = results[i]["turns"]
            result.append({"user": cases[i]["turns"][turn_index]["user"],
                           "answer": histories[i][-1]["content"],
                           **{k: v for k, v in reply.items() if k != "messages"}})
    for row in results:
        row["correct"] = all(turn["correct"] and turn["stopped"] for turn in row["turns"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE,
                        help="JSONL 题集。使用 messages 评测单轮回复，使用 turns 逐轮生成。")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--rolling-context", action="store_true", help="超出上下文时只保留最近的 token，与浏览器一致")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("生成上限必须为正数")
    if args.output.suffix != ".json":
        parser.error("评测结果文件名须以 .json 结尾")
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if sha256_file(TOKENIZER) != checkpoint["tokenizer_sha256"]:
        raise ValueError("检查点和 v3 分词器指纹不符")
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    model = AtmanLM(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    metadata = {
        "checkpoint": str(args.checkpoint), "stage": checkpoint["stage"], "step": checkpoint["step"],
        "suite": str(args.suite), "suite_sha256": sha256_file(args.suite), "tokenizer_sha256": checkpoint["tokenizer_sha256"],
        "max_new_tokens": args.max_new_tokens, "decoding": "greedy-fp32", "device": device,
        "context_mode": "trailing-window" if args.rolling_context else "full-prompt",
    }
    del checkpoint
    cases = [json.loads(line) for line in args.suite.read_text(encoding="utf-8").splitlines()]
    if not cases:
        parser.error("评测题集为空")
    dialogue = "turns" in cases[0]
    if any(("turns" in case) != dialogue for case in cases):
        parser.error("同一文件须使用相同的题集格式")
    if dialogue:
        if any(not case["turns"] or any(not isinstance(turn.get("user"), str)
                                        or not turn["user"].strip() or "expected" not in turn
                                        for turn in case["turns"]) for case in cases):
            parser.error("每道多轮题必须为每一轮提供用户文本和参考答案")
        metadata["history_mode"] = "generated"

    def generate(batch):
        return evaluate_batch(batch, model, tokenizer, ids, args.max_new_tokens, device,
                              rolling_context=args.rolling_context)

    rows = []
    for start in range(0, len(cases), 8):
        batch = cases[start:start + 8]
        rows.extend(evaluate_dialogues(batch, generate) if dialogue else generate(batch))
    result = {
        "meta": metadata, "summary": summarize(rows),
        "by_category": {category: summarize([r for r in rows if r["category"] == category])
                        for category in dict.fromkeys(row["category"] for row in rows)},
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    print(args.output)


if __name__ == "__main__":
    main()
