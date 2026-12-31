"""评测单轮和多轮对话，开放题保留原文供人工复核。"""

import argparse
import json
from pathlib import Path

import torch

from ..alignment.data import ROOT, load_sft_tokenizer
from ..model import AtmanLM, ModelConfig
from ..pretraining.data import sha256_file
from ..utils.generation import TOKENIZER, evaluate_batch, exact_answer
from .report import metadata, write_report


SUITE = ROOT / "data/eval/multitask_zh.jsonl"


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
    try:
        run(**vars(args))
    except ValueError as error:
        parser.error(str(error))


def run(*, checkpoint, suite, output, max_new_tokens, device, rolling_context=False, size=None):
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("生成上限必须为正数")
    if output.suffix != ".json":
        raise ValueError("评测结果文件名须以 .json 结尾")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    spec = ModelConfig(**state["model_config"])
    if (size and spec.size != size) or sha256_file(TOKENIZER) != state["tokenizer_sha256"]:
        raise ValueError("权重与模型规格或分词器不匹配。")
    tokenizer, ids = load_sft_tokenizer(TOKENIZER)
    model = AtmanLM(spec)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    meta = {
        **metadata(checkpoint, suite, max_new_tokens, device),
        "size": spec.size, "stage": state["stage"], "step": state["step"],
        "tokenizer_sha256": state["tokenizer_sha256"],
        "context_mode": "trailing-window" if rolling_context else "full-prompt",
    }
    del state
    cases = [json.loads(line) for line in suite.read_text(encoding="utf-8").splitlines()]
    if not cases:
        raise ValueError("评测题集为空")
    if any("actions" in case for case in cases):
        raise ValueError("工具调用题请使用 agent 模式")
    dialogue = "turns" in cases[0]
    if any(("turns" in case) != dialogue for case in cases):
        raise ValueError("同一文件须使用相同的题集格式")
    if dialogue:
        if any(not case["turns"] or any(not isinstance(turn.get("user"), str)
                                        or not turn["user"].strip() or "expected" not in turn
                                        for turn in case["turns"]) for case in cases):
            raise ValueError("每道多轮题必须为每一轮提供用户文本和参考答案")
        meta["history_mode"] = "generated"

    def generate(batch):
        return evaluate_batch(batch, model, tokenizer, ids, max_new_tokens, device,
                              rolling_context=rolling_context)

    rows = []
    for start in range(0, len(cases), 8):
        batch = cases[start:start + 8]
        rows.extend(evaluate_dialogues(batch, generate) if dialogue else generate(batch))
    summary = write_report(output, meta, rows, summarize)
    print(json.dumps(summary, ensure_ascii=False))
    print(output)


if __name__ == "__main__":
    main()
