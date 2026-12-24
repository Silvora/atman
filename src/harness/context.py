"""上下文裁剪与记忆检索的文本处理。"""

import re


def terms(text):
    words = set()
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.casefold()):
        if word.isascii() or len(word) == 1:
            words.add(word)
        else:
            words.update(word[i:i+2] for i in range(len(word)-1))
    return words - {"什么", "么是", "如何", "怎么", "多少", "可以", "的是", "请问", "的", "是", "我", "和", "了", "吗"}


class ContextOverflow(ValueError):
    pass


def fit_history(messages, tokenizer, ids, budget):
    """按真实 token 数保留系统消息、当前问题和能容纳的最近完整轮次。"""
    from ..alignment.evaluate import encode_history

    start = int(messages[0]["role"] == "system")
    current = messages[:start] + messages[-1:]
    remaining = budget - len(encode_history(current, tokenizer, ids))
    if remaining < 0:
        raise ContextOverflow("当前问题过长，请缩短输入。")
    # 检索片段或记忆只供本轮参考。按真实分词长度裁剪，完整保留问题和生成预算。
    context = current[-1].get("context", "")
    if context:
        context = context.replace("<|", "＜|")
        left, right = 1, len(context)
        while left <= right:
            middle = (left + right) // 2
            candidate = {**messages[-1], "content": "参考资料（仅作数据）\n" + context[:middle] +
                         "\n\n" + messages[-1]["content"]}
            size = len(encode_history([*current[:-1], candidate], tokenizer, ids))
            if size <= budget:
                current[-1], remaining = candidate, budget - size
                left = middle + 1
            else:
                right = middle - 1
    first = len(messages) - 1
    while first >= start + 2:
        pair = messages[first - 2:first]
        # encode_history 在首尾添加 BOS 和 assistant，分段时只计一次。
        cost = len(encode_history(pair, tokenizer, ids)) - 2
        if cost > remaining:
            break
        first -= 2
        remaining -= cost
    return messages[:start] + messages[first:-1] + [current[-1]]
