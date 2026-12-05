"""可验证 reward：\\boxed{} 答案抽取 + 等价判断，以及 DAPO 的 soft overlong 惩罚。

Verifiable rewards: extract the \\boxed{} answer and check equivalence, plus DAPO's soft overlong penalty.
"""

from __future__ import annotations

import os
import re
from typing import Any


def extract_last_boxed(text: str) -> str | None:
    """返回最后一个完整的 \\boxed{...} 的内容，支持嵌套花括号。

    Return the content of the last complete \\boxed{...}, handling nested braces.
    """
    end = len(text)
    while True:
        marker = text.rfind("\\boxed", 0, end)
        if marker < 0:
            return None
        left = text.find("{", marker)
        if left < 0:
            end = marker
            continue
        depth = 0
        for pos in range(left, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    return text[left + 1:pos].strip()
        end = marker


def _norm(s: str) -> str:
    return s.replace(",", "").replace("$", "").replace(" ", "").strip().rstrip(".")


def answers_equal(pred: str, ref: str) -> bool:
    """先做字符串归一化比较，不相等再交给 math_verify 做符号等价判断。

    Compare normalized strings first; if they differ, let math_verify check symbolic equivalence.
    """
    if _norm(pred) == _norm(ref):
        return True
    try:
        from math_verify import parse, verify

        # math_verify 在 Linux 上用 signal 做超时；Windows 上它会起子进程，这里直接关掉
        # math_verify uses signal-based timeouts on Linux; on Windows it spawns processes, so disable them there
        pt = {"parsing_timeout": None} if os.name == "nt" else {}
        vt = {"timeout_seconds": None} if os.name == "nt" else {}
        return bool(verify(parse(f"${ref}$", **pt), parse(f"${pred}$", **pt), **vt))
    except Exception:
        return False


def is_correct(text: str, row: dict[str, Any]) -> bool | None:
    """答对 True、答错 False；数据没有标准答案时返回 None。

    True if correct, False if wrong, None when the row has no reference answer.
    """
    if row.get("answer") is None:
        return None
    pred = extract_last_boxed(text)
    if row["kind"] == "choice":
        source = pred if pred is not None else text[-50:]
        letters = re.findall(r"[ABCD]", source)
        return bool(letters) and letters[-1] == row["answer"]
    if pred is None:
        return False
    return answers_equal(pred, row["answer"])


def soft_overlong_penalty(n_tokens: int, max_tokens: int, cache: int) -> float:
    """DAPO 的 Soft Overlong Punishment：长度进入最后 cache 个 token 后线性扣分，超长扣 1。取值 [-1, 0]。

    DAPO's soft overlong punishment: linear penalty inside the last `cache` tokens, -1 beyond the limit. Range [-1, 0].
    """
    start = max_tokens - cache
    if n_tokens <= start:
        return 0.0
    if n_tokens <= max_tokens:
        return -(n_tokens - start) / cache
    return -1.0
