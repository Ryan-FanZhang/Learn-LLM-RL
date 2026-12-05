"""数据集与 prompt。所有数据统一成 {kind, question, answer, solution} 的 dict。

Datasets and prompts. Every dataset is normalized to dicts of {kind, question, answer, solution}.
"""

from __future__ import annotations

import random
from typing import Any

GSM8K_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
# 以下两条是给中文医疗 / C-Eval 任务的 prompt，本身保持中文
# The two prompts below are for Chinese medical / C-Eval tasks and intentionally stay in Chinese
CHOICE_INSTRUCTION = "\n\n请先简要分析，最后用 \\boxed{} 给出选项字母。"
MEDICAL_SYSTEM = "你是一个中文医疗问答助手。请根据题目给出严谨的医学推理和最终答案。"

# 一道 few-shot，教会小模型用 \boxed{} 作答 / one few-shot example teaching the small model to answer in \boxed{}
GSM8K_FEWSHOT = [
    {"role": "user", "content": "How many r's are in strawberry?" + GSM8K_SUFFIX},
    {"role": "assistant", "content": (
        "Let's spell the word out and number all the letters: "
        "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
        "We have r's at positions 3, 8, and 9. There are three r's. \\boxed{3}")},
]

# OPSD 论文中 teacher 看完参考解后的过渡指令 / OPSD teacher instruction shown after the reference solution
OPSD_TEACHER_TRANSITION = (
    "After reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:"
)

CEVAL_MED = ["basic_medicine", "clinical_medicine", "physician"]
CEVAL_GENERAL = ["high_school_physics", "modern_chinese_history", "law", "computer_network", "high_school_chinese"]


def _gsm8k_answer(text: str) -> str:
    return text.split("####")[-1].replace(",", "").strip()


def _ceval(configs: list[str], split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows = []
    for cfg in configs:
        for r in load_dataset("ceval/ceval-exam", cfg, split=split):
            q = f"{r['question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}"
            rows.append(dict(kind="choice", question=q, answer=r.get("answer") or None, subject=cfg))
    return rows


def load_rows(name: str, split: str = "train", limit: int | None = None, seed: int = 0) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    if name in ("none", "", None):
        return []
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="train" if split == "train" else "test")
        rows = [dict(kind="gsm8k", question=r["question"], answer=_gsm8k_answer(r["answer"])) for r in ds]
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [dict(kind="math", question=r["problem"], answer=r["answer"]) for r in ds]
    elif name == "deepmath":
        ds = load_dataset("zwhe99/DeepMath-103K", split="train", streaming=True)
        for r in ds.take((limit or 5000) * 3):
            if r["final_answer"] and len(r["question"]) < 1200:
                rows.append(dict(kind="math", question=r["question"], answer=r["final_answer"]))
    elif name == "opsd":
        ds = load_dataset("siyanzhao/Openthoughts_math_30k_opsd", split="train")
        for r in ds:
            if r["problem"] and r["solution"] and len(r["solution"]) < 6000:
                ans = (r.get("Answer") or "").strip() or None
                rows.append(dict(kind="math", question=r["problem"], answer=ans, solution=r["solution"]))
    elif name == "medical":
        ds = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "zh", split="train")
        rows = [dict(kind="medical", question=r["Question"], answer=None, solution=r["Response"],
                     cot=r["Complex_CoT"]) for r in ds]
    elif name == "ceval_med":
        rows = _ceval(CEVAL_MED, "val")
    elif name == "ceval_general":
        rows = _ceval(CEVAL_GENERAL, "val")
    elif name == "ceval_general_prompts":   # 只当 prompt 池用（通用能力锚定），不参与评测 / prompt pool only (general anchoring), not for eval
        rows = _ceval(CEVAL_GENERAL, "test")
    else:
        raise ValueError(f"unknown dataset: {name}")
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def load_eval_sets(spec: str, size: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    """'gsm8k' 或 'ceval_med,ceval_general' → {name: rows}

    'gsm8k' or 'ceval_med,ceval_general' → {name: rows}
    """
    names = [n.strip() for n in (spec or "").split(",") if n.strip() and n.strip() != "none"]
    return {n: load_rows(n, "test", size, seed) for n in names}


def user_message(row: dict[str, Any], privileged: bool = False) -> str:
    kind = row["kind"]
    if kind == "gsm8k":
        return row["question"] + GSM8K_SUFFIX
    if kind == "choice":
        return row["question"] + CHOICE_INSTRUCTION
    if kind == "medical":
        return row["question"]
    if privileged:
        return (f"Problem: {row['question'].strip()}\n\n"
                "Here is a reference solution to this problem:\n"
                "=== Reference Solution Begin ===\n"
                f"{row['solution'].strip()}\n"
                "=== Reference Solution End ===\n\n\n"
                f"{OPSD_TEACHER_TRANSITION}\n\n{MATH_INSTRUCTION}")
    return f"Problem: {row['question'].strip()}\n\n{MATH_INSTRUCTION}"


def prompt_ids(tok, row: dict[str, Any], enable_thinking: bool = False, privileged: bool = False) -> list[int]:
    messages = []
    if row["kind"] in ("medical", "choice"):
        messages.append({"role": "system", "content": MEDICAL_SYSTEM})
    if row["kind"] == "gsm8k":
        messages += GSM8K_FEWSHOT
    messages.append({"role": "user", "content": user_message(row, privileged)})
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=enable_thinking)
    return tok.encode(text, add_special_tokens=False)


def infinite(rows: list[dict[str, Any]], seed: int):
    """无限循环、每轮重新洗牌的数据流。

    Endless stream that reshuffles the data every epoch.
    """
    if not rows:
        raise ValueError("empty training set")
    rng = random.Random(seed)
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            yield rows[i]
