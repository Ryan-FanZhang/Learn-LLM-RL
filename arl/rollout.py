"""Rollout：把 prompt 变成带 advantage 的训练样本。

RL（GRPO / DAPO / GSPO）：采样 G 个回答 → 可验证 reward → 组内 advantage（可选 dynamic sampling）
蒸馏（OPD / OPSD）     ：student 采样 → teacher 对同一条轨迹逐 token 打 logprob → reverse-KL advantage

Rollout: turn prompts into training samples with advantages.
RL (GRPO / DAPO / GSPO): sample G answers → verifiable reward → group advantage (optional dynamic sampling)
Distillation (OPD / OPSD): student samples → teacher scores the same trajectory token by token → reverse-KL advantage
"""

from __future__ import annotations

from typing import Any

import torch

from .data import prompt_ids
from .losses import group_advantages, reverse_kl_advantages
from .modeling import batched_logprobs, generate
from .reward import is_correct, soft_overlong_penalty


def rl_rollout(model, tok, it, cfg) -> tuple[list[dict[str, Any]], dict[str, float]]:
    want = cfg.prompts_per_step
    budget = want * (cfg.max_candidate_multiplier if cfg.dynamic_sampling else 1)
    kept: list[dict[str, Any]] = []
    sampled_groups = 0
    rewards_all, correct_all, lengths, truncs = [], [], [], []

    while sampled_groups < budget and len(kept) < want:
        # dynamic sampling：只补采"还差的组数"，直到凑够 want 个非退化组或用完 budget
        # dynamic sampling: resample only the missing groups until `want` non-degenerate groups or the budget is used up
        n = min(want - len(kept) if cfg.dynamic_sampling else want, budget - sampled_groups)
        rows = [next(it) for _ in range(n)]
        sampled_groups += n
        p_ids = [prompt_ids(tok, r, cfg.enable_thinking) for r in rows]
        outs = generate(model, tok, [p for p in p_ids for _ in range(cfg.group_size)], cfg)
        for gi, (row, p) in enumerate(zip(rows, p_ids)):
            group = outs[gi * cfg.group_size:(gi + 1) * cfg.group_size]
            rewards = []
            for o in group:
                o["text"] = tok.decode(o["tokens"], skip_special_tokens=True)
                ok = bool(is_correct(o["text"], row))
                r = 1.0 if ok else (-1.0 if cfg.reward_style == "signed" else 0.0)
                if cfg.soft_overlong:
                    r += soft_overlong_penalty(len(o["tokens"]), cfg.max_new_tokens, cfg.overlong_cache)
                o["reward"] = r
                rewards.append(r)
                correct_all.append(ok)
                lengths.append(len(o["tokens"]))
                truncs.append(o["truncated"])
            rewards_all += rewards
            advs = group_advantages(rewards, cfg.adv_norm)
            if all(a == 0 for a in advs):   # degenerate group：没有训练信号 / no training signal
                continue
            for o, a in zip(group, advs):
                o["advantage"] = a
            kept.append(dict(row=row, prompt=p, outs=group))
        if not cfg.dynamic_sampling:
            break

    samples = [dict(prompt=g["prompt"], completion=o["tokens"], adv_scalar=o["advantage"],
                    text=o["text"], reward=o["reward"], question=g["row"]["question"])
               for g in kept for o in g["outs"]]
    if samples:
        old = batched_logprobs(model, [(s["prompt"], s["completion"]) for s in samples], cfg.micro_batch_size)
        for s, lp in zip(samples, old):
            s["old_lp"] = lp
            s["adv"] = torch.full_like(lp, s["adv_scalar"])
    metrics = {
        "rollout/reward_mean": sum(rewards_all) / len(rewards_all),
        "rollout/accuracy": sum(correct_all) / len(correct_all),
        "rollout/avg_gen_len": sum(lengths) / len(lengths),
        "rollout/truncated_frac": sum(truncs) / len(truncs),
        "rollout/frac_degenerate": 1 - len(kept) / sampled_groups,
        "rollout/sampled_groups": sampled_groups,
        "rollout/train_groups": len(kept),
        "rollout/train_tokens": sum(len(s["completion"]) for s in samples),
    }
    return samples, metrics


def distill_rollout(model, teacher, tok, it, cfg, privileged: bool = False) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """teacher=None 表示 "self_base"：关掉 LoRA 的 student 自己（LoRA 初始化时 B=0，所以就是 step-0 策略）。

    teacher=None means "self_base": the student with LoRA disabled (LoRA starts with B=0, so this is the step-0 policy).
    """
    rows = [next(it) for _ in range(cfg.prompts_per_step)]
    s_prompts = [prompt_ids(tok, r, cfg.enable_thinking) for r in rows]
    outs = generate(model, tok, [p for p in s_prompts for _ in range(cfg.group_size)], cfg)
    samples = []
    for i, o in enumerate(outs):
        row, sp = rows[i // cfg.group_size], s_prompts[i // cfg.group_size]
        tp = prompt_ids(tok, row, cfg.enable_thinking, privileged=True) if privileged else sp
        text = tok.decode(o["tokens"], skip_special_tokens=True)
        samples.append(dict(prompt=sp, teacher_prompt=tp, completion=o["tokens"], text=text,
                            question=row["question"], correct=is_correct(text, row), truncated=o["truncated"]))

    student_lp = batched_logprobs(model, [(s["prompt"], s["completion"]) for s in samples], cfg.micro_batch_size)
    teacher_pairs = [(s["teacher_prompt"], s["completion"]) for s in samples]
    if teacher is None:
        with model.disable_adapter():
            teacher_lp = batched_logprobs(model, teacher_pairs, cfg.micro_batch_size)
    else:
        teacher_lp = batched_logprobs(teacher, teacher_pairs, cfg.micro_batch_size)

    rkls = []
    for s, slp, tlp in zip(samples, student_lp, teacher_lp):
        tlp = tlp.to(slp.device)
        s["old_lp"] = slp
        s["adv"] = reverse_kl_advantages(slp, tlp, cfg.kl_coef)
        s["reward"] = float(-(slp - tlp).mean())
        rkls.append(slp - tlp)
    flat = torch.cat(rkls)
    graded = [s["correct"] for s in samples if s["correct"] is not None]
    metrics = {
        "distill/reverse_kl_mean": float(flat.mean()),
        "distill/reverse_kl_std": float(flat.std()) if flat.numel() > 1 else 0.0,
        "distill/student_logprob_mean": float(torch.cat(student_lp).mean()),
        "distill/teacher_logprob_mean": float(torch.cat(teacher_lp).mean()),
        "rollout/avg_gen_len": sum(len(s["completion"]) for s in samples) / len(samples),
        "rollout/truncated_frac": sum(s["truncated"] for s in samples) / len(samples),
        "rollout/train_tokens": int(flat.numel()),
    }
    if graded:
        metrics["rollout/accuracy"] = sum(graded) / len(graded)
    return samples, metrics
