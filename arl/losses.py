"""本仓库最核心的文件：每篇论文的那几行公式。

约定：
    new_lp  当前策略对 completion 每个 token 的 log π_θ(o_t | q, o_<t)，带梯度
    old_lp  采样时（旧）策略的 log π_old，detach
    adv     每个 token 的 advantage（RL：整条序列同一个值；蒸馏：逐 token 不同）
所有 objective 都是"越大越好"，loss = -objective 经过 reduction 得到。

The core file of this repo: the few lines of math from each paper.

Conventions:
    new_lp  log π_θ(o_t | q, o_<t) of every completion token under the current policy, with gradient
    old_lp  log π_old under the sampling (old) policy, detached
    adv     per-token advantage (RL: one value per sequence; distillation: different per token)
Every objective is "higher is better"; loss = -objective after the reduction.
"""

from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------------------
# Advantage（优势）
# ---------------------------------------------------------------------------


def group_advantages(rewards: list[float], norm: str = "mean", eps: float = 1e-8) -> list[float]:
    """GRPO：同一道题的 G 个回答互为 baseline。

    mean：A_i = r_i - mean(r)                      （原仓库 GRPO demo 的写法，也接近 Dr. GRPO）
    std ：A_i = (r_i - mean(r)) / (std(r) + eps)   （DeepSeekMath 论文、DAPO、GSPO 的写法）
    整组 reward 相同（全对 / 全错）时 A ≡ 0，这组没有训练信号，称为 degenerate group。

    GRPO: the G answers to the same question serve as each other's baseline.
    mean: A_i = r_i - mean(r)                      (original repo's GRPO demo; close to Dr. GRPO)
    std : A_i = (r_i - mean(r)) / (std(r) + eps)   (DeepSeekMath paper, DAPO, GSPO)
    If all rewards in a group are equal (all right / all wrong), A ≡ 0: a degenerate group with no signal.
    """
    mean = sum(rewards) / len(rewards)
    if norm == "mean":
        return [r - mean for r in rewards]
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / max(len(rewards) - 1, 1))
    if std == 0:
        return [0.0 for _ in rewards]
    return [(r - mean) / (std + eps) for r in rewards]


def reverse_kl_advantages(student_lp: torch.Tensor, teacher_lp: torch.Tensor, kl_coef: float = 1.0) -> torch.Tensor:
    """OPD：A_t = -β · (log π_student(o_t) - log π_teacher(o_t))。

    student 比 teacher 更偏爱的 token（reverse KL > 0）被压低，反之被抬高——相当于 teacher 逐 token 批改。

    Tokens the student likes more than the teacher (reverse KL > 0) are pushed down, and vice versa —
    as if the teacher grades every token.
    """
    return -kl_coef * (student_lp - teacher_lp)


# ---------------------------------------------------------------------------
# Token 级 objective / token-level objectives
# ---------------------------------------------------------------------------


def importance_sampling_objective(new_lp, old_lp, adv):
    """REINFORCE + 重要性采样：J = ρ_t · A_t，ρ_t = π_θ / π_old。无 clip。

    REINFORCE with importance sampling: J = ρ_t · A_t, ρ_t = π_θ / π_old. No clipping.
    """
    ratio = torch.exp(new_lp - old_lp)
    return ratio * adv, {"ratio": ratio.detach()}


def ppo_objective(new_lp, old_lp, adv, clip_low: float = 0.8, clip_high: float = 1.2):
    """PPO clipped surrogate：J = min(ρ_t A_t, clip(ρ_t, 1-ε_low, 1+ε_high) A_t)。

    这里 clip_low / clip_high 直接写区间端点（0.8, 1.2）。DAPO 的 Clip-Higher 就是把 clip_high 调到 1.28：
    只放宽"提高低概率 token"的那一侧，给探索留出空间、缓解熵塌缩。

    PPO clipped surrogate. clip_low / clip_high are the interval end points (0.8, 1.2). DAPO's Clip-Higher
    raises clip_high to 1.28, relaxing only the side that pushes low-probability tokens up — leaving room
    for exploration and slowing entropy collapse.
    """
    ratio = torch.exp(new_lp - old_lp)
    clipped = ratio.clamp(clip_low, clip_high)
    unclipped_obj, clipped_obj = ratio * adv, clipped * adv
    stats = {
        "ratio": ratio.detach(),
        "clip": (clipped_obj.detach() < unclipped_obj.detach()).float(),
        "clip_low": ((ratio.detach() < clip_low) & (adv < 0)).float(),
        "clip_high": ((ratio.detach() > clip_high) & (adv > 0)).float(),
    }
    return torch.minimum(unclipped_obj, clipped_obj), stats


def cispo_objective(new_lp, old_lp, adv, clip_low: float = 0.0, clip_high: float = 4.0):
    """CISPO（MiniMax-M1）：J = sg(clip(ρ_t)) · A_t · log π_θ(o_t)。

    PPO 在越界时直接把该 token 的梯度变成 0；CISPO 把 clip 后的 ratio 当作 detach 的权重，
    梯度始终经过 log π_θ，所以每个 token 都保留梯度，只是幅度被限制。
    原仓库 GRPO 章节的默认区间是 [0, 4]。

    CISPO (MiniMax-M1). PPO zeroes a token's gradient once it is out of bounds; CISPO uses the clipped
    ratio as a detached weight, so the gradient always flows through log π_θ — every token keeps a
    gradient, only its magnitude is limited. The original repo's GRPO chapter uses [0, 4].
    """
    ratio = torch.exp(new_lp - old_lp)
    clipped = ratio.clamp(clip_low, clip_high)
    stats = {"ratio": ratio.detach(), "clip": (clipped.detach() != ratio.detach()).float()}
    return clipped.detach() * new_lp * adv, stats


# ---------------------------------------------------------------------------
# 序列级 objective / sequence-level objective
# ---------------------------------------------------------------------------


def gspo_objective(new_lp, old_lp, adv_scalar, clip_low: float = 3e-4, clip_high: float = 4e-4):
    """GSPO：把重要性比率提升到序列级。

    s(θ) = (π_θ(o|q) / π_old(o|q))^(1/|o|) = exp(mean_t(log π_θ - log π_old))   —— 长度归一化的几何平均
    J    = min(s · A, clip(s, 1-ε_low, 1+ε_high) · A)
    整条序列共享一个 ratio 和一个 clip 决定；因为 s 已经按长度归一化，ε 要比 token 级小几个数量级。

    GSPO: lift the importance ratio to the sequence level.
    s(θ) is the length-normalized geometric mean of the token ratios; J = min(s·A, clip(s)·A).
    The whole sequence shares one ratio and one clip decision; since s is length-normalized,
    ε is orders of magnitude smaller than at the token level.
    """
    seq_ratio = torch.exp((new_lp - old_lp).mean())
    clipped = seq_ratio.clamp(1 - clip_low, 1 + clip_high)
    unclipped_obj, clipped_obj = seq_ratio * adv_scalar, clipped * adv_scalar
    stats = {"ratio": seq_ratio.detach().reshape(1),
             "clip": (clipped_obj.detach() < unclipped_obj.detach()).float().reshape(1)}
    return torch.minimum(unclipped_obj, clipped_obj), stats


# ---------------------------------------------------------------------------
# 统一入口 + reduction / dispatch + reduction
# ---------------------------------------------------------------------------


def sample_objective(new_lp, old_lp, adv, cfg):
    """返回 (objective, 是否序列级, stats)。

    Return (objective, is_sequence_level, stats).
    """
    if cfg.loss == "gspo":
        obj, st = gspo_objective(new_lp, old_lp, adv[0], cfg.gspo_clip_low, cfg.gspo_clip_high)
        return obj, True, st
    if cfg.loss == "importance_sampling":
        obj, st = importance_sampling_objective(new_lp, old_lp, adv)
    elif cfg.loss == "ppo":
        obj, st = ppo_objective(new_lp, old_lp, adv, cfg.clip_low, cfg.clip_high)
    elif cfg.loss == "cispo":
        obj, st = cispo_objective(new_lp, old_lp, adv, cfg.cispo_clip_low, cfg.cispo_clip_high)
    else:
        raise ValueError(f"unknown loss: {cfg.loss}")
    return obj, False, st


def reduce(obj: torch.Tensor, seq_level: bool, reduction: str, n_seqs: int, n_tokens: int) -> torch.Tensor:
    """把一条序列的 objective 变成对整批 loss 的贡献（已除以全批的计数，可直接做梯度累积）。

    sample：每条回答先在 token 上平均，再在回答间平均 —— 回答等权，长回答里的单个 token 权重被稀释（GRPO）
    token ：所有 token 合起来平均 —— token 等权，长回答不再被稀释（DAPO 的 Token-Level Policy Gradient Loss）

    Turn one sequence's objective into its contribution to the batch loss (already divided by batch-wide
    counts, so gradient accumulation works directly).
    sample: mean over tokens within each answer, then over answers — answers weigh equally, tokens in
            long answers are diluted (GRPO)
    token : mean over all tokens together — tokens weigh equally, long answers are not diluted
            (DAPO's token-level policy gradient loss)
    """
    if seq_level:
        return -obj / n_seqs
    if reduction == "token":
        return -obj.sum() / n_tokens
    return -obj.mean() / n_seqs
