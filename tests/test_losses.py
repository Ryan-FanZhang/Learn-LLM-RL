import math

import torch

from arl import losses, make_config


def _grad(fn, ratio: float, adv: float) -> float:
    old = torch.tensor([-1.0])
    new = (old + math.log(ratio)).clone().requires_grad_(True)
    obj, _ = fn(new, old, torch.tensor([adv]))
    obj.sum().backward()
    return float(new.grad)


def test_group_advantages():
    assert losses.group_advantages([1, 0, 0, 1], "mean") == [0.5, -0.5, -0.5, 0.5]
    assert losses.group_advantages([1, 1, 1], "std") == [0, 0, 0]          # degenerate group
    a = losses.group_advantages([1, -1, -1, -1], "std")
    assert abs(sum(a)) < 1e-6 and a[0] > 0


def test_ratio_one_gives_policy_gradient():
    # ratio = 1 时，所有 token 级 loss 的梯度都等于 A（REINFORCE）
    # at ratio = 1 every token-level loss has gradient A (REINFORCE)
    for fn in (losses.importance_sampling_objective, losses.ppo_objective, losses.cispo_objective):
        assert abs(_grad(fn, 1.0, 1.0) - 1.0) < 1e-5
        assert abs(_grad(fn, 1.0, -1.0) + 1.0) < 1e-5


def test_ppo_clip_zeroes_gradient_outside_trust_region():
    assert _grad(losses.ppo_objective, 1.5, 1.0) == 0.0      # A>0 且 ratio 已超过 1.2 / A>0, ratio above 1.2
    assert _grad(losses.ppo_objective, 0.5, -1.0) == 0.0     # A<0 且 ratio 已低于 0.8 / A<0, ratio below 0.8
    assert _grad(losses.ppo_objective, 0.5, 1.0) != 0.0      # 方向相反时不 clip / no clip in the opposite direction
    # DAPO clip-higher：1.25 在 (1.2, 1.28) 之间，PPO 已 clip，DAPO 仍有梯度
    # DAPO clip-higher: 1.25 lies in (1.2, 1.28), PPO already clips, DAPO still has a gradient
    assert _grad(lambda n, o, a: losses.ppo_objective(n, o, a, 0.8, 1.28), 1.25, 1.0) > 0


def test_cispo_keeps_gradient_when_clipped():
    g = _grad(lambda n, o, a: losses.cispo_objective(n, o, a, 0.0, 1.2), 1.5, 1.0)
    assert abs(g - 1.2) < 1e-5     # 权重被 clip 到 1.2，但梯度没有消失 / weight clipped to 1.2, gradient survives


def test_gspo_sequence_ratio_is_geometric_mean():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([2.0, 0.5, 1.0, 1.0]))
    _, st = losses.gspo_objective(new, old, torch.tensor(1.0))
    assert abs(float(st["ratio"]) - 1.0) < 1e-6      # (2 * 0.5 * 1 * 1)^(1/4) = 1


def test_reduce_token_vs_sample():
    short, long_ = torch.ones(2), torch.ones(8)
    s = losses.reduce(short, False, "sample", 2, 10) + losses.reduce(long_, False, "sample", 2, 10)
    t = losses.reduce(short, False, "token", 2, 10) + losses.reduce(long_, False, "token", 2, 10)
    assert abs(float(s) + 1) < 1e-6 and abs(float(t) + 1) < 1e-6


def test_reverse_kl_advantage_sign():
    adv = losses.reverse_kl_advantages(torch.tensor([-1.0, -3.0]), torch.tensor([-2.0, -1.0]))
    assert adv[0] < 0 < adv[1]   # student 比 teacher 更偏爱的 token 被压低 / tokens the student prefers more are pushed down


def test_presets():
    d, g = make_config("dapo"), make_config("grpo")
    assert (d.clip_high, d.reduction, d.dynamic_sampling, d.soft_overlong) == (1.28, "token", True, True)
    assert (g.clip_high, g.reduction, g.dynamic_sampling) == (1.2, "sample", False)
    assert make_config("opsd").teacher_name == "self_base"
