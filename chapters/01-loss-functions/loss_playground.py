"""第 1 章：不用 GPU，直接画出各个 loss 的 objective 和梯度随 ratio 的变化。

    python chapters/01-loss-functions/loss_playground.py   # 生成 / writes images/*.png

调用的就是训练时用的 arl/losses.py，所以图上看到的就是实际训练里的行为。
对一个 token：ratio = π_θ/π_old = exp(new_lp - old_lp)，我们扫描 new_lp，用 autograd 求 ∂J/∂new_lp。

Chapter 1: no GPU needed — plot the objective and gradient of each loss as the ratio changes.
It calls the same arl/losses.py used in training, so the plots show the actual training behaviour.
For one token: ratio = π_θ/π_old = exp(new_lp - old_lp); we sweep new_lp and use autograd for ∂J/∂new_lp.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from arl import losses  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)

ratios = torch.linspace(0.3, 2.0, 400)
old_lp = torch.full_like(ratios, -1.0)

LOSSES = {
    "importance_sampling": lambda n, o, a: losses.importance_sampling_objective(n, o, a)[0],
    "PPO (0.8, 1.2)": lambda n, o, a: losses.ppo_objective(n, o, a, 0.8, 1.2)[0],
    "DAPO clip-higher (0.8, 1.28)": lambda n, o, a: losses.ppo_objective(n, o, a, 0.8, 1.28)[0],
    "CISPO [0, 4]": lambda n, o, a: losses.cispo_objective(n, o, a, 0.0, 4.0)[0],
}


def curves(fn, adv: float):
    new_lp = (old_lp + torch.log(ratios)).clone().requires_grad_(True)
    obj = fn(new_lp, old_lp, torch.full_like(ratios, adv))
    obj.sum().backward()
    return obj.detach(), new_lp.grad.detach()


fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
for col, adv in enumerate([1.0, -1.0]):
    for name, fn in LOSSES.items():
        obj, grad = curves(fn, adv)
        # CISPO 的 objective 只是一个"让梯度等于 sg(clip(ρ))·A"的代理函数，数值本身没有意义，只画梯度
        # CISPO's objective is only a surrogate whose gradient equals sg(clip(ρ))·A; its value means nothing, so plot the gradient only
        if not name.startswith("CISPO"):
            axes[0, col].plot(ratios, obj, label=name)
        axes[1, col].plot(ratios, grad, label=name, ls="--" if name.startswith("CISPO") else "-")
    axes[0, col].set_title(f"A = {adv:+.0f}: objective J")
    axes[1, col].set_title(f"A = {adv:+.0f}: gradient dJ / d log pi_theta")
    for ax in axes[:, col]:
        ax.axvline(1.0, color="gray", lw=0.6, ls=":")
        ax.grid(alpha=0.25)
    axes[1, col].set_xlabel("ratio = pi_theta / pi_old")
axes[0, 0].legend(fontsize=8)
axes[1, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "token_losses.png", dpi=140)
print("saved", OUT / "token_losses.png")

# GSPO：序列级 ratio 是 token 比率的几何平均，长度越长，单个 token 的变化对它影响越小
# GSPO: the sequence ratio is a geometric mean of token ratios; the longer the answer, the less one token matters
fig, ax = plt.subplots(figsize=(6.5, 4))
for length in [1, 16, 256]:
    shifts = torch.linspace(-0.6, 0.6, 400)            # 只改变第一个 token 的 log-ratio / change only the first token's log-ratio
    seq_ratio = torch.exp(shifts / length)
    ax.plot(shifts.exp(), seq_ratio, label=f"|o| = {length}")
ax.axhspan(1 - 3e-4, 1 + 4e-4, color="tab:red", alpha=0.25, label="GSPO clip range")
ax.set_xlabel("ratio of one token")
ax.set_ylabel("sequence ratio s(theta)")
ax.set_title("GSPO: one token's change is averaged over |o|")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "gspo_sequence_ratio.png", dpi=140)
print("saved", OUT / "gspo_sequence_ratio.png")
