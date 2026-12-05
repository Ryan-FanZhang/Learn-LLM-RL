# 第 1 章 · Loss Function：importance sampling、PPO、CISPO、Clip-Higher、GSPO

**中文** | [English](readme_en.md)

> 目标：不用 GPU，把后面所有章节用到的 policy loss 画出来，看清楚它们在"ratio 偏离 1"时各自怎么处理梯度。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/01-loss-functions/colab.ipynb)

## 相关论文

| 方法 | 论文 |
| --- | --- |
| PPO | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) |
| CISPO | [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) |
| Clip-Higher | [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) |
| 序列级 ratio | [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) |

## 三个量

对 completion 里的每个 token $o_t$：

- $\log\pi_\theta(o_t)$：**当前**策略的 logprob，带梯度；
- $\log\pi_{\text{old}}(o_t)$：**采样时**策略的 logprob，常数；
- $A_t$：advantage，这个 token 该被鼓励（>0）还是压低（<0）。

重要性比率 $\rho_t = \pi_\theta(o_t)/\pi_{\text{old}}(o_t) = \exp(\log\pi_\theta - \log\pi_{\text{old}})$。刚采样完 $\rho_t = 1$；同一批数据上更新过一次之后，$\rho_t$ 开始偏离 1。

## 五个 objective（越大越好，代码在 [`arl/losses.py`](../../arl/losses.py)）

**Importance sampling**（`importance_sampling_objective`）

$$J = \rho_t A_t$$

无约束。$\rho$ 越大梯度越大，一批数据反复用时容易走过头。

**PPO**（`ppo_objective`）

$$J = \min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t\big)$$

$A>0$ 时 $\rho$ 超过 $1+\varepsilon$、$A<0$ 时 $\rho$ 低于 $1-\varepsilon$，这个 token 的梯度直接变成 0——"已经改得够多了，别再推"。方向相反时不 clip，允许纠错。

**DAPO Clip-Higher**：还是 PPO，但上下界不对称，$(1-\varepsilon_{low}, 1+\varepsilon_{high}) = (0.8, 1.28)$。只放宽"把低概率 token 推高"那一侧，给探索留空间，缓解熵塌缩（第 3 章）。

**CISPO**（`cispo_objective`）

$$J = \operatorname{sg}\big(\operatorname{clip}(\rho_t, \varepsilon_{low}, \varepsilon_{high})\big)\cdot A_t \cdot \log\pi_\theta(o_t)$$

$\operatorname{sg}$ 是 stop-gradient。PPO 越界时把梯度归零；CISPO 只把权重 clip 住，梯度始终经过 $\log\pi_\theta$，**每个 token 都留着梯度**。MiniMax-M1 的动机是：PPO 会把一些低概率、但对推理很关键的 token（比如 "However"、"Recheck"）的梯度裁掉。

**GSPO**（`gspo_objective`，第 4 章）

$$s(\theta) = \Big(\frac{\pi_\theta(o\mid q)}{\pi_{\text{old}}(o\mid q)}\Big)^{1/|o|} = \exp\Big(\frac{1}{|o|}\sum_t (\log\pi_\theta - \log\pi_{\text{old}})\Big),\quad J = \min\big(s A,\ \operatorname{clip}(s, 1-\varepsilon_{low}, 1+\varepsilon_{high}) A\big)$$

ratio 和 clip 都在整条序列上算，一条回答要么整体被 clip，要么整体不被 clip。

## 运行

```bash
python chapters/01-loss-functions/loss_playground.py
```

![token losses](images/token_losses.png)

上排是 objective，下排是对 $\log\pi_\theta$ 的梯度（CISPO 用虚线，它的 objective 只是个让梯度对的代理函数，数值没意义，所以只画梯度）：

- **$A=+1$**：PPO 在 $\rho=1.2$ 处梯度掉到 0；Clip-Higher 推迟到 1.28；importance sampling 与 CISPO 一直有梯度（CISPO 的权重上限是 4，这张图的范围里碰不到）。
- **$A=-1$**：PPO 与 Clip-Higher 在 $\rho<0.8$ 时都归零，下界两者相同。

![gspo](images/gspo_sequence_ratio.png)

GSPO 的 ratio 是几何平均：回答越长，单个 token 的变化对 $s(\theta)$ 的影响越小，所以 clip 区间要窄到 $\pm 3\times10^{-4}$ 量级。

## Reduction：一个容易被忽略的差别

loss 不只看 objective，还要看怎么把一批 token 汇总（`arl/losses.py::reduce`）：

| reduction | 做法 | 谁在用 |
| --- | --- | --- |
| `sample` | 每条回答先在 token 上平均，再在回答之间平均 | GRPO |
| `token` | 所有 token 放在一起平均 | DAPO |

`sample` 下每条回答权重相同，所以长回答里每个 token 的权重被稀释。这有两面（DAPO 论文都提到了）：

- 好的长推理：每个 token 拿到的梯度变小，长链条推理学得更慢；
- 坏的长回答（重复、胡言乱语）：受到的惩罚也被稀释，这种模式压不下去。

DAPO 改成 `token` 平均，让每个 token 等权，长回答因此贡献更多梯度。代价是长回答在优化里占的权重更大，所以 DAPO 同时配了长度惩罚（第 3 章）。

> 原 agentic-rl-lab 第 2 章的 GRPO demo 用的是第三种：所有 token 直接**求和**（PyTRIO 内置 loss 的默认行为）。见第 2 章的说明。

## 和训练的关系

训练时 `num_minibatches`（默认 2）决定一批 rollout 拆成几次更新。设成 1 时，每次更新时 $\rho\equiv1$，上面这些 clip 全都不会触发，三种 loss 的梯度完全一样——这时候比较 loss 没有意义。第 2 章会让你亲眼看到这一点。

## 练习

1. 把 `loss_playground.py` 里 CISPO 的上限从 4 改成 1.2，重画，和 PPO 对比 $A=+1$ 一栏。
2. 跑 `pytest tests/test_losses.py -v`，读每个测试在断言什么。
