# Chapter 1 · Loss Functions: Importance Sampling, PPO, CISPO, Clip-Higher, GSPO

[中文](readme.md) | **English**

> Goal: without a GPU, plot every policy loss used in later chapters and see how each one treats the gradient once "the ratio drifts away from 1".

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/01-loss-functions/colab.ipynb)

## Papers

| Method | Paper |
| --- | --- |
| PPO | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) |
| CISPO | [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) |
| Clip-Higher | [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) |
| Sequence-level ratio | [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) |

## Three quantities

For each token $o_t$ in a completion:

- $\log\pi_\theta(o_t)$: logprob under the **current** policy, with gradient;
- $\log\pi_{\text{old}}(o_t)$: logprob under the **sampling** policy, a constant;
- $A_t$: the advantage — whether this token should be reinforced (>0) or pushed down (<0).

The importance ratio is $\rho_t = \pi_\theta(o_t)/\pi_{\text{old}}(o_t) = \exp(\log\pi_\theta - \log\pi_{\text{old}})$. Right after sampling, $\rho_t = 1$; once the batch has been used for one update, $\rho_t$ starts to drift from 1.

## Five objectives (higher is better; code in [`arl/losses.py`](../../arl/losses.py))

**Importance sampling** (`importance_sampling_objective`)

$$J = \rho_t A_t$$

Unconstrained. The larger $\rho$, the larger the gradient, so reusing a batch several times can overshoot.

**PPO** (`ppo_objective`)

$$J = \min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t\big)$$

When $A>0$ and $\rho$ exceeds $1+\varepsilon$, or $A<0$ and $\rho$ falls below $1-\varepsilon$, the token's gradient becomes exactly 0 — "it has moved enough, stop pushing". In the opposite direction nothing is clipped, so mistakes can still be corrected.

**DAPO Clip-Higher**: still PPO, but with asymmetric bounds $(1-\varepsilon_{low}, 1+\varepsilon_{high}) = (0.8, 1.28)$. Only the side that "pushes low-probability tokens up" is relaxed, leaving room for exploration and slowing entropy collapse (chapter 3).

**CISPO** (`cispo_objective`)

$$J = \operatorname{sg}\big(\operatorname{clip}(\rho_t, \varepsilon_{low}, \varepsilon_{high})\big)\cdot A_t \cdot \log\pi_\theta(o_t)$$

$\operatorname{sg}$ is stop-gradient. PPO zeroes the gradient once a token is out of bounds; CISPO only clips the weight, and the gradient always flows through $\log\pi_\theta$, so **every token keeps a gradient**. The motivation in MiniMax-M1: PPO clips away the gradient of low-probability tokens that matter for reasoning (such as "However" or "Recheck").

**GSPO** (`gspo_objective`, chapter 4)

$$s(\theta) = \Big(\frac{\pi_\theta(o\mid q)}{\pi_{\text{old}}(o\mid q)}\Big)^{1/|o|} = \exp\Big(\frac{1}{|o|}\sum_t (\log\pi_\theta - \log\pi_{\text{old}})\Big),\quad J = \min\big(s A,\ \operatorname{clip}(s, 1-\varepsilon_{low}, 1+\varepsilon_{high}) A\big)$$

Both the ratio and the clip are computed over the whole sequence: an answer is either clipped as a whole or not at all.

## Run

```bash
python chapters/01-loss-functions/loss_playground.py
```

![token losses](images/token_losses.png)

The top row is the objective, the bottom row is the gradient with respect to $\log\pi_\theta$ (CISPO is dashed; its objective is only a surrogate that makes the gradient right, the value itself means nothing, so only its gradient is plotted):

- **$A=+1$**: PPO's gradient drops to 0 at $\rho=1.2$; Clip-Higher delays that to 1.28; importance sampling and CISPO always keep a gradient (CISPO's weight cap is 4, outside the range of this plot).
- **$A=-1$**: PPO and Clip-Higher both go to 0 for $\rho<0.8$ — the lower bound is the same for both.

![gspo](images/gspo_sequence_ratio.png)

GSPO's ratio is a geometric mean: the longer the answer, the smaller the effect of a single token on $s(\theta)$, so the clip range has to be as narrow as $\pm 3\times10^{-4}$.

## Reduction: an easily overlooked difference

A loss is not only the objective; it also matters how a batch of tokens is aggregated (`arl/losses.py::reduce`):

| Reduction | How | Used by |
| --- | --- | --- |
| `sample` | Average over tokens within each answer, then over answers | GRPO |
| `token` | Average over all tokens together | DAPO |

With `sample`, every answer has the same weight, so each token in a long answer is diluted. This cuts both ways (the DAPO paper mentions both):

- Good long reasoning: each token gets a smaller gradient, so long chains of reasoning are learned more slowly;
- Bad long answers (repetition, gibberish): the penalty is diluted too, so these patterns are hard to suppress.

DAPO switches to the `token` average so every token has equal weight and long answers contribute more gradient. The cost is that long answers carry more weight in the optimization, which is why DAPO pairs it with a length penalty (chapter 3).

> The GRPO demo in chapter 2 of the original agentic-rl-lab uses a third variant: it simply **sums** over all tokens (the default behaviour of PyTRIO's built-in losses). See the note in chapter 2.

## How this relates to training

During training, `num_minibatches` (default 2) decides how many updates one batch of rollouts is split into. With 1, $\rho\equiv1$ at every update, none of the clips above ever trigger, and the three losses give exactly the same gradient — comparing losses is then meaningless. Chapter 2 lets you see this for yourself.

## Exercises

1. Change CISPO's upper bound in `loss_playground.py` from 4 to 1.2, re-plot, and compare with PPO in the $A=+1$ column.
2. Run `pytest tests/test_losses.py -v` and read what each test asserts.
