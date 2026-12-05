# Chapter 4 · GSPO: Lifting the Importance Ratio from Token Level to Sequence Level

[中文](readme.md) | **English**

> Goal: understand why rewards at the sequence level but ratios at the token level cause high variance; implement the sequence-level ratio and clip, and compare with GRPO / DAPO under the same setup.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/04-gspo/colab.ipynb)

## Paper

[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) (Qwen team)

## Motivation

In GRPO both the reward and the advantage refer to a whole answer, but the importance-sampling correction is applied per token: each token is sampled only once, so a single $\rho_t$ is a high-variance estimate, and the noise accumulates with answer length. The paper argues this is a major reason for unstable training, or even collapse, with long answers and MoE models.

GSPO makes "the unit of correction" match "the unit of reward": **both live at the sequence level**.

## Core equations

$$s_i(\theta)=\Big(\frac{\pi_\theta(o_i\mid q)}{\pi_{\text{old}}(o_i\mid q)}\Big)^{1/|o_i|}=\exp\Big(\frac{1}{|o_i|}\sum_{t}\big(\log\pi_\theta(o_{i,t})-\log\pi_{\text{old}}(o_{i,t})\big)\Big)$$

$$J_{\text{GSPO}}=\frac1G\sum_{i=1}^{G}\min\Big(s_i(\theta)\hat A_i,\ \operatorname{clip}\big(s_i(\theta),1-\varepsilon_{low},1+\varepsilon_{high}\big)\hat A_i\Big),\qquad \hat A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}$$

Key points:

- **Length normalization** (the $|o_i|$-th root): otherwise the probability ratio of a long sequence drifts from 1 exponentially.
- **One clip decision for the whole sequence**: either all of an answer's gradient is kept, or all of it is dropped.
- **A very narrow clip range**: the paper's defaults are $\varepsilon_{low}=3\times10^{-4},\ \varepsilon_{high}=4\times10^{-4}$, because $s_i$ is already a geometric mean and naturally stays very close to 1 (see `gspo_sequence_ratio.png` in chapter 1).

In terms of gradients, GSPO gives every token in an answer the same weight $s_i\hat A_i/|o_i|$, whereas GRPO multiplies each token by its own $\rho_t$.

## Code map

| Step | Where |
| --- | --- |
| Sequence-level ratio and clip | `arl/losses.py::gspo_objective` |
| Sequence-level reduction (divide by number of sequences) | `arl/losses.py::reduce(seq_level=True)` |
| Degenerate groups still count in the denominator | `norm = sampled_groups × group_size` in `arl/trainer.py::train` |
| Preset | `arl/config.py::PRESETS["gspo"]` |

## Run

```bash
python chapters/04-gspo/train.py --steps 30 --wandb-group policy-update --run-name gspo
```

Put it in the same group as the GRPO and DAPO runs from chapter 3.

## What to watch in wandb

- `train/clip_fraction`: here it is the **fraction of clipped sequences**. Because the range is so narrow, with `num_minibatches≥2` it is clearly higher than GRPO's token clip fraction. That is expected — the paper also reports that GSPO clips far more than GRPO, yet trains more efficiently.
- `train/ratio_mean`: mean sequence-level ratio, should be extremely close to 1.
- Compare `eval/*/accuracy` and how smooth `train/grad_norm` is against GRPO / DAPO.

## Exercises

1. `--gspo-clip-low 0.2 --gspo-clip-high 0.2`: use token-level ranges for sequence-level clipping; see how far the clip fraction drops and whether training becomes more aggressive.
2. `--num-minibatches 1`: what does GSPO reduce to when ratio ≡ 1? (Hint: look at the gradient weight $s_i\hat A_i/|o_i|$.)

## Differences from the paper and the original repo

- The paper's gains show up mainly with large models, MoE and long answers; a 0.6B dense model with short answers can hardly reproduce the "stability" advantage, so this chapter mainly verifies the mechanism and the clipping behaviour.
- The paper also gives a token-level variant, GSPO-token (for multi-turn and other settings that need per-token advantages); it is not implemented here and makes a good exercise.
