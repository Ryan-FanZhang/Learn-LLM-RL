# Chapter 3 · DAPO: Four Changes, Taken Apart One by One

[中文](readme.md) | **English**

> Goal: with exactly the same data, model and sampling budget as GRPO, switch on DAPO's four changes, see what each one does to the curves, and measure the time cost of Dynamic Sampling.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/03-dapo/colab.ipynb)

## Paper

[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)

## The four changes

| # | Change | Which GRPO problem it targets | Flag (`--…`) | GRPO → DAPO |
| --- | --- | --- | --- | --- |
| 1 | **Clip-Higher** | Upper bound too tight: low-probability tokens can hardly be pushed up, entropy collapses quickly, too little exploration | `clip-high` | 1.2 → 1.28 |
| 2 | **Dynamic Sampling** | All-correct / all-wrong groups have zero advantage, so the effective batch shrinks as training goes on | `dynamic-sampling` | off → on |
| 3 | **Token-Level Loss** | The `sample` average dilutes tokens in long answers: good long reasoning learns slowly, bad long answers are barely penalized | `reduction` | sample → token |
| 4 | **Overlong Reward Shaping** | Truncated answers are all simply marked wrong, which is noisy | `soft-overlong` | off → on |

DAPO also drops the KL penalty, uses ±1 rewards and divides the advantage by the group standard deviation (`reward-style signed`, `adv-norm std`).

### 1. Clip-Higher

$$J=\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t,1-\varepsilon_{low},1+\varepsilon_{high})A_t\big),\quad \varepsilon_{low}=0.2,\ \varepsilon_{high}=0.28$$

With an upper bound of 1.2, a token with probability 0.01 can be pushed to at most 0.012 in one update, while a token with probability 0.9 can reach 1.08 (capped). The upper bound restricts low-probability tokens far more, so only the upper bound is relaxed. Watch `train/clip_high_fraction`.

### 2. Dynamic Sampling

Keep sampling until `prompts_per_step` **non-degenerate** groups are collected, or until `max_candidate_multiplier × prompts_per_step` groups have been sampled (the while loop in `arl/rollout.py::rl_rollout`).

The benefit is a stable number of useful samples per update; the cost is more sampling. In the original agentic-rl-lab experiments this made training much longer, so compare `rollout/sampled_groups` and `time/rollout_s` here.

### 3. Token-Level Policy Gradient Loss

$$\mathcal L_{\text{token}} = -\frac{1}{\sum_i |o_i|}\sum_i\sum_t J_{i,t}\qquad\text{vs}\qquad \mathcal L_{\text{sample}} = -\frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t J_{i,t}$$

(`arl/losses.py::reduce`)

With `sample`, a 100-token answer and a 4000-token answer have the same weight at the outer level, so each token in the long answer gets a 40× smaller gradient. With `token`, every token has equal weight, so long reasoning naturally contributes more gradient — good for long CoT — and long wrong answers (repetition, gibberish) are finally penalized in full.

The cost: long answers carry more weight in the optimization, and without any length control the model may be pushed to write longer and longer. So token-mean should be read together with the overlong penalty below; watch `rollout/avg_gen_len` in wandb.

### 4. Soft Overlong Punishment

$$R_{\text{length}}(L)=\begin{cases}0 & L\le L_{max}-L_{cache}\\ \dfrac{(L_{max}-L_{cache})-L}{L_{cache}} & L_{max}-L_{cache}<L\le L_{max}\\ -1 & L>L_{max}\end{cases}$$

Added to the correctness reward (`arl/reward.py::soft_overlong_penalty`). $L_{max}$ = `max_new_tokens`, $L_{cache}$ = `overlong_cache` (default 128).

## Run (matched comparison)

```bash
# Same group, only the algorithm switches differ
python chapters/02-grpo/train.py --loss ppo --steps 30 --wandb-group policy-update --run-name grpo
python chapters/03-dapo/train.py            --steps 30 --wandb-group policy-update --run-name dapo
```

Take each change apart (ablation):

```bash
python chapters/03-dapo/train.py --no-dynamic-sampling --run-name dapo-no-ds   --wandb-group dapo-ablation
python chapters/03-dapo/train.py --reduction sample    --run-name dapo-sample  --wandb-group dapo-ablation
python chapters/03-dapo/train.py --clip-high 1.2       --run-name dapo-no-ch   --wandb-group dapo-ablation
python chapters/03-dapo/train.py --no-soft-overlong    --run-name dapo-no-ol   --wandb-group dapo-ablation
```

For data closer to the paper's difficulty, add `--train-data deepmath --eval-data math500` (0.6B scores low there, so there are more degenerate groups; Dynamic Sampling matters more but is also slower).

## What to watch in wandb

- `rollout/sampled_groups` vs `rollout/train_groups`: how many extra groups Dynamic Sampling draws per step.
- `time/rollout_s`: the time cost of resampling.
- `train/clip_high_fraction`, `train/clip_low_fraction`: whether Clip-Higher is doing anything.
- `rollout/avg_gen_len`, `rollout/truncated_frac`: effect of the token-level loss and the overlong penalty on length.
- `eval/*/accuracy`: whether it ends up better than GRPO. With a small model and short training it may not — that in itself is a result worth recording.

## Differences from the paper and the original repo

- The paper trains Qwen2.5-32B on DAPO-Math-17K for thousands of steps; here it is 0.6B, GSM8K and a few dozen steps — only the mechanisms are verified.
- The paper's Dynamic Sampling keeps sampling until the batch is full; here, like the original agentic-rl-lab, there is a cap (`max_candidate_multiplier`, 2× by default) so a single step cannot take forever.
