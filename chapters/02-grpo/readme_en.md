# Chapter 2 · GRPO: Your First RL Run on GSM8K, Comparing Three Losses

[中文](readme.md) | **English**

> Goal: train Qwen3-0.6B on GSM8K with group-relative advantages, compare `importance_sampling / ppo / cispo`, and learn to read RL curves in wandb.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/02-grpo/colab.ipynb)

## Papers

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (introduces GRPO)
- Further reading: [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (Dr. GRPO, discusses the length and standard-deviation biases in GRPO)

## What problem GRPO solves

PPO needs a value model (critic) about as large as the policy to estimate the baseline — doubling memory and requiring separate training. GRPO's observation: sample $G$ answers for the same question, and **their average reward is already a decent baseline**. So the critic is dropped altogether.

## Core equations

For a question $q$, sample $G$ answers $o_1,\dots,o_G$ with rewards $r_1,\dots,r_G$.

$$A_i = r_i - \operatorname{mean}(r_1,\dots,r_G)\qquad\text{(default in this repo, see below)}$$

$$A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)+\epsilon}\qquad\text{(paper's original form, `adv_norm=std`)}$$

All tokens in an answer share the same $A_i$. Then apply any token-level objective from chapter 1 and aggregate a batch of tokens into a single loss (the reduction).

> **On reduction — three sources do it differently, so here it is spelled out:**
>
> | Source | Aggregation |
> | --- | --- |
> | GRPO formula in the DeepSeekMath paper | Average over tokens within each answer, then over answers (`sample`) |
> | Original agentic-rl-lab chapter 2 (GRPO demo) | PyTRIO built-in loss, **plain sum over all tokens** (`.sum()`), no averaging |
> | Original agentic-rl-lab chapter 3 (GRPO baseline inside DAPO) | `sample` |
>
> GRPO in this repo uses `sample` by default, matching the paper and the chapter-3 baseline, which makes a matched comparison with DAPO easy. With a sum, the gradient grows linearly with the number of tokens, so the effective learning rate changes with answer length. To reproduce the original chapter 2 exactly, change `arl/losses.py::reduce` to not divide by the counts and lower the learning rate accordingly.

The paper also has a KL penalty $-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{ref})$; much later work (including DAPO) found that removing it works better for verifiable-reward tasks, so this repo leaves it out too.

> **Why subtract only the mean by default?** Dividing by the standard deviation turns the single wrong answer in an "almost all correct" group into a very large negative advantage; Dr. GRPO calls this a difficulty bias. Without it, the scale of the advantage directly reflects the reward gap. Try both and compare `train/grad_norm`.

## Code map

| Step | Where |
| --- | --- |
| Loading GSM8K, few-shot prompt | `arl/data.py::load_rows("gsm8k")`, `GSM8K_FEWSHOT` |
| Extract `\boxed{}` answer → 0/1 reward | `arl/reward.py::is_correct` |
| Group advantage, drop degenerate groups | `arl/losses.py::group_advantages`, `arl/rollout.py::rl_rollout` |
| The three losses | `arl/losses.py::{importance_sampling,ppo,cispo}_objective` |
| Split one rollout batch into several updates | `arl/trainer.py::update_policy` |

One full step:

```text
take 8 questions ──► sample 8 answers each (generate, T=1.0) ──► reward (correct=1, wrong=0)
     ──► group A = r - mean(r); drop groups where all rewards are equal
     ──► compute old logprobs under no_grad
     ──► split into num_minibatches: forward new logprobs → objective → backward → AdamW step
     ──► wandb.log
```

## Run

```bash
python chapters/02-grpo/train.py --loss ppo --steps 30
python chapters/02-grpo/train.py --loss cispo --steps 30 --wandb-group grpo-loss-compare
python chapters/02-grpo/train.py --help      # all flags
```

Default T4 configuration: 8 questions × 8 samples, `max_new_tokens=384`, LoRA rank 32, lr 3e-5. Check the time per step in wandb's `time/step_s`; most of it is spent in `generate`.

## What to watch in wandb

| Metric | Meaning | Expected |
| --- | --- | --- |
| `eval/gsm8k/accuracy` | Step 0 is the base-model score, then greedy evaluation every 10 steps | Goes up |
| `rollout/reward_mean` | Mean reward of this step's samples | Goes up; large noise is normal |
| `rollout/frac_degenerate` | Fraction of all-correct or all-wrong groups | Too high means the questions are too easy or too hard; signal is wasted |
| `rollout/avg_gen_len` / `truncated_frac` | Answer length, fraction cut off by `max_new_tokens` | Raise `max_new_tokens` if much is truncated |
| `train/clip_fraction` | Fraction of clipped tokens | Always 0 when `num_minibatches=1` |
| `train/ratio_mean` | Mean importance ratio | Close to 1 |
| `samples` | One sample every 10 steps | Eyeball format and reasoning |

## Suggested experiments

1. **Compare the three losses**: same `--wandb-group`, change only `--loss`, overlay `eval/gsm8k/accuracy` and `train/clip_fraction`.
2. **Show that losses don't differ on-policy**: run another set with `--num-minibatches 1`; the three curves nearly coincide and the clip fraction is 0.
3. **Advantage normalization**: `--adv-norm std` vs the default `mean`.
4. **Group size**: `--group-size 4` vs `16` (adjust `--prompts-per-step` to keep the total number of samples fixed) and watch `frac_degenerate`.

## Differences from the paper and the original repo

- The original agentic-rl-lab uses Qwen3.5-4B with PyTRIO remote training; here it is Qwen3-0.6B with LoRA on a local GPU, so scores are not directly comparable.
- The original repo does a single update per step; here a batch is split into 2 minibatches by default so the clip actually matters. `--num-minibatches 1` restores the original behaviour.
- No KL penalty and no reference model (same as the original repo).
- Reduction: the original chapter 2 sums over tokens; here we use the `sample` average (see "On reduction" above).
