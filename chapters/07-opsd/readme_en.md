# Chapter 7 · OPSD: Self-Distillation Without an External Teacher

[中文](readme.md) | **English**

> Goal: let "yourself, having seen the reference solution" act as the teacher for "yourself, not having seen it". No larger model and no extra memory needed.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/07-opsd/colab.ipynb)

## Paper

[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734); training data is the authors' `siyanzhao/Openthoughts_math_30k_opsd` (problems + reference solutions).

## Core idea

Chapter 5's OPD needs a stronger teacher. OPSD takes another angle: **the same model, once it sees the reference solution in its prompt, judges "the correct reasoning path" much more accurately**. So:

| Role | Model | Prompt it sees |
| --- | --- | --- |
| Student | $\pi_\theta$ (being trained) | The problem |
| Teacher | $\pi_{\theta_0}$ (step 0, fixed) | Problem + reference solution + an instruction to "re-derive it in your own words" |

The teacher is "yourself with privileged information", so its logprob is a per-token grading signal:

$$A_t=-\beta\big(\log\pi_\theta(o_t\mid q,o_{<t})-\log\pi_{\theta_0}(o_t\mid q,\text{solution},o_{<t})\big)$$

Note that teacher and student have **different contexts** (the teacher additionally has the solution), but they score the same sequence of completion tokens.

The teacher is frozen at step 0 (instead of moving along with the student) to stop "grading yourself" from drifting further and further.

## The paper's objective vs. this chapter's implementation

The paper describes two approaches; **this chapter (like the original agentic-rl-lab) implements the second, simplified one**:

| | Full-vocabulary distillation (paper's main experiments) | Sampled-token distillation (this chapter) |
| --- | --- | --- |
| Compared at each position | Teacher vs. student distribution over the **whole vocabulary** | Only the logprob of **the token the student actually sampled** |
| Divergence | Generalized JSD with $\beta=0.5$ (per the original repo's summary, the official code later added point-wise KL clipping to stop a few style tokens from dominating training) | Single-sample reverse-KL estimate: $\log\pi_S(o_t)-\log\pi_T(o_t)$ |
| How it is used | Back-propagated directly as the loss | Negated and used as a per-token advantage inside the importance-sampling loss |
| Cost | Two full sets of logits at every position | Just two scalars, exactly like an RL training loop |

The second approach plugs seamlessly into an RL training framework (the remote API used by the original repo returns only the sampled token's logprob, so it is the only option there); the cost is that each position uses the information of a single token, so the signal has higher variance. Therefore **this chapter's results should not be treated as a reproduction of the paper's method**; what it reproduces is the core mechanism of "privileged teacher + on-policy per-token signal".

## A convenient implementation detail

With LoRA training, the LoRA B matrix is initialized to 0, so **the step-0 policy = the base model with LoRA turned off**. No separate copy of the teacher is needed:

```python
with model.disable_adapter():          # arl/rollout.py::distill_rollout
    teacher_lp = batched_logprobs(model, teacher_pairs, ...)
```

## Code map

| Step | Where |
| --- | --- |
| The teacher's privileged prompt | `arl/data.py::user_message(privileged=True)`, `OPSD_TEACHER_TRANSITION` |
| self_base teacher | `arl/rollout.py::distill_rollout` (the `teacher=None` branch) |
| Preset (same as the original repo: group_size=1, T=1.1, top_p 0.95, top_k 20, LoRA rank 64, lr 5e-6) | `arl/config.py::PRESETS["opsd"]` |

## Run

```bash
python chapters/07-opsd/train.py --steps 30 --wandb-group distill --run-name opsd
```

Put it in the same `distill` group as chapter 5 to compare "a larger external teacher" with "your privileged self".

## What to watch in wandb

- `distill/reverse_kl_mean`: non-zero from the start (the teacher has seen the solution), decreasing during training.
- `eval/math500/accuracy`: in the original agentic-rl-lab 4B experiment, after 100 steps AIME25 Average@12 rose only slightly while Pass@12 improved more clearly; here it is single greedy accuracy, which may barely move — that too is a result to record honestly.
- `samples`: compare the student's reasoning with the reference solution to confirm the student is not just "memorizing" it.

## Exercises

1. Remove the privilege: `--no-privileged-teacher`. The teacher is then identical to the step-0 student, `reverse_kl` starts at 0 — is there any learning signal left?
2. Turn on thinking for both student and teacher: `--enable-thinking` (answers get much longer; remember to raise `--max-new-tokens`).
3. (Advanced) Get closer to the paper: this repo has both the teacher's and the student's full logits locally (the original repo's remote API cannot provide them), so you can implement the full-vocabulary JSD version in `arl/losses.py` and compare it with the sampled-token version.

## Differences from the paper and the original repo

- **Objective**: the paper's main experiments use full-vocabulary JSD; here, like the original repo, the sampled-token reverse KL is used (see above).
- **Hyperparameters**: sampling parameters, LoRA rank 64 and lr 5e-6 match the original repo; the original uses batch 32, here the default is 16 (T4 memory) — `--prompts-per-step 32` restores it.
- **Scale and evaluation**: the original uses Qwen3.5-4B, 100 steps, AIME25 Pass@12; here 0.6B / 1.7B, a few dozen steps, MATH-500 greedy.
- Only samples whose reference solution is shorter than 6000 characters are kept, to avoid overly long teacher prompts.
- With lr 5e-6, a few dozen steps may change little; if you just want to see the curves move, temporarily use `--lr 2e-5`, but note it in wandb.
