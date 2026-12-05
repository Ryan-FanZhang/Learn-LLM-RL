# Chapter 5 · General OPD: A Minimal On-Policy Distillation Loop

[中文](readme.md) | **English**

> Goal: the student samples its own answers, a larger teacher scores every token of them with its logprob, and the reverse KL becomes a per-token advantage. Once it runs, compare "the sparse reward of RL" with "the dense signal of distillation".

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/05-general-opd/colab.ipynb)

## Papers and references

- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649) (GKD — distilling on the student's own samples)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543) (reverse KL for LLM distillation)
- Thinking Machines Lab blog post [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (writes OPD as an advantage inside an RL training loop — exactly how this chapter implements it)

## Why on-policy distillation

| | SFT / offline distillation | RL (GRPO etc.) | On-policy distillation |
| --- | --- | --- | --- |
| Where training samples come from | Answers written by the teacher | Sampled by the student | Sampled by the student |
| Signal | Imitate token by token | One reward per answer | **Per-token** teacher scores |
| Problem | Train / inference mismatch: the student never sees the states it reaches after its own mistakes | Sparse signal: a few hundred tokens get a single bit | A teacher forward pass every step |

OPD gets both benefits: "learning on your own distribution" (on-policy) and "dense supervision".

## Core equations

The student samples an answer $o\sim\pi_\theta$ for prompt $q$, and the teacher computes each token's logprob on **exactly the same context**:

$$\text{rkl}_t=\log\pi_\theta(o_t\mid q,o_{<t})-\log\pi_T(o_t\mid q,o_{<t})$$

$$A_t=-\beta\cdot \text{rkl}_t$$

Then update with the importance-sampling loss $J=\sum_t\rho_t A_t$ (`token` reduction).

Intuition: tokens the student likes more than the teacher ($\text{rkl}_t>0$) are pushed down; tokens the teacher prefers are pushed up. The expectation of $A_t$ is a single-sample estimate of the reverse KL $\mathrm{KL}(\pi_\theta\Vert\pi_T)$, so the whole procedure minimizes reverse KL. Reverse KL is **mode-seeking**: a small student need not cover every mode of the teacher, only agree with it on the paths it actually takes.

Requirement: **student and teacher must share the tokenizer** (both are Qwen3 models here).

## Code map

| Step | Where |
| --- | --- |
| Student sampling + student / teacher logprobs | `arl/rollout.py::distill_rollout` |
| $A_t=-\beta\,\text{rkl}_t$ | `arl/losses.py::reverse_kl_advantages` |
| Teacher loading (frozen, LoRA can be merged) | `arl/modeling.py::load_frozen` |
| Preset | `arl/config.py::PRESETS["opd"]` |

## Run

```bash
# T4: student Qwen3-0.6B, teacher Qwen3-1.7B; on L4/A100 you can use Qwen3-4B
python chapters/05-general-opd/train.py --model-name Qwen/Qwen3-0.6B --teacher-name Qwen/Qwen3-1.7B \
    --steps 30 --wandb-group distill --run-name general-opd
```

Prompts are the questions of [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) (OPD needs no answers; they are only used for `rollout/accuracy`), and evaluation uses 100 MATH-500 problems.

## What to watch in wandb

- `distill/reverse_kl_mean`: the core metric, should keep going down.
- `distill/student_logprob_mean` vs `distill/teacher_logprob_mean`: they move closer.
- `eval/math500/accuracy`: whether the student gets stronger. Evaluate the teacher once first as an upper-bound reference (there is a cell for it in the notebook).
- `rollout/avg_gen_len`: whether the student's length moves toward the teacher's style.

## Exercises

1. Use the same `Qwen/Qwen3-0.6B` as the teacher: `reverse_kl` should start at 0 and almost nothing is learned — make sure you understand where the signal comes from.
2. `--kl-coef 0.5` vs `2.0`.
3. Compare with chapter 2's GRPO on the same data: time per step, sample efficiency.

## Differences from the original repo

- **Same**: importance-sampling loss, LoRA rank 32, lr 4e-5, `kl_coef=1.0`, DeepMath questions as prompts.
- **Different**: the original agentic-rl-lab uses a Qwen3.5-4B student and a 27B teacher; here it is 0.6B ← 1.7B/4B. The gap between teacher and student is small, so the gains will be small too.
- The original repo's OPD is also a "sampled-token only" reverse-KL estimate; the GKD / MiniLLM papers also describe full-vocabulary divergences — see the comparison in chapter 7.
