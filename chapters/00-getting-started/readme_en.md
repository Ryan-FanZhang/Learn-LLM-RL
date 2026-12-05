# Chapter 0 · Setup & Basic Concepts

[中文](readme.md) | **English**

> Goal: set up the environment on Colab, log in to wandb, and run one evaluation with the base model to confirm the whole pipeline works. Along the way, define the few terms that every later chapter uses.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/00-getting-started/colab.ipynb)

## 1. Who does what

| Component | Runs on | Responsible for |
| --- | --- | --- |
| `transformers` + `peft` | Colab GPU | Loading the model, attaching LoRA, sampling with `generate`, forward / backward |
| `arl/` (this repo) | Colab GPU | Data, reward, advantage, loss, training loop |
| Weights & Biases | Cloud | Curves, hyperparameters, sample tables, overlaying runs |

Compared with "training API" setups (remote services such as Tinker / PyTRIO): those put `forward_backward / sample / optim_step` in the cloud, while here everything runs on your own GPU. The cost is that only small models fit (0.6B on a T4); the benefit is no paid API and every line of code is visible.

## 2. Preparing Colab

1. **Runtime → Change runtime type → GPU**. A free T4 runs the smoke-test configuration of every chapter; L4 / A100 are faster and allow larger models.
2. In **🔑 Secrets** on the left sidebar, add:
   - `WANDB_API_KEY` (required, copy it from [wandb.ai/authorize](https://wandb.ai/authorize))
   - `WANDB_ENTITY` (optional, team name)
   - `HF_TOKEN` (optional, makes downloads more reliable)
3. Mounting Google Drive is recommended: LoRA adapters are saved there and survive disconnects.

The first two cells of every chapter notebook are the same setup: clone this repo → `pip install -e .` → log in to wandb → `gpu_defaults()` picks a scale from GPU memory.

| GPU memory | Default policy | Precision | Sequences per `generate` call |
| --- | --- | --- | --- |
| T4 16GB | Qwen3-0.6B | fp32 | 16 |
| L4 24GB | Qwen3-0.6B | bf16 | 32 |
| A100 40/80GB | Qwen3-1.7B | bf16 | 64 |

> Why fp32 on a T4: the T4 has no bf16 hardware, and training Qwen in fp16 overflows into NaNs easily. The fp32 weights of 0.6B are only 2.4GB, so they fit.

With a local GPU it works the same way:

```bash
git clone https://github.com/Ryan-FanZhang/Learn-LLM-RL.git && cd Learn-LLM-RL
pip install -e ".[dev]"
wandb login
python chapters/02-grpo/train.py --steps 30 --loss ppo
```

## 3. The minimal vocabulary for reading the code

**Policy / rollout / on-policy.** The policy is the model being trained (base + LoRA). Sampling one answer from a prompt is a rollout. On-policy means the training data is sampled by the current policy itself, so every step is "sample first, then update".

**Reward and verifiable rewards.** For math problems we extract the answer from `\boxed{}` and compare it with the reference (`arl/reward.py`): 1 if correct, 0 otherwise (or ±1). A reward that needs no reward model and can be checked directly is called a verifiable reward.

**Group and advantage.** GRPO samples G answers for the same question and uses the group mean as the baseline: answers better than average are reinforced, worse ones are pushed down. When the whole group is all correct or all wrong, every advantage is 0 and the group is wasted — that is `rollout/frac_degenerate` in the logs.

**Logprob and ratio.** The log probability of each token. The ratio of a token's probability under the current policy to its probability under the sampling policy is the importance ratio. Almost every RL loss is built around `ratio × advantage` (chapter 1).

**LoRA.** Freeze the base model and train only a low-rank adapter (rank 32 by default). What you save after training is this adapter directory.

**OPD (on-policy distillation).** The student also samples its own answers, but the signal is not a reward. Instead, a teacher scores each token of that answer with its logprob: tokens the student likes more than the teacher are pushed down, and vice versa (chapters 5–7).

## 4. What this chapter's notebook does

1. Checks the GPU, precision and memory.
2. Evaluates the base Qwen3-0.6B greedily on 50 GSM8K test questions and logs `eval/gsm8k/accuracy` to wandb (project `agentic-rl-colab`, run `getting-started-base-eval`).
3. Prints one full prompt and the model's output, so you can see what the chat template, the few-shot example and `\boxed{}` look like.

Once you can see this run in wandb, move on to chapter 1.
