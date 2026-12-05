# Chapter 6 · Medical OPD: Gaining Domain Skill While Keeping General Ability

[中文](readme.md) | **English**

> Goal: first SFT a medical teacher, then use OPD to distill medical skill into a fresh student; then "pull back" general ability in two ways: staged anchoring (SAR) and interleaved dual teachers (IDT).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/06-medical-opd/colab.ipynb)

## Papers and data

- Method: OPD from chapter 5 ([GKD](https://arxiv.org/abs/2306.13649), [MiniLLM](https://arxiv.org/abs/2306.08543))
- SFT data: `FreedomIntelligence/medical-o1-reasoning-SFT` (Chinese subset), released with [HuatuoGPT-o1, Towards Medical Complex Reasoning with LLMs](https://arxiv.org/abs/2412.18925)
- Evaluation: [C-Eval](https://arxiv.org/abs/2305.08322) medical subsets (basic medicine, clinical medicine, physician) and non-medical subsets (high-school physics, modern Chinese history, law, computer networks, high-school Chinese)

> SAR-OPD / IDT-OPD are names the original agentic-rl-lab author gave to two experimental setups; they are not standard algorithms from existing papers.

## The problem: catastrophic forgetting in domain fine-tuning

SFT directly on medical data improves medical questions but often hurts general ones. This chapter tracks both at once with two evaluation sets:

- `eval/ceval_med/accuracy`: medical ability
- `eval/ceval_general/accuracy`: general ability

## Three stages

```text
Stage 1  SFT             Qwen3-1.7B + LoRA  ──SFT on medical-o1──►  medical teacher
Stage 2  Medical OPD     fresh Qwen3-0.6B   ◄──per-token distill── medical teacher (medical prompts)
Stage 3a SAR             Stage-2 student    ◄──per-token distill── self_base (general prompts)
Stage 3b IDT (replaces 2+3) fresh student   ◄── odd steps:  medical teacher × medical prompts
                                            ◄── even steps: self_base × general prompts
```

`self_base` is a small trick in this repo: **turning off the student's LoRA gives you its original base model**. Using it as a teacher costs no extra memory, and it represents exactly "the original general ability".

- **SAR (Staged Anchor-Restoration)**: first learn medicine at full strength, then use the base model as an anchor to pull general ability back.
- **IDT (Interleaved Dual-Teacher)**: the two teachers alternate 1:1 by step (medical → general → medical → …), sharing the same LoRA and the same optimizer state, balancing both abilities within one training run. Watch the two curves `distill/reverse_kl_teacher0` (medical) and `distill/reverse_kl_teacher1` (base).

## Loss and learning rates (same as the original repo)

Unlike chapter 5, the OPD in this chapter uses a **PPO loss**, not importance sampling: the advantage is still the per-token $-\beta\,(\log\pi_S-\log\pi_T)$, just wrapped in PPO's clip so that several updates on the same batch cannot go too far. The student's LoRA rank is 16. These settings live in `arl/config.py::PRESETS["medical_opd"]`, which `train_opd.py` uses by default.

Each stage has its own learning rate (`arl.MEDICAL_LR`):

| Stage | Learning rate | Why |
| --- | --- | --- |
| Stage 1 SFT (1.7B teacher) | 1e-4 | Plain LoRA SFT |
| Stage 2 Medical OPD | 4e-5 | Start from the base, learn medicine at full strength |
| Stage 3a SAR | **5e-6** | Only recovery and fine adjustment; a larger rate would wash out the newly learned medical skill |
| Stage 3b IDT | 1e-5 | Two tasks alternate; in between the two |

> Note: since SAR and IDT use different learning rates to begin with, the difference between their results **cannot be attributed entirely** to "staged" versus "interleaved". The original author points this out explicitly as well.

## Run

```bash
# Stage 1: medical SFT teacher (2000 samples, 1 epoch by default; rank 32, lr 1e-4)
python chapters/06-medical-opd/sft.py --model-name Qwen/Qwen3-1.7B --train-limit 2000 --micro-batch-size 2 \
    --eval-data ceval_med,ceval_general --wandb-group medical-opd --run-name med-sft-teacher

# Stage 2: Medical OPD (the preset already sets PPO, rank 16, lr 4e-5, medical data, both eval sets)
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --teacher-name Qwen/Qwen3-1.7B --teacher-adapter outputs/med-sft-teacher \
    --steps 30 --wandb-group medical-opd --run-name med-opd

# Stage 3a: SAR — continue from Stage 2, teacher becomes self_base, prompts become general questions, lr drops to 5e-6
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --init-adapter outputs/med-opd --teacher-name self_base --train-data ceval_general_prompts \
    --lr 5e-6 --steps 20 --wandb-group medical-opd --run-name med-sar

# Stage 3b: IDT — from scratch, the two teachers alternate, lr 1e-5
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --teacher-name Qwen/Qwen3-1.7B --teacher-adapter outputs/med-sft-teacher \
    --alt-teacher-name self_base --alt-train-data ceval_general_prompts \
    --lr 1e-5 --steps 40 --wandb-group medical-opd --run-name med-idt
```

> About `self_base`: in Stage 3a the student continues from the Stage-2 LoRA, so turning the LoRA off gives the **original 0.6B base model** — exactly the anchor we want.

## What to watch in wandb

Put the runs of group `medical-opd` together and make a scatter plot (wandb's Scatter Plot panel) with `eval/ceval_med/accuracy` on the x-axis and `eval/ceval_general/accuracy` on the y-axis. The end point of each run is its position on the "medical vs. general" plane:

- Base model (step 0 of every run)
- SFT teacher (note it is 1.7B; for reference only)
- Stage 2: medical ↑, general possibly ↓
- SAR: general recovers, medical drops as little as possible
- IDT: balances both within one run

## Differences from the original repo

- **Same**: OPD uses a PPO loss, student LoRA rank 16, SFT rank 32; per-stage learning rates (1e-4 / 4e-5 / 5e-6 / 1e-5); SAR uses the original base as the anchor and C-Eval non-medical questions as prompts without reading the answers; IDT alternates 1:1.
- Original repo: Qwen3.5-4B, full SFT for 3 epochs, 300 OPD steps, MedQA-zh + C-Eval evaluation; here a 1.7B teacher, a 0.6B student and a few dozen steps.
- The original repo evaluates on MedQA-zh (which requires handling zipped data); here the C-Eval medical subsets are used instead because they are simpler to load.
- The original SAR / IDT anchor teacher is the 4B base; here it is `self_base` (the 0.6B base).
- Multiple-choice answers are graded via `\boxed{letter}`; 0.6B does not follow the format perfectly, which shows up in `eval/*/format_rate`.
