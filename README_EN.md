# Learn-LLM-RL

[中文](README.md) | **English**

> Reproduce the core algorithms of LLM reinforcement learning and on-policy distillation chapter by chapter — from the paper's equations to runnable code — on a single Colab GPU: GRPO → DAPO / GSPO → OPD → Medical OPD → OPSD. Every metric is logged to Weights & Biases.

The chapter layout follows [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab). The difference: the original repo hands training and sampling to the PyTRIO remote training service, while this repo **needs no paid training API**. Sampling, forward and backward passes all run locally on one GPU with `transformers + peft (LoRA)`, so every chapter runs on a free Colab T4.

The trade-off is a much smaller model (Qwen3-0.6B on a T4), so absolute scores are not comparable with the papers. The repo is meant for **understanding the equations, changing the code yourself, and comparing algorithms under identical settings**.

## Chapters

| # | Topic | Core paper | What you will do | Colab |
| --- | --- | --- | --- | --- |
| 0 | [Setup & basic concepts](chapters/00-getting-started/readme_en.md) | — | Set up the GPU and wandb, evaluate the base model once | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/00-getting-started/colab.ipynb) |
| 1 | [Loss functions](chapters/01-loss-functions/readme_en.md) | [PPO](https://arxiv.org/abs/1707.06347) · [CISPO](https://arxiv.org/abs/2506.13585) | Plot the gradients of IS / PPO / CISPO / Clip-Higher / GSPO (CPU only) | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/01-loss-functions/colab.ipynb) |
| 2 | [GRPO](chapters/02-grpo/readme_en.md) | [DeepSeekMath](https://arxiv.org/abs/2402.03300) | Run your first RL job on GSM8K and compare three losses | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/02-grpo/colab.ipynb) |
| 3 | [DAPO](chapters/03-dapo/readme_en.md) | [DAPO](https://arxiv.org/abs/2503.14476) | Matched comparison and ablation of the four changes; measure the time cost of dynamic sampling | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/03-dapo/colab.ipynb) |
| 4 | [GSPO](chapters/04-gspo/readme_en.md) | [GSPO](https://arxiv.org/abs/2507.18071) | Sequence-level ratio and clipping, compared with GRPO / DAPO under the same settings | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/04-gspo/colab.ipynb) |
| 5 | [General OPD](chapters/05-general-opd/readme_en.md) | [GKD](https://arxiv.org/abs/2306.13649) · [MiniLLM](https://arxiv.org/abs/2306.08543) | 0.6B student ← 1.7B/4B teacher, per-token reverse-KL distillation | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/05-general-opd/colab.ipynb) |
| 6 | [Medical OPD](chapters/06-medical-opd/readme_en.md) | [HuatuoGPT-o1](https://arxiv.org/abs/2412.18925) (data) · [C-Eval](https://arxiv.org/abs/2305.08322) (eval) | Medical SFT teacher → OPD → recover general ability with SAR / IDT | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/06-medical-opd/colab.ipynb) |
| 7 | [OPSD](chapters/07-opsd/readme_en.md) | [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734) | The step-0 model that has seen the reference solution acts as teacher | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/07-opsd/colab.ipynb) |

The Colab notebooks are bilingual (Chinese / English).

## Learning path

```text
0 Setup ─► 1 Loss ─► 2 GRPO ─┬─► Policy updates: 3 DAPO ─► 4 GSPO
                              └─► Distillation:  5 General OPD ─► 6 Medical OPD ─► 7 OPSD
```

New to LLM RL: go through 0 → 1 → 2, then pick a track. Already familiar with PPO / GRPO: skim the setup in chapter 0 and start from chapter 3 or chapter 5.

## Repository layout

```text
arl/                     Training library shared by all chapters (every file is short — worth reading in full)
├── config.py            Config and per-algorithm PRESETS — all differences between algorithms live here
├── losses.py            ★ The few lines of math from each paper: advantage, objective, reduction
├── rollout.py           RL rollout (with dynamic sampling) and distillation rollout
├── trainer.py           Training loop, minibatch updates, evaluation, wandb, SFT
├── modeling.py          Model / LoRA loading, generate, per-token logprobs
├── data.py              Datasets and prompts
├── reward.py            \boxed{} grading, soft overlong penalty
└── cli.py               Turns every Config field into a command-line flag
chapters/NN-*/           Per chapter: readme.md / readme_en.md (paper + equations + code map + experiments), train.py, colab.ipynb
tests/                   Unit tests for losses / rewards / notebooks; end-to-end smoke tests with ARL_SLOW=1
scripts/build_notebooks.py  Generates each chapter's colab.ipynb and writes the repo URL into links
```

Code comments and docstrings are bilingual (Chinese / English).

## Quick start

**Colab**: click any chapter's badge above, select a GPU runtime, add `WANDB_API_KEY` under Secrets, and run top to bottom.

**Local GPU**:

```bash
git clone https://github.com/Ryan-FanZhang/Learn-LLM-RL.git && cd Learn-LLM-RL
pip install -e ".[dev]"
wandb login
python chapters/02-grpo/train.py --loss ppo --steps 30
```

All training scripts share the same flags; see `--help`. By default the model and batch size are chosen from available GPU memory (disable with `--no-auto-gpu`):

| GPU memory | Policy | Precision | OPD teacher |
| --- | --- | --- | --- |
| T4 16GB | Qwen3-0.6B | fp32 | Qwen3-1.7B |
| L4 24GB | Qwen3-0.6B | bf16 | Qwen3-4B |
| A100 | Qwen3-1.7B | bf16 | Qwen3-4B |

## wandb conventions

- Default project is `agentic-rl-colab`. Put runs you want to compare in the same `--wandb-group` and overlay them by group in wandb.
- The x-axis is always `step` (step 0 is the evaluation before training).
- Metric prefixes: `rollout/*` sampling and reward, `train/*` loss / ratio / clip / grad norm, `distill/*` reverse KL, `eval/<dataset>/*` evaluation, `time/*` and `sys/*` timing and memory, `samples` is a table of example completions.

## Tests

```bash
pytest                         # fast unit tests (losses, rewards, CLI, notebook cells); no GPU needed
ARL_SLOW=1 pytest -s           # end-to-end: downloads Qwen3-0.6B, runs 2 steps of every algorithm on CPU
```

## Acknowledgements

- Chapter structure and learning path follow [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab); default hyperparameters (clip ranges, DAPO / GSPO presets, Medical OPD and OPSD settings, the OPSD teacher instruction) are aligned with it.
- The authors of the papers and datasets cited in each chapter.
