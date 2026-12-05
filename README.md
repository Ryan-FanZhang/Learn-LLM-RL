# Learn-LLM-RL

**中文** | [English](README_EN.md)

> 在一张 Colab GPU 上，从论文公式到可运行代码，逐章复现 LLM 强化学习与在线蒸馏的核心算法：GRPO → DAPO / GSPO → OPD → Medical OPD → OPSD。所有指标记录到 Weights & Biases。

本仓库的章节安排参考了 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab)。区别在于：原仓库把训练与采样交给 PyTRIO 远程训练服务；本仓库**不依赖任何付费训练 API**，用 `transformers + peft(LoRA)` 在本地单卡上完成采样、前向和反向，免费 Colab T4 就能把每一章跑通。

代价是模型更小（T4 上用 Qwen3-0.6B），绝对分数无法和论文比较；适合用来**看懂公式、亲手改代码、在相同设置下比较算法**。

## 章节

| 章 | 主题 | 核心论文 | 你会做什么 | Colab |
| --- | --- | --- | --- | --- |
| 0 | [环境配置与基础概念](chapters/00-getting-started/readme.md) | — | 配好 GPU 与 wandb，评测一次基座模型 | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/00-getting-started/colab.ipynb) |
| 1 | [Loss Function](chapters/01-loss-functions/readme.md) | [PPO](https://arxiv.org/abs/1707.06347) · [CISPO](https://arxiv.org/abs/2506.13585) | 画出 IS / PPO / CISPO / Clip-Higher / GSPO 的梯度形状（CPU 即可） | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/01-loss-functions/colab.ipynb) |
| 2 | [GRPO](chapters/02-grpo/readme.md) | [DeepSeekMath](https://arxiv.org/abs/2402.03300) | GSM8K 上跑通第一次 RL，比较三种 loss | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/02-grpo/colab.ipynb) |
| 3 | [DAPO](chapters/03-dapo/readme.md) | [DAPO](https://arxiv.org/abs/2503.14476) | 四项改动的 matched 对照与消融，观察动态采样的时间成本 | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/03-dapo/colab.ipynb) |
| 4 | [GSPO](chapters/04-gspo/readme.md) | [GSPO](https://arxiv.org/abs/2507.18071) | 序列级 ratio 与 clip，和 GRPO / DAPO 同设置对比 | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/04-gspo/colab.ipynb) |
| 5 | [General OPD](chapters/05-general-opd/readme.md) | [GKD](https://arxiv.org/abs/2306.13649) · [MiniLLM](https://arxiv.org/abs/2306.08543) | 0.6B student ← 1.7B/4B teacher，reverse KL 逐 token 蒸馏 | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/05-general-opd/colab.ipynb) |
| 6 | [Medical OPD](chapters/06-medical-opd/readme.md) | [HuatuoGPT-o1](https://arxiv.org/abs/2412.18925)（数据） · [C-Eval](https://arxiv.org/abs/2305.08322)（评测） | 医疗 SFT teacher → OPD → SAR / IDT 找回通用能力 | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/06-medical-opd/colab.ipynb) |
| 7 | [OPSD](chapters/07-opsd/readme.md) | [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734) | 看过参考解的 step-0 自己当 teacher | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/07-opsd/colab.ipynb) |

Colab notebook 是中英双语的。

## 学习路线

```text
0 环境 ─► 1 Loss ─► 2 GRPO ─┬─► 策略更新：3 DAPO ─► 4 GSPO
                             └─► 蒸馏：5 General OPD ─► 6 Medical OPD ─► 7 OPSD
```

第一次接触 LLM RL：按 0 → 1 → 2 走完，再按兴趣选一条线。已经熟悉 PPO / GRPO：快速过一遍第 0 章的环境配置，直接从第 3 章或第 5 章开始。

## 仓库结构

```text
arl/                     所有章节共用的训练库（每个文件都不长，建议通读）
├── config.py            Config 与各算法 PRESETS —— 算法之间的差别都在这里
├── losses.py            ★ 每篇论文的那几行公式：advantage、objective、reduction
├── rollout.py           RL rollout（含 dynamic sampling）与蒸馏 rollout
├── trainer.py           训练循环、minibatch 更新、评测、wandb、SFT
├── modeling.py          加载模型 / LoRA、generate、逐 token logprob
├── data.py              数据集与 prompt
├── reward.py            \boxed{} 判分、soft overlong 惩罚
└── cli.py               把 Config 每个字段自动变成命令行参数
chapters/NN-*/           每章：readme.md / readme_en.md（论文 + 公式 + 代码对照 + 实验建议）、train.py、colab.ipynb
tests/                   loss / reward / notebook 单元测试；ARL_SLOW=1 时跑端到端冒烟测试
scripts/build_notebooks.py  生成各章 colab.ipynb，并把仓库地址写进链接
```

代码注释与 docstring 均为中英双语。

## 快速开始

**Colab**：点上表任意一章的 badge，运行时选 GPU，在 Secrets 里加 `WANDB_API_KEY`，从上往下运行。

**本地 GPU**：

```bash
git clone https://github.com/Ryan-FanZhang/Learn-LLM-RL.git && cd Learn-LLM-RL
pip install -e ".[dev]"
wandb login
python chapters/02-grpo/train.py --loss ppo --steps 30
```

所有训练脚本共享同一套参数，`--help` 查看。默认按显存自动选模型与 batch（`--no-auto-gpu` 关闭）：

| 显存 | policy | 精度 | OPD teacher |
| --- | --- | --- | --- |
| T4 16GB | Qwen3-0.6B | fp32 | Qwen3-1.7B |
| L4 24GB | Qwen3-0.6B | bf16 | Qwen3-4B |
| A100 | Qwen3-1.7B | bf16 | Qwen3-4B |

## wandb 约定

- project 默认 `agentic-rl-colab`；同一组对比实验用同一个 `--wandb-group`，在 wandb 里按 group 叠图。
- 横轴统一为 `step`（step 0 是训练前的评测）。
- 指标前缀：`rollout/*` 采样与 reward，`train/*` loss / ratio / clip / grad norm，`distill/*` reverse KL，`eval/<数据集>/*` 评测，`time/*` 与 `sys/*` 耗时与显存，`samples` 是样本表格。

## 测试

```bash
pytest                         # 快速单元测试（loss、reward、CLI、notebook 代码格），不需要 GPU
ARL_SLOW=1 pytest -s           # 端到端：下载 Qwen3-0.6B，CPU 上每个算法跑 2 步
```

## 致谢

- 章节组织与学习路线参考 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab)；各算法的超参数默认值（clip 区间、DAPO / GSPO preset、Medical OPD 与 OPSD 的设置、OPSD 的 teacher 指令）与之对齐。
- 各章引用的论文作者与数据集作者。
