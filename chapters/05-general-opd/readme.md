# 第 5 章 · General OPD：在线蒸馏的最小闭环

**中文** | [English](readme_en.md)

> 目标：student 自己采样，更大的 teacher 对 student 的每个 token 打 logprob，用 reverse KL 当逐 token advantage。跑通后对比"RL 的稀疏 reward"和"蒸馏的稠密信号"。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/05-general-opd/colab.ipynb)

## 论文与资料

- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)（GKD，在 student 自己的样本上蒸馏）
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)（reverse KL 用于 LLM 蒸馏）
- Thinking Machines Lab 博客 [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)（把 OPD 写成 RL 训练循环里的一个 advantage，本章的实现方式就是这个）

## 为什么要 on-policy 蒸馏

| | SFT / 离线蒸馏 | RL（GRPO 等） | On-policy 蒸馏 |
| --- | --- | --- | --- |
| 训练样本从哪来 | teacher 写好的答案 | student 自己采样 | student 自己采样 |
| 信号 | 逐 token 模仿 | 一条回答一个 reward | **逐 token** 的 teacher 评分 |
| 问题 | 训练与推理分布不一致：student 自己犯错后的状态从没见过 | 信号稀疏，一条几百 token 的回答只有一个比特 | 每步都要跑 teacher 前向 |

OPD 同时拿到了"在自己分布上学习"（on-policy）和"稠密监督"两个好处。

## 核心公式

student 对 prompt $q$ 采样回答 $o\sim\pi_\theta$，teacher 在**完全相同的上下文**上算每个 token 的 logprob：

$$\text{rkl}_t=\log\pi_\theta(o_t\mid q,o_{<t})-\log\pi_T(o_t\mid q,o_{<t})$$

$$A_t=-\beta\cdot \text{rkl}_t$$

然后用 importance sampling loss $J=\sum_t\rho_t A_t$ 更新（`token` reduction）。

直觉：student 比 teacher 更偏爱的 token（$\text{rkl}_t>0$）被压低；teacher 更看好的 token 被抬高。对 $A_t$ 求期望就是 reverse KL $\mathrm{KL}(\pi_\theta\Vert\pi_T)$ 的单样本估计，所以整个过程是在最小化 reverse KL。reverse KL 是 **mode-seeking** 的：student 容量小，不必覆盖 teacher 的所有模式，只需在自己会走的路径上和 teacher 一致。

前提：**student 和 teacher 必须共用 tokenizer**（这里都是 Qwen3 家族）。

## 代码对照

| 步骤 | 位置 |
| --- | --- |
| student 采样 + student / teacher logprob | `arl/rollout.py::distill_rollout` |
| $A_t=-\beta\,\text{rkl}_t$ | `arl/losses.py::reverse_kl_advantages` |
| teacher 加载（冻结、可合并 LoRA） | `arl/modeling.py::load_frozen` |
| preset | `arl/config.py::PRESETS["opd"]` |

## 运行

```bash
# T4：student Qwen3-0.6B，teacher Qwen3-1.7B；L4/A100 可换 Qwen3-4B
python chapters/05-general-opd/train.py --model-name Qwen/Qwen3-0.6B --teacher-name Qwen/Qwen3-1.7B \
    --steps 30 --wandb-group distill --run-name general-opd
```

数据是 [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) 的题面（OPD 不需要答案，答案只用于统计 `rollout/accuracy`），评测用 MATH-500 的 100 题。

## 在 wandb 里看什么

- `distill/reverse_kl_mean`：核心指标，应持续下降。
- `distill/student_logprob_mean` vs `distill/teacher_logprob_mean`：两者靠拢。
- `eval/math500/accuracy`：student 是否变强。先单独评一次 teacher 的分数作为上限参考（notebook 里有一格）。
- `rollout/avg_gen_len`：student 的长度是否在向 teacher 的风格靠拢。

## 练习

1. 把 teacher 换成和 student 一样的 `Qwen/Qwen3-0.6B`：`reverse_kl` 应该从 0 开始，几乎学不到东西——确认你理解了信号从哪来。
2. `--kl-coef 0.5` vs `2.0`。
3. 和第 2 章的 GRPO 在同一数据上对比：每步耗时、样本效率。

## 和原仓库的差别

- **一致的**：importance sampling loss、LoRA rank 32、lr 4e-5、`kl_coef=1.0`、DeepMath 题面作 prompt。
- **不同的**：原 agentic-rl-lab 用 Qwen3.5-4B student 和 27B teacher；这里 0.6B ← 1.7B/4B。teacher 与 student 差距小，提升幅度也会小。
- 原仓库 OPD 也是"只看采样 token"的 reverse KL 估计；GKD / MiniLLM 论文里还有全词表散度的做法，第 7 章有对比说明。
