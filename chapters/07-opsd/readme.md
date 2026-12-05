# 第 7 章 · OPSD：没有外部 teacher 的自蒸馏

**中文** | [English](readme_en.md)

> 目标：让"看过参考解的自己"当 teacher，蒸馏"没看过参考解的自己"。不需要更大的模型，也不需要额外显存。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/07-opsd/colab.ipynb)

## 论文

[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)，训练数据为作者发布的 `siyanzhao/Openthoughts_math_30k_opsd`（题目 + 参考解）。

## 核心思想

第 5 章的 OPD 需要一个更强的 teacher。OPSD 换了一个角度：**同一个模型，只要在 prompt 里看到参考解，它对"正确推理路径"的判断就会明显更准**。于是：

| 角色 | 模型 | 看到的 prompt |
| --- | --- | --- |
| student | $\pi_\theta$（训练中） | 题目 |
| teacher | $\pi_{\theta_0}$（step 0，固定） | 题目 + 参考解 + "用自己的话重新推导"的指令 |

teacher 是"特权信息版的自己"，所以它的 logprob 就是一个逐 token 的批改信号：

$$A_t=-\beta\big(\log\pi_\theta(o_t\mid q,o_{<t})-\log\pi_{\theta_0}(o_t\mid q,\text{solution},o_{<t})\big)$$

注意 teacher 和 student 的**上下文不同**（teacher 多了参考解），但打分的是同一串 completion token。

teacher 固定在 step 0（而不是跟着 student 一起变）是为了防止"自己给自己打分"越训越偏。

## 论文的目标函数 vs 本章的实现

论文给出了两种做法，**本章（和原 agentic-rl-lab 一样）实现的是第二种简化版**：

| | 全词表蒸馏（论文主实验） | 采样 token 蒸馏（本章） |
| --- | --- | --- |
| 每个位置比较什么 | teacher 与 student 在**整个词表**上的分布 | 只比较 student **实际采到的那个 token** 的 logprob |
| 散度 | 广义 JSD，$\beta=0.5$（据原仓库整理，官方代码后来还加了逐点 KL clipping，防止少数风格 token 主导训练） | 单样本 reverse KL 估计：$\log\pi_S(o_t)-\log\pi_T(o_t)$ |
| 怎么用 | 直接作为 loss 反向传播 | 取负作为逐 token advantage，套 importance sampling loss |
| 代价 | 每个位置都要两份完整 logits | 只要两个标量，和 RL 训练循环完全一样 |

第二种的好处是可以无缝接进 RL 训练框架（原仓库用的远程 API 只返回采样 token 的 logprob，所以只能这么做）；代价是每个位置只用了一个 token 的信息，信号方差更大。因此**本章的结果不能直接当作论文方法的复现**，它复现的是"特权 teacher + on-policy 逐 token 信号"这个核心机制。

## 一个实现上的便利

用 LoRA 训练时，LoRA 的 B 矩阵初始化为 0，所以 **step-0 的策略 = 关掉 LoRA 的基座**。teacher 不需要另存一份模型：

```python
with model.disable_adapter():          # arl/rollout.py::distill_rollout
    teacher_lp = batched_logprobs(model, teacher_pairs, ...)
```

## 代码对照

| 步骤 | 位置 |
| --- | --- |
| teacher 的特权 prompt | `arl/data.py::user_message(privileged=True)`、`OPSD_TEACHER_TRANSITION` |
| self_base teacher | `arl/rollout.py::distill_rollout`（`teacher=None` 分支） |
| preset（与原仓库一致：group_size=1、T=1.1、top_p 0.95、top_k 20、LoRA rank 64、lr 5e-6） | `arl/config.py::PRESETS["opsd"]` |

## 运行

```bash
python chapters/07-opsd/train.py --steps 30 --wandb-group distill --run-name opsd
```

和第 5 章放在同一个 `distill` group 里，对比"外部大 teacher"和"特权自己"。

## 在 wandb 里看什么

- `distill/reverse_kl_mean`：初始就不为 0（teacher 看了参考解），训练中下降。
- `eval/math500/accuracy`：原 agentic-rl-lab 的 4B 实验里，100 步后 AIME25 的 Average@12 只小幅上升、Pass@12 提升更明显；这里是单次 greedy 准确率，变化可能很小，这本身也是需要如实记录的结果。
- `samples`：对比 student 的推理和参考解，确认 student 不是在"背"参考解。

## 练习

1. 去掉特权：`--no-privileged-teacher`。这时 teacher 和 step-0 的 student 一模一样，`reverse_kl` 从 0 开始，看还有没有学习信号。
2. 让 student 和 teacher 都开 thinking：`--enable-thinking`（回答会显著变长，记得调大 `--max-new-tokens`）。
3. （进阶）向论文靠近：本仓库在本地同时拿得到 teacher 和 student 的完整 logits（原仓库的远程 API 做不到），可以在 `arl/losses.py` 里实现全词表 JSD 版本，和采样 token 版对比。

## 和原论文、原仓库的差别

- **目标函数**：论文主实验是全词表 JSD；这里和原仓库一样用采样 token 的 reverse KL（见上文）。
- **超参数**：采样参数、LoRA rank 64、lr 5e-6 与原仓库一致；原仓库 batch 32，这里默认 16（T4 显存），可用 `--prompts-per-step 32` 还原。
- **规模与评测**：原仓库 Qwen3.5-4B、100 步、AIME25 Pass@12；这里 0.6B / 1.7B、几十步、MATH-500 greedy。
- 只保留参考解长度 < 6000 字符的样本，避免 teacher prompt 过长。
- 学习率 5e-6 在几十步内变化可能很小；只想快速看到曲线动起来，可以临时用 `--lr 2e-5`，但要在 wandb 里注明。
