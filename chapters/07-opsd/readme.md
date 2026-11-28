# 第 7 章 · OPSD：没有外部 teacher 的自蒸馏

> 目标：让"看过参考解的自己"当 teacher，蒸馏"没看过参考解的自己"。不需要更大的模型，也不需要额外显存。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_NAME/agentic-rl-colab/blob/main/chapters/07-opsd/colab.ipynb)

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
| preset（group_size=1、T=1.1、top_p 0.95、top_k 20、lr 1e-5） | `arl/config.py::PRESETS["opsd"]` |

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

## 和原论文、原仓库的差别

- 原 agentic-rl-lab：Qwen3.5-4B、batch 32、100 步、AIME25 Pass@12 评测；这里 0.6B / 1.7B、几十步、MATH-500 greedy。
- 只保留参考解长度 < 6000 字符的样本，避免 teacher prompt 过长。
