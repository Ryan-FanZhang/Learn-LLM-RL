# 第 2 章 · GRPO：在 GSM8K 上跑通第一次 RL，并比较三种 loss

**中文** | [English](readme_en.md)

> 目标：用 group-relative advantage 训练 Qwen3-0.6B 做 GSM8K，比较 `importance_sampling / ppo / cispo`，学会在 wandb 上读 RL 曲线。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/02-grpo/colab.ipynb)

## 论文

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)（提出 GRPO）
- 延伸：[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)（Dr. GRPO，讨论了 GRPO 里的长度与标准差偏置）

## GRPO 解决什么问题

PPO 需要一个和 policy 差不多大的 value 模型（critic）来估计 baseline，显存翻倍、还要单独训练。GRPO 的观察是：对同一道题采 $G$ 个回答，**它们的平均 reward 本身就是一个不错的 baseline**，于是直接扔掉 critic。

## 核心公式

对一道题 $q$ 采样 $G$ 个回答 $o_1,\dots,o_G$，得到 reward $r_1,\dots,r_G$。

$$A_i = r_i - \operatorname{mean}(r_1,\dots,r_G)\qquad\text{（本仓库默认，见下方说明）}$$

$$A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)+\epsilon}\qquad\text{（论文原式，`adv_norm=std`）}$$

一条回答里所有 token 共享同一个 $A_i$。之后套第 1 章的任意一个 token 级 objective，再把一批 token 汇总成一个 loss（reduction）。

> **关于 reduction，三个来源写法不同，这里说清楚：**
>
> | 来源 | 汇总方式 |
> | --- | --- |
> | DeepSeekMath 论文的 GRPO 公式 | 每条回答先在 token 上平均，再在回答间平均（`sample`） |
> | 原 agentic-rl-lab 第 2 章（GRPO demo） | 用 PyTRIO 内置 loss，**所有 token 直接求和**（`.sum()`），不做平均 |
> | 原 agentic-rl-lab 第 3 章（DAPO 里的 GRPO 对照组） | `sample` |
>
> 本仓库的 GRPO 默认用 `sample`，和论文、和第 3 章的对照组一致，方便和 DAPO 做 matched 对比。求和版本的梯度会随 token 数线性放大，相当于有效学习率随回答长度变化；如果想完全还原原仓库第 2 章，需要把 `arl/losses.py::reduce` 改成不除以计数，并相应调小学习率。

论文还有一项 KL 惩罚 $-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{ref})$；后续很多工作（包括 DAPO）发现在可验证奖励任务里去掉它效果更好，本仓库也不加。

> **为什么默认只减均值？** 除以标准差会让"几乎全对、只错一个"的组把那一个错误放大成很大的负 advantage；Dr. GRPO 把这称为难度偏置。只减均值时 advantage 的尺度直接反映 reward 差距。两种都试试，看 `train/grad_norm` 的差别。

## 代码对照

| 步骤 | 位置 |
| --- | --- |
| GSM8K 加载、few-shot prompt | `arl/data.py::load_rows("gsm8k")`、`GSM8K_FEWSHOT` |
| `\boxed{}` 抽答案 → 0/1 reward | `arl/reward.py::is_correct` |
| 组内 advantage、丢掉退化组 | `arl/losses.py::group_advantages`、`arl/rollout.py::rl_rollout` |
| 三种 loss | `arl/losses.py::{importance_sampling,ppo,cispo}_objective` |
| 一批 rollout 拆成多次更新 | `arl/trainer.py::update_policy` |

一个 step 的完整流程：

```text
取 8 道题 ──► 每题采 8 个回答（generate, T=1.0）──► reward（对=1 错=0）
     ──► 组内 A = r - mean(r)；整组相同的丢掉
     ──► no_grad 算 old logprob
     ──► 拆成 num_minibatches 份：forward 新 logprob → objective → backward → AdamW step
     ──► wandb.log
```

## 运行

```bash
python chapters/02-grpo/train.py --loss ppo --steps 30
python chapters/02-grpo/train.py --loss cispo --steps 30 --wandb-group grpo-loss-compare
python chapters/02-grpo/train.py --help      # 所有参数
```

T4 默认配置：8 题 × 8 采样、`max_new_tokens=384`、LoRA rank 32、lr 3e-5。每步耗时请在 wandb 的 `time/step_s` 里看，主要花在 `generate`。

## 在 wandb 里看什么

| 指标 | 含义 | 期望 |
| --- | --- | --- |
| `eval/gsm8k/accuracy` | step 0 是基座分数，之后每 10 步 greedy 评测一次 | 上升 |
| `rollout/reward_mean` | 本步采样的平均 reward | 上升，抖动大是正常的 |
| `rollout/frac_degenerate` | 全对或全错组的比例 | 太高说明题太易或太难，信号浪费 |
| `rollout/avg_gen_len` / `truncated_frac` | 回答长度、被 `max_new_tokens` 截断的比例 | 截断多时调大 `max_new_tokens` |
| `train/clip_fraction` | 被 clip 的 token 比例 | `num_minibatches=1` 时恒为 0 |
| `train/ratio_mean` | 平均重要性比率 | 接近 1 |
| `samples` | 每 10 步一条样本 | 肉眼看格式和推理 |

## 实验建议

1. **三种 loss 对比**：同一个 `--wandb-group`，只改 `--loss`，叠 `eval/gsm8k/accuracy` 和 `train/clip_fraction`。
2. **证明 on-policy 下 loss 没区别**：再跑一组 `--num-minibatches 1`，你会看到三种 loss 的曲线几乎重合、clip 比例为 0。
3. **advantage 归一化**：`--adv-norm std` 对比默认的 `mean`。
4. **group size**：`--group-size 4` vs `16`（相应调整 `--prompts-per-step` 保持总采样数不变），看 `frac_degenerate`。

## 和原论文、原仓库的差别

- 原 agentic-rl-lab 用 Qwen3.5-4B + PyTRIO 远程训练；这里是 Qwen3-0.6B 在本地 GPU 上 LoRA 训练，分数不可直接比较。
- 原仓库每步只做一次更新；这里默认拆成 2 个 minibatch，让 clip 起作用。`--num-minibatches 1` 即可还原。
- 没有 KL 惩罚、没有 reference model（与原仓库一致）。
- reduction：原仓库第 2 章对 token 求和，这里用 `sample` 平均（见上文"关于 reduction"）。
