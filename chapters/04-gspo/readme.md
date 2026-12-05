# 第 4 章 · GSPO：把重要性比率从 token 级提升到序列级

**中文** | [English](readme_en.md)

> 目标：理解为什么 reward 在序列级、ratio 却在 token 级会带来高方差；实现序列级 ratio 与 clip，并和 GRPO / DAPO 在同一设置下对比。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/04-gspo/colab.ipynb)

## 论文

[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)（Qwen 团队）

## 动机

GRPO 的 reward 和 advantage 都是针对整条回答的，但重要性采样修正却逐 token 做：每个 token 只有一次采样，单个 $\rho_t$ 的估计方差很大；回答越长，噪声累积越多。论文认为这是长回答、MoE 模型训练不稳定甚至崩溃的一个重要原因。

GSPO 的做法是让"修正的单位"和"奖励的单位"一致：**都在序列上**。

## 核心公式

$$s_i(\theta)=\Big(\frac{\pi_\theta(o_i\mid q)}{\pi_{\text{old}}(o_i\mid q)}\Big)^{1/|o_i|}=\exp\Big(\frac{1}{|o_i|}\sum_{t}\big(\log\pi_\theta(o_{i,t})-\log\pi_{\text{old}}(o_{i,t})\big)\Big)$$

$$J_{\text{GSPO}}=\frac1G\sum_{i=1}^{G}\min\Big(s_i(\theta)\hat A_i,\ \operatorname{clip}\big(s_i(\theta),1-\varepsilon_{low},1+\varepsilon_{high}\big)\hat A_i\Big),\qquad \hat A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}$$

要点：

- **长度归一化**（开 $|o_i|$ 次方）：否则长序列的概率比会指数级偏离 1。
- **整条序列共享一个 clip 决定**：要么整条回答的梯度都保留，要么都去掉。
- **clip 区间极窄**：论文默认 $\varepsilon_{low}=3\times10^{-4},\ \varepsilon_{high}=4\times10^{-4}$。因为 $s_i$ 已经是几何平均，量级本来就离 1 很近（见第 1 章的 `gspo_sequence_ratio.png`）。

梯度上，GSPO 让一条回答里的所有 token 获得相同权重 $s_i\hat A_i/|o_i|$；GRPO 则是每个 token 各自乘 $\rho_t$。

## 代码对照

| 步骤 | 位置 |
| --- | --- |
| 序列级 ratio、clip | `arl/losses.py::gspo_objective` |
| 序列级 reduction（除以序列数） | `arl/losses.py::reduce(seq_level=True)` |
| 退化组仍计入分母 | `arl/trainer.py::train` 中 `norm = sampled_groups × group_size` |
| preset | `arl/config.py::PRESETS["gspo"]` |

## 运行

```bash
python chapters/04-gspo/train.py --steps 30 --wandb-group policy-update --run-name gspo
```

和第 3 章的 GRPO、DAPO run 放在同一个 group 里对比。

## 在 wandb 里看什么

- `train/clip_fraction`：这里是**被 clip 的序列比例**。因为区间极窄，在 `num_minibatches≥2` 时它会明显高于 GRPO 的 token clip 比例——这是正常的，论文也报告了 GSPO 裁掉的比例远高于 GRPO，但训练效率反而更好。
- `train/ratio_mean`：序列级 ratio 的平均，应极其接近 1。
- 与 GRPO / DAPO 对比 `eval/*/accuracy`、`train/grad_norm` 的平稳程度。

## 练习

1. `--gspo-clip-low 0.2 --gspo-clip-high 0.2`：用 token 级的区间做序列级 clip，看 clip 比例掉到多少、训练是否变得更激进。
2. `--num-minibatches 1`：ratio ≡ 1 时 GSPO 退化成什么？（提示：看梯度权重 $s_i\hat A_i/|o_i|$。）

## 和原论文、原仓库的差别

- 论文的收益主要体现在大模型、MoE、长回答上；0.6B 稠密模型 + 短回答很难复现"稳定性"优势，这里主要验证机制和 clip 行为。
- 论文还给出了 token 级变体 GSPO-token（用于多轮等需要逐 token 调 advantage 的场景），本仓库未实现，可作为练习。
