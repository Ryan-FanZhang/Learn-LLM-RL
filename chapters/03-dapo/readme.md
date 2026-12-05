# 第 3 章 · DAPO：四个改动，逐个拆开看

**中文** | [English](readme_en.md)

> 目标：在和 GRPO 完全相同的数据、模型、采样预算下，打开 DAPO 的四个开关，观察每一个在曲线上的作用，以及 Dynamic Sampling 的时间成本。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/03-dapo/colab.ipynb)

## 论文

[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)

## 四个改动

| # | 改动 | 针对 GRPO 的什么问题 | 开关（`--…`） | GRPO → DAPO |
| --- | --- | --- | --- | --- |
| 1 | **Clip-Higher** | 上界太紧，低概率 token 很难被推高，熵快速塌缩、探索不足 | `clip-high` | 1.2 → 1.28 |
| 2 | **Dynamic Sampling** | 全对 / 全错组 advantage 为 0，有效 batch 越训越小 | `dynamic-sampling` | 关 → 开 |
| 3 | **Token-Level Loss** | `sample` 平均让长回答的 token 权重被稀释：好的长推理学得慢，坏的长回答罚得轻 | `reduction` | sample → token |
| 4 | **Overlong Reward Shaping** | 被截断的回答一律判错，噪声大 | `soft-overlong` | 关 → 开 |

另外 DAPO 去掉了 KL 惩罚、reward 用 ±1、advantage 除以组内标准差（`reward-style signed`、`adv-norm std`）。

### 1. Clip-Higher

$$J=\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t,1-\varepsilon_{low},1+\varepsilon_{high})A_t\big),\quad \varepsilon_{low}=0.2,\ \varepsilon_{high}=0.28$$

一个概率 0.01 的 token，上界 1.2 时一次最多被推到 0.012；概率 0.9 的 token 却可以推到 1.08（封顶）。上界对低概率 token 限制更狠，所以只放宽上界。看 `train/clip_high_fraction`。

### 2. Dynamic Sampling

一直补采，直到凑够 `prompts_per_step` 个**非退化**组，或者已经采了 `max_candidate_multiplier × prompts_per_step` 组为止（`arl/rollout.py::rl_rollout` 的 while 循环）。

收益是每次更新的有效样本数稳定；代价是采样次数变多。原 agentic-rl-lab 的实验里这一项把训练时间拉长了很多，这里请对比 `rollout/sampled_groups` 和 `time/rollout_s`。

### 3. Token-Level Policy Gradient Loss

$$\mathcal L_{\text{token}} = -\frac{1}{\sum_i |o_i|}\sum_i\sum_t J_{i,t}\qquad\text{vs}\qquad \mathcal L_{\text{sample}} = -\frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t J_{i,t}$$

（`arl/losses.py::reduce`）

`sample` 下，一条 100 token 的回答和一条 4000 token 的回答在最外层权重相同，长回答里每个 token 分到的梯度小了 40 倍。改成 `token` 后每个 token 等权，长推理自然贡献更多梯度，这对 long CoT 有利；同时，长而错的回答（重复、胡言乱语）也终于被足额惩罚。

代价是：长回答在优化里的权重变大了，如果不管长度，模型可能被推向越写越长。所以 token-mean 要和下面的 Overlong 惩罚一起看，在 wandb 里盯 `rollout/avg_gen_len`。

### 4. Soft Overlong Punishment

$$R_{\text{length}}(L)=\begin{cases}0 & L\le L_{max}-L_{cache}\\ \dfrac{(L_{max}-L_{cache})-L}{L_{cache}} & L_{max}-L_{cache}<L\le L_{max}\\ -1 & L>L_{max}\end{cases}$$

加在正确性 reward 上（`arl/reward.py::soft_overlong_penalty`）。$L_{max}$ = `max_new_tokens`，$L_{cache}$ = `overlong_cache`（默认 128）。

## 运行（matched 对照）

```bash
# 同一个 group，只有算法开关不同
python chapters/02-grpo/train.py --loss ppo --steps 30 --wandb-group policy-update --run-name grpo
python chapters/03-dapo/train.py            --steps 30 --wandb-group policy-update --run-name dapo
```

拆开看每个改动（消融）：

```bash
python chapters/03-dapo/train.py --no-dynamic-sampling --run-name dapo-no-ds   --wandb-group dapo-ablation
python chapters/03-dapo/train.py --reduction sample    --run-name dapo-sample  --wandb-group dapo-ablation
python chapters/03-dapo/train.py --clip-high 1.2       --run-name dapo-no-ch   --wandb-group dapo-ablation
python chapters/03-dapo/train.py --no-soft-overlong    --run-name dapo-no-ol   --wandb-group dapo-ablation
```

想更接近论文的数据难度，加 `--train-data deepmath --eval-data math500`（0.6B 在上面正确率低，退化组多，Dynamic Sampling 的作用更明显，但也更慢）。

## 在 wandb 里看什么

- `rollout/sampled_groups` vs `rollout/train_groups`：Dynamic Sampling 每步多采了多少组。
- `time/rollout_s`：补采的时间成本。
- `train/clip_high_fraction`、`train/clip_low_fraction`：Clip-Higher 是否在起作用。
- `rollout/avg_gen_len`、`rollout/truncated_frac`：token-level loss 与 overlong 惩罚对长度的影响。
- `eval/*/accuracy`：最终是否比 GRPO 好。小模型、短训练下不一定，这本身就是值得记录的结论。

## 和原论文、原仓库的差别

- 论文在 Qwen2.5-32B、DAPO-Math-17K 上训练数千步；这里 0.6B、GSM8K、几十步，只验证机制。
- 论文的 Dynamic Sampling 会一直采到凑满为止；这里和原 agentic-rl-lab 一样设了上限（`max_candidate_multiplier`，默认 2 倍），避免单步时间失控。
