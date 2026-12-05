# 第 0 章 · 环境配置与基础概念

**中文** | [English](readme_en.md)

> 目标：在 Colab 上装好环境、登录 wandb，用基座模型跑一次评测，确认整条链路是通的；顺便把后面每一章都会用到的几个词讲清楚。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/00-getting-started/colab.ipynb)

## 1. 谁在干什么

| 组件 | 跑在哪 | 负责 |
| --- | --- | --- |
| `transformers` + `peft` | Colab GPU | 加载模型、挂 LoRA、`generate` 采样、前向反向 |
| `arl/`（本仓库） | Colab GPU | 数据、reward、advantage、loss、训练循环 |
| Weights & Biases | 云端 | 曲线、超参数、样本表格、不同 run 叠图对比 |

和"训练 API"方案（Tinker / PyTRIO 这类远程服务）的区别：那边把 `forward_backward / sample / optim_step` 放到云端，这里全部在你自己的卡上跑。代价是模型只能用小的（T4 上 0.6B），好处是不需要任何付费 API，每一行代码都看得到。

## 2. Colab 上的准备

1. **运行时 → 更改运行时类型 → GPU**。免费 T4 能跑完所有章节的冒烟配置；L4 / A100 更快、能换更大的模型。
2. **左侧 🔑 Secrets** 添加：
   - `WANDB_API_KEY`（必填，在 [wandb.ai/authorize](https://wandb.ai/authorize) 复制）
   - `WANDB_ENTITY`（可选，团队名）
   - `HF_TOKEN`（可选，下载更稳）
3. 推荐挂载 Google Drive，LoRA 存在 Drive 里，断线不丢。

每章 notebook 的前两格都是同一套 setup：clone 本仓库 → `pip install -e .` → 登录 wandb → `gpu_defaults()` 按显存选规模。

| 显存 | 默认 policy | 精度 | 一次 generate 的序列数 |
| --- | --- | --- | --- |
| T4 16GB | Qwen3-0.6B | fp32 | 16 |
| L4 24GB | Qwen3-0.6B | bf16 | 32 |
| A100 40/80GB | Qwen3-1.7B | bf16 | 64 |

> 为什么 T4 用 fp32：T4 没有 bf16 硬件，fp16 训练 Qwen 很容易溢出出 NaN。0.6B 的 fp32 权重才 2.4GB，放得下。

本地有 GPU 也一样：

```bash
git clone https://github.com/Ryan-FanZhang/Learn-LLM-RL.git && cd Learn-LLM-RL
pip install -e ".[dev]"
wandb login
python chapters/02-grpo/train.py --steps 30 --loss ppo
```

## 3. 读代码需要的最小词汇表

**policy / rollout / on-policy。** policy 就是正在训练的模型（基座 + LoRA）。从一个 prompt 采样出一条回答叫一次 rollout。on-policy 指训练数据由当前 policy 自己采出来；所以每个 step 都是"先采样、再更新"。

**reward 与可验证奖励。** 数学题用 `\boxed{}` 抽答案，和标准答案比对（`arl/reward.py`），对 1 错 0（或 ±1）。这种不需要奖励模型、能直接判对错的 reward 叫 verifiable reward。

**group 与 advantage。** GRPO 对同一道题采 G 个回答，用组内平均做 baseline：比平均好的回答被鼓励，差的被压低。整组全对或全错时 advantage 全是 0，这组就白采了——日志里的 `rollout/frac_degenerate`。

**logprob 与 ratio。** 每个 token 的 log 概率。同一个 token 在当前 policy 和采样时 policy 下的概率之比叫重要性比率 ratio。几乎所有 RL loss 都是在 `ratio × advantage` 上做文章（第 1 章）。

**LoRA。** 冻住基座，只训一个低秩适配器（默认 rank 32）。训练结束保存的就是这个适配器目录。

**OPD（在线蒸馏）。** 也是 student 自己采样，但信号不是 reward，而是 teacher 对这条回答逐 token 的 logprob：student 比 teacher 更偏爱的 token 被压低，反之被抬高（第 5–7 章）。

## 4. 这一章的 notebook 做什么

1. 检查 GPU、精度、显存。
2. 用基座 Qwen3-0.6B 在 50 道 GSM8K test 上 greedy 评测，把 `eval/gsm8k/accuracy` 记进 wandb（project `agentic-rl-colab`，run `getting-started-base-eval`）。
3. 打印一条完整的 prompt 和模型输出，看清楚 chat template、few-shot 和 `\boxed{}` 长什么样。

能在 wandb 里看到这条 run，就可以进入第 1 章。
