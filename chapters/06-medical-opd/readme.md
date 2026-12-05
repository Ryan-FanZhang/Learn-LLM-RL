# 第 6 章 · Medical OPD：增强领域能力，同时保住通用能力

**中文** | [English](readme_en.md)

> 目标：先 SFT 出一个医疗 teacher，再用 OPD 把医疗能力蒸馏给一个新的 student；然后用两种方式把通用能力"拉回来"：分阶段锚定（SAR）和交替双教师（IDT）。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ryan-FanZhang/Learn-LLM-RL/blob/main/chapters/06-medical-opd/colab.ipynb)

## 论文与数据

- 方法：第 5 章的 OPD（[GKD](https://arxiv.org/abs/2306.13649)、[MiniLLM](https://arxiv.org/abs/2306.08543)）
- SFT 数据：[HuatuoGPT-o1, Towards Medical Complex Reasoning with LLMs](https://arxiv.org/abs/2412.18925) 开源的 `FreedomIntelligence/medical-o1-reasoning-SFT`（中文子集）
- 评测：[C-Eval](https://arxiv.org/abs/2305.08322) 的医学子集（基础医学、临床医学、医师资格）和非医学子集（高中物理、近代史、法学、计算机网络、高中语文）

> SAR-OPD / IDT-OPD 是原 agentic-rl-lab 作者给两套实验方案起的名字，不是已有论文里的标准算法。

## 问题：领域微调的"灾难性遗忘"

直接在医疗数据上 SFT，医疗题会变好，通用题往往变差。这一章用两个评测集同时盯住两件事：

- `eval/ceval_med/accuracy`：医疗能力
- `eval/ceval_general/accuracy`：通用能力

## 三个阶段

```text
Stage 1  SFT            Qwen3-1.7B + LoRA  ──在 medical-o1 上 SFT──►  医疗 teacher
Stage 2  Medical OPD    fresh Qwen3-0.6B   ◄──逐 token 蒸馏── 医疗 teacher（医疗 prompt）
Stage 3a SAR            Stage 2 的 student ◄──逐 token 蒸馏── self_base（通用 prompt）
Stage 3b IDT（替代 2+3） fresh student      ◄── 奇数步：医疗 teacher × 医疗 prompt
                                           ◄── 偶数步：self_base × 通用 prompt
```

`self_base` 是本仓库的一个小技巧：**把 student 的 LoRA 关掉，就是它的原始基座**。用它当 teacher 不需要额外显存，也正好代表"原来的通用能力"。

- **SAR（Staged Anchor-Restoration）**：先全力学医疗，再用基座当锚把通用能力往回拉。
- **IDT（Interleaved Dual-Teacher）**：两个 teacher 按 step 1:1 交替（医疗 → 通用 → 医疗 → …），共用同一个 LoRA、同一个优化器状态，在同一个训练过程里平衡两种能力。看 `distill/reverse_kl_teacher0`（医疗）和 `distill/reverse_kl_teacher1`（基座）两条曲线。

## Loss 与学习率（与原仓库一致）

和第 5 章不同，这一章的 OPD 用的是 **PPO loss**，不是 importance sampling：advantage 仍然是逐 token 的 $-\beta\,(\log\pi_S-\log\pi_T)$，只是外面套了 PPO 的 clip，防止同一批数据多次更新时走得太远。student 的 LoRA rank 是 16。这些设置写在 `arl/config.py::PRESETS["medical_opd"]` 里，`train_opd.py` 默认就用它。

三个阶段的学习率不同（`arl.MEDICAL_LR`）：

| 阶段 | 学习率 | 为什么 |
| --- | --- | --- |
| Stage 1 SFT（1.7B teacher） | 1e-4 | 普通 LoRA SFT |
| Stage 2 Medical OPD | 4e-5 | 从基座出发，全力学医疗 |
| Stage 3a SAR | **5e-6** | 只是能力恢复和微调，学习率大了会把刚学到的医疗能力冲掉 |
| Stage 3b IDT | 1e-5 | 两个任务交替，介于两者之间 |

> 注意：因为 SAR 和 IDT 的学习率本来就不同，两者结果的差异**不能全部归因于**"分阶段"还是"交替"这一个设计。原仓库作者也明确提醒了这一点。

## 运行

```bash
# Stage 1：医疗 SFT teacher（默认抽 2000 条、1 epoch；rank 32、lr 1e-4）
python chapters/06-medical-opd/sft.py --model-name Qwen/Qwen3-1.7B --train-limit 2000 --micro-batch-size 2 \
    --eval-data ceval_med,ceval_general --wandb-group medical-opd --run-name med-sft-teacher

# Stage 2：Medical OPD（preset 已经是 PPO、rank 16、lr 4e-5、医疗数据、两个评测集）
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --teacher-name Qwen/Qwen3-1.7B --teacher-adapter outputs/med-sft-teacher \
    --steps 30 --wandb-group medical-opd --run-name med-opd

# Stage 3a：SAR，从 Stage 2 接着训，teacher 换成 self_base，prompt 换成通用题，lr 降到 5e-6
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --init-adapter outputs/med-opd --teacher-name self_base --train-data ceval_general_prompts \
    --lr 5e-6 --steps 20 --wandb-group medical-opd --run-name med-sar

# Stage 3b：IDT，从头训，两个 teacher 交替，lr 1e-5
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --teacher-name Qwen/Qwen3-1.7B --teacher-adapter outputs/med-sft-teacher \
    --alt-teacher-name self_base --alt-train-data ceval_general_prompts \
    --lr 1e-5 --steps 40 --wandb-group medical-opd --run-name med-idt
```

> `self_base` 注意事项：在 Stage 3a 里 student 是从 Stage 2 的 LoRA 接着训的，所以关掉 LoRA 得到的是**原始 0.6B 基座**，这正是我们想要的锚。

## 在 wandb 里看什么

把 group `medical-opd` 里的 run 放在一起，用 `eval/ceval_med/accuracy` 做横轴、`eval/ceval_general/accuracy` 做纵轴画散点（wandb 的 Scatter Plot 面板），每个 run 的终点就是它在"医疗—通用"平面上的位置：

- 基座（每个 run 的 step 0）
- SFT teacher（注意它是 1.7B，只作参考）
- Stage 2：医疗 ↑，通用可能 ↓
- SAR：通用回升，医疗尽量不掉
- IDT：一次训练同时兼顾

## 和原仓库的差别

- **一致的**：OPD 用 PPO loss、student LoRA rank 16、SFT rank 32；各阶段学习率（1e-4 / 4e-5 / 5e-6 / 1e-5）；SAR 用原始基座当锚、用 C-Eval 非医学题当 prompt 且不读答案；IDT 1:1 交替。
- 原仓库：Qwen3.5-4B 全量 SFT 3 epoch，OPD 300 步，MedQA-zh + C-Eval 评测；这里 1.7B teacher、0.6B student、几十步。
- 原仓库评测 MedQA-zh（需要处理 zip 数据）；这里用 C-Eval 医学子集代替，数据加载更简单。
- 原仓库 SAR / IDT 的锚定 teacher 是 4B 基座；这里用 `self_base`（0.6B 基座）。
- 选择题用 `\boxed{字母}` 判分，0.6B 的格式遵循不完美，`eval/*/format_rate` 能看到这一点。
