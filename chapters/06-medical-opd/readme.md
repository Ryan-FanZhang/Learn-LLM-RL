# 第 6 章 · Medical OPD：增强领域能力，同时保住通用能力

> 目标：先 SFT 出一个医疗 teacher，再用 OPD 把医疗能力蒸馏给一个新的 student；然后用两种方式把通用能力"拉回来"：分阶段锚定（SAR）和交替双教师（IDT）。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_NAME/agentic-rl-colab/blob/main/chapters/06-medical-opd/colab.ipynb)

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
- **IDT（Interleaved Dual-Teacher）**：两个 teacher 按 step 交替，在同一个训练过程里平衡两种能力。看 `distill/reverse_kl_teacher0`（医疗）和 `distill/reverse_kl_teacher1`（基座）两条曲线。

## 运行

```bash
# Stage 1：医疗 SFT teacher（默认抽 2000 条、1 epoch）
python chapters/06-medical-opd/sft.py --model-name Qwen/Qwen3-1.7B --train-limit 2000 \
    --eval-data ceval_med,ceval_general --wandb-group medical-opd --run-name med-sft-teacher

# Stage 2：Medical OPD
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --teacher-name Qwen/Qwen3-1.7B --teacher-adapter outputs/med-sft-teacher \
    --train-data medical --eval-data ceval_med,ceval_general --steps 30 \
    --wandb-group medical-opd --run-name med-opd

# Stage 3a：SAR，从 Stage 2 接着训，teacher 换成 self_base，prompt 换成通用题
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --init-adapter outputs/med-opd --teacher-name self_base \
    --train-data ceval_general_prompts --eval-data ceval_med,ceval_general --steps 20 \
    --wandb-group medical-opd --run-name med-sar

# Stage 3b：IDT，从头训，两个 teacher 交替
python chapters/06-medical-opd/train_opd.py --model-name Qwen/Qwen3-0.6B \
    --teacher-name Qwen/Qwen3-1.7B --teacher-adapter outputs/med-sft-teacher --train-data medical \
    --alt-teacher-name self_base --alt-train-data ceval_general_prompts \
    --eval-data ceval_med,ceval_general --steps 40 --wandb-group medical-opd --run-name med-idt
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

- 原仓库：Qwen3.5-4B 全量 SFT 3 epoch，OPD 300 步，MedQA-zh + C-Eval 评测；这里 1.7B teacher、0.6B student、几十步。
- 原仓库评测 MedQA-zh（需要处理 zip 数据）；这里用 C-Eval 医学子集代替，数据加载更简单。
- 原仓库 SAR / IDT 的锚定 teacher 是 4B 基座；这里用 `self_base`（0.6B 基座）。
- 选择题用 `\boxed{字母}` 判分，0.6B 的格式遵循不完美，`eval/*/format_rate` 能看到这一点。
