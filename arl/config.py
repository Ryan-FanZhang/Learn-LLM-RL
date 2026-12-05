"""实验配置：一个 dataclass 覆盖所有章节，算法之间的差别全部写在 PRESETS 里。

Experiment config: one dataclass covers every chapter; all differences between algorithms live in PRESETS.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass
class Config:
    # ---- 算法 / algorithm ----
    algo: str = "grpo"                  # grpo | dapo | gspo | opd | opsd | sft
    loss: str = "ppo"                   # importance_sampling | ppo | cispo | gspo

    # ---- 模型 / model ----
    model_name: str = "Qwen/Qwen3-0.6B"
    init_adapter: str | None = None     # 从已有 LoRA 继续训练（Medical OPD 的 Stage 3 用）/ resume from an existing LoRA (Medical OPD stage 3)
    lora_rank: int = 32
    lora_alpha: int = 64
    dtype: str = "auto"                 # auto：Ampere 及以上用 bf16，T4 / CPU 用 fp32 / auto: bf16 on Ampere+, fp32 on T4 / CPU
    gradient_checkpointing: bool = True
    enable_thinking: bool = False

    # ---- 蒸馏 teacher / distillation teacher ----
    # teacher_name 可以是 HF 模型名，也可以是 "self_base"：关掉 LoRA 的 student 自己（= step-0 策略）
    # teacher_name is a HF model id, or "self_base": the student itself with LoRA disabled (= the step-0 policy)
    teacher_name: str | None = None
    teacher_adapter: str | None = None
    privileged_teacher: bool = False    # OPSD：teacher 的 prompt 里额外给参考解 / OPSD: the teacher's prompt also contains the reference solution
    kl_coef: float = 1.0
    # IDT（交替双教师）：偶数步换成 alt teacher + alt 数据
    # IDT (interleaved dual teacher): even steps switch to the alt teacher + alt data
    alt_teacher_name: str | None = None
    alt_teacher_adapter: str | None = None
    alt_train_data: str | None = None

    # ---- 数据 / data ----
    train_data: str = "gsm8k"           # gsm8k | deepmath | opsd | medical | ceval_general_prompts
    eval_data: str = "gsm8k"            # 逗号分隔 / comma-separated: gsm8k, math500, ceval_med, ceval_general, none
    train_limit: int = 5000
    eval_size: int = 100

    # ---- rollout ----
    steps: int = 30
    prompts_per_step: int = 8
    group_size: int = 8
    max_new_tokens: int = 384
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    gen_batch_size: int = 16            # 一次 generate 的序列数，决定 KV cache 显存 / sequences per generate call (KV-cache memory)

    # ---- 优化 / optimization ----
    lr: float = 3e-5
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    num_minibatches: int = 2            # 一批 rollout 拆成几次 optimizer step；1 = 纯 on-policy（ratio ≡ 1）
                                        # optimizer steps per rollout batch; 1 = purely on-policy (ratio ≡ 1)
    micro_batch_size: int = 4           # 梯度累积粒度，只影响显存 / gradient-accumulation chunk, affects memory only

    # ---- PPO 族 / PPO family ----
    clip_low: float = 0.8
    clip_high: float = 1.2
    reduction: str = "sample"           # sample：序列内平均再平均（GRPO）；token：全体 token 等权（DAPO）
                                        # sample: mean within each answer, then across answers (GRPO); token: all tokens equal weight (DAPO)
    adv_norm: str = "mean"              # mean：r - mean；std：(r - mean) / (std + eps)
    reward_style: str = "binary"        # binary：0/1；signed：±1
    dynamic_sampling: bool = False
    max_candidate_multiplier: int = 2
    soft_overlong: bool = False
    overlong_cache: int = 128
    cispo_clip_low: float = 0.0
    cispo_clip_high: float = 4.0
    gspo_clip_low: float = 3e-4
    gspo_clip_high: float = 4e-4

    # ---- SFT ----
    sft_epochs: int = 1
    sft_batch_size: int = 8
    sft_max_length: int = 1024
    sft_include_cot: bool = False

    # ---- 日志与输出 / logging and output ----
    eval_every: int = 10
    log_samples_every: int = 10
    wandb_project: str = "agentic-rl-colab"
    wandb_group: str | None = None
    wandb_mode: str | None = None       # online | offline | disabled；None 跟随 WANDB_MODE / None follows WANDB_MODE
    run_name: str | None = None
    output_dir: str = "outputs"
    seed: int = 42
    extra: dict = field(default_factory=dict)


PRESETS: dict[str, dict[str, Any]] = {
    # GRPO 与 DAPO 的 matched 对照只在这几个开关上不同（DAPO 论文的四项改动）
    # The matched GRPO vs DAPO comparison differs only in these switches (the four changes of the DAPO paper)
    "grpo": dict(loss="ppo", clip_low=0.8, clip_high=1.2, reduction="sample", adv_norm="mean",
                 reward_style="binary", dynamic_sampling=False, soft_overlong=False),
    "dapo": dict(loss="ppo", clip_low=0.8, clip_high=1.28, reduction="token", adv_norm="std",
                 reward_style="signed", dynamic_sampling=True, soft_overlong=True),
    # GSPO：序列级 ratio 与极窄 clip 区间（论文默认值）
    # GSPO: sequence-level ratio with a very narrow clip range (paper defaults)
    "gspo": dict(loss="gspo", adv_norm="std", reward_style="signed", reduction="sample"),
    # OPD：student 采样，外部 teacher 逐 token 打分（与原仓库 general-opd 一致：importance_sampling、lr 4e-5）
    # OPD: the student samples, an external teacher scores every token (matches original general-opd: importance_sampling, lr 4e-5)
    "opd": dict(loss="importance_sampling", reduction="token", train_data="deepmath",
                eval_data="math500", teacher_name="Qwen/Qwen3-1.7B", group_size=4, lr=4e-5),
    # OPSD：teacher = step-0 的自己 + 参考解（与原仓库 opsd 一致：LoRA rank 64、lr 5e-6）
    # OPSD: teacher = the step-0 self + reference solution (matches original opsd: LoRA rank 64, lr 5e-6)
    "opsd": dict(loss="importance_sampling", reduction="token", train_data="opsd", eval_data="math500",
                 teacher_name="self_base", privileged_teacher=True, group_size=1, prompts_per_step=16,
                 temperature=1.1, top_p=0.95, top_k=20, lr=5e-6, lora_rank=64, lora_alpha=128),
    # Medical OPD 的 SFT teacher（与原仓库 02-medical-sft 一致：rank 32、lr 1e-4）
    # SFT teacher for Medical OPD (matches original 02-medical-sft: rank 32, lr 1e-4)
    "sft": dict(train_data="medical", eval_data="ceval_med", lr=1e-4, micro_batch_size=2, eval_every=50),
    # Medical OPD 的 student（与原仓库 03/05 脚本一致：PPO loss、LoRA rank 16）。
    # 学习率按阶段不同：Stage 2 = 4e-5（这里的默认），SAR Stage 3 = 5e-6，IDT = 1e-5，运行时用 --lr 覆盖。
    # Medical OPD student (matches original scripts 03/05: PPO loss, LoRA rank 16).
    # Learning rate depends on the stage: stage 2 = 4e-5 (default here), SAR stage 3 = 5e-6, IDT = 1e-5; override with --lr.
    "medical_opd": dict(algo="opd", loss="ppo", reduction="token", train_data="medical",
                        eval_data="ceval_med,ceval_general", teacher_name="Qwen/Qwen3-1.7B",
                        group_size=4, lr=4e-5, lora_rank=16, lora_alpha=32, max_new_tokens=512),
}

# 各阶段学习率，notebook 与 readme 共用 / per-stage learning rates, shared by notebooks and readmes
MEDICAL_LR = {"stage2": 4e-5, "sar": 5e-6, "idt": 1e-5}


def make_config(algo: str, **overrides: Any) -> Config:
    """先套 preset，再覆盖用户参数。preset 可以自带 algo（如 medical_opd 实际是 opd）。

    Apply the preset, then the user overrides. A preset may set its own algo (medical_opd is really opd).
    """
    return replace(Config(algo=algo), **{**PRESETS.get(algo, {}), **overrides})


def gpu_defaults() -> dict[str, Any]:
    """按显存给出一组能跑起来的默认规模（T4 / L4 / A100）。

    Default scale that fits the available GPU memory (T4 / L4 / A100).
    """
    import torch

    if not torch.cuda.is_available():
        return dict(model_name="Qwen/Qwen3-0.6B", gen_batch_size=4, micro_batch_size=2, max_new_tokens=128)
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    if mem < 20:   # T4 16GB, fp32
        return dict(model_name="Qwen/Qwen3-0.6B", gen_batch_size=16, micro_batch_size=4, max_new_tokens=384)
    if mem < 30:   # L4 24GB, bf16
        return dict(model_name="Qwen/Qwen3-0.6B", gen_batch_size=32, micro_batch_size=8, max_new_tokens=512)
    return dict(model_name="Qwen/Qwen3-1.7B", gen_batch_size=64, micro_batch_size=8, max_new_tokens=512)


def teacher_default() -> str:
    """OPD 外部 teacher 的默认大小：T4 放 1.7B，更大的卡放 4B。

    Default size of the external OPD teacher: 1.7B on a T4, 4B on larger GPUs.
    """
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory / 1e9 >= 20:
        return "Qwen/Qwen3-4B"
    return "Qwen/Qwen3-1.7B"
