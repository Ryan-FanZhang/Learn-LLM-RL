"""生成 chapters/*/colab.ipynb（中英双语），并（可选）把 README 与 notebook 里的仓库地址替换成你的。

Generate the bilingual chapters/*/colab.ipynb and (optionally) write your repo URL into the README and notebook links.

    python scripts/build_notebooks.py                                # 只重新生成 notebook / regenerate notebooks only
    python scripts/build_notebooks.py --repo alice/agentic-rl-colab  # 同时替换链接里的仓库地址 / also rewrite repo links
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "YOUR_GITHUB_NAME/agentic-rl-colab"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def setup_cells(repo: str, need_gpu: bool = True) -> list[dict]:
    """每章共用的两格：环境准备 + 输出目录 / The two setup cells shared by every chapter."""
    gpu_check = (
        'assert torch.cuda.is_available(), "请在 运行时 → 更改运行时类型 中选择 GPU / '
        'Select a GPU under Runtime → Change runtime type"'
        if need_gpu else 'print("本章不需要 GPU / This chapter does not need a GPU")'
    )
    return [
        code(f'''
#@title 环境准备 / Setup：clone → install → wandb login
REPO = "{repo}"  #@param {{type:"string"}}
import os, sys
if not os.path.exists("/content/agentic-rl-colab"):
    !git clone -q https://github.com/{{REPO}}.git /content/agentic-rl-colab
%cd /content/agentic-rl-colab
!pip -q install -e .
sys.path.insert(0, "/content/agentic-rl-colab")

# 从 Colab Secrets 读取 key / read keys from Colab Secrets
from google.colab import userdata
for key in ["WANDB_API_KEY", "WANDB_ENTITY", "HF_TOKEN"]:
    try:
        os.environ[key] = userdata.get(key)
    except Exception:
        if key == "WANDB_API_KEY":
            raise RuntimeError("请在左侧 Secrets 添加 WANDB_API_KEY 并打开 Notebook access / "
                               "Add WANDB_API_KEY in Secrets (left sidebar) and enable notebook access")
import torch, wandb
wandb.login()
{gpu_check}
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), f"{{torch.cuda.get_device_properties(0).total_memory/1e9:.0f}} GB")
'''),
        code('''
#@title 输出目录与默认规模 / Output dir & default scale（推荐 Google Drive / Drive recommended）
USE_DRIVE = True  #@param {type:"boolean"}
if USE_DRIVE:
    # 存到 Drive，断线不丢 / save to Drive so results survive disconnects
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/agentic-rl-colab/outputs"
else:
    OUT = "/content/agentic-rl-colab/outputs"
os.makedirs(OUT, exist_ok=True)

import arl
# 按显存选模型与 batch / pick model and batch size from GPU memory
BASE = {**arl.gpu_defaults(), "output_dir": OUT}
TEACHER = arl.teacher_default()
print("BASE =", BASE, "| OPD teacher =", TEACHER)
'''),
    ]


def header(n: str, title_zh: str, title_en: str, goal_zh: str, goal_en: str) -> dict:
    d = CHAPTER_DIRS[n]
    base = f"https://github.com/{PLACEHOLDER}/blob/main/chapters/{d}"
    return md(f"""
# 第 {n} 章 · {title_zh} / Chapter {n} · {title_en}

{goal_zh}

{goal_en}

完整讲解（论文、公式、代码对照、实验建议）/ Full walkthrough (paper, equations, code map, experiments)：
[中文 readme]({base}/readme.md) · [English readme]({base}/readme_en.md)
""")


CHAPTER_DIRS = {
    "0": "00-getting-started", "1": "01-loss-functions", "2": "02-grpo", "3": "03-dapo", "4": "04-gspo",
    "5": "05-general-opd", "6": "06-medical-opd", "7": "07-opsd",
}

CHAPTERS: dict[str, list] = {}

CHAPTERS["0"] = [
    header("0", "环境配置与基础概念", "Setup & Basic Concepts",
           "检查 GPU 与精度，用基座模型在 GSM8K 上评测一次，把结果写进 wandb，确认整条链路是通的。",
           "Check the GPU and precision, evaluate the base model once on GSM8K, log the result to wandb, "
           "and confirm the whole pipeline works."),
    "SETUP",
    code('''
#@title 用基座模型评测 50 道 GSM8K（不训练）/ Evaluate the base model on 50 GSM8K questions (no training)
from arl.data import load_rows, prompt_ids
from arl.modeling import generate, load_policy, load_tokenizer, pick_dtype
from arl.trainer import evaluate, init_wandb

cfg = arl.make_config("grpo", **BASE, run_name="getting-started-base-eval")
print("model:", cfg.model_name, "| dtype:", pick_dtype(cfg.dtype))
tok, model = load_tokenizer(cfg.model_name), load_policy(cfg)
rows = load_rows("gsm8k", "test", 50, seed=0)
run = init_wandb(cfg)
metrics = evaluate(model, tok, rows, cfg, prefix="eval/gsm8k")
wandb.log({"step": 0, **metrics})
run.finish()
print(metrics)
'''),
    code('''
#@title 看一条完整的 prompt 和模型输出 / Inspect one full prompt (chat template + few-shot) and the output
p = prompt_ids(tok, rows[0], cfg.enable_thinking)
print("=" * 30, "PROMPT", "=" * 30)
print(tok.decode(p))
out = generate(model, tok, [p], cfg, greedy=True)[0]
print("=" * 30, "OUTPUT", "=" * 30)
print(tok.decode(out["tokens"]))
print("标准答案 / reference answer:", rows[0]["answer"])
'''),
]

CHAPTERS["1"] = [
    header("1", "Loss Function", "Loss Functions",
           "不需要 GPU：调用训练时用的同一份 `arl/losses.py`，画出各个 loss 的 objective 与梯度。",
           "No GPU needed: plot the objective and gradient of each loss using the same `arl/losses.py` as training."),
    "SETUP_CPU",
    code('''
#@title 画图 / Plot
!python chapters/01-loss-functions/loss_playground.py
from IPython.display import Image, display
display(Image("chapters/01-loss-functions/images/token_losses.png"))
display(Image("chapters/01-loss-functions/images/gspo_sequence_ratio.png"))
'''),
    code('''
#@title 单元测试：每条断言对应 readme 里的一句结论 / Unit tests: each assertion matches a claim in the readme
!pip -q install pytest
!python -m pytest tests/test_losses.py -v
'''),
]

CHAPTERS["2"] = [
    header("2", "GRPO", "GRPO",
           "GSM8K 上训练 Qwen3，比较 `importance_sampling / ppo / cispo`。wandb 重点看 `eval/gsm8k/accuracy`、"
           "`rollout/reward_mean`、`rollout/frac_degenerate`、`train/clip_fraction`。",
           "Train Qwen3 on GSM8K and compare `importance_sampling / ppo / cispo`. In wandb, watch "
           "`eval/gsm8k/accuracy`, `rollout/reward_mean`, `rollout/frac_degenerate` and `train/clip_fraction`."),
    "SETUP",
    code('''
#@title 2.1 第一次 GRPO 训练 / First GRPO run
LOSS = "ppo"  #@param ["importance_sampling", "ppo", "cispo"]
STEPS = 30  #@param {type:"integer"}
grpo_dir = arl.train(arl.make_config("grpo", **BASE, loss=LOSS, steps=STEPS,
                                     wandb_group="grpo-loss-compare", run_name=f"grpo-{LOSS}"))
'''),
    code('''
#@title 2.2（可选）补齐另外两种 loss，按 group 叠图 / (Optional) run the other two losses and overlay by group
RUN_COMPARE = False  #@param {type:"boolean"}
if RUN_COMPARE:
    for loss in ["importance_sampling", "ppo", "cispo"]:
        if loss != LOSS:
            arl.train(arl.make_config("grpo", **BASE, loss=loss, steps=STEPS,
                                      wandb_group="grpo-loss-compare", run_name=f"grpo-{loss}"))
'''),
    code('''
#@title 2.3（可选）纯 on-policy：ratio≡1，三种 loss 应几乎重合 / (Optional) purely on-policy: ratio≡1, the three losses should nearly coincide
RUN_ONPOLICY = False  #@param {type:"boolean"}
if RUN_ONPOLICY:
    for loss in ["importance_sampling", "ppo", "cispo"]:
        arl.train(arl.make_config("grpo", **BASE, loss=loss, steps=STEPS, num_minibatches=1,
                                  wandb_group="grpo-onpolicy", run_name=f"grpo-{loss}-mb1"))
'''),
]

CHAPTERS["3"] = [
    header("3", "DAPO", "DAPO",
           "和 GRPO 在同一数据、同一采样预算下对比；再逐个关掉四项改动做消融。重点看 `rollout/sampled_groups`、"
           "`time/rollout_s`、`train/clip_high_fraction`。",
           "Compare with GRPO on the same data and sampling budget, then ablate the four changes one at a time. "
           "Watch `rollout/sampled_groups`, `time/rollout_s` and `train/clip_high_fraction`."),
    "SETUP",
    code('''
#@title 3.1 GRPO vs DAPO（matched 对照 / matched comparison）
STEPS = 30  #@param {type:"integer"}
TRAIN_DATA = "gsm8k"  #@param ["gsm8k", "deepmath"]
EVAL_DATA = "gsm8k" if TRAIN_DATA == "gsm8k" else "math500"
common = dict(**BASE, steps=STEPS, train_data=TRAIN_DATA, eval_data=EVAL_DATA, wandb_group=f"policy-update-{TRAIN_DATA}")
# 第 2 章已跑过同配置的 GRPO 时可以关掉 / untick if you already ran the same GRPO config in chapter 2
RUN_GRPO_BASELINE = True  #@param {type:"boolean"}
if RUN_GRPO_BASELINE:
    arl.train(arl.make_config("grpo", **common, loss="ppo", run_name=f"grpo-{TRAIN_DATA}"))
dapo_dir = arl.train(arl.make_config("dapo", **common, run_name=f"dapo-{TRAIN_DATA}"))
'''),
    code('''
#@title 3.2（可选）消融：每次只关掉一项 / (Optional) ablation: turn off one change at a time
RUN_ABLATION = False  #@param {type:"boolean"}
ablations = {
    "no-dynamic-sampling": dict(dynamic_sampling=False),
    "sample-reduction": dict(reduction="sample"),
    "no-clip-higher": dict(clip_high=1.2),
    "no-soft-overlong": dict(soft_overlong=False),
}
if RUN_ABLATION:
    for name, kw in ablations.items():
        arl.train(arl.make_config("dapo", **{**common, "wandb_group": "dapo-ablation"}, **kw, run_name=f"dapo-{name}"))
'''),
]

CHAPTERS["4"] = [
    header("4", "GSPO", "GSPO",
           "序列级 ratio 与 clip。建议和第 3 章用同一个 `wandb_group` 放在一起比。",
           "Sequence-level ratio and clipping. Use the same `wandb_group` as chapter 3 to compare them side by side."),
    "SETUP",
    code('''
#@title 4.1 GSPO
STEPS = 30  #@param {type:"integer"}
TRAIN_DATA = "gsm8k"  #@param ["gsm8k", "deepmath"]
EVAL_DATA = "gsm8k" if TRAIN_DATA == "gsm8k" else "math500"
gspo_dir = arl.train(arl.make_config("gspo", **BASE, steps=STEPS, train_data=TRAIN_DATA, eval_data=EVAL_DATA,
                                     wandb_group=f"policy-update-{TRAIN_DATA}", run_name=f"gspo-{TRAIN_DATA}"))
'''),
    code('''
#@title 4.2（可选）用 token 级的宽区间做序列级 clip / (Optional) sequence-level clipping with a token-level-wide range
RUN_WIDE = False  #@param {type:"boolean"}
if RUN_WIDE:
    arl.train(arl.make_config("gspo", **BASE, steps=STEPS, train_data=TRAIN_DATA, eval_data=EVAL_DATA,
                              gspo_clip_low=0.2, gspo_clip_high=0.2,
                              wandb_group=f"policy-update-{TRAIN_DATA}", run_name="gspo-wide-clip"))
'''),
]

CHAPTERS["5"] = [
    header("5", "General OPD", "General OPD",
           "student 采样，更大的 teacher 逐 token 打 logprob，reverse KL 作为 advantage。重点看 "
           "`distill/reverse_kl_mean` 与 `eval/math500/accuracy`。",
           "The student samples, a larger teacher scores every token with its logprob, and the reverse KL is the "
           "advantage. Watch `distill/reverse_kl_mean` and `eval/math500/accuracy`."),
    "SETUP",
    code('''
#@title 5.1（推荐）先评一次 teacher，作为上限参考 / (Recommended) evaluate the teacher first as an upper bound
from arl.data import load_rows
from arl.modeling import load_frozen, load_tokenizer
from arl.trainer import evaluate
rows = load_rows("math500", "test", 100, seed=43)
cfg_t = arl.make_config("opd", **{**BASE, "model_name": TEACHER})
teacher = load_frozen(TEACHER, cfg_t.dtype)
print("teacher", TEACHER, evaluate(teacher, load_tokenizer(TEACHER), rows, cfg_t, prefix="teacher/math500"))
del teacher; torch.cuda.empty_cache()
'''),
    code('''
#@title 5.2 OPD：Qwen3-0.6B student ← teacher
STEPS = 30  #@param {type:"integer"}
opd_dir = arl.train(arl.make_config("opd", **{**BASE, "model_name": "Qwen/Qwen3-0.6B"}, teacher_name=TEACHER,
                                    steps=STEPS, wandb_group="distill", run_name="general-opd"))
'''),
]

CHAPTERS["6"] = [
    header("6", "Medical OPD", "Medical OPD",
           "Stage 1 医疗 SFT teacher → Stage 2 Medical OPD → Stage 3 用 SAR 或 IDT 找回通用能力。两个评测集同时看："
           "`eval/ceval_med/accuracy` 与 `eval/ceval_general/accuracy`。",
           "Stage 1 medical SFT teacher → stage 2 Medical OPD → stage 3 recovers general ability with SAR or IDT. "
           "Watch both eval sets: `eval/ceval_med/accuracy` and `eval/ceval_general/accuracy`."),
    "SETUP",
    code('''
#@title Stage 1：医疗 SFT teacher / Medical SFT teacher（LoRA rank 32、lr 1e-4）
MED_TEACHER = "Qwen/Qwen3-1.7B"  #@param ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]
SFT_SAMPLES = 2000  #@param {type:"integer"}
EVAL = "ceval_med,ceval_general"
sft_dir = arl.sft(arl.make_config("sft", **{**BASE, "model_name": MED_TEACHER, "micro_batch_size": 2},
                                  train_limit=SFT_SAMPLES, eval_data=EVAL, eval_size=150,
                                  wandb_group="medical-opd", run_name="med-sft-teacher"))
'''),
    code('''
#@title Stage 2：Medical OPD（fresh 0.6B student ← 医疗 teacher / medical teacher；PPO、rank 16、lr 4e-5）
STEPS = 30  #@param {type:"integer"}
# medical_opd preset = opd + PPO loss + LoRA rank 16；各阶段学习率见 / per-stage learning rates: arl.MEDICAL_LR
student = {**BASE, "model_name": "Qwen/Qwen3-0.6B", "max_new_tokens": 512,
           "eval_data": EVAL, "eval_size": 150, "wandb_group": "medical-opd"}
med_opd_dir = arl.train(arl.make_config("medical_opd", **student, teacher_name=MED_TEACHER, teacher_adapter=sft_dir,
                                        lr=arl.MEDICAL_LR["stage2"], steps=STEPS, run_name="med-opd"))
'''),
    code('''
#@title Stage 3a：SAR —— 从 Stage 2 接着训，teacher = self_base，通用 prompt，lr 5e-6 / continue from stage 2, teacher = self_base, general prompts, lr 5e-6
SAR_STEPS = 20  #@param {type:"integer"}
sar_dir = arl.train(arl.make_config("medical_opd", **student, init_adapter=med_opd_dir, teacher_name="self_base",
                                    train_data="ceval_general_prompts", lr=arl.MEDICAL_LR["sar"],
                                    steps=SAR_STEPS, run_name="med-sar"))
'''),
    code('''
#@title Stage 3b：IDT —— 从头训，奇数步医疗 teacher、偶数步 self_base，lr 1e-5 / from scratch, odd steps medical teacher, even steps self_base, lr 1e-5
RUN_IDT = True  #@param {type:"boolean"}
IDT_STEPS = 40  #@param {type:"integer"}
if RUN_IDT:
    idt_dir = arl.train(arl.make_config("medical_opd", **student, teacher_name=MED_TEACHER, teacher_adapter=sft_dir,
                                        alt_teacher_name="self_base", alt_train_data="ceval_general_prompts",
                                        lr=arl.MEDICAL_LR["idt"], steps=IDT_STEPS, run_name="med-idt"))
'''),
    md("""
在 wandb 里新建一个 **Scatter Plot** 面板：x = `eval/ceval_med/accuracy`，y = `eval/ceval_general/accuracy`，按 run 着色。每个 run 的终点就是它在"医疗—通用"平面上的位置。

In wandb, add a **Scatter Plot** panel with x = `eval/ceval_med/accuracy` and y = `eval/ceval_general/accuracy`, colored by run. The end point of each run is its position on the "medical vs. general" plane.
"""),
]

CHAPTERS["7"] = [
    header("7", "OPSD", "OPSD",
           "teacher = 看过参考解的 step-0 自己（关掉 LoRA 即得），不需要额外模型。和第 5 章用同一个 `distill` group 对比。",
           "Teacher = the step-0 self that has seen the reference solution (just disable LoRA); no extra model needed. "
           "Use the same `distill` group as chapter 5 to compare."),
    "SETUP",
    code('''
#@title 7.1 OPSD
STEPS = 30  #@param {type:"integer"}
opsd_dir = arl.train(arl.make_config("opsd", **BASE, steps=STEPS, wandb_group="distill", run_name="opsd"))
'''),
    code('''
#@title 7.2（可选）去掉特权信息：teacher = 普通的 step-0 自己 / (Optional) no privilege: teacher = the plain step-0 self
RUN_ABLATION = False  #@param {type:"boolean"}
if RUN_ABLATION:
    arl.train(arl.make_config("opsd", **BASE, steps=STEPS, privileged_teacher=False,
                              wandb_group="distill", run_name="opsd-no-privilege"))
'''),
]


def build(repo: str) -> None:
    for n, cells in CHAPTERS.items():
        out: list[dict] = []
        for c in cells:
            if c == "SETUP":
                out += setup_cells(repo, need_gpu=True)
            elif c == "SETUP_CPU":
                out += setup_cells(repo, need_gpu=False)
            else:
                out.append(json.loads(json.dumps(c).replace(PLACEHOLDER, repo)))
        for c in out:
            lines = c["source"].split("\n") if isinstance(c["source"], str) else c["source"]
            c["source"] = [line + "\n" for line in lines[:-1]] + [lines[-1]]
        nb = {"nbformat": 4, "nbformat_minor": 5,
              "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                           "kernelspec": {"name": "python3", "display_name": "Python 3"},
                           "language_info": {"name": "python"}},
              "cells": out}
        path = ROOT / "chapters" / CHAPTER_DIRS[n] / "colab.ipynb"
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", path.relative_to(ROOT))


def replace_repo_links(repo: str) -> None:
    """把中英文 README 与各章 readme 里的占位地址换成真实仓库 / Replace the placeholder URL in all READMEs."""
    docs = [ROOT / "README.md", ROOT / "README_EN.md",
            *sorted((ROOT / "chapters").glob("*/readme.md")), *sorted((ROOT / "chapters").glob("*/readme_en.md"))]
    for path in docs:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if PLACEHOLDER in text:
            path.write_text(text.replace(PLACEHOLDER, repo), encoding="utf-8")
            print("updated links in", path.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=PLACEHOLDER,
                        help="owner/name，例如 / e.g. alice/agentic-rl-colab")
    args = parser.parse_args()
    build(args.repo)
    if args.repo != PLACEHOLDER:
        replace_repo_links(args.repo)
