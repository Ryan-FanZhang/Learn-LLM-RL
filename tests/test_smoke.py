"""端到端冒烟测试：真实下载 Qwen3-0.6B，在 CPU 上把每个算法跑 1~2 步。

默认跳过（要下载 ~1.5GB 模型、跑几分钟）。运行：ARL_SLOW=1 pytest tests/test_smoke.py -s

End-to-end smoke tests: download the real Qwen3-0.6B and run every algorithm for 1-2 steps on CPU.
Skipped by default (~1.5GB download, a few minutes). Run: ARL_SLOW=1 pytest tests/test_smoke.py -s
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not os.environ.get("ARL_SLOW"), reason="set ARL_SLOW=1 to run")

MODEL = "Qwen/Qwen3-0.6B"
SMALL = dict(model_name=MODEL, steps=2, prompts_per_step=2, group_size=2, max_new_tokens=24, gen_batch_size=4,
             micro_batch_size=2, eval_every=2, log_samples_every=1, lora_rank=8, lora_alpha=16, wandb_mode="offline")
GSM = [dict(kind="gsm8k", question="Tom has 3 apples and buys 4 more. How many apples?", answer="7")] * 4
MATH = [dict(kind="math", question="What is 2+3?", answer="5", solution="2+3=5, so \\boxed{5}")] * 4
# 医疗样例是中文的，与真实数据一致 / the medical sample is Chinese, like the real data
MED = [dict(kind="medical", question="感冒发烧应该注意什么？", answer=None, solution="多休息，多喝水。", cot="")] * 4
CHOICE = [dict(kind="choice", question="1+1=?\nA. 1\nB. 2\nC. 3\nD. 4", answer="B")] * 2


def test_logprob_alignment():
    from arl import make_config
    from arl.data import prompt_ids
    from arl.modeling import completion_logprobs, load_policy, load_tokenizer

    cfg = make_config("grpo", model_name=MODEL, lora_rank=8)
    tok, model = load_tokenizer(MODEL), load_policy(cfg)
    model.eval()
    p1, p2 = prompt_ids(tok, GSM[0]), prompt_ids(tok, MATH[0])
    c1, c2 = tok.encode(" 3+4=7, \\boxed{7}", add_special_tokens=False), tok.encode("5", add_special_tokens=False)
    with torch.no_grad():
        got = completion_logprobs(model, [(p1, c1), (p2, c2)])
        for p, c, g in [(p1, c1, got[0]), (p2, c2, got[1])]:
            logits = model(input_ids=torch.tensor([p + c])).logits[0, len(p) - 1:-1].float()
            ref = logits.log_softmax(-1).gather(-1, torch.tensor(c).unsqueeze(-1)).squeeze(-1)
            assert torch.allclose(ref, g, atol=1e-3)


@pytest.mark.parametrize("algo,extra", [("grpo", dict(loss="ppo")), ("grpo", dict(loss="cispo")),
                                        ("dapo", dict(overlong_cache=8)), ("gspo", {})])
def test_rl(tmp_path, algo, extra):
    from arl import make_config, train

    out = train(make_config(algo, **SMALL, **extra, output_dir=str(tmp_path)), train_rows=GSM, eval_sets={"t": GSM[:2]})
    assert os.path.isdir(out)


def test_opsd_and_opd(tmp_path):
    from arl import make_config, train

    train(make_config("opsd", **{**SMALL, "group_size": 1}, output_dir=str(tmp_path)), train_rows=MATH, eval_sets={})
    train(make_config("opd", **SMALL, teacher_name=MODEL, output_dir=str(tmp_path)), train_rows=MATH, eval_sets={})


def test_medical_pipeline(tmp_path):
    from arl import make_config, sft, train

    teacher = sft(make_config("sft", **SMALL, sft_max_length=96, sft_batch_size=2, output_dir=str(tmp_path),
                              run_name="sft"), train_rows=MED, eval_sets={"c": CHOICE})
    # medical_opd preset：PPO loss + 逐 token reverse-KL advantage + LoRA rank 16
    # medical_opd preset: PPO loss + per-token reverse-KL advantage + LoRA rank 16
    student = train(make_config("medical_opd", **SMALL, teacher_name=MODEL, teacher_adapter=teacher,
                                output_dir=str(tmp_path), run_name="stage2"), train_rows=MED, eval_sets={"c": CHOICE})
    # Stage 3 / IDT：从 stage2 的 LoRA 接着训，偶数步换 self_base teacher + 通用 prompt
    # Stage 3 / IDT: continue from the stage-2 LoRA; even steps use the self_base teacher + general prompts
    train(make_config("medical_opd", **SMALL, init_adapter=student, teacher_name=MODEL, teacher_adapter=teacher,
                      alt_teacher_name="self_base", output_dir=str(tmp_path), run_name="idt"),
          train_rows=MED, eval_sets={}, alt_rows=CHOICE)
