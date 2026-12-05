"""训练循环：rollout → 多次 minibatch 更新 → 评测 → wandb。

Training loop: rollout → several minibatch updates → evaluation → wandb.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict
from typing import Any

import torch

from . import losses
from .data import infinite, load_eval_sets, load_rows, prompt_ids
from .modeling import completion_logprobs, generate, load_frozen, load_policy, load_tokenizer, pick_dtype
from .reward import extract_last_boxed, is_correct
from .rollout import distill_rollout, rl_rollout

# ---------------------------------------------------------------------------
# 一次参数更新 / one policy update
# ---------------------------------------------------------------------------


def update_policy(model, optimizer, samples: list[dict[str, Any]], cfg, norm_seqs: int | None = None) -> dict[str, float]:
    """一批 rollout 拆成 num_minibatches 次 optimizer step。

    第 1 个 minibatch 时 π_θ = π_old，ratio ≡ 1；从第 2 个开始策略已经被更新过，ratio 偏离 1，clip 才起作用。
    原仓库每个 step 只做一次更新（等价于 num_minibatches=1）。

    Split one rollout batch into num_minibatches optimizer steps. In the first minibatch π_θ = π_old and
    ratio ≡ 1; from the second one on the policy has already moved, the ratio drifts from 1 and clipping
    starts to matter. The original repo does one update per step (equivalent to num_minibatches=1).
    """
    model.train()
    stats: dict[str, list[torch.Tensor]] = {}
    order = list(range(len(samples)))
    random.shuffle(order)
    n_mb = max(1, min(cfg.num_minibatches, len(samples)))
    trainable = [p for p in model.parameters() if p.requires_grad]
    losses_, grad_norms = [], []
    for mb in range(n_mb):
        batch = [samples[i] for i in order[mb::n_mb]]
        n_tok = sum(len(s["completion"]) for s in batch)
        n_seq = len(batch) if norm_seqs is None else max(len(batch), round(norm_seqs / n_mb))
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(0, len(batch), cfg.micro_batch_size):
            micro = batch[i:i + cfg.micro_batch_size]
            new_lps = completion_logprobs(model, [(s["prompt"], s["completion"]) for s in micro])
            loss = 0.0
            for s, new_lp in zip(micro, new_lps):
                obj, seq_level, st = losses.sample_objective(new_lp, s["old_lp"], s["adv"], cfg)
                loss = loss + losses.reduce(obj, seq_level, cfg.reduction, n_seq, n_tok)
                for k, v in st.items():
                    stats.setdefault(k, []).append(v.float().reshape(-1))
            loss.backward()
            total += float(loss.detach())
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)))
        optimizer.step()
        losses_.append(total)
    out = {"train/loss": sum(losses_) / len(losses_), "train/grad_norm": sum(grad_norms) / len(grad_norms),
           "train/optimizer_steps": n_mb}
    for k, v in stats.items():
        name = "train/ratio_mean" if k == "ratio" else f"train/{k}_fraction"
        out[name] = float(torch.cat(v).mean())
    return out


# ---------------------------------------------------------------------------
# 评测 / evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model, tok, rows: list[dict[str, Any]], cfg, prefix: str = "eval") -> dict[str, float]:
    """greedy 解码，统计正确率 / \\boxed 格式率 / 平均长度。

    Greedy decoding; report accuracy / \\boxed format rate / mean length.
    """
    if not rows:
        return {}
    outs = generate(model, tok, [prompt_ids(tok, r, cfg.enable_thinking) for r in rows], cfg, greedy=True)
    correct = boxed = length = 0
    for r, o in zip(rows, outs):
        text = tok.decode(o["tokens"], skip_special_tokens=True)
        correct += bool(is_correct(text, r))
        boxed += extract_last_boxed(text) is not None
        length += len(o["tokens"])
    n = len(rows)
    return {f"{prefix}/accuracy": correct / n, f"{prefix}/format_rate": boxed / n, f"{prefix}/avg_len": length / n}


def evaluate_all(model, tok, eval_sets, cfg) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, rows in eval_sets.items():
        out.update(evaluate(model, tok, rows, cfg, prefix=f"eval/{name}"))
    return out


# ---------------------------------------------------------------------------
# wandb
# ---------------------------------------------------------------------------


def init_wandb(cfg):
    import wandb

    name = cfg.run_name or f"{cfg.algo}-{cfg.loss}-{cfg.model_name.split('/')[-1]}"
    kwargs = dict(mode=cfg.wandb_mode) if cfg.wandb_mode else {}
    run = wandb.init(project=cfg.wandb_project, name=name, group=cfg.wandb_group,
                     config={**asdict(cfg), "dtype_resolved": str(pick_dtype(cfg.dtype)),
                             "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"},
                     tags=[cfg.algo, cfg.loss, cfg.model_name.split("/")[-1]], **kwargs)
    wandb.define_metric("step")
    wandb.define_metric("*", step_metric="step")
    return run


def _resolve_teacher(name: str | None, adapter: str | None, cfg):
    """返回 (teacher 模型或 None)；None 代表 self_base。

    Return the teacher model, or None meaning self_base.
    """
    if name in (None, "self_base"):
        return None
    return load_frozen(name, cfg.dtype, adapter)


def _free_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 主入口：RL 与蒸馏 / main entry: RL and distillation
# ---------------------------------------------------------------------------


def train(cfg, train_rows=None, eval_sets=None, alt_rows=None) -> str:
    """跑完一次实验，返回保存的 LoRA 目录。

    Run one experiment and return the saved LoRA directory.
    """
    import wandb

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    tok = load_tokenizer(cfg.model_name)
    if train_rows is None:
        train_rows = load_rows(cfg.train_data, "train", cfg.train_limit, cfg.seed)
    if eval_sets is None:
        eval_sets = load_eval_sets(cfg.eval_data, cfg.eval_size, cfg.seed + 1)
    distill = cfg.algo in ("opd", "opsd")
    interleave = distill and cfg.alt_teacher_name is not None
    if interleave and alt_rows is None:
        alt_rows = load_rows(cfg.alt_train_data or cfg.train_data, "train", cfg.train_limit, cfg.seed + 2)
    print(f"[{cfg.algo}] train rows {len(train_rows)} | eval {{{', '.join(f'{k}: {len(v)}' for k, v in eval_sets.items())}}}")

    model = load_policy(cfg)
    teacher = _resolve_teacher(cfg.teacher_name, cfg.teacher_adapter, cfg) if distill else None
    alt_teacher = _resolve_teacher(cfg.alt_teacher_name, cfg.alt_teacher_adapter, cfg) if interleave else None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr,
                                  betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
    run = init_wandb(cfg)
    save_dir = os.path.join(cfg.output_dir, run.name)
    it = infinite(train_rows, cfg.seed)
    alt_it = infinite(alt_rows, cfg.seed + 2) if interleave else None
    table_rows: list[list[Any]] = []

    if cfg.eval_every and eval_sets:
        m = evaluate_all(model, tok, eval_sets, cfg)
        wandb.log({"step": 0, **m})
        print("step 0", {k: round(v, 4) for k, v in m.items()})

    t_start = time.time()
    for step in range(1, cfg.steps + 1):
        t0 = time.time()
        norm = None
        if distill:
            use_alt = interleave and step % 2 == 0
            samples, metrics = distill_rollout(model, alt_teacher if use_alt else teacher, tok,
                                               alt_it if use_alt else it, cfg, privileged=cfg.privileged_teacher)
            if interleave:
                metrics["distill/teacher_id"] = int(use_alt)
                metrics[f"distill/reverse_kl_teacher{int(use_alt)}"] = metrics["distill/reverse_kl_mean"]
        else:
            samples, metrics = rl_rollout(model, tok, it, cfg)
            if cfg.algo == "gspo":  # 退化组的零目标仍计入分母（与原仓库 gspo/loss.py 一致）
                # degenerate groups still count in the denominator (as in the original gspo/loss.py)
                norm = metrics["rollout/sampled_groups"] * cfg.group_size
        t_rollout = time.time() - t0
        if samples:
            metrics.update(update_policy(model, optimizer, samples, cfg, norm_seqs=norm))
        else:
            print(f"step {step}: 所有 group 都退化（全对或全错），跳过更新 / all groups degenerate (all right or all wrong), skipping update")
        if torch.cuda.is_available():
            metrics["sys/max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
            _free_cuda()
        metrics.update({"step": step, "time/rollout_s": t_rollout, "time/step_s": time.time() - t0,
                        "time/elapsed_min": (time.time() - t_start) / 60})
        if cfg.eval_every and eval_sets and (step % cfg.eval_every == 0 or step == cfg.steps):
            metrics.update(evaluate_all(model, tok, eval_sets, cfg))
        if cfg.log_samples_every and samples and step % cfg.log_samples_every == 0:
            s = samples[0]
            table_rows.append([step, s["question"][:500], s["text"][:2000], s["reward"]])
            metrics["samples"] = wandb.Table(columns=["step", "question", "completion", "reward"], data=table_rows)
        wandb.log(metrics)
        keys = ("rollout/reward_mean", "rollout/accuracy", "rollout/frac_degenerate", "distill/reverse_kl_mean",
                "train/loss", "train/clip_fraction", "time/step_s")
        brief = {k.split("/")[-1]: round(metrics[k], 4) for k in keys if k in metrics}
        brief.update({k: round(v, 4) for k, v in metrics.items() if k.endswith("/accuracy") and k.startswith("eval")})
        print(f"step {step}/{cfg.steps}", brief)

    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    run.summary["adapter_dir"] = save_dir
    run.finish()
    del model, teacher, alt_teacher, optimizer
    _free_cuda()
    print("saved LoRA ->", save_dir)
    return save_dir


# ---------------------------------------------------------------------------
# SFT（Medical OPD 的 teacher）/ SFT (the Medical OPD teacher)
# ---------------------------------------------------------------------------


def sft(cfg, train_rows=None, eval_sets=None) -> str:
    """LoRA SFT：只对 assistant 部分算 token 平均 cross-entropy。

    LoRA SFT: token-averaged cross-entropy on the assistant part only.
    """
    import wandb

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    tok = load_tokenizer(cfg.model_name)
    rows = train_rows if train_rows is not None else load_rows(cfg.train_data, "train", cfg.train_limit, cfg.seed)
    if eval_sets is None:
        eval_sets = load_eval_sets(cfg.eval_data, cfg.eval_size, cfg.seed + 1)
    model = load_policy(cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    run = init_wandb(cfg)
    end = tok.convert_tokens_to_ids("<|im_end|>")

    def encode(r):
        p = prompt_ids(tok, r, cfg.enable_thinking)
        body = (f"<think>\n{r['cot']}\n</think>\n\n" if cfg.sft_include_cot else "") + r["solution"]
        room = max(1, cfg.sft_max_length - len(p) - 1)
        return p, tok.encode(body, add_special_tokens=False)[:room] + [end]

    if eval_sets:
        wandb.log({"step": 0, **evaluate_all(model, tok, eval_sets, cfg)})
    total_steps = cfg.sft_epochs * math.ceil(len(rows) / cfg.sft_batch_size)
    step = 0
    for _ in range(cfg.sft_epochs):
        random.shuffle(rows)
        for i in range(0, len(rows), cfg.sft_batch_size):
            model.train()
            batch = [encode(r) for r in rows[i:i + cfg.sft_batch_size]]
            n_tok = sum(len(c) for _, c in batch)
            optimizer.zero_grad(set_to_none=True)
            loss_val = 0.0
            for j in range(0, len(batch), cfg.micro_batch_size):
                lps = completion_logprobs(model, batch[j:j + cfg.micro_batch_size])
                loss = -sum(lp.sum() for lp in lps) / n_tok
                loss.backward()
                loss_val += float(loss.detach())
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm))
            optimizer.step()
            step += 1
            m = {"step": step, "sft/loss": loss_val, "sft/grad_norm": gn, "sft/tokens": n_tok}
            if cfg.eval_every and eval_sets and (step % cfg.eval_every == 0 or step == total_steps):
                m.update(evaluate_all(model, tok, eval_sets, cfg))
            wandb.log(m)
            if step % 10 == 0 or step == total_steps:
                print(f"sft step {step}/{total_steps} loss {loss_val:.4f}",
                      {k: round(v, 4) for k, v in m.items() if k.endswith("accuracy")})
    save_dir = os.path.join(cfg.output_dir, run.name)
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    run.summary["adapter_dir"] = save_dir
    run.finish()
    del model, optimizer
    _free_cuda()
    print("saved LoRA ->", save_dir)
    return save_dir
