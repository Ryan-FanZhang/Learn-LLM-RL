"""模型加载、采样、逐 token logprob。

这三件事在原 PyTRIO 方案里是 create_lora_training_client / sample / compute_logprobs，
这里全部用 transformers + peft 在本地 GPU 上完成。

Model loading, sampling and per-token logprobs. In the original PyTRIO setup these are
create_lora_training_client / sample / compute_logprobs; here they all run locally with transformers + peft.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(name: str = "auto") -> torch.dtype:
    """T4 不支持 bf16，而 fp16 训练 Qwen 容易溢出，所以 T4 上退回 fp32。

    The T4 has no bf16 and fp16 training of Qwen overflows easily, so fall back to fp32 there.
    """
    if name != "auto":
        return getattr(torch, name)
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float32


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _load_base(name: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:  # transformers < 4.56 不认识 dtype= / does not accept dtype=
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    return model.to(device())


def load_policy(cfg):
    """基座 + 可训练 LoRA（或从 cfg.init_adapter 接着训）。

    Base model + trainable LoRA (or continue from cfg.init_adapter).
    """
    from peft import LoraConfig, PeftModel, get_peft_model

    model = _load_base(cfg.model_name, pick_dtype(cfg.dtype))
    if cfg.gradient_checkpointing:
        # transformers v5 起改名为 activation_checkpointing_enable，旧名将在 v6 移除
        # Renamed to activation_checkpointing_enable in transformers v5; the old name goes away in v6
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if cfg.init_adapter:
        return PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
    lora = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=0.0,
                      target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(model, lora)


def load_frozen(name: str, dtype: str = "auto", adapter: str | None = None):
    """只读模型（teacher / 推理）。有 adapter 时合并进权重。

    Frozen model (teacher / inference). An adapter, if given, is merged into the weights.
    """
    model = _load_base(name, pick_dtype(dtype))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def stop_token_ids(tok) -> list[int]:
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end != tok.unk_token_id:
        ids.add(im_end)
    return [i for i in ids if i is not None]


def left_pad(seqs: list[list[int]], pad: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s)
        mask[i, width - len(s):] = 1
    return ids.to(dev), mask.to(dev)


@torch.no_grad()
def generate(model, tok, prompts: list[list[int]], cfg, greedy: bool = False) -> list[dict[str, Any]]:
    """每个 prompt 生成一条 completion，返回 {tokens, truncated}。

    Generate one completion per prompt and return {tokens, truncated}.
    """
    model.eval()
    dev = next(model.parameters()).device
    stop = stop_token_ids(tok)
    outputs: list[dict[str, Any]] = []
    for start in range(0, len(prompts), cfg.gen_batch_size):
        ids, mask = left_pad(prompts[start:start + cfg.gen_batch_size], tok.pad_token_id, dev)
        kwargs = dict(max_new_tokens=cfg.max_new_tokens, pad_token_id=tok.pad_token_id,
                      eos_token_id=stop, use_cache=True)
        if greedy:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
                          top_k=cfg.top_k if cfg.top_k > 0 else None)
        out = model.generate(input_ids=ids, attention_mask=mask, **kwargs)
        for row in out[:, ids.shape[1]:].tolist():
            tokens, truncated = [], True
            for t in row:
                tokens.append(t)
                if t in stop:
                    truncated = False
                    break
            # 去掉 batch 内其它序列结束后补上的 pad / strip padding added after other sequences finished
            if truncated:
                while tokens and tokens[-1] == tok.pad_token_id:
                    tokens.pop()
            outputs.append(dict(tokens=tokens or [stop[0]], truncated=truncated))
    return outputs


def completion_logprobs(model, pairs: list[tuple[list[int], list[int]]]) -> list[torch.Tensor]:
    """对每个 (prompt, completion) 返回 completion 各 token 的 log p（温度 1）。

    整条序列左 padding，于是所有 completion 都结束在最后一个位置；只保留末尾
    max_C + 1 个位置的 logits（logits_to_keep），显存只和 completion 长度有关，与 prompt 无关。

    Return the log p (temperature 1) of every completion token for each (prompt, completion).
    Sequences are left-padded, so every completion ends at the last position; only the last
    max_C + 1 logits are kept (logits_to_keep), so memory scales with completion length, not prompt length.
    """
    dev = next(model.parameters()).device
    ids, mask = left_pad([p + c for p, c in pairs], 0, dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)  # 左 padding 时必须显式给 position_ids / left padding needs explicit position_ids
    max_c = max(len(c) for _, c in pairs)
    try:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                       logits_to_keep=max_c + 1, use_cache=False).logits
    except TypeError:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        logits = logits[:, -(max_c + 1):]
    logits = logits[:, :-1].float()          # 位置 t 的 logits 预测 t+1 的 token / logits at t predict token t+1
    targets = ids[:, -max_c:]
    lp = torch.gather(F.log_softmax(logits, dim=-1), -1, targets.unsqueeze(-1)).squeeze(-1)
    return [lp[i, max_c - len(c):] for i, (_, c) in enumerate(pairs)]


@torch.no_grad()
def batched_logprobs(model, pairs, micro: int) -> list[torch.Tensor]:
    model.eval()
    out: list[torch.Tensor] = []
    for i in range(0, len(pairs), micro):
        out += [t.detach() for t in completion_logprobs(model, pairs[i:i + micro])]
    return out
