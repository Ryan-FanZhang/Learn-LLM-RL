"""把 Config 的每个字段自动变成命令行参数，各章节 train.py 只需一行 run_cli("grpo")。

Turn every Config field into a command-line flag, so each chapter's train.py is just run_cli("grpo").
"""

from __future__ import annotations

import argparse
import typing
from dataclasses import fields

from .config import Config, gpu_defaults, make_config, teacher_default


def _arg_type(tp):
    """`str | None` → str；其余原样返回。

    `str | None` → str; anything else is returned unchanged.
    """
    args = typing.get_args(tp)
    if args and type(None) in args:
        return next(a for a in args if a is not type(None))
    return tp


def build_parser(algo: str) -> argparse.ArgumentParser:
    preset = make_config(algo)
    hints = typing.get_type_hints(Config)
    parser = argparse.ArgumentParser(description=f"{algo} on a single GPU (wandb logging)")
    parser.add_argument("--auto-gpu", action=argparse.BooleanOptionalAction, default=True,
                        help="按显存自动选模型与 batch 规模（显式传入的参数优先）/ "
                             "pick model and batch size from GPU memory (explicit flags win)")
    for f in fields(Config):
        if f.name in ("algo", "extra"):
            continue
        tp = _arg_type(hints[f.name])
        flag = "--" + f.name.replace("_", "-")
        default = getattr(preset, f.name)
        if tp is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None,
                                help=f"default: {default}")
        else:
            parser.add_argument(flag, type=tp, default=None, help=f"default: {default}")
    return parser


def run_cli(algo: str, entry: str = "train") -> str:
    from . import trainer

    args = vars(build_parser(algo).parse_args())
    auto = args.pop("auto_gpu")
    given = {k: v for k, v in args.items() if v is not None}
    base = gpu_defaults() if auto else {}
    if auto and algo == "opd":
        base["teacher_name"] = teacher_default()
    cfg = make_config(algo, **{**base, **given})
    print(cfg)
    return trainer.sft(cfg) if entry == "sft" else trainer.train(cfg)
