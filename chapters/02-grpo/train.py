"""第 2 章 GRPO：GSM8K 上比较 importance_sampling / ppo / cispo 三种 loss。
Chapter 2 GRPO: compare the importance_sampling / ppo / cispo losses on GSM8K.

用法 / Usage: python chapters/02-grpo/train.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("grpo", entry="train")
