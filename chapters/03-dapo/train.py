"""第 3 章 DAPO：clip-higher + token-mean + dynamic sampling + soft overlong。
GRPO 对照：用相同规模运行 chapters/02-grpo/train.py --loss ppo。
Chapter 3 DAPO: clip-higher + token-mean + dynamic sampling + soft overlong.
GRPO baseline: run chapters/02-grpo/train.py --loss ppo at the same scale.

用法 / Usage: python chapters/03-dapo/train.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("dapo", entry="train")
