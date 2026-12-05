"""第 4 章 GSPO：序列级重要性比率与裁剪。
Chapter 4 GSPO: sequence-level importance ratio and clipping.

用法 / Usage: python chapters/04-gspo/train.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("gspo", entry="train")
