"""第 5 章 General OPD：student 采样、外部 teacher 逐 token 打分、reverse KL 作 advantage。
Chapter 5 General OPD: the student samples, an external teacher scores every token, reverse KL is the advantage.

用法 / Usage: python chapters/05-general-opd/train.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("opd", entry="train")
