"""第 5 章 General OPD：student 采样、外部 teacher 逐 token 打分、reverse KL 作 advantage。

用法：python chapters/05-general-opd/train.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("opd", entry="train")
