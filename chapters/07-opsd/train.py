"""第 7 章 OPSD：teacher = step-0 的自己 + 参考解。

用法：python chapters/07-opsd/train.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("opsd", entry="train")
