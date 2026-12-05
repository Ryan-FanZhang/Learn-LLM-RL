"""第 6 章 Medical OPD · Stage 1：在 medical-o1-reasoning-SFT(zh) 上 LoRA SFT 出医疗 teacher。
Chapter 6 Medical OPD · stage 1: LoRA SFT a medical teacher on medical-o1-reasoning-SFT (zh).

用法 / Usage: python chapters/06-medical-opd/sft.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("sft", entry="sft")
