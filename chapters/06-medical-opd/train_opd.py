"""第 6 章 Medical OPD · Stage 2/3 与 IDT：用医疗 teacher（或 self_base）蒸馏 student。
Chapter 6 Medical OPD · stage 2/3 and IDT: distill the student from the medical teacher (or self_base).

用法 / Usage: python chapters/06-medical-opd/train_opd.py --help
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from arl.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli("medical_opd", entry="train")
