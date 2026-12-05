"""arl：agentic-rl-colab 的共享训练库。
arl: the training library shared by every chapter of agentic-rl-colab.

    from arl import make_config, train, sft, gpu_defaults
    cfg = make_config("grpo", **gpu_defaults(), loss="ppo", steps=30)
    train(cfg)
"""

from .config import MEDICAL_LR, PRESETS, Config, gpu_defaults, make_config, teacher_default
from .trainer import evaluate, sft, train

__all__ = ["Config", "PRESETS", "MEDICAL_LR", "make_config", "gpu_defaults", "teacher_default", "train", "sft", "evaluate"]
