"""执行每个 colab.ipynb 的代码格，但把训练 / 加载模型换成桩函数。

目的：在本地就发现 notebook 里的参数错误（例如同一个关键字传了两次、preset 名写错），
不用等到 Colab 上跑到那一格才报错。所有可选格（boolean 表单）都会被打开。

Execute every colab.ipynb code cell with training / model loading stubbed out, to catch argument errors
(a keyword passed twice, a misspelled preset) locally instead of on Colab. All optional cells (boolean
form fields) are switched on.
"""

import json
import re
import types
from pathlib import Path

import pytest

import arl

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "chapters").glob("*/colab.ipynb"))
# 跳过：Colab 专属的格子、真正加载模型的格子、以及依赖已加载模型的格子
# Skip: Colab-only cells, cells that really load models, and cells that depend on a loaded model
SKIP_MARKERS = ("google.colab", "arl.modeling", "generate(model", "!python", "!pip")


def _cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if any(m in src for m in SKIP_MARKERS):
            continue
        src = re.sub(r"= False(\s+#@param \{type:\"boolean\"\})", r"= True\1", src)
        out.append(src)
    return out


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.parent.name)
def test_notebook_cells_build_valid_configs(path, monkeypatch):
    built = []

    def fake_run(cfg, *args, **kwargs):
        assert isinstance(cfg, arl.Config)
        built.append(cfg)
        return f"/tmp/{cfg.run_name}"

    monkeypatch.setattr(arl, "train", fake_run)
    monkeypatch.setattr(arl, "sft", fake_run)
    ns = {
        "arl": arl, "os": __import__("os"), "torch": __import__("torch"),
        "wandb": types.SimpleNamespace(log=lambda *a, **k: None),
        "BASE": {"model_name": "Qwen/Qwen3-0.6B", "gen_batch_size": 16, "micro_batch_size": 4,
                 "max_new_tokens": 384, "output_dir": "/tmp/out"},
        "TEACHER": "Qwen/Qwen3-1.7B",
    }
    for src in _cells(path):
        exec(compile(src, str(path), "exec"), ns)
    for cfg in built:
        if cfg.algo in ("opd", "opsd"):
            assert cfg.teacher_name, cfg.run_name


def test_medical_notebook_matches_original_hyperparameters(monkeypatch):
    built = {}
    monkeypatch.setattr(arl, "train", lambda cfg, *a, **k: built.setdefault(cfg.run_name, cfg) and cfg.run_name)
    monkeypatch.setattr(arl, "sft", lambda cfg, *a, **k: built.setdefault(cfg.run_name, cfg) and cfg.run_name)
    ns = {"arl": arl, "BASE": {"model_name": "Qwen/Qwen3-0.6B", "max_new_tokens": 384, "output_dir": "/tmp"},
          "TEACHER": "Qwen/Qwen3-1.7B"}
    for src in _cells(ROOT / "chapters/06-medical-opd/colab.ipynb"):
        exec(src, ns)
    assert (built["med-sft-teacher"].lora_rank, built["med-sft-teacher"].lr) == (32, 1e-4)
    for name, lr in [("med-opd", 4e-5), ("med-sar", 5e-6), ("med-idt", 1e-5)]:
        cfg = built[name]
        assert (cfg.algo, cfg.loss, cfg.lora_rank, cfg.lr) == ("opd", "ppo", 16, lr), name
    assert built["med-sar"].teacher_name == "self_base" and built["med-sar"].init_adapter == "med-opd"
    assert built["med-idt"].alt_teacher_name == "self_base"
