from arl.cli import build_parser
from arl.reward import answers_equal, extract_last_boxed, is_correct, soft_overlong_penalty


def test_extract_last_boxed_nested():
    assert extract_last_boxed(r"a \boxed{1} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_last_boxed("no answer") is None


def test_answers_equal():
    assert answers_equal("1,000", "1000")
    assert answers_equal("1/2", r"\frac{1}{2}")
    assert not answers_equal("3", "4")


def test_is_correct_kinds():
    # 中文字符串是故意的：选择题来自中文 C-Eval / Chinese strings are intentional: choice questions come from C-Eval
    assert is_correct(r"so \boxed{7}", dict(kind="gsm8k", answer="7"))
    assert is_correct(r"答案 \boxed{B}", dict(kind="choice", answer="B"))
    assert not is_correct("答案是 C", dict(kind="choice", answer="B"))
    assert is_correct("whatever", dict(kind="medical", answer=None)) is None


def test_soft_overlong():
    assert soft_overlong_penalty(90, 128, 32) == 0.0
    assert soft_overlong_penalty(112, 128, 32) == -0.5
    assert soft_overlong_penalty(200, 128, 32) == -1.0


def test_cli_parses_every_field():
    args = build_parser("grpo").parse_args(["--loss", "cispo", "--steps", "3", "--no-dynamic-sampling",
                                            "--teacher-name", "self_base"])
    assert (args.loss, args.steps, args.dynamic_sampling, args.teacher_name) == ("cispo", 3, False, "self_base")
    assert args.lr is None   # 没传的参数保持 None，交给 preset / unset flags stay None and defer to the preset
