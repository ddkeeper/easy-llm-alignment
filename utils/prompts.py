# -*- coding: utf-8 -*-
"""提示词模板与采样参数：提示词实验、GRPO 训练和后续实验共用这一份。

一个 mode 对应一份模板和一个打分函数，两边都按 mode 取，加新模板只改这里。
"""

from pathlib import Path

from utils.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"

# 三份模板的差别只在有没有 few-shot 示例；判分口径只有两种：从 \boxed{} 里抠答案，
# 或者看 <think> / <answer> 标签。
MODES = {
    "question_only": {"template": "question_only.prompt", "reward_fn": question_only_reward_fn},
    "r1_zero": {"template": "r1_zero.prompt", "reward_fn": r1_zero_reward_fn},
    "r1_zero_three_shot": {"template": "r1_zero_three_shot_gsm8k.prompt",
                           "reward_fn": r1_zero_reward_fn},
}


def load_prompt(mode: str) -> str:
    """读出一份模板的全文，调用方自己 .format(question=...)。

    用 str.format 而不是 str.replace：r1_zero 正文里含有 "question" 字样，
    replace 会把正文一起换掉。
    """
    return (PROMPT_DIR / MODES[mode]["template"]).read_text(encoding="utf-8")


def sampling_params(mode: str, max_tokens: int, temperature: float, seed: int, n: int) -> dict:
    """一次请求的采样参数；n 是每个 prompt 采几条（GRPO 里等于 group_size）。

    question_only 不要求输出 </answer>，加 stop 会把正常回答截断；
    r1_zero 一族要求以 </answer> 收尾，截到这里就停，省掉后面的废话。
    """
    params = {"max_tokens": max_tokens, "temperature": temperature, "seed": seed, "n": n}
    if mode.startswith("r1_zero"):
        params["stop"] = ["</answer>"]
        params["include_stop_str_in_output"] = True
    return params
