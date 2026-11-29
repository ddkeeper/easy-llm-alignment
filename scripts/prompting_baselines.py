# -*- coding: utf-8 -*-
"""2.4 实验：在 GSM8K 上评估 OLMo-2-0425-1B 的三种提示词。

每种提示词跑一遍测试集，逐条打分，统计三类输出：
    (1, 1) 格式对、答案也对
    (1, 0) 格式对、答案错
    (0, 0) 格式就不对，压根没解析出答案
后两类按分组写进 review.md，方便人工翻看「到底是真答错，还是没被解析出来」。

vLLM 只能跑在 Linux / WSL，Windows 上要连远程服务，见 README「实验」。
运行（在仓库根目录下）：python scripts/prompting_baselines.py
"""

import json
import sys
from pathlib import Path

# 公共模块在根目录的 utils/ 下，加进搜索路径才 import 得到
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.data import load_gsm8k
from utils.prompts import MODES, load_prompt, sampling_params
from utils.vllm_utils import VLLMServer

# ---------------------------------- 配置 ----------------------------------
MODEL_ID = "allenai/OLMo-2-0425-1B"

LAUNCH_SERVER = False  # True = 本机拉起 vLLM（仅 Linux）；False = 连已经跑着的服务
HOST = "127.0.0.1"
PORT = 8000  # vLLM 服务端口，与启动命令里的 --port 一致；客户端跨机直连时填服务端的端口
GPU = 0  # 只在 LAUNCH_SERVER=True 时生效

MAX_TOKENS = 512  # 文档 3.4
TEMPERATURE = 1.0  # 文档 3.4（top-p 用 vLLM 默认的 1.0）
SEED = 0

BATCH_SIZE = 64  # 每次 HTTP 请求塞多少条 prompt，只决定分块，不影响返回顺序
NUM_EXAMPLES = None  # 调试时填个小数字；None = 跑完整测试集 1319 条
REVIEW_LIMIT = 50  # review.md 里每类列多少条

DATA_DIR = _ROOT / "data" / "gsm8k"
OUTPUT_DIR = _ROOT / "outputs" / "prompting_baselines_try" # 结果输出的根目录
# --------------------------------------------------------------------------


def summarize(rows) -> dict:
    """三分类计数、准确率、平均生成长度。作业要你实现的就是这个函数。

    文档 3.3 规定不给 partial credit，total reward 就等于 answer reward，
    所以准确率的分子是 answer_reward == 1 的条数，分母是全部条数。
    """
    num_fmt1_ans1 = sum(r["format_reward"] == 1 and r["answer_reward"] == 1 for r in rows)
    num_fmt1_ans0 = sum(r["format_reward"] == 1 and r["answer_reward"] == 0 for r in rows)
    num_fmt0_ans0 = sum(r["format_reward"] == 0 and r["answer_reward"] == 0 for r in rows)
    return {
        "num_fmt1_ans1": num_fmt1_ans1,
        "num_fmt1_ans0": num_fmt1_ans0,
        "num_fmt0_ans0": num_fmt0_ans0,
        "accuracy": num_fmt1_ans1 / len(rows) if rows else 0.0,
        "average_num_tokens": sum(r["num_tokens"] for r in rows) / len(rows) if rows else 0.0,
        "num_truncated": sum(r["finish_reason"] == "length" for r in rows),
    }


def save(mode, rows) -> None:
    """全量写 all.jsonl 给程序读；两类待复查的样本按分组写进 review.md 给人眼读。"""
    out_dir = OUTPUT_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "all.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    groups = [
        ("格式对、答案错", [r for r in rows if (r["format_reward"], r["answer_reward"]) == (1, 0)]),
        ("格式没解析出来", [r for r in rows if r["format_reward"] == 0]),
    ]
    lines = [f"# {mode}", "", f"共 {len(rows)} 条", ""]
    for title, group in groups:
        lines += [f"## {title}（{len(group)} 条，下面列前 {min(REVIEW_LIMIT, len(group))} 条）", ""]
        for row in group[:REVIEW_LIMIT]:
            lines += [f"### gold={row['gold']} · tokens={row['num_tokens']} · {row['finish_reason']}", ""]
            lines += ["**Question**", "", "> " + row["question"].replace("\n", " "), "", "**Response**", ""]
            body = row["response"].splitlines() or ["(空输出)"]
            # 缩进 4 空格 = markdown 代码块，回答里带任何符号都不会破坏排版
            lines += ["    " + ln if ln.strip() else "    " for ln in body]
            lines += ["", "---", ""]
    (out_dir / "review.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    examples = load_gsm8k(DATA_DIR / "test.jsonl")
    if NUM_EXAMPLES is not None:
        examples = examples[:NUM_EXAMPLES]
    print(f"测试集：{len(examples)} 条")

    server = VLLMServer(
        model_id=MODEL_ID,
        host=HOST,
        port=PORT,
        gpu=GPU,
        seed=SEED,
        launch_server=LAUNCH_SERVER,
    )
    server.start()

    summary = {}
    try:
        for mode, cfg in MODES.items():
            # 1. 拼提示词。模板里只有 {question} 一个占位符，用 format；
            #    不能用 replace——r1_zero 正文里有 "The User asks a question"，会被一起换掉
            template = load_prompt(mode)
            prompts = [template.format(question=ex["question"]) for ex in examples]

            # 2. 生成。只采一条，n=1；stop 由 mode 决定，question_only 不加
            params = sampling_params(mode, MAX_TOKENS, TEMPERATURE, SEED, n=1)
            completions = server.generate_completions(prompts, params, BATCH_SIZE)
            assert len(completions) == len(prompts)  # 返回顺序与 prompts 一一对应

            # 3. 打分：格式和答案各拿一个 reward，total 等于 answer（不给 partial credit）
            rows = [
                {
                    "question": ex["question"],
                    "gold": ex["gold"],
                    "response": c.text,
                    "finish_reason": c.finish_reason,
                    "num_tokens": len(c.token_ids),
                    **cfg["reward_fn"](c.text, ex["gold"]),
                }
                for ex, c in zip(examples, completions)
            ]

            save(mode, rows)
            summary[mode] = summarize(rows)
            print(f"{mode}: {summary[mode]}")
    finally:
        server.stop()

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n结果目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
