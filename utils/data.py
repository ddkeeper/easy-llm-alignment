# -*- coding: utf-8 -*-
"""数据集读取。目前只有 GSM8K，训练脚本与 prompting 基线共用。"""

import json


def load_gsm8k(path) -> list[dict]:
    """读 jsonl，返回 [{"question": str, "gold": str}]。

    原始 answer 是 "{rationale} #### {answer}"，打分只要最后那个答案，
    所以按最后一个 #### 切开再 strip。
    """
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            examples.append(
                {
                    "question": record["question"],
                    "gold": record["answer"].rsplit("####", 1)[-1].strip(),
                }
            )
    return examples
