# -*- coding: utf-8 -*-
"""加载 HF 模型与分词器。训练脚本、notebook、示例代码共用这一份。"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_model_and_tokenizer(model_id_or_dir: str,
                            device: str = "cuda:0",
                            attn_implementation: str = "sdpa"):
    """按设备取默认精度：cuda 上 bf16，cpu 上 fp32（bf16 在 CPU 上极慢）。

    attn_implementation 由调用方指定：sdpa 是通用默认，装了 flash-attn 且序列很长时
    换 flash_attention_2。用 .to(device) 而不是 device_map=device——后者要 accelerate，
    训练环境里没装。
    """
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    # 训练时要按 pad 对齐 batch；pad_id 可能是 0，所以判断 None 而不是真假
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer
