"""第二章 3.2 节的 GRPO 实现：分词、对数概率、四个损失组件、单步训练。

notebooks/3_grpo/ 里的示范代码与 scripts/grpo_train.py 都用这里的实现；
每个函数的签名与 CS336 作业五 4.2 节给出的接口一致。
"""
from __future__ import annotations

import math
from typing import Callable, Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from torch.nn.utils import clip_grad_norm_
from transformers import PreTrainedModel, PreTrainedTokenizer


# =====================================================================
# 3.2.1 加载模型与分词
# =====================================================================
def tokenize_prompt_and_output(prompt_strs: list[str],
                               output_strs: list[str],
                               tokenizer: PreTrainedTokenizer) -> dict[str, torch.Tensor]:
    """把 prompt 与回答分别分词后首尾相接，返回错开一格的输入、标签与回答掩码。

    prompt_strs: list[str]  长度 batch_size，一批 prompt 文本
    output_strs: list[str]  长度 batch_size，对应的回答文本
    tokenizer: PreTrainedTokenizer  预训练分词器
    returns dict，含 input_ids、labels、response_mask 三个键，形状都是
            (batch_size, max_len - 1)；max_len 是本批最长那条「prompt + 回答」的 token 数
    """
    # 两个列表长度不一致时 zip 会静默截断，先拦一下
    assert len(prompt_strs) == len(output_strs), "prompt 和回答必须一一对应"

    # 两段文本分别分词，都不加特殊 token——拼接处不插 EOS、BOS 或分隔符。
    # tokenizer 一次吃一个列表，比逐条调用 encode 少很多次 Python 开销
    prompt_ids = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    output_ids = tokenizer(output_strs, add_special_tokens=False)["input_ids"]

    # 以最长的一条为准，短的在末尾补 pad；pad 只加在整条序列尾巴上
    max_len = max(len(p) + len(o) for p, o in zip(prompt_ids, output_ids))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    complete_ids, response_mask = [], []
    for p, o in zip(prompt_ids, output_ids):
        pad_len = max_len - len(p) - len(o)
        complete_ids.append(p + o + [pad_id] * pad_len)
        # 与拼接后的序列逐位对齐：prompt 段 0、回答段 1、padding 段 0
        response_mask.append([0] * len(p) + [1] * len(o) + [0] * pad_len)

    complete_ids = torch.tensor(complete_ids)                      # (batch_size, max_len)
    response_mask = torch.tensor(response_mask, dtype=torch.bool)  # (batch_size, max_len)

    # 错开一格：input 取前 max_len-1 个，label 取后 max_len-1 个；mask 与 labels 对齐
    return {
        "input_ids": complete_ids[:, :-1],      # (batch_size, max_len - 1)
        "labels": complete_ids[:, 1:],          # (batch_size, max_len - 1)
        "response_mask": response_mask[:, 1:],  # (batch_size, max_len - 1)
    }


def get_response_log_probs(model: PreTrainedModel,
                          input_ids: torch.Tensor,
                          labels: torch.Tensor,
                          return_token_entropy: bool = False) -> dict[str, torch.Tensor]:
    """计算每个位置上真实 token 的条件对数概率，可选返回逐 token 熵。

    model: PreTrainedModel  已经放到正确设备上的因果语言模型
    input_ids: (batch_size, sequence_length)  输入 token
    labels: (batch_size, sequence_length)  与 input_ids 错开一格的标签
    return_token_entropy: bool  为 True 时额外返回逐 token 熵
    returns dict，log_probs 形状 (batch_size, sequence_length)；
            开关打开时还有同形状的 token_entropy
    """
    logits = model(input_ids).logits   # (batch_size, sequence_length, vocab_size)

    # bf16 的尾数只有 8 位，log 概率这种量级到十几的负数会丢掉 1e-2 量级的精度，
    # 而它接下来要参与乘法和求导，所以先升到 float32 再算
    log_probs_all = F.log_softmax(logits.float(), dim=-1)   # (B, S, V)

    # 每个位置上真实 token 的对数概率：沿词表维按 labels 取值
    log_probs = log_probs_all.gather(-1, labels.unsqueeze(-1)).squeeze(-1)   # (B, S)

    result = {"log_probs": log_probs}
    if return_token_entropy:
        # 熵 H = -Σ_v p_v log p_v，其中 p_v 就是 softmax 之后的分量，即 exp(log_softmax)
        result["token_entropy"] = -(log_probs_all.exp() * log_probs_all).sum(dim=-1)   # (B, S)
    return result


# =====================================================================
# 3.2.3 GRPO 组件
# =====================================================================
def compute_rollout_rewards(reward_fn: Callable[[str, str], dict[str, float]],
                            rollout_responses: list[str],
                            repeated_ground_truths: list[str]) -> tuple[torch.Tensor, dict[str, float]]:
    """逐条给 rollout 打分，返回未归一化的奖励与可记录的统计量。

    reward_fn: Callable[[str, str], dict]  打分函数，返回含 reward、format_reward、
            answer_reward 三个键的字典
    rollout_responses: list[str]  长度 rollout_batch_size，模型采样出的回答
    repeated_ground_truths: list[str]  同样长度，每个 prompt 的标答重复 group_size 次
    returns (raw_rewards, metadata)：前者形状 (rollout_batch_size,)，后者至少含整批的
            平均总奖励与平均格式奖励
    """
    raw_rewards = []
    total, format_total, answer_total = 0.0, 0.0, 0.0
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        out = reward_fn(response, ground_truth)
        raw_rewards.append(out["reward"])
        total += out["reward"]
        format_total += out["format_reward"]
        answer_total += out["answer_reward"]

    # 一次建张量比逐条 torch.tensor(x) 再 cat 快得多
    n = len(rollout_responses)
    metadata = {
        "mean_reward": total / n,
        "mean_format_reward": format_total / n,
        "mean_answer_reward": answer_total / n,
    }
    return torch.tensor(raw_rewards), metadata


def compute_pass_at_k(raw_rewards: torch.Tensor,
                      group_size: int,
                      ks: list[int] | None = None) -> dict[str, float]:
    """从一批 rollout 的原始 reward 估计 pass@k，k = 1..group_size。

    raw_rewards: (rollout_batch_size,) 未归一化 reward，同一 prompt 的 group_size 条必须连续
    group_size: int  每个 prompt 的 rollout 条数，也是能估的最大 k
    ks: list[int] | None  要估的 k，默认 1..group_size
    returns: {"pass@1": ..., ...}，另附 group_all_wrong / group_all_correct 两个诊断量

    每个 prompt 只有 n = group_size 条样本，估 k>1 时不能「取前 k 条」，那样只有
    group_size/k 条样本起作用、且与采样顺序强相关。无偏做法是从 n 条里无放回抽 k 条，
    其中一条都没答对的有 C(n-c, k) 种（c 为答对条数），于是 pass@k = 1 - C(n-c,k)/C(n,k)。
    k=1 退化为 c/n，就是普通准确率。

    group_all_wrong / group_all_correct 是 GRPO 的两个诊断量：这两类组的组内奖励没有
    差异，减均值后 advantage 全零，贡献不了任何梯度。它们占比高，loss 不涨就有了解释。
    """
    n = group_size
    rewards = rearrange(
        raw_rewards.detach().reshape(-1),
        "(n_prompt group_size) -> n_prompt group_size",
        group_size=group_size,
    )
    correct = (rewards >= 0.5).sum(dim=-1).tolist()  # (n_prompts,) 每个 prompt 答对几条

    results = {}
    for k in (ks if ks is not None else range(1, n + 1)):
        if k > n:
            continue
        # math.comb(a, b) 在 a < b 时返回 0，正好对应「答对的条数凑不出 k 条」
        estimates = [1.0 - math.comb(n - c, k) / math.comb(n, k) for c in correct]
        results[f"pass@{k}"] = sum(estimates) / max(len(estimates), 1)

    if correct:
        results["group_all_wrong"] = sum(1 for c in correct if c == 0) / len(correct)
        results["group_all_correct"] = sum(1 for c in correct if c == n) / len(correct)
    return results


def compute_group_normalized_rewards(raw_rewards: torch.Tensor,
                                     group_size: int,
                                     baseline: Literal["mean", "none"] = "mean",
                                     advantage_eps: float = 1e-6,
                                     advantage_normalizer: Literal["std", "none", "mean"] = "std"
                                     ) -> tuple[torch.Tensor, dict[str, float]]:
    """在组内减去基线、再做归一化，得到优势。

    raw_rewards: (rollout_batch_size,)  上一题输出的未归一化奖励
    group_size: int  每个 prompt 的回答条数
    baseline: "mean" 时减去组内均值；"none" 不减（这一阶段不支持）
    advantage_eps: float  加在分母上，防止组内标准差为 0 时除零
    advantage_normalizer: "std" 时除以组内标准差；"none"/"mean" 这一阶段不支持
    returns (advantages, metadata)：前者形状 (rollout_batch_size,)，后者记录优势的均值与标准差
    """
    if baseline != "mean":
        raise NotImplementedError("这一阶段只实现 baseline='mean'")
    if advantage_normalizer != "std":
        raise NotImplementedError("这一阶段只实现 advantage_normalizer='std'")

    # 一维张量先还原成 (题数, 每组条数)，才能在「组内」而不是「整批」上算统计量
    grouped = rearrange(raw_rewards, "(n_prompt group_size) -> n_prompt group_size",
                        group_size=group_size)

    # keepdim=True 才能让 (n_prompt, 1) 按行广播到 (n_prompt, group_size)
    centered = grouped - grouped.mean(dim=-1, keepdim=True)
    advantages = centered / (grouped.std(dim=-1, keepdim=True) + advantage_eps)

    metadata = {
        "mean_advantage": advantages.mean().item(),
        "std_advantage": advantages.std().item(),
        "max_reward": grouped.max().item(),
        "min_reward": grouped.min().item(),
    }
    return rearrange(advantages, "n_prompt group_size -> (n_prompt group_size)",
                     group_size=group_size), metadata


def compute_policy_gradient_loss(raw_rewards_or_advantages: torch.Tensor,
                                 policy_log_probs: torch.Tensor,
                                 importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
                                 old_log_probs: torch.Tensor | None = None,
                                 cliprange: float | None = None,
                                 response_mask: torch.Tensor | None = None
                                 ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """逐 token 计算策略梯度损失（还没做序列归一化）。

    注意这不是训练中会下降的那种 loss，只是一个对 θ 求导能得到策略梯度的表达式，
    所以返回的是它的负值。

    raw_rewards_or_advantages: (batch_size,) 或 (batch_size, 1)  每条回答的奖励或优势
    policy_log_probs: (batch_size, sequence_length)  逐 token 的对数概率
    importance_reweighting_method: "none" 表示不做重要性重加权（on-policy）
    old_log_probs: (batch_size, sequence_length)  method != "none" 时才需要
    cliprange: float  method 为 "grpo" / "gspo" 时才需要
    response_mask: (batch_size, sequence_length)  GSPO 做序列级平均时才需要
    returns (per_token_loss, metadata)：前者形状 (batch_size, sequence_length)
    """
    if importance_reweighting_method != "none":
        raise NotImplementedError("这一阶段只实现 importance_reweighting_method='none'")

    # 优势可能是 (B,) 也可能是 (B, 1)，统一成列向量再按位置广播到 (B, S)
    if raw_rewards_or_advantages.dim() == 1:
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(-1)

    # detach：优势是常量，不该把梯度沿着奖励计算往回传；负号来自「对目标取反 → 梯度下降」
    per_token_loss = -raw_rewards_or_advantages.detach() * policy_log_probs

    return per_token_loss, {}


def aggregate_loss_across_microbatch(per_token_policy_gradient_loss: torch.Tensor,
                                     mask: torch.Tensor,
                                     loss_normalization: Literal["sequence", "constant"] = "sequence",
                                     normalization_constant: int | None = None) -> torch.Tensor:
    """按回答掩码把逐 token 损失聚合成一个标量。

    per_token_policy_gradient_loss: (batch_size, sequence_length)  逐 token 损失
    mask: (batch_size, sequence_length)  哪些位置计入损失
    loss_normalization: "sequence" 先在序列内平均、再在序列间平均；"constant" 除以固定常数
    normalization_constant: int  loss_normalization="constant" 时必填
    returns 标量张量，能直接 backward
    """
    masked_loss = mask.to(per_token_policy_gradient_loss.dtype) * per_token_policy_gradient_loss

    if loss_normalization == "sequence":
        # 每条序列除以自己的回答 token 数：长度是变的，不能写成常数
        per_sequence = masked_loss.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
        return per_sequence.mean()
    if loss_normalization == "constant":
        return masked_loss.sum() / normalization_constant
    raise NotImplementedError(f"未知的 loss_normalization: {loss_normalization}")


# =====================================================================
# 3.2.4 单步训练
# =====================================================================
def grpo_train_step(model: PreTrainedModel,
                    tokenizer: PreTrainedTokenizer,
                    optimizer: torch.optim.Optimizer,
                    gradient_accumulation_steps: int,
                    max_grad_norm: float | None,
                    reward_fn: Callable[[str, str], dict[str, float]],
                    repeated_prompts: list[str],
                    rollout_responses: list[str],
                    repeated_ground_truths: list[str],
                    group_size: int,
                    baseline: Literal["mean", "none"] = "mean",
                    advantage_eps: float = 1e-6,
                    advantage_normalizer: Literal["std", "none", "mean"] = "std",
                    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
                    old_log_probs: torch.Tensor | None = None,
                    cliprange: float | None = None,
                    loss_normalization: Literal["sequence", "constant"] = "sequence",
                    normalization_constant: int | None = None
                    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """用一批 rollout 完成一次参数更新（含梯度累积）。

    model / tokenizer / optimizer: 待训练的模型、分词器、优化器
    gradient_accumulation_steps: int  每个 optimizer step 拆成几个微批次
    max_grad_norm: float | None  不为 None 时在 optimizer.step() 前按该值裁剪梯度范数
    reward_fn: 打分函数，同 compute_rollout_rewards
    repeated_prompts / rollout_responses / repeated_ground_truths: 三个等长列表，
            长度都是 rollout_batch_size，prompt 与标答各重复 group_size 次
    group_size: int  每个 prompt 的回答条数
    其余超参与 3.2.3 三个函数里的同名参数同义
    returns (loss, metadata)：loss 已按梯度累积缩放；metadata 至少含裁剪前的梯度范数
    """
    batch_size = len(repeated_prompts)
    microbatch_size = batch_size // gradient_accumulation_steps

    # 分词、奖励、优势都只算一次，与微批次的切分无关
    out = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    device = next(model.parameters()).device
    input_ids = out["input_ids"].to(device)
    labels = out["labels"].to(device)
    response_mask = out["response_mask"].to(device)

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths)
    advantages, _ = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer)
    advantages = advantages.to(device)

    total_loss = torch.zeros((), device=device)
    entropy_chunks = []

    # 梯度累积：循环里只 backward 不清零，梯度自然累加到 .grad 上
    for start in range(0, batch_size, microbatch_size):
        sl = slice(start, start + microbatch_size)
        out_log_probs = get_response_log_probs(model, input_ids[sl], labels[sl],
                                               return_token_entropy=True)
        per_token_loss, _ = compute_policy_gradient_loss(
            advantages[sl], out_log_probs["log_probs"],
            importance_reweighting_method,
            None if old_log_probs is None else old_log_probs[sl],
            cliprange, response_mask[sl])
        microbatch_loss = aggregate_loss_across_microbatch(
            per_token_loss, response_mask[sl], loss_normalization, normalization_constant)

        # 折算成在整批 loss 里的份额；最后一批可能不满，所以不能用 1/steps
        loss = microbatch_loss * (input_ids[sl].shape[0] / batch_size)
        loss.backward()

        total_loss += loss.detach()
        entropy_chunks.append(out_log_probs["token_entropy"].detach())

    # 累积完只裁一次。max_norm=inf 时不裁剪，但仍然返回真实的梯度范数，正好用来记录
    max_norm = max_grad_norm if max_grad_norm is not None else math.inf
    grad_norm = clip_grad_norm_(model.parameters(), max_norm=max_norm)

    optimizer.step()
    optimizer.zero_grad()

    metadata = {
        "loss": total_loss,
        "grad_norm": grad_norm,
        "token_entropy": torch.cat(entropy_chunks, dim=0),
        "train_rewards": reward_metadata,
    }
    # pass@k 与两个诊断量一起进 metadata：日志里每步都能看到「整组全错」占多少
    metadata.update(compute_pass_at_k(raw_rewards, group_size))
    return total_loss, metadata
