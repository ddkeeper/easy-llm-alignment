"""3.3 节的 GRPO 训练脚本：GSM8K 上的标准同策略（on-policy）GRPO。

采样交给独立的 vLLM 服务：每一步先把当前策略的权重推过去，再让它按 prompt 采一组
回答，rollout 因此始终是 on-policy。vllm_utils 里的 pkill / killpg 是 POSIX 专用，
整条流程只能在 Linux（或 WSL）上跑。

单机双卡（训练、推理各占一张）：
    python scripts/grpo_train.py --policy-gpu 0 --vllm-gpu 1 --launch-server --seed 2025
批量实验由 scripts/run_experiments.sh 驱动；首次跑前 export HF_ENDPOINT=https://hf-mirror.com
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.checkpoint import get_model_and_tokenizer
from utils.data import load_gsm8k
from utils.grpo import compute_pass_at_k, grpo_train_step
from utils.prompts import MODES, load_prompt, sampling_params
from utils.vllm_utils import VLLMServer


# =====================================================================
# 命令行
# =====================================================================
# 解析命令行参数
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """默认值即 PDF 4.3 的建议值，`python grpo_train.py` 不带参也能跑。"""
    p = argparse.ArgumentParser(description="GRPO (standard, on-policy) on GSM8K")

    # 数据与提示词
    p.add_argument("--data-dir", type=Path, default=_REPO_ROOT / "data" / "gsm8k",
                   help="train.jsonl / test.jsonl 所在目录")
    p.add_argument("--prompt-mode", choices=sorted(MODES), default="r1_zero",
                   help="提示词模板，同时决定打分函数")
    p.add_argument("--n-train-examples", type=int, default=6400, help="训练集取前多少条")
    p.add_argument("--n-val-examples", type=int, default=1024, help="验证集取前多少条")

    # 模型与训练
    p.add_argument("--model-id", default="allenai/OLMo-2-0425-1B", help="HF 模型名或本地路径")
    p.add_argument("--num-rollout-steps", type=int, default=200,
                   help="训练步数，一步 = 一批 rollout + 一次参数更新")
    p.add_argument("--n-prompts-per-batch", type=int, default=32, help="每步采多少个 prompt")
    p.add_argument("--group-size", type=int, default=8, help="每个 prompt 采几条回答")
    p.add_argument("--gradient-accumulation-steps", type=int, default=128,
                   help="梯度累积步数，需整除 n-prompts-per-batch × group-size")
    p.add_argument("--learning-rate", type=float, default=1e-5, help="学习率")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="梯度裁剪阈值")
    p.add_argument("--attn-implementation", default="sdpa",
                   help="sdpa 通用；装了 flash-attn 且序列很长才换 flash_attention_2")

    # 采样
    p.add_argument("--temperature", type=float, default=1.0, help="采样温度")
    p.add_argument("--max-tokens", type=int, default=512, help="单条回答的最大 token 数")

    # vLLM 服务
    p.add_argument("--launch-server", action="store_true",
                   help="由本脚本拉起 vLLM（仅 Linux）；接已有服务时不加")
    p.add_argument("--vllm-host", default="127.0.0.1", help="vLLM 服务地址")
    p.add_argument("--vllm-port", type=int, default=8000, help="vLLM 服务端口")
    p.add_argument("--policy-gpu", type=int, default=0, help="训练用的 CUDA 设备序号")
    p.add_argument("--vllm-gpu", type=int, default=1,
                   help="vLLM 用的 CUDA 设备序号；与 --policy-gpu 相同即单卡同跑")
    p.add_argument("--vllm-gpu-util", type=float, default=0.8,
                   help="占整卡显存的比例：独占一卡 0.8~0.9，与训练同卡降到 0.5 左右")
    p.add_argument("--vllm-kv-cache-bytes", type=int, default=None,
                   help="直接指定 KV cache 字节数（2 GiB 写 2147483648）；给了就跳过显存 "
                        "profiling，同卡同跑时用它给训练留出余量")
    p.add_argument("--weight-sync-backend", choices=["nccl", "ipc"], default="nccl",
                   help="权重同步通道：双卡用 nccl，同卡必须用 ipc（NCCL 会报 Duplicate GPU）")

    # 评估与保存
    p.add_argument("--eval-every", type=int, default=10, help="每 N 步评估一次，0 表示不评估")
    p.add_argument("--eval-batch-prompts", type=int, default=128,
                   help="评估时每批送多少 prompt，显存不够就调小")
    p.add_argument("--log-rollouts", action=argparse.BooleanOptionalAction, default=True,
                   help="评估时把回答原文写进 rollouts.jsonl（每批约 1 MB），只想看曲线可以关掉")
    p.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "outputs" / "grpo",
                   help="run 目录的父目录")
    p.add_argument("--experiment", default="base",
                   help="实验类型，作为 run 名前缀：base / probe / main / lr_sweep / prompt_ablation")
    p.add_argument("--run-name", default=None,
                   help="留空按「实验类型-数据集-关键超参-seed」生成，"
                        "如 base-gsm8k-lr1e-5-bs256-g8-s0")
    p.add_argument("--save-every", type=int, default=0,
                   help="每 N 步存一份 HF 权重；0 表示不存（1B 一份约 2 GB）")
    p.add_argument("--wandb-project", default="cs336-a5-grpo",
                   help="wandb 项目名，传空字符串关闭")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online",
                   help="无外网时用 offline，事后 wandb sync")

    # 其他
    p.add_argument("--seed", type=int, default=0, help="随机种子")

    args = p.parse_args(argv)
    # 同卡双进程时 NCCL 会报 Duplicate GPU detected，只能走 ipc，提前拦下免得加载完模型才崩
    if (args.launch_server and args.policy_gpu == args.vllm_gpu
            and args.weight_sync_backend != "ipc"):
        p.error(f"--policy-gpu 和 --vllm-gpu 都是 {args.policy_gpu}，"
                f"单卡同跑必须加 --weight-sync-backend ipc")
    return args


# =====================================================================
# 采样
# =====================================================================
# 一批 rollout 的平行 list，按 (prompt, j) 排列
@dataclass
class RolloutBatch:
    """五个 list 等长；同一 prompt 的 group_size 条连续。"""
    prompts: list[str]
    responses: list[str]
    ground_truths: list[str]
    finish_reasons: list[str]
    token_counts: list[int]   # 响应 token 数，评估按 token 而非字符算平均长度


# 每个 prompt 采 group_size 条，摊平成训练要的平行 list
def sample_rollouts(
    server: VLLMServer,
    examples: list[dict],
    prompt_fn: Callable[[str], str],
    sampling: dict,
) -> RolloutBatch:
    """例：examples=[q1, q2]、group_size=2，返回的 prompts 是 [q1, q1, q2, q2]。

    同一 prompt 的几条必须连续，compute_group_normalized_rewards 才能按组 reshape。
    """
    prompt_texts = [prompt_fn(example["question"]) for example in examples]
    # generate_completions 内部按 index 排过序，返回的是 prompt-major 顺序
    completions = server.generate_completions(prompt_texts, sampling)
    n = sampling["n"]
    if len(completions) != len(prompt_texts) * n:
        raise RuntimeError(f"vLLM 返回 {len(completions)} 条，期望 {len(prompt_texts) * n} 条")

    batch = RolloutBatch([], [], [], [], [])
    for index, (example, prompt_text) in enumerate(zip(examples, prompt_texts)):
        group = completions[index * n: (index + 1) * n]
        batch.prompts += [prompt_text] * n
        batch.responses += [completion.text for completion in group]
        batch.ground_truths += [example["gold"]] * n
        batch.finish_reasons += [completion.finish_reason for completion in group]
        batch.token_counts += [len(completion.token_ids) for completion in group]
    return batch


# =====================================================================
# 评估
# =====================================================================
# 逐条打分，训练与评估共用同一套口径
def _score(batch: RolloutBatch, reward_fn) -> tuple[torch.Tensor, dict[str, float]]:
    """返回 (reward 张量, 计数和)；计数和除以条数就是平均值。"""
    scores = [reward_fn(response, gold)
              for response, gold in zip(batch.responses, batch.ground_truths)]
    rewards = torch.tensor([score["reward"] for score in scores], dtype=torch.float32)
    stats = {
        "reward": float(rewards.sum()),
        "format_reward": float(sum(score["format_reward"] for score in scores)),
        "tokens": float(sum(batch.token_counts)),
        "truncated": float(sum(1 for reason in batch.finish_reasons if reason == "length")),
    }
    return rewards, stats


# 在整个验证集上跑一遍，返回 val/* 指标
def evaluate(
    server: VLLMServer,
    examples: list[dict],
    prompt_fn: Callable[[str], str],
    reward_fn: Callable[[str, str], dict[str, float]],
    sampling: dict,
    batch_prompts: int = 128,
) -> dict[str, float]:
    """返回的键统一加 val/ 前缀，与训练指标写进同一行。"""
    group_size = sampling["n"]
    totals = {"n": 0, "reward": 0.0, "format_reward": 0.0, "tokens": 0.0, "truncated": 0.0}
    pass_sums: dict[str, float] = {}

    for start in range(0, len(examples), batch_prompts):
        chunk = examples[start: start + batch_prompts]
        batch = sample_rollouts(server, chunk, prompt_fn, sampling)
        rewards, stats = _score(batch, reward_fn)
        totals["n"] += len(rewards)
        for key, value in stats.items():
            totals[key] += value
        for key, value in compute_pass_at_k(rewards, group_size).items():
            pass_sums[key] = pass_sums.get(key, 0.0) + value * len(chunk)

    n = totals["n"]
    metrics = {
        "val/reward": totals["reward"] / n,                  # 验证集平均 reward
        "val/format_reward": totals["format_reward"] / n,    # 格式正确率
        "val/response_tokens": totals["tokens"] / n,         # 平均回答长度（token）
        "val/truncation_rate": totals["truncated"] / n,      # 截断率
        "val/n_prompts": float(len(examples)),               # 验证集题目数
    }
    # pass@k 口径同训练侧，分母是 prompt 数而不是回答条数
    metrics.update({f"val/{k}": v / len(examples) for k, v in pass_sums.items()})
    return metrics


# =====================================================================
# 训练
# =====================================================================
# 主循环：同步权重 → 采样 → 更新 → 记录
def train(
    args: argparse.Namespace,
    policy,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    server: VLLMServer,
    train_examples: list[dict],
    val_examples: list[dict],
    run_dir: Path,
    wandb_run=None,
) -> None:
    """按 args 里的超参跑完 num_rollout_steps 步，每 eval_every 步验证一次。

    args: argparse.Namespace         命令行超参
    policy: PreTrainedModel          待训练的策略模型
    tokenizer: PreTrainedTokenizer   与 policy 配套的分词器
    optimizer: torch.optim.Optimizer 只含 policy 参数的 AdamW
    server: VLLMServer               负责采样的 vLLM 服务
    train_examples: list[dict]       训练集，每条形如 {"question": str, "gold": str}
    val_examples: list[dict]         验证集，同上
    run_dir: Path                    metrics.jsonl / rollouts.jsonl 的落盘目录
    wandb_run: wandb.Run | None      未启用 wandb 时为 None
    """
    prompt_template = load_prompt(args.prompt_mode) # 载入提示词模板，r1_zero（零样本 CoT）
    sampling = sampling_params( # 构建采样参数字典
        args.prompt_mode, args.max_tokens, args.temperature, args.seed, args.group_size
    )
    reward_fn = MODES[args.prompt_mode]["reward_fn"] # 拿到奖励函数

    batch_size = args.n_prompts_per_batch * args.group_size # 32 * 8 = 256
    if batch_size % args.gradient_accumulation_steps:
        raise ValueError(
            f"gradient_accumulation_steps={args.gradient_accumulation_steps} 不能整除 "
            f"batch_size={batch_size}（= n_prompts_per_batch × group_size）"
        )

    def prompt_fn(question: str) -> str: # 构造问题模板
        return prompt_template.format(question=question)

    def run_eval() -> dict[str, float]: # 跑一次评估
        start = time.time()
        metrics = evaluate(server, val_examples, prompt_fn, reward_fn, sampling,
                           args.eval_batch_prompts)
        metrics["time/eval"] = time.time() - start
        return metrics

    # 打乱训练集（独立 Random，不动全局随机源）。默认 200 步 × 32 prompt = 6400，
    # 正好一轮；步数超过一轮就绕回开头
    random.Random(args.seed).shuffle(train_examples)
    n_batches = max(1, len(train_examples) // args.n_prompts_per_batch)

    # step 0 的基线：必须早于任何一次参数更新，否则没法和后面的 reward 比
    server.sync_policy_weights(policy)
    if val_examples and args.eval_every: # 记录基线性能
        log_metrics(run_dir, 0, run_eval(), wandb_run)

    for step in range(1, args.num_rollout_steps + 1): # 跑 grpo 训练步 args.num_rollout_steps 次
        start = ((step - 1) % n_batches) * args.n_prompts_per_batch
        examples = train_examples[start: start + args.n_prompts_per_batch] # 32 条
        t0 = time.time()

        # 1. 将当前权重同步给 vLLM 服务（必须在采样之前，否则这一步的 rollout 是旧权重产出的）
        policy.eval() # 无需追踪梯度
        server.sync_policy_weights(policy)
        t_sync = time.time()

        # 2. 用同步后的权重采样一组 rollout
        rollout = sample_rollouts(server, examples, prompt_fn, sampling)
        t_rollout = time.time()

        # 3. 跑一步 GRPO 训练步，更新模型权重
        policy.train() # 开始跟踪梯度
        _, metadata = grpo_train_step(
            model=policy,
            tokenizer=tokenizer,
            optimizer=optimizer,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            reward_fn=reward_fn,
            repeated_prompts=rollout.prompts,
            rollout_responses=rollout.responses,
            repeated_ground_truths=rollout.ground_truths,
            group_size=args.group_size,
        )
        t_train = time.time()

        # 4. 记录这一步的指标，到评估步顺带跑验证集
        _, stats = _score(rollout, reward_fn)
        n = len(rollout.responses)
        metrics = {
            "train/loss": metadata["loss"],                    # 策略梯度损失（按累积步数缩放）
            "train/grad_norm": metadata["grad_norm"],          # 裁剪前的梯度范数
            "train/token_entropy": metadata["token_entropy"],  # 回答 token 的平均熵
            "train/reward": stats["reward"] / n,               # 本批平均 reward
            "train/format_reward": stats["format_reward"] / n, # 格式正确率
            "train/response_tokens": stats["tokens"] / n,      # 平均回答长度（token）
            "train/truncation_rate": stats["truncated"] / n,   # 截断率（finish_reason=length）
            "time/sync": t_sync - t0,                          # 权重同步耗时
            "time/rollout": t_rollout - t_sync,                # 采样耗时
            "time/train": t_train - t_rollout,                 # 一步训练耗时
            "mem/peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,   # 峰值显存 allocated
            "mem/peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9, # 峰值 reserved（含碎片）
        }
        # pass@k：每个 prompt 的 group_size 条里抽 k 条、至少一条答对的概率（无偏估计）；
        # pass@8：统计 pass@8 样本占的比例，pass@8 样本指的是从某个样本里抽取 8 条回答，至少一条答对的概率
        # 再对所有 prompt 取平均；group_all_correct / group_all_wrong 是全对、全错组的占比
        for key, value in metadata.items():
            if key.startswith(("pass@", "group_")):
                metrics[f"train/{key}"] = value

        # 验证指标并入同一行，jsonl 保证一行一步
        is_eval = bool(args.eval_every) and (
            step % args.eval_every == 0 or step == args.num_rollout_steps)
        if is_eval:
            metrics.update(run_eval())
        log_metrics(run_dir, step, metrics, wandb_run)
        if is_eval and args.log_rollouts:
            log_rollouts(run_dir, step, rollout, reward_fn) # 记录训练侧的回答

        if args.save_every and step % args.save_every == 0:
            ckpt_dir = run_dir / "checkpoints" / f"step{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            policy.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)


# =====================================================================
# 保存与日志
# =====================================================================
# 终端只打这四个，全量指标看 metrics.jsonl / wandb
_TERMINAL_KEYS = ("train/loss", "train/reward", "val/reward", "val/response_tokens")


# 学习率压成短串：1e-05 → 1e-5
def _fmt_num(value: float) -> str:
    """例：2.4e-03 → 2.4e-3。"""
    mantissa, exponent = f"{value:.6e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


# 拼 run 名、建目录、写 args.json
def setup_run_dir(args: argparse.Namespace) -> Path:
    """例：base-gsm8k-lr1e-5-bs256-g8-s2025；目录已存在时抛 FileExistsError。"""
    name = args.run_name or "-".join([
        args.experiment,
        args.data_dir.name,
        *([args.prompt_mode] if args.prompt_mode != "r1_zero" else []),
        f"lr{_fmt_num(args.learning_rate)}",
        # bs 数的是响应条数（prompt × group），g 单独标出才知道一组几条
        f"bs{args.n_prompts_per_batch * args.group_size}",
        f"g{args.group_size}",
        f"s{args.seed}",
    ])
    args.run_name = name   # 回写，保证目录名、wandb 名、args.json 三处一致
    run_dir = args.output_dir / name
    if (run_dir / "metrics.jsonl").exists():
        # 已有日志说明这个配置跑过，直接续写会把两次曲线混在一起
        raise FileExistsError(
            f"{run_dir}/metrics.jsonl 已存在。删掉该目录重跑，或用 --run-name 换个名字。"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps({
        "argv": sys.argv,
        "hostname": socket.gethostname(),
        "args": {key: str(value) for key, value in vars(args).items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


# 一行一步写 metrics.jsonl，同时推 wandb
def log_metrics(run_dir: Path, step: int, metrics: dict, wandb_run=None) -> None:
    """张量取均值后再记（token_entropy 是 (B, S)）；终端每 10 步打一次关键指标。"""
    flat = {
        key: float(value.detach().float().mean()) if isinstance(value, torch.Tensor)
        else float(value)
        for key, value in metrics.items()
    }
    with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step, **flat}, ensure_ascii=False) + "\n")
    if wandb_run is not None:
        wandb_run.log(flat, step=step)
    if step % 10 == 0 or step <= 1:
        shown = "  ".join(f"{key}={flat[key]:.4f}" for key in _TERMINAL_KEYS if key in flat)
        print(f"[step {step:4d}] {shown}", flush=True)


# 把这一批回答写进 rollouts.jsonl
def log_rollouts(run_dir: Path, step: int, batch: RolloutBatch,
                 reward_fn: Callable[[str, str], dict[str, float]], n_show: int = 2) -> None:
    """每行一条：step / gold / 两个 reward / token 数 / finish_reason / 回答原文；终端再抽前两条。"""
    rows = [
        {"step": step, "gold": gold, **reward_fn(response, gold),
         "tokens": n_tokens, "finish_reason": finish, "response": response}
        for response, gold, finish, n_tokens in zip(
            batch.responses, batch.ground_truths, batch.finish_reasons, batch.token_counts)
    ]
    with open(run_dir / "rollouts.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    for row in rows[:n_show]:
        print(f"  [rollout step {step}] reward={row['reward']} format={row['format_reward']} "
              f"tokens={row['tokens']} finish={row['finish_reason']}\n"
              f"    gold={row['gold']!r}\n"
              f"    response={row['response'][:400]!r}", flush=True)


# 按需初始化 wandb，关闭或没装时返回 None
def init_wandb(args: argparse.Namespace, run_dir: Path):
    """run 名与本地目录同名，config 里存全部命令行参数。"""
    if args.wandb_mode == "disabled" or not args.wandb_project:
        return None
    try:
        import wandb
    except ImportError:
        print("[warn] 未安装 wandb，仅写本地 metrics.jsonl / rollouts.jsonl", flush=True)
        return None

    os.environ["WANDB_MODE"] = args.wandb_mode   # 命令行优先于 shell 里的同名环境变量
    return wandb.init(
        project=args.wandb_project,
        name=run_dir.name,
        config={key: str(value) for key, value in vars(args).items()},
        dir=str(run_dir),
    )


# =====================================================================
# 主入口
# =====================================================================
# 装配模型、优化器与 vLLM 服务，跑完收尾
def main(argv: list[str] | None = None) -> None:
    """建 run 目录 → 读数据 → 铺模型与优化器 → 拉起 vLLM → 训练 → 收尾。"""
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    run_dir = setup_run_dir(args)

    # 初始化日志记录工具
    wandb_run = init_wandb(args, run_dir) 

    # 加载数据
    train_examples = load_gsm8k(args.data_dir / "train.jsonl")[: args.n_train_examples]
    val_examples = load_gsm8k(args.data_dir / "test.jsonl")[: args.n_val_examples]

    
    torch.cuda.set_device(args.policy_gpu) # 训练卡定成当前设备，max_memory_allocated() 报的才是训练侧的峰值

    # 加载模型与分词器
    policy, tokenizer = get_model_and_tokenizer(
        args.model_id, f"cuda:{args.policy_gpu}", attn_implementation=args.attn_implementation
    )

    # 初始化优化器
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.0
    )

    # 初始化 vllm 服务器
    server = VLLMServer(
        model_id=args.model_id,
        host=args.vllm_host,
        port=args.vllm_port,
        gpu=args.vllm_gpu,
        seed=args.seed,
        launch_server=args.launch_server,
        gpu_memory_utilization=args.vllm_gpu_util,
        kv_cache_memory_bytes=args.vllm_kv_cache_bytes,
        weight_sync_backend=args.weight_sync_backend,
    )
    server.start()

    # 执行训练循环 train()，内部会反复调用单步训练函数 grpo_train_step(...)
    try:
        server.init_weight_sync(f"cuda:{args.policy_gpu}")
        train(args, policy, tokenizer, optimizer, server,
              train_examples, val_examples, run_dir, wandb_run)
    finally:
        server.stop()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
