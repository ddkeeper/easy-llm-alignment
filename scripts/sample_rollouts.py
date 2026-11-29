# -*- coding: utf-8 -*-
"""GRPO 案例研究第一步：轨迹采样。

对 5 个 checkpoint 在 GSM8K test 前 1024 题上各采 8 条回答，落成 JSONL，
供 scripts/analyze_rollouts.py 做统计、画图和抽案例。这个脚本只负责
"把回答拿到手并打分"，不产出任何图表或结论。

协议与训练时的 evaluate() 对齐，否则后面的统计和曲线对不上：
  - 同一批题：test.jsonl 前 1024 条（训练时的 n_val_examples）
  - 同一套模板：utils/prompts.py 里的 MODES
  - 同样的解码参数：T=1.0、top_p=1.0、max_tokens=512
  - 同样的 stop：非 question_only 用 ["</answer>"]，且把 stop 串留在文本里
  - 同样的 reward_fn：也从 MODES 取

打分放在采样这一步，不留给分析脚本：判分要跟模型在同一台机器上做，一次判完落盘，
后面的统计分析就只是读 JSONL，不重复依赖 sympy / math_verify。

用法（仓库根目录）：
    ~/anaconda3/envs/vllm/bin/python scripts/sample_rollouts.py --runs all --gpu 1
    ~/anaconda3/envs/vllm/bin/python scripts/sample_rollouts.py --run main_s200 --limit 3  # 冒烟
    ~/anaconda3/envs/vllm/bin/python scripts/sample_rollouts.py --runs all --resume       # 断了接着跑

输出（默认 <仓库根>/results/case_study/raw/）：
    <tag>.jsonl       一行一道题：题面、金标准、8 条样本的文本与打分
    <tag>.meta.json   该 run 的聚合指标，用来和日志里的 val/* 对照
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
if str(ROOT) not in sys.path:   # 直接 `python scripts/xxx.py` 跑时，仓库根不在 sys.path
    sys.path.insert(0, str(ROOT))

from utils.prompts import MODES, load_prompt, sampling_params

# 五个权重：tag -> (相对 --ckpt-root 的路径 或 hf:模型名, 提示词模式)
#
# 主实验和消融的 checkpoint 都在 outputs/grpo/<run_name>/checkpoints/stepN 下，
# save_every 决定存了哪几个 step：step100 那行要用 --save-every 100 跑一次，
# 默认的 200 只留末轮。base 不是训练产物，用 hf: 前缀去本地缓存找。
RUNS = {
    "base": ("hf:allenai/OLMo-2-0425-1B", "r1_zero"),
    "main_s100": ("main-gsm8k-lr1e-5-bs256-g8-s2026/checkpoints/step100", "r1_zero"),
    "main_s200": ("main-gsm8k-lr1e-5-bs256-g8-s2026/checkpoints/step200", "r1_zero"),
    "qo_s200": (
        "prompt_ablation-gsm8k-question_only-lr1e-5-bs256-g8-s2026/checkpoints/step200",
        "question_only",
    ),
    "ts_s200": (
        "prompt_ablation-gsm8k-r1_zero_three_shot-lr1e-5-bs256-g8-s2026/checkpoints/step200",
        "r1_zero_three_shot",
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=None, help="只跑一个 tag；不给就按 --runs 依次跑")
    p.add_argument("--runs", default="all", help="逗号分隔的 tag，或 all")
    p.add_argument("--ckpt-root", default=str(ROOT / "outputs" / "grpo"),
        help="训练输出根目录，五个 checkpoint 都相对它定位")
    p.add_argument("--data", default=str(ROOT / "data" / "gsm8k" / "test.jsonl"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "case_study" / "raw"))
    p.add_argument("--n-questions", type=int, default=1024)
    p.add_argument("--n-samples", type=int, default=8, help="与训练 group_size 对齐")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=1152,
                   help="three_shot 的 prompt 最长 503 token，加 512 生成上限后仍有余量")
    p.add_argument("--gpu", default=None,
                   help="nvidia-smi 的卡号；换算成 CUDA_VISIBLE_DEVICES，避免抢到别人的卡")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--batch-prompts", type=int, default=128,
                   help="每批提交多少题；只影响进度显示和显存峰值，不影响结果")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0, help="冒烟用：只跑前 N 题")
    p.add_argument("--resume", action="store_true", help="跳过已有记录的题")
    return p.parse_args()


def resolve_model(spec: str, ckpt_root: str) -> str:
    """把 RUNS 里的路径解析成 vLLM 能直接加载的目录。

    hf: 前缀走本地缓存：服务器的 /home 已经满了，不能让 huggingface_hub 去联网
    或写锁文件，所以直接定位 snapshots 目录，绕开 hub 的解析流程。
    """
    if not spec.startswith("hf:"):
        return os.path.join(ckpt_root, spec)
    name = spec[3:]
    hub = os.path.join(os.path.expanduser("~/.cache/huggingface/hub"),
                       "models--" + name.replace("/", "--"), "snapshots")
    candidates = [d for d in glob.glob(os.path.join(hub, "*"))
                  if os.path.exists(os.path.join(d, "config.json"))]
    if not candidates:
        raise FileNotFoundError(f"{name} 不在 HF 缓存里：{hub}")
    return sorted(candidates)[-1]


def load_examples(path: str, n: int) -> list[dict]:
    """读 test.jsonl 前 n 条。原始 answer 是 '推理 #### 答案'，只留最后一段。"""
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            examples.append({
                "question": record["question"],
                "gold": record["answer"].split("####")[-1].strip(),
            })
            if len(examples) >= n:
                break
    return examples


def run_one(tag: str, args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    spec, mode = RUNS[tag]
    model_dir = resolve_model(spec, args.ckpt_root)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"{tag}: 找不到权重目录 {model_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{tag}.jsonl")
    meta_path = os.path.join(args.out_dir, f"{tag}.meta.json")

    examples = load_examples(args.data, args.n_questions)
    if args.limit:
        examples = examples[: args.limit]

    # 断点续跑：已经写进文件的题直接跳过，末尾追加
    done = set()
    if args.resume and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["qid"])
        print(f"[{tag}] 续跑：已有 {len(done)} 题", flush=True)

    todo = [(i, ex) for i, ex in enumerate(examples) if i not in done]
    print(f"[{tag}] mode={mode}\n[{tag}] 权重 {model_dir}\n"
          f"[{tag}] 待采样 {len(todo)} 题 × {args.n_samples} 条", flush=True)
    if not todo:
        print(f"[{tag}] 没有待跑的题，跳过", flush=True)
        return

    t0 = time.time()
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,  # 同模板前缀固定，KV 复用能省掉大部分 prefill
        seed=args.seed,
        disable_log_stats=True,
    )
    tokenizer = llm.get_tokenizer()
    # 模板、stop、n/temperature/seed 都从 utils.prompts 取，与训练侧的 evaluate() 同一份
    sampling = SamplingParams(
        top_p=1.0,
        **sampling_params(mode, args.max_tokens, args.temperature, args.seed, args.n_samples),
    )
    print(f"[{tag}] 加载完成 {time.time() - t0:.0f}s", flush=True)

    prompt_template = load_prompt(mode)
    reward_fn = MODES[mode]["reward_fn"]

    def prompt_fn(question: str) -> str:  # 构造问题模板
        return prompt_template.format(question=question)

    n_done, n_tokens = 0, 0
    t_gen = time.time()
    with open(out_path, "a" if done else "w", encoding="utf-8") as fout:
        for start in range(0, len(todo), args.batch_prompts):
            chunk = todo[start: start + args.batch_prompts]
            prompts = [prompt_fn(ex["question"]) for _, ex in chunk]
            outputs = llm.generate(prompts, sampling, use_tqdm=False)

            for (qid, ex), prompt, out in zip(chunk, prompts, outputs):
                samples = []
                for o in out.outputs:
                    score = reward_fn(o.text, ex["gold"])
                    samples.append({
                        "text": o.text,
                        "tokens": len(o.token_ids),
                        "finish_reason": o.finish_reason,
                        "format_reward": score["format_reward"],
                        "answer_reward": score["answer_reward"],
                        "reward": score["reward"],
                    })
                    n_tokens += len(o.token_ids)
                fout.write(json.dumps({
                    "run": tag,
                    "prompt_mode": mode,
                    "qid": qid,
                    "question": ex["question"],
                    "gold": ex["gold"],
                    "prompt_tokens": len(tokenizer(prompt)["input_ids"]),
                    "n_correct": int(sum(s["answer_reward"] for s in samples)),
                    "samples": samples,
                }, ensure_ascii=False) + "\n")
                n_done += 1

            # 每批落一次盘：中途断掉时已完成的题不会丢
            fout.flush()
            elapsed = time.time() - t_gen
            print(f"[{tag}] {n_done}/{len(todo)} 题 | {n_tokens / max(elapsed, 1e-9):.0f} tok/s | "
                  f"{elapsed:.0f}s", flush=True)

    # 聚合指标：把这几行和 wandb 里对应 step 的 val/reward、val/response_tokens 对一遍，
    # reward 差超过 1 pp 就说明采样协议跑偏了，后面的统计别信
    rewards, formats, tokens, truncs, any_correct = [], [], [], [], []
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["run"] != tag:
                continue
            rewards.extend(s["reward"] for s in rec["samples"])
            formats.extend(s["format_reward"] for s in rec["samples"])
            tokens.extend(s["tokens"] for s in rec["samples"])
            truncs.extend(1.0 if s["finish_reason"] == "length" else 0.0 for s in rec["samples"])
            any_correct.append(any(s["answer_reward"] > 0 for s in rec["samples"]))

    meta = {
        "run": tag,
        "prompt_mode": mode,
        "model_dir": model_dir,
        "n_questions": len(any_correct),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "elapsed_s": round(time.time() - t0, 1),
        "mean_reward": sum(rewards) / len(rewards),
        "format_rate": sum(formats) / len(formats),
        "mean_tokens": sum(tokens) / len(tokens),
        "truncation_rate": sum(truncs) / len(truncs),
        "pass_at_n": sum(any_correct) / len(any_correct),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[{tag}] 完成 | reward={meta['mean_reward']:.4f} fmt={meta['format_rate']:.3f} "
          f"tok={meta['mean_tokens']:.0f} trunc={meta['truncation_rate']:.3f} "
          f"pass@{args.n_samples}={meta['pass_at_n']:.3f} | {meta['elapsed_s']:.0f}s", flush=True)


def main() -> None:
    args = parse_args()
    # 必须在 import vllm / 任何 torch 之前定卡。CUDA 默认按"最快优先"枚举设备，
    # 这台机器上 cuda:0 是 3090、cuda:1 是 3060，与 nvidia-smi 的编号相反；
    # 固定成 PCI 顺序后，--gpu 的数字就能直接照抄 nvidia-smi 的 index。
    if args.gpu is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.run:
        run_one(args.run, args)
        return

    tags = list(RUNS) if args.runs == "all" else [t.strip() for t in args.runs.split(",") if t.strip()]
    unknown = [t for t in tags if t not in RUNS]
    if unknown:
        raise SystemExit(f"未知 tag {unknown}，可选 {list(RUNS)}")

    # 一个模型一个子进程：vLLM 的 EngineCore 随进程退出才彻底释放显存，
    # 在同一个进程里 del llm 再建下一个，容易在第二份权重上 OOM。
    for tag in tags:
        cmd = [sys.executable, os.path.abspath(__file__), "--run", tag,
               "--ckpt-root", args.ckpt_root, "--data", args.data, "--out-dir", args.out_dir,
               "--n-questions", str(args.n_questions), "--n-samples", str(args.n_samples),
               "--temperature", str(args.temperature), "--max-tokens", str(args.max_tokens),
               "--max-model-len", str(args.max_model_len),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--batch-prompts", str(args.batch_prompts), "--seed", str(args.seed)]
        if args.gpu is not None:
            cmd += ["--gpu", str(args.gpu)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.resume:
            cmd += ["--resume"]
        print(f"\n===== {tag} =====", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
