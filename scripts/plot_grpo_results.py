"""把 results/grpo 下的训练日志画成 3.3 节要用的图，输出到 results/figures/。

用法（在仓库根目录执行）：
    python scripts/plot_grpo_results.py               # 全部重画
    python scripts/plot_grpo_results.py --only 332    # 只画 3.3.2 用的
    python scripts/plot_grpo_results.py --only 333    # 只画 3.3.3 用的

约定：
- 图只服务 3.3 节的问题，不做通用封装；要改样式直接改下面的常量。
- 横纵轴一律写清含义与单位，脱离正文也能读懂。
- 每张图单独存 PNG，notebook 用相对路径引用，不重复画。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不弹窗，只存文件；notebook 里不需要 matplotlib 后端
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN_ROOT = Path("results/grpo")
FIG_DIR = Path("results/figures")
CASE_STUDY = Path("results/case_study/raw")  # three_shot 的 run 不在仓库里，用这里存的案例采样结果
SEEDS = (2025, 2026, 2027, 2028)
BLACK = "#000000"
GRAY = "#BFBFBF"
MAX_TOKENS = 512  # 采样上限，算「未截断样本长度」时要用

plt.rcParams.update({
    # 中文落到宋体、西文用 Times New Roman；font.family 写列表才会逐字回退
    "font.family": ["Times New Roman", "SimSun"],
    "axes.unicode_minus": False,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "text.color": BLACK,
    "axes.grid": True,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.6,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
})


# --------------------------------------------------------------------------- #
# 读数据
# --------------------------------------------------------------------------- #

def load_run(name: str) -> pd.DataFrame:
    """读一个 run 的 metrics.jsonl。

    一行一步，但字段不齐：train/* 每步都有，val/* 每 10 步一次，
    所以转成 DataFrame 后会有 NaN，画图前按列 dropna 即可。
    """
    path = RUN_ROOT / name / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return pd.DataFrame(rows)


def main_run(seed: int) -> str:
    return f"main-gsm8k-lr1e-5-bs256-g8-s{seed}"


def final_val(name: str) -> dict:
    """一个 run 最后一行验证指标。"""
    frame = load_run(name)
    val = frame[frame["val/reward"].notna()]
    last = val.iloc[-1]
    return {
        "step": int(last["step"]),
        "reward": float(last["val/reward"]),
        "format": float(last["val/format_reward"]),
        "tokens": float(last["val/response_tokens"]),
        "trunc": float(last["val/truncation_rate"]),
    }


# --------------------------------------------------------------------------- #
# 画图工具
# --------------------------------------------------------------------------- #

def label(ax, xlabel: str, ylabel: str) -> None:
    """统一写轴标题。每张图都必须调到，否则读者要靠猜。"""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_seeds(ax, frames, key: str, title: str, ylabel: str, scale: float = 1.0) -> None:
    """4 个 seed 各画一条淡细线，再叠一条均值粗线（3.3.2 选定的画法）。

    scale 用来把 0~1 的比例换成百分数：奖励类乘 100，长度和范数保持 1。
    """
    curves = []
    for frame in frames:
        curve = frame[["step", key]].dropna()
        if curve.empty:
            continue
        ax.plot(curve["step"], curve[key] * scale, color=BLACK, alpha=0.22, lw=0.8)
        curves.append(curve.set_index("step")[key] * scale)
    mean = pd.concat(curves, axis=1).mean(axis=1)
    ax.plot(mean.index, mean.values, color=BLACK, lw=1.8)
    ax.set_title(title)
    label(ax, "rollout step（每步 256 条响应）", ylabel)


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[figure] {path}")


# --------------------------------------------------------------------------- #
# 3.3.2：训练结果
# --------------------------------------------------------------------------- #

def fig_332_variance_styles(frames) -> None:
    """第一个实验图：同一组验证曲线用 PDF 给的三种方差画法各画一遍。

    三种画法的差别只在「run 间差异怎么呈现」：
        1. 4 条实际 run + 均值 —— 差异就是曲线本身
        2. 均值 ± 1.96σ/√n —— 均值的 95% 置信区间，宽度只有 σ 的 0.98 倍
        3. 均值 + 每步最小/最大 —— 只看两条极端 run
    """
    curves = [
        frame[frame["val/reward"].notna()].set_index("step")["val/reward"] for frame in frames
    ]
    matrix = pd.concat(curves, axis=1).dropna()
    steps = matrix.index.values
    values = matrix.values * 100          # 转成百分数，纵轴更好读
    mean = values.mean(axis=1)
    ci = 1.96 * values.std(axis=1, ddof=1) / np.sqrt(values.shape[1])

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.8), sharey=True)
    for col in range(values.shape[1]):
        axes[0].plot(steps, values[:, col], color=BLACK, alpha=0.28, lw=0.8,
                     label=f"seed {SEEDS[col]}")
    axes[0].plot(steps, mean, color=BLACK, lw=2, label="4 seed 均值")
    axes[0].set_title("(1) 均值 + 4 条实际 run")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].plot(steps, mean, color=BLACK, lw=2)
    axes[1].fill_between(steps, mean - ci, mean + ci, color=GRAY, alpha=0.6)
    axes[1].set_title("(2) 均值 ± 1.96σ/√n")

    axes[2].plot(steps, mean, color=BLACK, lw=2)
    axes[2].fill_between(steps, values.min(axis=1), values.max(axis=1),
                         color=GRAY, alpha=0.6)
    axes[2].set_title("(3) 均值 + 每步最小/最大值")

    for ax in axes:
        label(ax, "rollout step（每步 256 条响应）", "验证集 reward（%）")
    fig.tight_layout()
    save(fig, "332_variance_styles.png")

    spread = values[-1].max() - values[-1].min()
    print(f"          第 200 步 run 间极差 {spread:.2f} 个百分点；"
          f"1.96σ/√n 带宽 {2 * ci[-1]:.2f} 个百分点")


def fig_332_probe() -> None:
    """Problem 10(b)：50 步 sanity check 的三条曲线。

    格式 reward 一开局就有 42.6%，reward（= 答对率）从 0 起步：
    随机策略先学会收尾，再学会答对，所以要盯这两条曲线的先后。
    """
    probe = load_run("probe-gsm8k-lr1e-5-bs256-g8-s0")
    val = probe[probe["val/reward"].notna()]
    panels = [
        ("val/reward", "(1) reward（= 答对率）", "验证 reward（%）", 100),
        ("val/format_reward", "(2) 格式 reward", "验证格式 reward（%）", 100),
        ("val/response_tokens", "(3) 平均响应长度", "响应长度（token）", 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.4))
    for ax, (key, title, ylabel, scale) in zip(axes, panels):
        ax.plot(val["step"], val[key] * scale, marker="o", ms=3.5, color=BLACK)
        ax.set_title(title)
        label(ax, "rollout step（验证每 5 步一次）", ylabel)

    # 格式 reward 起点 42.6，自动纵轴会从 50 起把它切到框外；手动留出下沿并标出起点值
    first = val.iloc[0]["val/format_reward"] * 100
    axes[1].set_ylim(35, 95)
    axes[1].set_yticks(np.arange(40, 91, 10))
    axes[1].annotate(f"{first:.1f}", (val.iloc[0]["step"], first),
                     textcoords="offset points", xytext=(5, -13), fontsize=10)

    fig.tight_layout()
    save(fig, "332_probe_50steps.png")
    print(f"          50 步里第一个非零 reward 出现在 step "
          f"{int(val[val['val/reward'] > 0].iloc[0]['step'])}")


def fig_332_train(frames) -> None:
    """Problem 10(c) 训练侧 6 个指标。

    第一格是代理损失 −A·log π：对它求导正好得到策略梯度的相反数，
    所以它只负责反传方向，绝对值不衡量模型好坏（序列长度、优势大小、
    策略有多确定都会改变量级），不能像监督学习那样拿 loss 判性能。
    """
    panels = [
        ("train/loss", "代理损失（−A·log π）", "代理损失", 1),
        ("train/grad_norm", "梯度范数（裁剪前）", "梯度范数", 1),
        ("train/token_entropy", "token 熵", "token 熵（nats）", 1),
        ("train/reward", "训练 reward（= 答对率）", "训练 reward（%）", 100),
        ("train/format_reward", "训练格式 reward", "格式 reward（%）", 100),
        ("train/response_tokens", "训练平均响应长度", "响应长度（token）", 1),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 6.4))
    for ax, (key, title, ylabel, scale) in zip(axes.flat, panels):
        plot_seeds(ax, frames, key, title, ylabel, scale)
    axes.flat[0].text(0.97, 0.93, "只提供梯度方向，大小不代表性能",
                      transform=axes.flat[0].transAxes, ha="right", va="top", fontsize=11)
    fig.tight_layout()
    save(fig, "332_train_metrics.png")


def fig_332_val(frames) -> None:
    """Problem 10(c) 验证侧 4 个指标，第一张标 25% 验收线。"""
    panels = [
        ("val/reward", "验证 reward（= 答对率）", "验证 reward（%）", 100),
        ("val/format_reward", "验证格式 reward", "格式 reward（%）", 100),
        ("val/response_tokens", "验证平均响应长度", "响应长度（token）", 1),
        ("val/truncation_rate", "验证截断率", "截断率（%）", 100),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.0))
    for ax, (key, title, ylabel, scale) in zip(axes.flat, panels):
        plot_seeds(ax, frames, key, title, ylabel, scale)
    axes.flat[0].axhline(25, color=BLACK, ls="--", lw=1)
    axes.flat[0].text(4, 26.5, "25% 验收线", fontsize=10)
    fig.tight_layout()
    save(fig, "332_val_metrics.png")


# --------------------------------------------------------------------------- #
# 3.3.3：消融
# --------------------------------------------------------------------------- #

def fig_333_lr() -> None:
    """Problem 11：最终验证 reward 对学习率。

    横轴取 log —— 学习率扫的是数量级，线性轴上 3e-6 和 1e-5 会挤在一起。
    发散的那个点画成空心，并在旁边注明训练崩溃。
    """
    runs = {
        3e-6: "lr_sweep-gsm8k-lr3e-6-bs256-g8-s2026",
        1e-5: "main-gsm8k-lr1e-5-bs256-g8-s2026",
        3e-5: "lr_sweep-gsm8k-lr3e-5-bs256-g8-s2026",
        1e-4: "lr_sweep-gsm8k-lr1e-4-bs256-g8-s2026",
    }
    points = []
    for lr, name in runs.items():
        points.append((lr, final_val(name)["reward"] * 100))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lr, reward in points:
        diverged = reward < 1.0          # 发散后 reward 归零，用空心点区分
        ax.plot(lr, reward, marker="o", ms=9,
                mfc="white" if diverged else BLACK, mec=BLACK, mew=1.6)
        # 发散的那次不是慢慢变差：第 5 步第一次拿到非零 advantage，一步就把格式打崩了
        note = f"{reward:.1f}%" if not diverged else "训练崩溃，格式 reward 归零"
        # 最后一个点的注释靠右对齐，否则会被右边界裁掉
        last = lr == max(runs)
        ax.annotate(note, (lr, reward), textcoords="offset points",
                    xytext=(8, 9) if last else (0, 11),
                    ha="right" if last else "center", fontsize=10)
    ax.axhline(25, color=BLACK, ls="--", lw=1)
    # 文字放在右下方，避开 3e-6 那个数据点
    ax.text(1.4e-5, 20.5, "25% 验收线", fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks(list(runs))
    ax.set_xticklabels([f"{lr:.0e}" for lr in runs])
    ax.set_ylim(-4, max(r for _, r in points) * 1.18)
    ax.set_title("最终验证 reward 随学习率的变化")
    label(ax, "学习率（log 刻度）", "最终验证 reward（%）")
    save(fig, "333_lr_sweep.png")


def fig_333_prompt() -> None:
    """Problem 12：三种提示词的最终验证 reward。

    每个 seed 一个点、横线是均值；three_shot 只跑了一个 seed，就画一个点。
    它的训练日志不在仓库里，这一点取 CASE_STUDY 下的案例采样（1024 题 × 8 条，
    与训练侧验证同协议），和另外两组来自 metrics.jsonl 的数相差约 0.5 个百分点以内。
    """
    three_shot = json.loads((CASE_STUDY / "ts_s200.meta.json").read_text(encoding="utf-8"))
    groups = {
        "r1_zero\n（零样本 CoT）": [final_val(main_run(seed))["reward"] * 100 for seed in SEEDS],
        "question_only\n（只给题目）": [
            final_val("prompt_ablation-gsm8k-question_only-lr1e-5-bs256-g8-s2025")["reward"] * 100,
            final_val("prompt_ablation-gsm8k-question_only-lr1e-5-bs256-g8-s2026")["reward"] * 100,
        ],
        "three_shot\n（三个示例）": [three_shot["mean_reward"] * 100],
    }
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for index, (name, values) in enumerate(groups.items()):
        jitter = np.linspace(-0.08, 0.08, len(values))
        ax.plot(index + jitter, values, "o", color=BLACK, ms=8, alpha=0.55)
        if len(values) > 1:
            mean = float(np.mean(values))
            ax.plot([index - 0.22, index + 0.22], [mean, mean], color=BLACK, lw=2)
            ax.annotate(f"均值 {mean:.1f}%（{len(values)} seed）", (index, mean),
                        textcoords="offset points", xytext=(0, 12), ha="center", fontsize=10)
        else:
            ax.annotate(f"{values[0]:.1f}%（{len(values)} seed）", (index, values[0]),
                        textcoords="offset points", xytext=(0, 12), ha="center", fontsize=10)
    ax.axhline(25, color=BLACK, ls="--", lw=1)
    ax.text(-0.45, 27.0, "25% 验收线", fontsize=10)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(list(groups))
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 60)
    ax.set_title("提示词对最终验证 reward 的影响")
    label(ax, "提示词", "最终验证 reward（%，第 200 步）")
    ax.xaxis.labelpad = 10  # 横轴是两行标签，留点缝
    fig.tight_layout()
    save(fig, "333_prompt_ablation.png")


def fig_333_dynamics() -> None:
    """答疑用：question_only 的训练动态。

    三张图回答「为什么前期每步慢」：
        (1) 每步训练耗时 —— 前期 60 s 量级，后期 35 s 量级；
        (2) 截断率 —— 撞 512 token 上限的样本占比，前期三成、后期不到 2%；
        (3) 未截断样本的平均长度 —— 由均值和截断率反推，注意它在变长。

    第 (3) 张的推导：设截断样本长度都等于 max_tokens，则
        E[L] = (1 - p) * E[L | 未截断] + p * MAX_TOKENS
    反解得 E[L | 未截断] = (E[L] - p * MAX_TOKENS) / (1 - p)。
    直接用 E[L] 会把两种效应混在一起：既看长度，又看截断。
    """
    name = "prompt_ablation-gsm8k-question_only-lr1e-5-bs256-g8-s2025"
    frame = load_run(name)
    train = frame[frame["train/loss"].notna()].copy()
    p = train["train/truncation_rate"].to_numpy()
    mean_len = train["train/response_tokens"].to_numpy()
    untrunc = (mean_len - p * MAX_TOKENS) / (1 - p)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.8))
    axes[0].plot(train["step"], train["time/train"], color=BLACK, lw=1.2)
    axes[0].set_title("(1) 每步训练耗时")
    label(axes[0], "rollout step", "单步训练耗时（秒）")

    axes[1].plot(train["step"], p * 100, color=BLACK, lw=1.2)
    axes[1].set_title("(2) 截断率")
    label(axes[1], "rollout step", "撞 512 token 上限的样本占比（%）")

    axes[2].plot(train["step"], untrunc, color=BLACK, lw=1.2)
    axes[2].set_title("(3) 未截断样本的平均长度")
    label(axes[2], "rollout step", "平均响应长度（token，剔除截断样本）")

    fig.tight_layout()
    save(fig, "333_training_dynamics.png")
    print(f"          未截断平均长度：step {int(train['step'].iloc[0])} "
          f"{untrunc[0]:.0f} token → step {int(train['step'].iloc[-1])} "
          f"{untrunc[-1]:.0f} token；截断率 {p[0]:.1%} → {p[-1]:.1%}")


# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["332", "333", "all"], default="all")
    args = parser.parse_args()

    if args.only in ("332", "all"):
        frames = [load_run(main_run(seed)) for seed in SEEDS]
        fig_332_variance_styles(frames)
        fig_332_probe()
        fig_332_train(frames)
        fig_332_val(frames)
    if args.only in ("333", "all"):
        fig_333_lr()
        fig_333_prompt()
        fig_333_dynamics()


if __name__ == "__main__":
    main()
