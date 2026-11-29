# -*- coding: utf-8 -*-
"""GRPO 案例研究第二步：统计、画图、挑案例。

读 `results/case_study/raw/<tag>.jsonl`（`scripts/sample_rollouts.py` 的产物），
按 `docs/案例研究分析方案.md` 的口径产出：

    results/case_study/tables/a1_sections.csv   组 A 三截面总表
    results/case_study/tables/a2_cells.csv      组 A 八格分布
    results/case_study/tables/b1_sections.csv   组 B 三方总表
    results/case_study/tables/b2_cells.csv      组 B 八格分布
    results/case_study/figures/a2_cells.png     八格条形图
    results/case_study/figures/b2_cells.png
    results/case_study/cases/a_candidates.md    候选案例（人读，圈定用）
    results/case_study/cases/a_candidates.json  候选案例（带全文，写正文用）
    results/case_study/cases/b_candidates.*     同上

只读 JSONL，不碰模型、不碰 GPU。判分已在采样时做完，这里不再调 reward_fn。

用法（仓库根目录）：
    python scripts/analyze_rollouts.py
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results/case_study/raw"
TABLE_DIR = ROOT / "results/case_study/tables"
FIG_DIR = ROOT / "results/case_study/figures"
CASE_DIR = ROOT / "results/case_study/cases"

# 组 A：同一个提示词，训练前 / 中 / 后
GROUP_A = ("base", "main_s100", "main_s200")
GROUP_A_NAMES = ("base", "step100", "step200")
# 组 B：同一个 step200，三种训练提示词
GROUP_B = ("qo_s200", "main_s200", "ts_s200")
GROUP_B_NAMES = ("question_only", "r1_zero", "three_shot")

# 八格的解释。键按 GROUP 里的顺序写 0/1，1 = 该题 8 条里至少 1 条答对
CELL_LABELS_A = {
    "000": "三阶段全错",
    "001": "仅 step200 对",
    "010": "仅 step100 对",
    "011": "训练后都对",
    "100": "仅 base 对",
    "101": "base 与 step200 对",
    "110": "base 与 step100 对",
    "111": "三阶段全对",
}
CELL_LABELS_B = {
    "000": "三方全错",
    "001": "仅 three_shot 对",
    "010": "仅 r1_zero 对",
    "011": "仅 question_only 错",
    "100": "仅 question_only 对",
    "101": "仅 r1_zero 错",
    "110": "仅 three_shot 错",
    "111": "三方全对",
}

# 每组的四格挑案例，顺序即 md 里的小节顺序
FOCUS_A = ("011", "001", "010", "000")
FOCUS_B = ("011", "001", "100", "000")

# GSM8K 自身标注有错的题，不能拿来当「模型答错」的案例。
# 454：题干是「两人各吃 4 个」，参考答案却按 4 + 1 算成 150，模型答 240 才是对的。
BAD_QIDS = {454}

# 人工复核的取舍：脚本按「正确条数降序、回答长度升序」排，下面是看过回答后另行判断的格子。
# 键是 (标题, 格)，值写进该格候选表下方，重跑脚本不会丢。
MANUAL_NOTES = {
    ("组 B：step200 三方", "001"): (
        "人工复核：qid 37 的 3 条「对」都算错了题（两条把 $35 + $5 再除以 $15 得 2.67、"
        "取整成 2，一条算 $30 / $15 = 2），都不是「13 套卖掉 11 套」的正解，不采用；"
        "这一格选 qid 702。"
    ),
}

BLACK = "#000000"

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
    "axes.axisbelow": True,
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
# 读数据与总表
# --------------------------------------------------------------------------- #

def load(tag: str) -> list[dict]:
    """读一个 tag 的采样结果，按 qid 排好。

    五个文件的 qid 都是 0..1023，跨 run 对齐只认它。
    """
    path = RAW_DIR / f"{tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"缺少 {path}，先跑 scripts/sample_rollouts.py")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: r["qid"])
    if [r["qid"] for r in rows] != list(range(len(rows))):
        raise SystemExit(f"{path} 的 qid 不连续")
    return rows


def summarize(rows: list[dict]) -> dict:
    """把一份采样结果压成总表要的一组指标。

    口径见方案文档第 2 节：样本准确率按 8192 条算，pass@8 按题算，
    长度只统计生成的 token（不含 prompt）。
    """
    samples = [s for r in rows for s in r["samples"]]
    n = len(samples)
    return {
        "n_questions": len(rows),
        "sample_acc": sum(s["answer_reward"] for s in samples) / n,
        "pass_at_8": sum(1 for r in rows if r["n_correct"] > 0) / len(rows),
        "format_rate": sum(s["format_reward"] for s in samples) / n,
        "mean_tokens": sum(s["tokens"] for s in samples) / n,
        "truncation": sum(1 for s in samples if s["finish_reason"] == "length") / n,
        "mean_correct": sum(r["n_correct"] for r in rows) / len(rows),
    }


def write_sections(rows_by_tag: dict, order: tuple, names: tuple, path: Path) -> None:
    """总表：一行一个权重，八列指标。百分比按 0~100 写，方便直接进文档。"""
    header = ["阶段" if order is GROUP_A else "模型", "tag", "题目数", "样本准确率(%)",
              "pass@8(%)", "格式率(%)", "平均长度(token)", "截断率(%)", "平均每题答对(/8)"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for tag, name in zip(order, names):
            s = summarize(rows_by_tag[tag])
            writer.writerow([name, tag, s["n_questions"],
                             f"{s['sample_acc'] * 100:.2f}", f"{s['pass_at_8'] * 100:.2f}",
                             f"{s['format_rate'] * 100:.2f}", f"{s['mean_tokens']:.1f}",
                             f"{s['truncation'] * 100:.2f}", f"{s['mean_correct']:.2f}"])


# --------------------------------------------------------------------------- #
# 八格
# --------------------------------------------------------------------------- #

def cell_counts(rows_by_tag: dict, order: tuple) -> Counter:
    """每题按各权重是否答对拼成一个 0/1 串，统计每个串的题数。"""
    counts = Counter()
    for i in range(len(rows_by_tag[order[0]])):
        counts["".join("1" if rows_by_tag[t][i]["n_correct"] > 0 else "0" for t in order)] += 1
    return counts


def write_cells(counts: Counter, labels: dict, names: tuple, path: Path) -> None:
    """八格表：八种组合全写，题数为 0 的也留着——「没有这类题」本身就是结论。"""
    total = sum(counts.values())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["组合", *names, "题数", "占比(%)", "含义"])
        for key in sorted(labels):
            writer.writerow([key, *key, counts.get(key, 0),
                             f"{counts.get(key, 0) / total * 100:.2f}", labels[key]])


def symbols(key: str) -> str:
    """0/1 串转成 √ ×。宋体里没有 ✓ ✗ 的字形，别用那两个。"""
    return "".join("√" if c == "1" else "×" for c in key)


def plot_cells(counts: Counter, labels: dict, names: tuple, notes: tuple,
               path: Path, title: str) -> None:
    """八格条形图：横轴题数，纵轴组合（带中文含义），按题数从多到少排。

    横着画是为了让组合标签能写全——竖着画的话八个「√×√」挤在一起，
    还得回头查顺序。三个模型各自的含义写在右下角：图截下来单独看也读得懂。
    """
    items = sorted(((k, counts.get(k, 0)) for k in labels), key=lambda kv: -kv[1])
    total = sum(counts.values())
    fig, ax = plt.subplots(figsize=(5.0, 0.38 * len(items) + 1.3))
    ys = list(range(len(items)))[::-1]  # 题数最多的排最上面
    ax.barh(ys, [v for _, v in items], height=0.6, color=BLACK, edgecolor="none")
    top = max(v for _, v in items)
    for y, (key, v) in zip(ys, items):
        label = f"{v}（{v / total * 100:.1f}%）" if v else "0"
        ax.text(v + top * 0.012, y, label, va="center", fontsize=8.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{symbols(k)}  {labels[k]}" for k, _ in items], fontsize=9)
    ax.set_xlim(0, top * 1.28)
    ax.set_xlabel("题数（√ = 该题 8 条里至少 1 条答对）", fontsize=9)
    ax.set_ylabel("答对组合", fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", visible=False)

    # 右下角是空的（题数少的组合都在下面），三行说明放这里不挡数据；
    # 每行「名字：含义」不靠对齐，避免三列名长度不一（question_only / r1_zero / three_shot）时错位
    note = "组合从左到右依次为\n" + "\n".join(
        f"{name}：{desc}" for name, desc in zip(names, notes))
    ax.text(0.95, 0.02, note, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, linespacing=1.7)

    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# 案例候选
# --------------------------------------------------------------------------- #

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def _boxed(text: str) -> str | None:
    """取最后一个 \\boxed{...}，手动配对大括号（嵌套时正则处理不了）。"""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth, buf = 1, []
    while i < len(text) and depth:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if depth:
            buf.append(ch)
        i += 1
    return "".join(buf).strip() or None


def final_answer(text: str) -> str | None:
    """从回答里抠出最终答案，只用于给错误样本分组，不参与判分。

    r1_zero 看 `<answer>`，question_only 看 `\\boxed{}`；都没有就返回 None，
    调用方据此把它们归到「没写出答案」那一类。
    """
    match = _ANSWER_RE.search(text)
    if match:
        return match.group(1).strip()
    return _boxed(text)


def _normalize(text: str) -> str:
    return re.sub(r"[\s,$]+", "", text).lower().rstrip(".")


def _same_answer(a: str | None, b: str | None) -> bool:
    return a is not None and b is not None and _normalize(a) == _normalize(b)


def rep_correct(samples: list[dict]) -> dict | None:
    """对的那一侧：取最短的正确样本，贴出来最省篇幅。"""
    pool = [s for s in samples if s["answer_reward"] == 1]
    if not pool:
        return None
    best = min(pool, key=lambda s: s["tokens"])
    return {"text": best["text"], "tokens": best["tokens"],
            "answer": final_answer(best["text"]), "count": len(pool)}


def rep_wrong(samples: list[dict]) -> dict | None:
    """错的那一侧：按最终答案聚类，取最大簇里最短的一条。

    这样贴的是「最常见那种错法」，不是随机撞上的一种。簇内只要有一条
    格式通过，就认为这类回答的格式是过得去的。
    """
    pool = [s for s in samples if s["answer_reward"] != 1]
    if not pool:
        return None
    groups = defaultdict(list)
    for s in pool:
        groups[final_answer(s["text"])].append(s)
    answer, group = max(groups.items(), key=lambda kv: (len(kv[1]), -min(s["tokens"] for s in kv[1])))
    best = min(group, key=lambda s: s["tokens"])
    return {"text": best["text"], "tokens": best["tokens"], "answer": answer,
            "count": len(group), "format_ok": any(s["format_reward"] for s in group)}


def right_tokens(cand: dict) -> int:
    """候选里各权重正确代表回答的 token 总和，用来把短题排前面。"""
    return sum(v["correct"]["tokens"] for v in cand["reps"].values() if v["correct"])


def wrong_tokens(cand: dict) -> int:
    """全错格没有正确回答，退而用错误代表回答的总长度排序。"""
    return sum(v["wrong"]["tokens"] for v in cand["reps"].values() if v["wrong"])


def error_text(rep: dict | None, gold: str) -> str:
    """把一条错误代表压成一句话：没写答案 / 格式没过 / 算成多少。

    簇大小不到一半（<4/8）时用「最多」，免得把分散的错法说成主流。
    """
    if rep is None:
        return "没有错误样本"
    lead = "多数" if rep["count"] >= 4 else "最多"
    if rep["answer"] is None:
        return f"{lead}未给出可判答案（{rep['count']}/8）"
    if _same_answer(rep["answer"], gold):
        return f"答案对但格式没过（{rep['count']}/8）"
    answer = rep["answer"].replace("\n", " ")
    answer = answer[:16] + ("…" if len(answer) > 16 else "")
    return f"{lead}算成 {answer}（{rep['count']}/8）"


def shorten_question(text: str, width: int = 62) -> str:
    """英文题面按词截断，别把单词切一半。"""
    text = text.replace("\n", " ")
    if len(text) <= width:
        return text
    cut = text[:width].rsplit(" ", 1)[0]
    return cut + "…"


def collect(rows_by_tag: dict, order: tuple, names: tuple, pattern: str, k: int) -> list[dict]:
    """挑某个格子的候选案例。

    先保证「属于这一格」：对该格为 ✓ 的模型每条都要有答对、为 ✗ 的必须 0/8。
    再按方案文档的硬条件筛强度：对的一侧每题至少 5/8 条对，不足 k 题时依次放宽到 3/8、2/8。
    放宽只降强度、不放松归属——否则会把「仅 step200 对」放宽成「step100 也答对过 1 条」，
    题目就不属于这一格了。
    全错格没有对的一侧，只要求三方都是 0/8。
    """
    rows = [rows_by_tag[t] for t in order]
    n = len(rows[0])
    for threshold in (5, 3, 2):
        picked = []
        for i in range(n):
            if i in BAD_QIDS:
                continue
            counts = [r[i]["n_correct"] for r in rows]
            right = [c for c, p in zip(counts, pattern) if p == "1"]
            wrong = [c for c, p in zip(counts, pattern) if p == "0"]
            if right:
                if min(right) <= 0 or max(wrong) > 0:
                    continue
                if min(right) < threshold:
                    continue
            elif max(wrong) > 0:  # 全错格的成员必须三方都是 0/8，不然就不属于这格
                continue

            reps = {}
            for tag, name in zip(order, names):
                samples = rows_by_tag[tag][i]["samples"]
                reps[name] = {"n_correct": rows_by_tag[tag][i]["n_correct"],
                              "correct": rep_correct(samples) if right else None,
                              "wrong": rep_wrong(samples)}
            picked.append({
                "qid": i,
                "question": rows_by_tag[order[0]][i]["question"],
                "gold": rows_by_tag[order[0]][i]["gold"],
                "counts": dict(zip(names, counts)),
                "reps": reps,
                "threshold": threshold,
            })
        if len(picked) >= k or threshold == 2:
            break

    if right:
        key = lambda c: (-min(c["counts"][n] for n, p in zip(names, pattern) if p == "1"),
                         right_tokens(c))
    else:
        # 全错格：优先挑「三方各自的错法都很稳定」的题，错法越分散越像噪声，不好讲
        key = lambda c: (-sum(v["wrong"]["count"] for v in c["reps"].values() if v["wrong"]),
                         wrong_tokens(c))
    picked.sort(key=key)
    return picked[:k]


def annotate(cells: list[dict], names: tuple, pattern: str) -> None:
    """给每个候选补三样东西，md 与 json 共用，免得两边各算一遍：

    - wrong_summary：错的一侧一句话（逐模型）
    - min_tokens：最短的代表回答长度，用来判断好不好贴
    - same_error：错的一侧是否算成了同一个答案——一致就说明是共同的推理毛病
    """
    wrongs = [n for n, p in zip(names, pattern) if p == "0"]
    for c in cells:
        c["wrong_summary"] = "；".join(
            f"{n} {error_text(c['reps'][n]['wrong'], c['gold'])}" for n in wrongs)
        # 只有写出答案的那几个模型才谈得上「错法一致」，没写答案的单独算一类
        answered = [(n, _normalize(c["reps"][n]["wrong"]["answer"])) for n in wrongs
                    if c["reps"][n]["wrong"] and c["reps"][n]["wrong"]["answer"] is not None]
        c["agree"] = [n for n, _ in answered] if len(answered) >= 2 and len({v for _, v in answered}) == 1 else []
        toks = [r["correct"]["tokens"] for r in c["reps"].values() if r["correct"]]
        if not toks:
            toks = [r["wrong"]["tokens"] for r in c["reps"].values() if r["wrong"]]
        c["min_tokens"] = min(toks) if toks else None


def suggestion(cand: dict, names: tuple, pattern: str) -> str:
    """给候选里排第一的题写一句推荐理由，数字全部来自这条数据。"""
    rights = [n for n, p in zip(names, pattern) if p == "1"]
    parts = []
    if rights:
        parts.append("、".join(f"{n} {cand['counts'][n]}/8" for n in rights))
    parts.append(cand["wrong_summary"])
    if cand["min_tokens"]:
        parts.append(f"代表回答最短 {cand['min_tokens']} token")
    text = f"建议 qid {cand['qid']}：" + "，".join(parts)
    if cand["agree"]:
        who = "三方" if len(cand["agree"]) == len(names) else "、".join(cand["agree"])
        text += f"。{who}{'' if who == '三方' else ' '}的错法完全一致，说明是共同的推理缺口"
    return text + "。"


def write_candidates(rows_by_tag: dict, order: tuple, names: tuple, focus: tuple,
                     labels: dict, path_md: Path, path_json: Path, title: str) -> None:
    """把四个重点格子的候选案例写成 md（圈定用）和 json（写正文用）。"""
    counts = cell_counts(rows_by_tag, order)
    lines = [f"# {title}候选案例", "",
             "筛选口径：属于该格（✓ 的模型都答对过、✗ 的模型 0/8），且对的一侧每题至少 5/8 条对；不足 6 道时依次放宽到 3/8、2/8。",
             "排序：对的一侧最差那条降序，其次代表回答总长度升序；全错格按错法集中度排。",
             "⭐ 是建议优先看的题，理由写在小节末尾。", ""]

    payload = {"group": title, "groups": {}}
    for pattern in focus:
        cells = collect(rows_by_tag, order, names, pattern, k=6)
        annotate(cells, names, pattern)
        payload["groups"][pattern] = cells
        lines.append(f"## {pattern} {labels[pattern]}（{counts.get(pattern, 0)} 题）")
        lines.append("")
        if not cells:
            lines.append("该格没有可挑的题。")
            lines.append("")
            continue
        if cells[0]["threshold"] < 5:
            lines.append(f"> 满足 5/8 的题不足 6 道，下表放宽到 {cells[0]['threshold']}/8"
                         "（错的一侧仍为 0/8，归属不变）。")
            lines.append("")
        lines.append("| # | qid | 题面 | 金标准 | " + " / ".join(names) + " | 错的一侧 | 代表回答 |")
        lines.append("|---|---|---|---|---|---|---|")
        for idx, c in enumerate(cells, 1):
            lines.append(
                f"| {'⭐' if idx <= 2 else ''}{idx} | {c['qid']} | {shorten_question(c['question'])} | "
                f"{c['gold']} | " + " / ".join(str(c["counts"][n]) for n in names) +
                f" | {c['wrong_summary']} | {c['min_tokens']} |")
        lines.append("")
        lines.append(suggestion(cells[0], names, pattern))
        note = MANUAL_NOTES.get((title, pattern))
        if note:
            lines.append("")
            lines.append(note)
        lines.append("")
    path_md.write_text("\n".join(lines), encoding="utf-8")
    path_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[case] {path_md.relative_to(ROOT)}  {path_json.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #

def main() -> None:
    for d in (TABLE_DIR, FIG_DIR, CASE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    tags = (*GROUP_A, "qo_s200", "ts_s200")  # main_s200 两组共用，只读一次
    rows_by_tag = {t: load(t) for t in tags}

    write_sections(rows_by_tag, GROUP_A, GROUP_A_NAMES, TABLE_DIR / "a1_sections.csv")
    write_sections(rows_by_tag, GROUP_B, GROUP_B_NAMES, TABLE_DIR / "b1_sections.csv")

    cells_a = cell_counts(rows_by_tag, GROUP_A)
    cells_b = cell_counts(rows_by_tag, GROUP_B)
    write_cells(cells_a, CELL_LABELS_A, GROUP_A_NAMES, TABLE_DIR / "a2_cells.csv")
    write_cells(cells_b, CELL_LABELS_B, GROUP_B_NAMES, TABLE_DIR / "b2_cells.csv")

    plot_cells(cells_a, CELL_LABELS_A, GROUP_A_NAMES,
               ("训练前（基座模型）", "训练中", "训练后"),
               FIG_DIR / "a2_cells.png", "组 A：三个训练阶段的答对组合分布")
    plot_cells(cells_b, CELL_LABELS_B, GROUP_B_NAMES,
               ("只给题目", "零样本思维链", "三个示例"),
               FIG_DIR / "b2_cells.png", "组 B：三种提示词在 step200 的答对组合分布")

    write_candidates(rows_by_tag, GROUP_A, GROUP_A_NAMES, FOCUS_A, CELL_LABELS_A,
                     CASE_DIR / "a_candidates.md", CASE_DIR / "a_candidates.json", "组 A：r1_zero 三截面")
    write_candidates(rows_by_tag, GROUP_B, GROUP_B_NAMES, FOCUS_B, CELL_LABELS_B,
                     CASE_DIR / "b_candidates.md", CASE_DIR / "b_candidates.json", "组 B：step200 三方")

    print("\n== 组 A 八格 ==")
    for key in sorted(cells_a, key=lambda k: -cells_a[k]):
        print(f"  {key} {symbols(key)}  {cells_a[key]:>4} 题  {cells_a[key] / 1024 * 100:>5.1f}%  {CELL_LABELS_A[key]}")
    print("\n== 组 B 八格 ==")
    for key in sorted(cells_b, key=lambda k: -cells_b[k]):
        print(f"  {key} {symbols(key)}  {cells_b[key]:>4} 题  {cells_b[key] / 1024 * 100:>5.1f}%  {CELL_LABELS_B[key]}")


if __name__ == "__main__":
    main()
