# -*- coding: utf-8 -*-
"""生成实验报告 / PPT 用的可视化：静态图（PNG+SVG）+ 动图（GIF）。

只读已归档数据（results/tables/、data/annotations/），不重跑任何实验。
运行：.venv/Scripts/python.exe scripts/build_figures.py
输出：results/figures/{png,svg,gif}/
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
for sub in ("png", "svg", "gif"):
    (FIG / sub).mkdir(parents=True, exist_ok=True)

# ---------------- 字体与样式 ----------------
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#D8E1F2",
})

# ---------------- 颜色（与 Web theme.py 保持一致） ----------------
LABEL_COLORS = {
    "ADOPT": "#1F6FEB", "DISTINGUISH": "#B45309", "DEPART": "#B91C1C",
    "RECITE": "#6D28D9", "NEUTRAL": "#6B7280",
}
LABEL_CN = {"ADOPT": "沿用", "DISTINGUISH": "区分", "DEPART": "背离",
            "RECITE": "转述", "NEUTRAL": "中性"}
BASELINE = "#9CA3AF"
FAMILY = {  # 模型族颜色
    "b0": "#1F6FEB", "b1": "#0B7285", "b2": "#B45309",
    "b3_early": "#8B5CF6", "b3_late": "#6D28D9", "b4": "#B91C1C",
}
GOOD, BAD, WARN = "#15803D", "#B91C1C", "#B45309"
INK = "#10213B"
MUTED = "#5B6B85"

def family_of(model: str) -> str:
    if model.startswith("b0"): return "b0"
    if model.startswith("b1"): return "b1"
    if model.startswith("b2"): return "b2"
    if model.startswith("b3_late"): return "b3_late"
    if model.startswith("b3"): return "b3_early"
    if model.startswith("b4"): return "b4"
    return "b0"

def save(fig, name: str) -> None:
    fig.savefig(FIG / "png" / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "svg" / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved", name)

# ---------------- 数据加载 ----------------
def load_manifest() -> dict:
    return json.loads((ROOT / "data/annotations/gold/gold_350_v1_manifest.json").read_text(encoding="utf-8"))

def load_metrics() -> pd.DataFrame:
    return pd.read_csv(RES / "tables/week3_val_audit/C_metrics_all.csv")

def load_summary() -> pd.DataFrame:
    return pd.read_csv(RES / "tables/week3_val_audit/C_model_summary.csv")

def load_confusion(model: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"tables/week3_val_audit/confusion/{model}.csv", index_col=0)

def load_a5_agg() -> pd.DataFrame:
    return pd.read_csv(RES / "tables/week4_footnote_aware/A5_aggregate.csv")

def load_a5_boot() -> pd.DataFrame:
    return pd.read_csv(RES / "tables/week4_footnote_aware/A5_delta_bootstrap.csv")

def load_a5_group() -> pd.DataFrame:
    return pd.read_csv(RES / "tables/week4_footnote_aware/A5_by_group.csv")

def load_failure() -> pd.DataFrame:
    return pd.read_csv(RES / "error_cases/failure_mode_summary_v1.csv")

# 平凡基线：全判 ADOPT（可由 support 直接算，确定性）
def trivial_baseline():
    support = {"ADOPT": 47, "DISTINGUISH": 1, "DEPART": 2, "RECITE": 3, "NEUTRAL": 6}
    n = sum(support.values())
    prec = support["ADOPT"] / n
    f1_adopt = 2 * prec / (prec + 1.0)
    return f1_adopt / 5, prec  # macro-F1, accuracy

BASELINE_F1, BASELINE_ACC = trivial_baseline()

# ============================================================
# fig01 五类 Gold 分布
# ============================================================
def fig01_label_distribution():
    m = load_manifest()["labels"]
    order = ["ADOPT", "NEUTRAL", "RECITE", "DISTINGUISH", "DEPART"]
    vals = [m[k] for k in order]
    total = sum(vals)
    colors = [LABEL_COLORS[k] for k in order]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    wedges, _ = ax.pie(vals, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.5))
    ax.text(0, 0.06, "341", ha="center", va="center", fontsize=24, fontweight="bold", color=INK)
    ax.text(0, -0.20, "条五类标注", ha="center", va="center", fontsize=11, color=MUTED)
    # 右侧图例带数量
    legend = [f"{LABEL_CN[k]} {k}  {m[k]}（{m[k]/total*100:.0f}%）" for k in order]
    ax.legend(wedges, legend, loc="center left", bbox_to_anchor=(1.0, 0.5),
              frameon=False, fontsize=11)
    ax.set_title("五类引用功能标注分布（Gold 341 条）", fontsize=14, color=INK, pad=14)
    save(fig, "fig01_label_distribution")

# ============================================================
# fig02 主结果：全模型 macro-F1 + 平凡基线
# ============================================================
def fig02_main_results():
    s = load_summary()
    # 关键模型（与报告主表一致）
    key = ["b0_logreg", "b1_tfidf_svm", "b2_bert", "b2_roberta", "b2_legalbert",
           "b3_early_legalbert", "b3_late_legalbert", "b4_fewshot"]
    names = ["B0 结构+逻辑回归", "B1 TF-IDF+SVM", "B2 BERT", "B2 RoBERTa",
             "B2 Legal-BERT", "B3 early Legal-BERT", "B3 late Legal-BERT", "B4 few-shot"]
    rows = []
    for k, nm in zip(key, names):
        r = s[s["model"] == k]
        m = r["macro_f1_mean"].iloc[0]
        sd = r["macro_f1_sample_sd"].iloc[0]
        rows.append((nm, m, sd, k))
    rows.sort(key=lambda x: -x[1])
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    sds = [r[2] for r in rows]
    colors = [FAMILY[family_of(r[3])] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    ax.barh(y, vals, xerr=sds, color=colors, height=0.62, capsize=3,
            error_kw=dict(ecolor="#94A3B8", lw=1, capthick=1))
    ax.axvline(BASELINE_F1, color=BASELINE, lw=1.7, ls="--", zorder=3)
    for yi, v, sd, c in zip(y, vals, sds, colors):
        ax.text(v + sd + 0.007, yi, f"{v:.3f}", va="center", fontsize=10.5,
                color=c, fontweight="bold", clip_on=False)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=11.5, color=INK)
    ax.set_xlim(0, 0.39)
    ax.set_xlabel("验证集五类 Macro-F1（n=59）", fontsize=11.5, color=MUTED, labelpad=9)
    ax.set_title("主结果：结构基线与预训练模型对比", fontsize=15, color=INK, pad=15, loc="left")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#E8EDF5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    # 基线说明放在坐标轴外的专用图注区，避免压住条形和横轴刻度。
    fig.subplots_adjust(left=0.30, right=0.94, top=0.88, bottom=0.17)
    fig.text(0.50, 0.045, "虚线：全判 ADOPT 平凡基线（Macro-F1 = %.3f）" % BASELINE_F1,
             ha="center", va="center", fontsize=10.5, color=MUTED)
    save(fig, "fig02_main_results")

# ============================================================
# fig03 39 组 val 运行 vs 平凡基线
# ============================================================
def fig03_runs_vs_baseline():
    m = load_metrics()
    f1 = m["macro_f1"].values
    models = m["model"].values
    n = len(f1)
    # 相同 F1 的运行在纵向均匀展开，减少基线处点位完全重叠。
    rng = np.random.default_rng(42)
    jitter = np.zeros(n, dtype=float)
    for score in np.unique(np.round(f1, 4)):
        idx = np.flatnonzero(np.round(f1, 4) == score)
        slots = np.linspace(-0.62, 0.62, len(idx)) if len(idx) > 1 else np.array([0.0])
        jitter[idx] = rng.permutation(slots)
    colors = [FAMILY[family_of(md)] for md in models]
    below = f1 <= BASELINE_F1 + 1e-9
    fig, (ax, info) = plt.subplots(1, 2, figsize=(11.6, 5.1),
                                   gridspec_kw={"width_ratios": [4.6, 1.45], "wspace": 0.08})
    ax.scatter(f1, jitter, c=colors, s=48, alpha=0.9, edgecolor="white", linewidth=0.7, zorder=3)
    ax.scatter(f1[below], jitter[below], facecolor="none", edgecolor=BAD, s=88,
               lw=1.3, zorder=4, label="不高于基线")
    ax.axvline(BASELINE_F1, color=BAD, lw=1.8, ls="--", zorder=2)
    ax.set_xlim(0.14, 0.42); ax.set_ylim(-0.78, 0.78)
    ax.set_yticks([])
    ax.set_xlabel("验证集五类 Macro-F1", fontsize=11.5, color=MUTED, labelpad=9)
    ax.set_title("39 组验证运行的 Macro-F1 分布", fontsize=15, color=INK, pad=14, loc="left")
    ax.grid(axis="x", color="#E8EDF5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # 右侧专用信息栏：结论、图例和圆环含义不再覆盖散点。
    info.axis("off")
    info.text(0.02, 0.96, "运行概览", transform=info.transAxes,
              fontsize=11, color=MUTED, fontweight="bold", va="top")
    info.text(0.02, 0.84, f"{int(below.sum())} / {n}", transform=info.transAxes,
              fontsize=24, color=BAD, fontweight="bold", va="top")
    info.text(0.02, 0.72, "组不高于平凡基线", transform=info.transAxes,
              fontsize=10, color=INK, va="top")
    info.text(0.02, 0.61, f"基线 Macro-F1\n{BASELINE_F1:.4f}", transform=info.transAxes,
              fontsize=10, color=BAD, va="top", linespacing=1.5)
    info.text(0.02, 0.49, "红色空心圈：不高于基线", transform=info.transAxes,
              fontsize=8.5, color=MUTED, va="top")
    info.plot([0.02, 0.98], [0.42, 0.42], transform=info.transAxes,
              color="#E2E8F0", lw=1, clip_on=False)
    info.text(0.02, 0.36, "模型族", transform=info.transAxes,
              fontsize=10, color=MUTED, fontweight="bold", va="top")
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=FAMILY[k],
                          label={"b0":"B0 结构","b1":"B1 TF-IDF","b2":"B2 预训练",
                                 "b3_early":"B3 early","b3_late":"B3 late","b4":"B4 few-shot"}[k])
               for k in ["b0", "b1", "b2", "b3_early", "b3_late", "b4"]]
    info.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.29),
                frameon=False, fontsize=9.2, labelspacing=0.58, handletextpad=0.55,
                borderaxespad=0.0)
    save(fig, "fig03_runs_vs_baseline")

# ============================================================
# fig04 混淆矩阵
# ============================================================
def fig04_confusion_matrix():
    cm = load_confusion("b0_logreg_seed42")
    labels = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]
    mat = cm.reindex(index=labels, columns=labels).values.astype(float)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max())
    ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticks(range(5)); ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("预测", fontsize=11, color=MUTED)
    ax.set_ylabel("Gold", fontsize=11, color=MUTED)
    for i in range(5):
        for j in range(5):
            v = int(mat[i, j])
            if v == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=9, color="#CBD5E1")
            else:
                color = "white" if v > mat.max() * 0.55 else INK
                ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                        fontweight="bold", color=color)
                if i == 0 and j == 4:  # ADOPT→NEUTRAL
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                               edgecolor=BAD, lw=2.4))
    ax.set_title("B0 混淆矩阵（val, n=59）", fontsize=14, color=INK, pad=12)
    ax.text(4, 4.55, "ADOPT→NEUTRAL 17 条全为脚注锚点", ha="right", color=BAD, fontsize=9.5)
    save(fig, "fig04_confusion_matrix")

# ============================================================
# fig05 正文 vs 脚注分层（模型 vs 组内先验）
# ============================================================
def fig05_stratified():
    # 数据来自 backend_audit B2_footnote_stratified_val.csv（B0 seed42），脚本重算不写死
    strat = pd.read_csv(RES / "tables/week4_backend_audit_2026-12-07/B2_footnote_stratified_val.csv")
    r = strat[(strat["model"] == "b0_logreg") & (strat["seed"] == 42)]
    body = r[r["in_footnote"] == False].iloc[0]
    fn = r[r["in_footnote"] == True].iloc[0]
    groups = ["正文锚点", "脚注锚点"]
    model_f1 = [float(body["macro_f1_5label"]), float(fn["macro_f1_5label"])]
    prior_f1 = [float(body["group_prior_macro_f1"]), float(fn["group_prior_macro_f1"])]
    x = np.arange(len(groups))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.bar(x - w/2, model_f1, w, color="#1F6FEB", label="B0 模型")
    ax.bar(x + w/2, prior_f1, w, color=BASELINE, label="组内先验（多数类）")
    for xi, v in zip(x - w/2, model_f1):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=11, color="#1F6FEB", fontweight="bold")
    for xi, v in zip(x + w/2, prior_f1):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=11, color="#64748B")
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=12)
    ax.set_ylim(0, 0.50)
    ax.set_ylabel("五类 macro-F1", fontsize=11, color=MUTED)
    ax.set_title("正文：模型明显高于先验；脚注：几乎无区分能力", fontsize=13, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    save(fig, "fig05_stratified")

# ============================================================
# fig06 A5 干预：补脚注前 vs 后（含 CI）
# ============================================================
def fig06_a5_intervention():
    agg = load_a5_agg()
    boot = load_a5_boot()
    grp = load_a5_group()
    # 脚注组准确率（B0/B1 × base/footnote_aware）
    def fn_acc(model, cond):
        r = grp[(grp["model"] == model) & (grp["condition"] == cond) &
                (grp["in_footnote"] == True) & (grp["seed"] == 42)]
        return float(r["accuracy"].iloc[0])
    models = ["B0 结构", "B1 TF-IDF"]
    base = [fn_acc("b0_logreg", "base_input"), fn_acc("b1_tfidf_svm", "base_input")]
    aware = [fn_acc("b0_logreg", "footnote_aware"), fn_acc("b1_tfidf_svm", "footnote_aware")]
    x = np.arange(len(models)); w = 0.34
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.bar(x - w/2, base, w, color="#CBD5E1", label="原输入（脚注缺失）")
    ax.bar(x + w/2, aware, w, color=[GOOD, BAD], label="脚注感知输入")
    for xi, b, a in zip(x, base, aware):
        ax.text(xi - w/2, b + 0.015, f"{b*100:.0f}%", ha="center", fontsize=11, color="#64748B")
        ax.text(xi + w/2, a + 0.015, f"{a*100:.0f}%", ha="center", fontsize=11,
                color=GOOD if a > b else BAD, fontweight="bold")
    # 箭头标注 B0 提升
    ax.annotate("", xy=(x[0] + w/2, aware[0]), xytext=(x[0] - w/2, base[0]),
                arrowprops=dict(arrowstyle="->", color=GOOD, lw=1.8))
    ax.annotate("", xy=(x[1] + w/2, aware[1]), xytext=(x[1] - w/2, base[1]),
                arrowprops=dict(arrowstyle="->", color=BAD, lw=1.8))
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("脚注组准确率（val n=32）", fontsize=11, color=MUTED)
    ax.set_title("A5：修输入对结构模型有效、对词袋模型有害", fontsize=13, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=10)
    # 底部 CI 说明
    ax.text(0.5, -0.16, "B0 Δ=+0.038（95% CI −0.049~+0.069，区间跨 0，方向正向未确认）；B1 Δ=−0.049（CI 100% 为负，下降稳健）",
            transform=ax.transAxes, ha="center", fontsize=8.5, color=MUTED)
    save(fig, "fig06_a5_intervention")

# ============================================================
# fig07 失败模式 E1–E6
# ============================================================
def fig07_failure_modes():
    df = load_failure()
    df = df.sort_values("n_records", ascending=True)
    modes = df["failure_mode"].tolist()
    cn = df["failure_mode_cn"].tolist()
    rec = df["n_records"].astype(int).tolist()
    anchors = df["n_anchors"].astype(int).tolist()
    colors = [FAMILY["b0"], FAMILY["b1"], FAMILY["b2"], FAMILY["b3_early"],
              FAMILY["b3_late"], FAMILY["b4"]][:len(modes)]
    y = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.barh(y, rec, color=colors, height=0.6)
    for yi, r, a in zip(y, rec, anchors):
        ax.text(r + 0.5, yi, f"{r} 条 · {a} 锚点", va="center", fontsize=10, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m} {c}" for m, c in zip(modes, cn)], fontsize=10.5)
    ax.set_xlim(0, 50)
    ax.set_xlabel("错误记录数（锚点 × 模型，共 90 条）", fontsize=10.5, color=MUTED)
    ax.set_title("失败模式分布：E1 窗口截断是最大族，100% 落在脚注", fontsize=13, color=INK, pad=12)
    ax.text(43, len(modes)-0.6, "E1 脚注占比 100%", color=BAD, fontsize=9, fontweight="bold")
    save(fig, "fig07_failure_modes")

# ============================================================
# fig08 流水线流程图
# ============================================================
def fig08_pipeline():
    steps = [
        ("官方 PDF", "#E2E8F0"), ("段落/脚注解析", "#E2E8F0"), ("引用锚点抽取", "#DBEAFE"),
        ("案件规范化", "#DBEAFE"), ("双标 + 仲裁 Gold", "#DBEAFE"), ("DS 级 split", "#DBEAFE"),
        ("B0–B4 模型", "#DBEAFE"), ("独立复核 + 审计", "#DBEAFE"), ("Web 判定/证据/检索", "#DBEAFE"),
    ]
    fig, ax = plt.subplots(figsize=(10.4, 2.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2); ax.axis("off")
    n = len(steps)
    for i, (txt, c) in enumerate(steps):
        x = 0.1 + i * (9.6 / n)
        w = 9.6 / n * 0.86
        ax.add_patch(FancyBboxPatch((x, 0.6), w, 0.8, boxstyle="round,pad=0.02",
                                    fc=c, ec="#94A3B8", lw=0.8))
        ax.text(x + w/2, 1.0, txt, ha="center", va="center", fontsize=8.6, color=INK)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, 1.0), (x + w + 0.14, 1.0),
                                         arrowstyle="-|>", mutation_scale=10, color="#94A3B8"))
    ax.set_title("端到端研究流水线（M1–M7）", fontsize=14, color=INK, pad=8)
    save(fig, "fig08_pipeline")

# ============================================================
# 动图 anim01：流水线逐步点亮
# ============================================================
def anim01_pipeline():
    steps = ["官方 PDF", "段落/脚注解析", "引用锚点抽取", "案件规范化",
             "双标 + 仲裁 Gold", "DS 级 split", "B0–B4 模型", "独立复核 + 审计", "Web 演示"]
    n = len(steps)
    fig, ax = plt.subplots(figsize=(10.4, 2.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2); ax.axis("off")
    boxes, texts = [], []
    for i, txt in enumerate(steps):
        x = 0.1 + i * (9.6 / n); w = 9.6 / n * 0.86
        b = FancyBboxPatch((x, 0.6), w, 0.8, boxstyle="round,pad=0.02",
                           fc="#DBEAFE", ec="#60A5FA", lw=1.2, alpha=0.0)
        t = ax.text(x + w/2, 1.0, txt, ha="center", va="center", fontsize=9, color=INK, alpha=0.0)
        ax.add_patch(b); boxes.append(b); texts.append(t)
    def update(f):
        for i, (b, t) in enumerate(zip(boxes, texts)):
            a = 1.0 if i <= f else 0.12
            b.set_alpha(a); t.set_alpha(a)
            b.set_facecolor("#DBEAFE" if i <= f else "#F1F5F9")
        return boxes + texts
    ani = FuncAnimation(fig, update, frames=n + 3, interval=650, blit=False)
    ani.save(FIG / "gif" / "anim01_pipeline.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)
    print("  saved anim01_pipeline.gif")

# ============================================================
# 动图 anim02：脚注截断机制
# ============================================================
def anim02_footnote_truncation():
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    # 文档：正文段落 + 脚注
    body = FancyBboxPatch((1.0, 3.1), 5.2, 2.2, boxstyle="round,pad=0.1", fc="#FFFFFF", ec="#94A3B8", lw=1.2)
    fn = FancyBboxPatch((1.0, 0.7), 5.2, 1.4, boxstyle="round,pad=0.1", fc="#FEF3C7", ec="#B45309", lw=1.2)
    ax.add_patch(body); ax.add_patch(fn)
    ax.text(3.6, 4.55, "正文：…we adopt the reasoning in【US – Softwood…】", ha="center", fontsize=9, color=INK)
    ax.text(3.6, 3.45, "（采纳句在主文，引用在脚注）", ha="center", fontsize=8.5, color=MUTED)
    ax.text(3.6, 1.55, "脚注：Appellate Body Report, DS… para. 131", ha="center", fontsize=9, color="#92400E")
    ax.text(3.6, 1.05, "【被引案件在这里，但输入窗口不含它】", ha="center", fontsize=8.5, color=BAD)
    # 输入窗口框
    win = FancyBboxPatch((0.7, 2.9), 5.8, 2.7, boxstyle="round,pad=0.06", fc="none", ec=BAD, lw=2, ls="--")
    ax.add_patch(win)
    ax.text(1.0, 5.85, "模型输入窗口（context_window）", fontsize=10, color=BAD, fontweight="bold")
    # 右侧预测
    pred_box = FancyBboxPatch((7.2, 2.6), 2.4, 1.6, boxstyle="round,pad=0.1", fc="#FEF2F2", ec=BAD, lw=1.4)
    ax.add_patch(pred_box)
    pred_txt = ax.text(8.4, 3.9, "预测：NEUTRAL", ha="center", fontsize=11, color=BAD, fontweight="bold")
    pred_sub = ax.text(8.4, 3.1, "Gold：ADOPT ×", ha="center", fontsize=10, color=MUTED)
    def update(f):
        if f == 0:
            win.set_alpha(0.25)
        else:
            win.set_alpha(1.0)
        return [win, pred_txt, pred_sub]
    ani = FuncAnimation(fig, update, frames=6, interval=600, blit=False)
    ani.save(FIG / "gif" / "anim02_footnote_truncation.gif", writer=PillowWriter(fps=1.6))
    plt.close(fig)
    print("  saved anim02_footnote_truncation.gif")

# ============================================================
# 动图 anim03：A5 修输入，由错变对
# ============================================================
def anim03_a5_flip():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.set_xlim(0, 8); ax.set_ylim(0, 5); ax.axis("off")
    ax.text(4.0, 4.75, "DS523_PANEL_2018 #7.10（脚注锚点，Gold = ADOPT）",
            ha="center", fontsize=11, color=INK, fontweight="bold")
    lbox = FancyBboxPatch((0.6, 1.6), 3.0, 2.0, boxstyle="round,pad=0.12", fc="#FFFFFF", ec="#94A3B8", lw=1.3)
    rbox = FancyBboxPatch((4.4, 1.6), 3.0, 2.0, boxstyle="round,pad=0.12", fc="#FFFFFF", ec="#94A3B8", lw=1.3)
    ax.add_patch(lbox); ax.add_patch(rbox)
    ax.text(2.1, 3.15, "输入：截断（无脚注）", ha="center", fontsize=9.5, color=MUTED)
    ax.text(5.9, 3.15, "输入：补上脚注文本", ha="center", fontsize=9.5, color=MUTED)
    l_badge = ax.text(2.1, 2.25, "NEUTRAL", ha="center", fontsize=20, color=BAD, fontweight="bold")
    r_badge = ax.text(5.9, 2.25, "ADOPT", ha="center", fontsize=20, color=GOOD, fontweight="bold")
    l_mark = ax.text(2.1, 1.75, "× 判错", ha="center", fontsize=11, color=BAD)
    r_mark = ax.text(5.9, 1.75, "√ 判对", ha="center", fontsize=11, color=GOOD)
    def update(f):
        a = min(1.0, f / 5)
        l_badge.set_alpha(a); l_mark.set_alpha(a)
        r_badge.set_alpha(max(0.0, a - 0.35)); r_mark.set_alpha(max(0.0, a - 0.35))
        rbox.set_edgecolor(GOOD if f >= 5 else "#94A3B8")
        return [l_badge, l_mark, r_badge, r_mark, rbox]
    ani = FuncAnimation(fig, update, frames=10, interval=500, blit=False)
    ani.save(FIG / "gif" / "anim03_a5_flip.gif", writer=PillowWriter(fps=1.8))
    plt.close(fig)
    print("  saved anim03_a5_flip.gif")

# ============================================================
def main():
    print("平凡基线：macro-F1 =", round(BASELINE_F1, 4), "准确率 =", round(BASELINE_ACC, 4))
    print("生成静态图…")
    fig01_label_distribution()
    fig02_main_results()
    fig03_runs_vs_baseline()
    fig04_confusion_matrix()
    fig05_stratified()
    fig06_a5_intervention()
    fig07_failure_modes()
    fig08_pipeline()
    print("生成动图…")
    anim01_pipeline()
    anim02_footnote_truncation()
    anim03_a5_flip()
    print("完成。输出目录：", FIG)

if __name__ == "__main__":
    main()
