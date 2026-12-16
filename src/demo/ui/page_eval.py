"""评测页：主结果表 + 混淆矩阵 + 分层条形 + 错误案例。"""
from __future__ import annotations

from ast import literal_eval
from html import escape

import pandas as pd
import streamlit as st

from data_access import (
    load_baselines, load_stratified, load_a5_aggregate, load_a5_bootstrap,
    load_model_summary, load_confusion, load_error_cases, load_gold_val,
)
from ui.theme import page_header, caveat_box, warning_box
from ui.components import render_html_table, confusion_heatmap, stratified_bar

ALL_LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]


def render() -> None:
    page_header("0.327 不是「好」，它是「高于平凡基线但准确率更低」，失败集中在脚注与少数类。")

    gold_val = load_gold_val()
    baselines = load_baselines()
    stratified = load_stratified()
    summary = load_model_summary()
    a5_agg = load_a5_aggregate()
    a5_boot = load_a5_bootstrap()
    errors = load_error_cases()

    # ── 口径框 ──
    caveat_box(
        "val n=59 · 少数类 support 1–3 · val 曾用于早停（非 blind test）。"
        "以下均为 val 指标，不含 test 分数。"
    )

    # ── 1. 主结果表 ──
    st.markdown("### 主结果")
    _render_main_table(baselines, summary)

    # ── 2. 混淆矩阵 ──
    st.markdown("### 混淆矩阵")
    cm_options = ["b1_tfidf_svm_seed42", "b0_logreg_seed42", "b2_legalbert_seed42"]
    cm_choice = st.selectbox("选择模型", cm_options, index=0)
    cm = load_confusion(cm_choice)
    if not cm.empty:
        chart = confusion_heatmap(cm)
        st.altair_chart(chart, use_container_width=False)
        # 脚注错误占比
        total_errors = int(cm.values.sum()) - int(cm.values.diagonal().sum())
        if total_errors > 0:
            st.caption(f"总错误 {total_errors} 条。少数类（DISTINGUISH/DEPART/RECITE）多数被预测为 ADOPT 或 NEUTRAL。")
    else:
        st.warning("未找到该模型的混淆矩阵。")

    # ── 3. 分层条形 ──
    st.markdown("### 正文 vs 脚注分层")
    _render_stratified(stratified)

    # ── 4. A5 脚注感知消融 ──
    st.markdown("### A5 脚注感知输入消融")
    _render_a5(a5_agg, a5_boot)

    # ── 5. 错误案例 ──
    st.markdown("### 错误案例（前 10 条）")
    _render_errors(errors)
    if st.button("打开失败案例库（按 E1–E6 筛选，90 条记录）"):
        st.session_state["nav_target"] = "失败库"
        st.session_state["nav_jump_msg"] = "已跳转到失败案例库"
        st.rerun()

    # ── 「不能说的话」折叠区 ──
    with st.expander("不能说的话（口径红线）"):
        st.markdown(
            "- ❌ 不报告五类外部验证（Gold 仅 341，无外部集）\n"
            "- ❌ 不报告 test 排名（test 未用于早停选择）\n"
            "- ❌ 不声称 late 融合有提升（7/9 late run 与 B0 逐条相同）\n"
            "- ❌ 不报告抽取 F1（无人工标注的抽取边界）\n"
            "- ❌ 不用「显著」「大幅」「有效提升」（除非有区间且区间不含 0）"
        )


def _render_main_table(baselines: pd.DataFrame, summary: pd.DataFrame) -> None:
    """主结果 HTML 表，首行为平凡基线。"""
    # 选关键模型
    key_models = ["b0_logreg", "b1_tfidf_svm", "b2_bert", "b2_legalbert", "b2_roberta"]
    rows = []

    # 基线行
    baseline_row_data = baselines[baselines["model"] == "b0_logreg"].iloc[0] if "b0_logreg" in baselines["model"].values else None
    # 全判 ADOPT 基线
    rows.append(["全判 ADOPT（基线）", "—", "0.1774", "0.7966", "—", "59"])

    for model in key_models:
        # 取 seed42 或第一个
        model_rows = baselines[baselines["model"] == model]
        if model_rows.empty:
            continue
        row = model_rows[model_rows["seed"] == 42].iloc[0] if 42 in model_rows["seed"].values else model_rows.iloc[0]
        delta = row["delta_macro_f1_vs_majority"]
        delta_str = f"+{delta:.4f}" if delta > 0 else f"{delta:.4f}"
        rows.append([
            model,
            f"seed {int(row['seed'])}",
            f"{row['macro_f1_5label']:.4f}",
            f"{row['accuracy']:.4f}",
            delta_str,
            f"{int(row['n'])}",
        ])

    render_html_table(
        headers=["模型", "seed", "macro-F1", "准确率", "Δ vs 基线", "n"],
        rows=rows,
        baseline_row=0,
        num_cols={2, 3, 4, 5},
    )


def _render_stratified(stratified: pd.DataFrame) -> None:
    """正文 vs 脚注分层条形。用 B0 (b0_logreg seed42)。"""
    model = "b0_logreg"
    seed = 42
    rows = stratified[(stratified["model"] == model) & (stratified["seed"] == seed)]
    if rows.empty:
        st.warning("未找到分层数据。")
        return

    body_f1 = float(rows[rows["in_footnote"] == False]["macro_f1_5label"].iloc[0])
    fn_f1 = float(rows[rows["in_footnote"] == True]["macro_f1_5label"].iloc[0])
    body_prior = float(rows[rows["in_footnote"] == False]["group_prior_macro_f1"].iloc[0])
    fn_prior = float(rows[rows["in_footnote"] == True]["group_prior_macro_f1"].iloc[0])

    chart = stratified_bar(body_f1, fn_f1, body_prior, fn_prior)
    st.altair_chart(chart, use_container_width=False)

    st.caption(
        f"正文 macro-F1 {body_f1:.4f}（组内先验 {body_prior:.4f}）· "
        f"脚注 macro-F1 {fn_f1:.4f}（组内先验 {fn_prior:.4f}）· "
        f"模型 {model} seed {seed}"
    )

    # B1 对照
    b1_rows = stratified[(stratified["model"] == "b1_tfidf_svm") & (stratified["seed"] == seed)]
    if not b1_rows.empty:
        b1_body = float(b1_rows[b1_rows["in_footnote"] == False]["macro_f1_5label"].iloc[0])
        b1_fn = float(b1_rows[b1_rows["in_footnote"] == True]["macro_f1_5label"].iloc[0])
        st.caption(
            f"B1 对照：正文 {b1_body:.4f} / 脚注 {b1_fn:.4f}"
        )


def _render_a5(a5_agg: pd.DataFrame, a5_boot: pd.DataFrame) -> None:
    """A5 脚注感知消融表 + CI。"""
    rows = []
    for _, r in a5_agg.iterrows():
        model = r["model"]
        cond = r["condition"]
        f1 = r["macro_f1_5label_mean"]
        acc = r["accuracy_mean"]
        rows.append([
            model, cond, f"{f1:.4f}", f"{acc:.4f}",
        ])

    render_html_table(
        headers=["模型", "条件", "macro-F1", "准确率"],
        rows=rows,
        num_cols={2, 3},
    )

    # Bootstrap CI
    if not a5_boot.empty:
        st.markdown("**Bootstrap 置信区间（2000 次重采样）**")
        boot_rows = []
        # CSV 按三个 seed 保存相同的文档级重采样结果；展示 seed42 一行即可。
        boot_display = a5_boot[a5_boot["seed"] == 42] if "seed" in a5_boot else a5_boot
        for _, r in boot_display.iterrows():
            model = r.get("model", "")
            cond = "footnote_aware vs base_input"
            delta = float(r["delta_point"])
            ci_lo, ci_hi = map(float, literal_eval(r["delta_ci95"]))
            crosses_zero = ci_lo <= 0 <= ci_hi
            flag = "（区间跨 0）" if crosses_zero else ""
            boot_rows.append([
                model, cond,
                f"{delta:+.4f}",
                f"[{ci_lo:+.4f}, {ci_hi:+.4f}]",
                flag,
            ])
        render_html_table(
            headers=["模型", "条件", "Δ vs base", "95% CI", ""],
            rows=boot_rows,
            num_cols={2, 3},
        )

    caveat_box(
        "B0 Δ=+0.038（CI 跨 0，方向正向但未确认）；B1 Δ=−0.049（CI 上界为 0，重采样差值均非正）。"
        "脚注感知输入对 B0 有正向趋势，对 B1 反而下降——B1 的 TF-IDF 特征已足够区分，"
        "额外标记未带来增益。"
    )


def _render_errors(errors: pd.DataFrame) -> None:
    """错误案例表（前 10 条）。"""
    display = errors.head(10)[["anchor_id", "gold", "prediction", "model", "triage_note"]].copy()
    display.columns = ["锚点", "Gold", "预测", "模型", "初筛提示"]
    rows = [[escape(str(value)) for value in row]
            for row in display.fillna("").itertuples(index=False, name=None)]
    render_html_table(
        headers=display.columns.tolist(),
        rows=rows,
    )

    with st.expander("查看完整错误案例详情"):
        anchor = st.selectbox("选择案例", errors["anchor_id"].tolist())
        row = errors[errors["anchor_id"] == anchor].iloc[0]
        st.write(f"**Gold：** {row.get('gold', '')}　**预测：** {row.get('prediction', '')}　**模型：** `{row.get('model', '')}`")
        st.write(f"**Gold 证据：** {row.get('evidence_quote', '')}")
        st.write(f"**Gold 理由：** {row.get('gold_rationale', '')}")
        st.write(f"**模型证据句：** {row.get('model_evidence_sentence', '')}")
        st.info(f"初筛提示：{row.get('triage_note', '')}")
