"""P4 失败案例库：按失败模式（E1–E6）筛选，展示原文、预测、Gold 与点评。

大纲（项目技术文档表 20/21）要求：按失败模式筛选，展示 E1–E5 的原文样例、
模型预测、人工标签与点评，至少 30 条。本页数据来自
results/error_cases/failure_mode_library_v1.csv（90 条记录 / 38 个锚点），
按固定规则归并。
"""
from __future__ import annotations

from html import escape

import streamlit as st

from data_access import load_failure_library, load_failure_summary
from ui.theme import page_header, caveat_box
from ui.components import badge

MODE_COLORS = {
    "E1": "#0B4DFF",
    "E2": "#B45309",
    "E3": "#0E7490",
    "E4": "#7C3AED",
    "E5": "#6D28D9",
    "E6": "#6B7280",
}

MODE_JUDGE = {
    "E1": "采纳/表态句落在主文，脚注锚点的输入只覆盖脚注块",
    "E2": "Gold 或预测属 DISTINGUISH/DEPART，少数类方向混淆",
    "E3": "同一被引案件跨协定领域 Gold 不同（如 DS322：ADA=Depart / SCM=Adopt）",
    "E4": "否定句的对象是当事方主张或证据链，不是先例命题",
    "E5": "脚注/出处列表无实质论证，被读成实质功能",
    "E6": "单句断言语气下的 ADOPT / RECITE / NEUTRAL 边界（审计增列）",
}


def render() -> None:
    lib = load_failure_library()
    summary = load_failure_summary()

    n_rec = len(lib)
    n_anchor = lib["anchor_id"].nunique()
    top = summary.sort_values("n_anchors", ascending=False).iloc[0]
    page_header(
        f"{n_anchor} 个错误锚点、{n_rec} 条错误记录，按失败模式归档；"
        f"最大一类是 {top['failure_mode']} {top['failure_mode_cn']}（{int(top['n_anchors'])} 个锚点），"
        f"而不是随机噪声。"
    )

    caveat_box(
        "失败模式为**规则归并**，不是双人标注；"
        "30 条与第三周已初筛案例表重合（卡片标「已初筛」），其余仅规则归类。"
        "仅 val 59 条，不含 test。"
    )

    _render_mode_legend(summary)

    # ── 筛选 ──
    st.markdown("### 筛选")
    modes = summary["failure_mode"].tolist()
    col_mode, col_model = st.columns([3, 2])
    picked_modes = col_mode.multiselect(
        "失败模式", modes, default=modes,
        format_func=lambda m: f"{m} {_cn(summary, m)}",
    )
    picked_models = col_model.multiselect(
        "模型", sorted(lib["model_tag"].unique().tolist()), default=None,
        help="留空表示全部模型",
    )

    col_group, col_rev, col_q = st.columns([2, 2, 3])
    group = col_group.segmented_control("组别", ["全部", "正文", "脚注"], default="全部") or "全部"
    only_reviewed = col_rev.checkbox("只看已初筛（30 条）", value=False)

    preset = st.session_state.pop("fail_preset_anchor", None)
    if preset:
        st.session_state["fail_query"] = preset
    query = col_q.text_input("搜锚点或案件", key="fail_query", placeholder="例如 DS523 或 US – Zeroing")

    sub = lib[lib["failure_mode"].isin(picked_modes)]
    if picked_models:
        sub = sub[sub["model_tag"].isin(picked_models)]
    if group == "正文":
        sub = sub[~sub["in_footnote"]]
    elif group == "脚注":
        sub = sub[sub["in_footnote"]]
    if only_reviewed:
        sub = sub[sub["reviewed"]]
    q = (query or "").strip().casefold()
    if q:
        masks = (
            sub["anchor_id"].str.casefold().str.contains(q, regex=False)
            | sub["cited_case_short"].str.casefold().str.contains(q, regex=False)
        )
        sub = sub[masks]

    if sub.empty:
        st.warning("当前筛选下没有案例。请放宽失败模式、组别或搜索词。")
        return

    st.caption(f"命中 {len(sub)} 条 · {sub['anchor_id'].nunique()} 个锚点")

    # ── 案例卡片 ──
    if len(sub) <= 5:
        limit = len(sub)
    else:
        limit = st.slider("显示条数", 5, min(30, len(sub)), min(10, len(sub)), step=1)
    for _, row in sub.head(limit).iterrows():
        _render_case(row)

    if len(sub) > limit:
        st.caption(f"已显示前 {limit} 条；调高「显示条数」或缩小筛选范围可看其余 {len(sub) - limit} 条。")


def _cn(summary, mode: str) -> str:
    hit = summary[summary["failure_mode"] == mode]
    return str(hit["failure_mode_cn"].iloc[0]) if len(hit) else ""


def _render_mode_legend(summary) -> None:
    rows = []
    for _, r in summary.iterrows():
        mode = r["failure_mode"]
        rows.append(
            f'<div style="display:flex;gap:10px;align-items:baseline;margin-bottom:6px;">'
            f'<span class="wto-mode-chip" style="border-color:{MODE_COLORS.get(mode, "#D8E1F2")};'
            f'color:{MODE_COLORS.get(mode, "#0B4DFF")};">{mode} {escape(str(r["failure_mode_cn"]))}</span>'
            f'<span class="wto-fail-note" style="margin:0;">{escape(MODE_JUDGE.get(mode, ""))}</span>'
            f'<span class="wto-fail-note" style="margin:0 0 0 auto;white-space:nowrap;">'
            f'{int(r["n_records"])} 条 / {int(r["n_anchors"])} 锚点</span>'
            f"</div>"
        )
    st.markdown(
        '<div class="wto-card">'
        '<div class="wto-card-label">失败模式与判据</div>'
        + "".join(rows) +
        "</div>",
        unsafe_allow_html=True,
    )


def _render_case(row) -> None:
    mode = row["failure_mode"]
    color = MODE_COLORS.get(mode, "#0B4DFF")
    kind = "脚注" if row["in_footnote"] else "正文"
    reviewed = (
        '<span class="wto-mode-chip" style="background:#F0FDF4;color:#15803D;'
        'border-color:#BBF7D0;">已初筛</span>'
        if row["reviewed"] else ""
    )

    quote = str(row["evidence_quote"] or "").strip()
    note = str(row["gold_note"] or "").strip()
    model_sent = str(row["model_evidence_sentence"] or "").strip()
    basis = str(row["mode_basis"] or "").strip()
    triage = str(row["triage_note"] or "").strip()

    html = [
        '<div class="wto-fail-card">',
        '<div class="wto-fail-head">',
        f'<span class="wto-fail-anchor">{escape(str(row["case_id"]))} · {escape(str(row["anchor_id"]))}</span>',
        f'<span style="display:flex;gap:6px;align-items:center;">{reviewed}'
        f'<span class="wto-mode-chip" style="border-color:{color};color:{color};">'
        f'{mode} {escape(str(row["failure_mode_cn"]))}</span></span>',
        "</div>",
        '<div class="wto-fail-meta">',
        f'<span>模型 {escape(str(row["model"]))}</span>',
        f'<span>置信度 {_fmt(row["confidence"])}</span>',
        f'<span>{kind}</span>',
        f'<span>{escape(str(row["anchor_id"]).split("#")[0])} · {escape(str(row["agreement_area"]))} · {escape(str(row["section"]))}</span>',
        f'<span>被引：{escape(str(row["cited_case_short"]))}</span>',
        f'<span>同锚点错 {int(row["n_models_wrong"])}/4 个模型</span>',
        "</div>",
        f'<div style="margin:10px 0 8px;">{badge(str(row["gold"]), "sm")}'
        f'<span class="wto-fail-note" style="margin:0 8px;">→</span>'
        f'{badge(str(row["prediction"]), "sm")}'
        f'<span class="wto-fail-note" style="margin-left:8px;">Gold → 预测</span></div>',
    ]
    if quote:
        html.append(f'<div class="wto-fail-quote">"{escape(quote)}"</div>')
    if note:
        html.append(
            f'<div class="wto-fail-note"><b>Gold 理由（人工标注）：</b>{escape(_clip(note, 420))}</div>'
        )
    if model_sent:
        html.append(
            f'<div class="wto-fail-note"><b>模型证据句：</b>{escape(_clip(model_sent, 300))}</div>'
        )
    if basis:
        html.append(
            f'<div class="wto-fail-note"><b>模式依据：</b>{escape(_clip(basis, 260))}</div>'
        )
    if triage:
        html.append(
            f'<div class="wto-fail-note" style="color:#B45309;"><b>初筛提示：</b>{escape(triage)}</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)

    if st.button("查看证据页", key=f"fm_ev_{row['case_id']}"):
        st.session_state["evidence_anchor"] = row["anchor_id"]
        st.session_state["nav_target"] = "证据"
        st.session_state["nav_jump_msg"] = f"已跳转到证据页：{row['anchor_id']}"
        st.rerun()


def _fmt(value) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n].rstrip() + "…"
