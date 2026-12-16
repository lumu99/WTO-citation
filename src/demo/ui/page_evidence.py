"""证据页：引用片段 → 所在段落/脚注 → PDF 页码 → 判断对照。"""
from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from data_access import (
    load_anchors, load_gold, load_parsed_index, load_predictions, ROOT,
)
from evidence import resolve_anchor, format_page_label, pdf_exists
from ui.theme import page_header, caveat_box, warning_box
from ui.components import badge, footnote_tag, render_card, consistency_indicator

LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]


def render() -> None:
    page_header("这个标签不是凭空来的——它在原文的哪一句、哪个脚注、哪一页。")

    anchors = load_anchors("v2")
    gold = load_gold().set_index("anchor_id", drop=False)
    predictions = load_predictions()

    # 检索页跳转
    jump_anchor = st.session_state.pop("evidence_anchor", None)

    # ── 选择器 ──
    docs = sorted(anchors["doc_id"].unique().tolist())
    default_doc_idx = 0
    if jump_anchor:
        row = anchors[anchors["anchor_id"] == jump_anchor]
        if len(row):
            default_doc_idx = docs.index(row.iloc[0]["doc_id"])

    col_sel = st.columns([3, 2, 2])
    doc_id = col_sel[0].selectbox("文书", docs, index=default_doc_idx,
                                   format_func=lambda x: x.replace("_", " "))
    doc_anchors = anchors[anchors["doc_id"] == doc_id]

    # 段落选择
    paras = sorted(doc_anchors["para_id"].unique().tolist(), key=_para_sort_key)
    default_para_idx = 0
    if jump_anchor:
        row = doc_anchors[doc_anchors["anchor_id"] == jump_anchor]
        if len(row):
            pid = str(row.iloc[0]["para_id"])
            if pid in paras:
                default_para_idx = paras.index(pid)
    para_id = col_sel[1].selectbox("段落", paras, index=default_para_idx)

    # 锚点选择
    para_anchors = doc_anchors[doc_anchors["para_id"].astype(str) == str(para_id)]
    anchor_ids = para_anchors["anchor_id"].tolist()
    default_anchor_idx = 0
    if jump_anchor and jump_anchor in anchor_ids:
        default_anchor_idx = anchor_ids.index(jump_anchor)

    anchor_id = col_sel[2].selectbox("锚点", anchor_ids, index=default_anchor_idx,
                                      format_func=lambda x: x.split("#")[-1])

    st.caption(f"共 {len(anchors):,} 个锚点 · 当前文书 {len(doc_anchors)} 个 · 本段 {len(para_anchors)} 个")

    if not anchor_id:
        st.info("请选择一个锚点。")
        return

    # ── 解析锚点 ──
    try:
        resolved = resolve_anchor(anchor_id)
    except Exception as exc:
        warning_box(f"锚点解析失败：{exc}")
        return

    anchor_row = para_anchors[para_anchors["anchor_id"] == anchor_id].iloc[0]
    in_fn = bool(anchor_row["in_footnote"])
    span = str(anchor_row.get("citation_span", ""))
    cited_case = str(anchor_row.get("cited_case_short", ""))
    cited_id = str(anchor_row.get("cited_case_id", ""))
    report_type = str(anchor_row.get("cited_report_type", ""))

    # ── 证据 1：引用片段 ──
    body1 = (
        f'<div style="font-size:16px;font-weight:600;margin-bottom:8px;">'
        f'"{escape(span)}"</div>'
        f'<div class="wto-muted">'
        f'{"脚注引用" if in_fn else "正文引用"} · '
        f'被引案件 {escape(cited_case)}'
    )
    if cited_id:
        body1 += f"（{escape(cited_id)}）"
    if report_type:
        body1 += f" · 报告类型 {escape(report_type)}"
    char_range = f"{anchor_row.get('char_start','?')}–{anchor_row.get('char_end','?')}"
    body1 += f" · 字符区间 {char_range}</div>"
    render_card("证据 1 · 引用片段", body_html=body1)

    # ── 证据 2：所在段落/脚注 ──
    if in_fn:
        fn_idx = resolved.get("footnote_index")
        fn_id = resolved.get("footnote_fn_id")
        fn_tag = footnote_tag(fn_idx, str(fn_id) if fn_id else None)
        status = resolved.get("locator_status", "")
        base_text = resolved.get("text", "")
        highlighted = resolved.get("highlighted_html", escape(base_text))

        body2 = f'<div style="margin-bottom:6px;">{fn_tag}</div>'
        if status == "resolved_by_order":
            body2 += '<div class="wto-muted" style="margin-bottom:6px;">偏移基准：脚注块文本（保序唯一解）</div>'
        elif status and status != "unique_by_offset":
            body2 += f'<div class="wto-muted" style="margin-bottom:6px;color:#B45309;">归属状态：{escape(status)}</div>'

        body2 += f'<div style="font-size:14px;line-height:1.65;max-height:300px;overflow-y:auto;border:1px solid #E6ECF7;border-radius:6px;padding:12px;">{highlighted}</div>'
        render_card("证据 2 · 脚注原文", body_html=body2)
    else:
        base_text = resolved.get("text", "")
        highlighted = resolved.get("highlighted_html", escape(base_text))
        body2 = f'<div style="font-size:14px;line-height:1.65;max-height:300px;overflow-y:auto;border:1px solid #E6ECF7;border-radius:6px;padding:12px;">{highlighted}</div>'
        render_card("证据 2 · 段落原文（高亮引用片段）", body_html=body2)

    # ── 证据 3：原文位置 ──
    page_label = format_page_label(resolved)
    pdf_path = ROOT / "data" / "raw" / f"{doc_id}.pdf"
    body3 = f'<div style="font-size:15px;margin-bottom:8px;">{escape(doc_id)} §{escape(str(para_id))}</div>'
    body3 += f'<div class="wto-muted" style="margin-bottom:8px;">{escape(page_label)}</div>'

    if pdf_exists(doc_id):
        page_pdf = resolved.get("page_pdf", 0) or resolved.get("page_pdf_start", 0)
        if page_pdf > 0:
            body3 += f'<div class="wto-muted">PDF 文件：data/raw/{escape(doc_id)}.pdf（第 {page_pdf} 页）</div>'
        else:
            body3 += f'<div class="wto-muted">PDF 文件：data/raw/{escape(doc_id)}.pdf</div>'
    else:
        body3 += '<div class="wto-muted" style="color:#B45309;">PDF 文件不存在</div>'

    render_card("证据 3 · 原文位置", body_html=body3)

    # ── 判断对照 ──
    gold_label = ""
    gold_note = ""
    if anchor_id in gold.index:
        g = gold.loc[anchor_id]
        if isinstance(g, pd.DataFrame):
            g = g.iloc[0]
        gold_label = str(g.get("function_label", ""))
        gold_note = str(g.get("note", ""))

    pred_label = ""
    pred_probs = {}
    model_name = "b1_tfidf_svm_seed42"
    if model_name in predictions:
        pred_df = predictions[model_name]
        match = pred_df[pred_df["anchor_id"] == anchor_id]
        if len(match):
            pred_label = str(match.iloc[0].get("function_label", ""))

    body4 = '<div style="display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap;">'
    body4 += f'<div><div class="wto-muted" style="margin-bottom:4px;">Gold</div>{badge(gold_label or "—")}</div>'
    body4 += f'<div><div class="wto-muted" style="margin-bottom:4px;">模型预测</div>{badge(pred_label or "—")}</div>'
    body4 += f'<div><div class="wto-muted" style="margin-bottom:4px;">一致性</div><div style="padding-top:4px;">{consistency_indicator(gold_label, pred_label)}</div></div>'
    body4 += '</div>'

    # 输入可见性
    if in_fn:
        caveat_box(
            "⚠ 脚注锚点——模型输入（context_window）可能不含被引案件名。"
            "模型只能看到上下文的标记特征，这是脚注类错误的主要来源。"
        )

    if gold_note and gold_note != "nan":
        body4 += f'<div class="wto-muted" style="margin-top:10px;">Gold 标注理由：{escape(gold_note[:200])}</div>'

    render_card("判断对照", body_html=body4)


def _para_sort_key(pid: str):
    """段落号排序：7.133 → (7, 133)。"""
    try:
        parts = str(pid).split(".")
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except (ValueError, IndexError):
        return (999, 0)
