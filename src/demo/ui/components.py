"""可复用 UI 组件：徽章、分数条、卡片、热力图、分层条形。

所有组件返回 HTML 字符串（通过 st.markdown 渲染）或 Altair 图表。
"""
from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from .theme import (
    LABEL_COLORS, LABEL_CN, ALL_LABELS,
    BG_CARD, BORDER, BG_TABLE_HEADER, BAR_TRACK, TEXT_DARK, TEXT_MUTED,
    SUCCESS, DANGER, WARNING,
)


# ── 徽章 ──────────────────────────────────────────────────────
def badge(label: str, size: str = "md") -> str:
    """标签徽章：色块 + 大写标签 + 中文释义。"""
    color = LABEL_COLORS.get(label, "#6B7280")
    cn = LABEL_CN.get(label, "")
    cls = "wto-badge-sm" if size == "sm" else "wto-badge"
    return (
        f'<span class="{cls}" style="border-left-color:{color};">'
        f'<span style="color:{color};">{escape(label)}</span>'
        f'<span class="wto-badge-cn">{cn}</span>'
        f"</span>"
    )


def footnote_tag(index: int, fn_id: str | None = None) -> str:
    """脚注标签。"""
    fid = f" fn_id {fn_id}" if fn_id else ""
    return f'<span class="wto-fn-tag">脚注 {index}{fid}</span>'


def render_badge(label: str, size: str = "md") -> None:
    st.markdown(badge(label, size), unsafe_allow_html=True)


# ── 分数条 ────────────────────────────────────────────────────
def score_bars(scores: dict[str, float], highlight_label: str | None = None) -> str:
    """五类分数横向条。highlight_label 对应的条加粗。"""
    rows = []
    # 按分数降序
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    for label, score in ordered:
        color = LABEL_COLORS.get(label, "#6B7280")
        pct = max(0, min(100, score * 100))
        bold = "font-weight:700;" if label == highlight_label else ""
        rows.append(
            f'<div class="wto-score-row">'
            f'<span class="wto-score-label" style="{bold}">{escape(label)}</span>'
            f'<div class="wto-score-track">'
            f'<div class="wto-score-fill" style="width:{pct:.1f}%;background:{color};"></div>'
            f'</div>'
            f'<span class="wto-score-value">{score:.4f}</span>'
            f'</div>'
        )
    return "".join(rows)


def render_score_bars(scores: dict[str, float], highlight_label: str | None = None) -> None:
    st.markdown(score_bars(scores, highlight_label), unsafe_allow_html=True)


# ── 卡片 ──────────────────────────────────────────────────────
def card(label: str, title: str = "", body_html: str = "") -> str:
    """证据卡：白底、1px 边框、左上角小标签。"""
    title_html = f'<div class="wto-card-title">{title}</div>' if title else ""
    return (
        f'<div class="wto-card">'
        f'<div class="wto-card-label">{escape(label)}</div>'
        f'{title_html}'
        f'<div>{body_html}</div>'
        f'</div>'
    )


def render_card(label: str, title: str = "", body_html: str = "") -> None:
    st.markdown(card(label, title, body_html), unsafe_allow_html=True)


# ── HTML 表格 ─────────────────────────────────────────────────
def html_table(headers: list[str], rows: list[list], baseline_row: int | None = None,
               num_cols: set[int] | None = None) -> str:
    """主结果 HTML 表。baseline_row 行加粗。num_cols 中的列右对齐等宽。"""
    num_cols = num_cols or set()
    th = "".join(
        f'<th class="{"num" if i in num_cols else ""}">{escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    trs = []
    for ri, row in enumerate(rows):
        cls = ' class="baseline"' if ri == baseline_row else ""
        tds = []
        for ci, cell in enumerate(row):
            cls_td = ' class="num"' if ci in num_cols else ""
            tds.append(f"<td{cls_td}>{cell}</td>")
        trs.append(f"<tr{cls}>{''.join(tds)}</tr>")
    return f'<table class="wto-table"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def render_html_table(headers: list[str], rows: list[list], baseline_row: int | None = None,
                      num_cols: set[int] | None = None) -> None:
    st.markdown(html_table(headers, rows, baseline_row, num_cols), unsafe_allow_html=True)


# ── 混淆矩阵热力图 ────────────────────────────────────────────
def confusion_heatmap(cm: pd.DataFrame) -> alt.Chart:
    """5×5 混淆矩阵热力图。行=Gold，列=预测。"""
    cm = cm.reindex(index=ALL_LABELS, columns=ALL_LABELS, fill_value=0)
    records = []
    for gold_label in cm.index:
        for pred_label in cm.columns:
            count = int(cm.loc[gold_label, pred_label])
            records.append({
                "Gold": gold_label,
                "预测": pred_label,
                "计数": count,
                "对角": gold_label == pred_label,
            })
    df = pd.DataFrame(records)
    max_val = max(df["计数"].max(), 1)

    base = alt.Chart(df).encode(
        x=alt.X("预测:O", sort=ALL_LABELS, title=None),
        y=alt.Y("Gold:O", sort=list(reversed(ALL_LABELS)), title=None),
    )
    rects = base.mark_rect().encode(
        color=alt.Color("计数:Q",
                        scale=alt.Scale(domain=[0, max_val], range=["#F3ECE2", "#A65E2E"]),
                        legend=None),
    )
    text = base.mark_text(baseline="middle", fontSize=13).encode(
        text="计数:Q",
        color=alt.condition(alt.datum.计数 > max_val * 0.5,
                            alt.value("#FFFFFF"), alt.value("#2B2118")),
    )
    return (rects + text).properties(width=340, height=340)


# ── 分层条形图 ────────────────────────────────────────────────
def stratified_bar(body_f1: float, fn_f1: float,
                   body_prior: float, fn_prior: float) -> alt.Chart:
    """正文 vs 脚注 macro-F1，同图画组内先验参照。

    注意：Altair 6 不允许对 faceted chart 做 layer，故用分组条形（x/xOffset），
    不用 row facet。
    """
    df = pd.DataFrame([
        {"组": "正文 (n=27)", "类型": "模型 macro-F1", "值": body_f1},
        {"组": "正文 (n=27)", "类型": "组内先验", "值": body_prior},
        {"组": "脚注 (n=32)", "类型": "模型 macro-F1", "值": fn_f1},
        {"组": "脚注 (n=32)", "类型": "组内先验", "值": fn_prior},
    ])
    color = alt.Color("类型:N",
                      scale=alt.Scale(domain=["模型 macro-F1", "组内先验"],
                                      range=["#A65E2E", "#E7DCCB"]),
                      legend=alt.Legend(title=None, labelFontSize=12))
    x = alt.X("组:N", title=None, axis=alt.Axis(labelAngle=0))
    x_off = alt.XOffset("类型:N", title=None)
    y = alt.Y("值:Q", scale=alt.Scale(domain=[0, 0.5]), title=None)
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=x, xOffset=x_off, y=y, color=color,
    )
    text = alt.Chart(df).mark_text(dy=-7, fontSize=12, color="#2B2118").encode(
        x=x, xOffset=x_off, y=y, text=alt.Text("值:Q", format=".3f"),
    )
    return (bars + text).properties(width=420, height=240)


# ── 一致性指示 ────────────────────────────────────────────────
def consistency_indicator(gold: str, pred: str) -> str:
    """Gold vs 预测一致性指示。"""
    if not gold or not pred:
        return ""
    match = gold == pred
    color = SUCCESS if match else DANGER
    symbol = "✓" if match else "✗"
    text = "一致" if match else "不一致"
    return (
        f'<span style="color:{color};font-weight:600;">{symbol} {text}</span>'
    )
