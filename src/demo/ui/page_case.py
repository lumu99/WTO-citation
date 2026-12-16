"""案件档案：选一个被引案件，看它在哪些报告、哪一段、被怎样使用。"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from data_access import load_anchor_gold
from evidence import resolve_anchor, format_page_label
from ui.theme import page_header, ALL_LABELS, LABEL_COLORS
from ui.components import badge


def _case_list(df: pd.DataFrame) -> list[str]:
    s = df["cited_case_short"].dropna().astype(str)
    s = s[s.str.strip() != ""]
    return s.value_counts().index.tolist()


def render() -> None:
    page_header("选一个被引案件，看它在哪些报告、哪一段、被怎样使用。")
    df = load_anchor_gold()
    cases = _case_list(df)
    if not cases:
        st.info("暂无被引案件数据。")
        return

    top = st.columns([3, 1])
    with top[0]:
        case = st.selectbox("被引案件（按被引次数排序）", cases, index=0)
    sub = df[df["cited_case_short"] == case].copy()
    with top[1]:
        st.metric("被引次数", int(len(sub)))

    cid = sub["cited_case_id"].dropna().iloc[0] if sub["cited_case_id"].notna().any() else ""
    areas = sorted(set(sub["agreement_area"].dropna().astype(str)))
    years = sorted(int(y) for y in sub["report_year"].dropna().unique())
    span = f"{years[0]}–{years[-1]}" if years else "—"
    st.markdown(
        f'<div class="wto-card">'
        f'<div class="wto-card-label">案件概要</div>'
        f'<div class="wto-card-title">{case} {("（" + str(cid) + "）") if cid else ""}</div>'
        f'<div class="wto-muted">协定：{", ".join(areas) if areas else "—"} · 引用年份：{span} · 被引 {len(sub)} 次</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    labeled = sub[sub["function_label"].notna() & (sub["function_label"] != "")]
    st.markdown("**功能分布（有金标的引用）**")
    if len(labeled):
        dist = labeled["function_label"].value_counts().reindex(ALL_LABELS).fillna(0).reset_index()
        dist.columns = ["标签", "次数"]
        chart = alt.Chart(dist).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("次数:Q", title=None),
            y=alt.Y("标签:N", title=None, sort=ALL_LABELS),
            color=alt.Color("标签:N", scale=alt.Scale(domain=ALL_LABELS,
                range=[LABEL_COLORS[k] for k in ALL_LABELS]), legend=None),
        ).properties(height=150)
        st.altair_chart(chart, use_container_width=True)
        st.caption(f"{len(labeled)} / {len(sub)} 条有金标功能标签；其余为未标注锚点。")
    else:
        st.caption("该案件暂无金标功能标签。")

    st.markdown(f"**引用列表（共 {len(sub)} 条，显示前 {min(len(sub), 30)} 条）**")
    for _, row in sub.head(30).iterrows():
        _citation_card(row)


def _citation_card(row: pd.Series) -> None:
    anchor_id = row["anchor_id"]
    label = row.get("function_label")
    in_fn = str(row.get("in_footnote", "")).lower() == "true"
    try:
        pg = format_page_label(resolve_anchor(anchor_id))
    except Exception:
        pg = ""
    badge_html = badge(label) if isinstance(label, str) and label else '<span class="wto-muted">未标注</span>'
    quote = str(row.get("evidence_quote") or "").strip() or str(row.get("citation_span") or "")
    fn_html = ' <span class="wto-fn-tag">脚注</span>' if in_fn else ""
    st.markdown(
        f'<div class="wto-search-card">'
        f'<div class="wto-search-title">{row["doc_id"]} §{row["para_id"]} · {badge_html}{fn_html}</div>'
        f'<div class="wto-search-snippet">{quote[:150]}</div>'
        f'<div class="wto-search-meta"><span>{pg}</span><span>{anchor_id}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
