"""查询页：条件查询 + 文本检索（规则匹配，非生成式）。"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_access import load_anchor_gold, load_anchors
from evidence import resolve_anchor, format_page_label
from ui.theme import page_header, ALL_LABELS
from ui.components import badge

AREA_ALIASES = [("ada", "ADA"), ("scm", "SCM"), ("sa", "SA"),
                ("反倾销", "ADA"), ("补贴", "SCM"), ("保障", "SA")]
LABEL_ALIASES = [("adopt", "ADOPT"), ("distinguish", "DISTINGUISH"), ("depart", "DEPART"),
                 ("recite", "RECITE"), ("neutral", "NEUTRAL"),
                 ("沿用", "ADOPT"), ("区分", "DISTINGUISH"), ("背离", "DEPART"),
                 ("转述", "RECITE"), ("中性", "NEUTRAL")]


def _parse(q: str):
    ql = q.lower()
    area = next((v for k, v in AREA_ALIASES if k in ql), None)
    label = next((v for k, v in LABEL_ALIASES if k in ql), None)
    m = re.search(r"ds\s?\d{2,4}", ql)
    case = m.group(0).replace(" ", "").upper() if m else None
    ym = re.search(r"(19|20)\d{2}", q)
    year = int(ym.group(0)) if ym else None
    return area, label, case, year


@st.cache_resource(show_spinner=False)
def _build_index():
    anchors = load_anchors("v3")
    texts = anchors["citation_span"].fillna("").astype(str).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000)
    mat = vec.fit_transform(texts)
    return anchors, vec, mat


def render() -> None:
    page_header("查引用：按协定/功能/案件/年份筛选，或按文本描述检索。")
    tab_cond, tab_text = st.tabs(["条件查询", "文本检索"])
    with tab_cond:
        _render_structured()
    with tab_text:
        _render_text()


def _render_structured() -> None:
    df = load_anchor_gold()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        area = st.selectbox("协定", ["全部", "ADA", "SCM", "SA"])
    with c2:
        label = st.selectbox("功能", ["全部"] + ALL_LABELS)
    with c3:
        case_q = st.text_input("案件号", placeholder="DS436")
    with c4:
        year_q = st.number_input("年份", min_value=0, max_value=2030, value=0, step=1)
    q = st.text_input("或者一句话问", placeholder="例如：SCM 下的 DEPART ／ DS436 被怎么用")

    if not st.button("查询", type="primary", key="structured_go"):
        st.markdown('<div class="wto-card" style="text-align:center;padding:30px;">'
                    '<div class="wto-muted">输入条件后点「查询」；也可以直接用一句话问。</div></div>',
                    unsafe_allow_html=True)
        return

    p_area, p_label, p_case, p_year = _parse(q) if q.strip() else (None, None, None, None)
    use_area = p_area or (area if area != "全部" else None)
    use_label = p_label or (label if label != "全部" else None)
    use_case = p_case or (case_q.strip().upper() if case_q.strip() else None)
    use_year = p_year or (int(year_q) if year_q else None)

    sub = df
    if use_area:
        sub = sub[sub["agreement_area"].astype(str).str.upper() == use_area]
    if use_label:
        sub = sub[sub["function_label"] == use_label]
    if use_case:
        c = str(use_case).replace("DS", "")
        mask = (sub["cited_case_id"].astype(str).str.contains(c, regex=False, na=False)
                | sub["cited_case_short"].astype(str).str.contains(str(use_case), case=False, regex=False, na=False))
        sub = sub[mask]
    if use_year:
        sub = sub[sub["report_year"] == use_year]

    st.caption(f"命中 {len(sub)} 条 · 条件：协定={use_area or '不限'} · 功能={use_label or '不限'} · 案件={use_case or '不限'} · 年份={use_year or '不限'}")
    if sub.empty:
        st.info("没有符合条件的引用。试试放宽条件。")
        return
    for _, row in sub.head(40).iterrows():
        _card(row)
    if len(sub) > 40:
        st.caption(f"仅显示前 40 条，共 {len(sub)} 条。")


def _render_text() -> None:
    anchors, vec, mat = _build_index()
    c1, c2 = st.columns([3, 1])
    with c1:
        query = st.text_input("文本描述", placeholder="输入英文描述或引用片段")
    with c2:
        top_k = st.slider("返回条数", 1, 10, 5)
    if not st.button("检索", type="primary", key="text_go") or not query.strip():
        st.caption("按文本相似度检索引用片段（TF-IDF 演示，不计分）。")
        return
    scores = cosine_similarity(vec.transform([query]), mat).ravel()
    idx = scores.argsort()[::-1][:top_k]
    hits = [(int(i), float(scores[i])) for i in idx if scores[i] > 0]
    st.caption(f"命中 {len(hits)} 条 · TF-IDF 相似度（演示，不计分）")
    if not hits:
        st.warning("未找到相关结果，换个描述或缩短查询。")
        return
    for rank, (i, s) in enumerate(hits, start=1):
        _search_card(rank, anchors.iloc[i], s)


def _card(row: pd.Series) -> None:
    _anchor_card(row)


def _search_card(rank: int, row: pd.Series, score: float) -> None:
    _anchor_card(row, prefix=f"{rank}. ", extra=f"<span>相似度 {score:.3f}</span>")


def _anchor_card(row: pd.Series, prefix: str = "", extra: str = "") -> None:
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
        f'<div class="wto-search-title">{prefix}{row["doc_id"]} §{row["para_id"]} · {badge_html}{fn_html}</div>'
        f'<div class="wto-search-snippet">{quote[:150]}</div>'
        f'<div class="wto-search-meta"><span>{pg}</span>{extra}<span>{anchor_id}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
