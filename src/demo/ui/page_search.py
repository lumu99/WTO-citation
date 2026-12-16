"""检索页：案件号 + 文本 TF-IDF 检索，结果卡片可跳转证据页。"""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_access import load_anchors, load_gold_val, ROOT
from ui.theme import page_header, caveat_box
from ui.components import badge

ALL_LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]


@st.cache_resource(show_spinner=False)
def _build_index():
    """TF-IDF 索引（v3 锚点池）。"""
    anchors = load_anchors("v3")
    texts = anchors["citation_span"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000)
    matrix = vectorizer.fit_transform(texts)
    return anchors, vectorizer, matrix


def render() -> None:
    page_header("按案件号或描述找到相关段落，并能跳到证据页。")

    caveat_box(
        "TF-IDF 演示原型，未做相关性标注，不报告 Recall/MRR/nDCG。"
    )

    anchors, vectorizer, matrix = _build_index()

    col_search = st.columns([2, 3, 1])
    case_id = col_search[0].text_input("案件号", placeholder="例如 DS437")
    query = col_search[1].text_input("文本描述", placeholder="输入英文描述或引用片段")
    top_k = col_search[2].slider("返回条数", 1, 10, 5)

    if not st.button("检索", type="primary") or (not case_id.strip() and not query.strip()):
        _render_empty_state(anchors)
        return

    # 案件号精确匹配
    matches: list[tuple[pd.Series, float]] = []
    if case_id.strip():
        mask = pd.Series(False, index=anchors.index)
        cid_lower = case_id.strip().casefold()
        for col in ["cited_case_id", "cited_case_short", "doc_id", "anchor_id"]:
            if col in anchors.columns:
                mask |= anchors[col].fillna("").astype(str).str.casefold().str.contains(cid_lower, regex=False)
        exact = anchors[mask]
        if len(exact):
            st.success(f"案件号匹配：{len(exact)} 条")
            for _, row in exact.head(top_k).iterrows():
                matches.append((row, 1.0))
        elif query.strip():
            st.info("无精确案件号匹配，按文本相似度检索。")

    # 文本 TF-IDF 检索
    if not matches and query.strip():
        vec = vectorizer.transform([query])
        scores = cosine_similarity(vec, matrix).ravel()
        indices = scores.argsort()[::-1][:top_k]
        for idx in indices:
            if scores[idx] > 0:
                matches.append((anchors.iloc[int(idx)], float(scores[idx])))
        if not matches:
            st.warning("未找到相关结果。请换案件号、缩短查询或查看可用案件列表。")
            return

    # 结果列表
    if not matches:
        if case_id.strip() and not query.strip():
            st.warning(f"未找到案件号 {case_id} 的匹配。请检查写法，或补充英文文本进行相似检索。")
        return

    st.caption(f"命中 {len(matches)} 条 · 排序：{'精确匹配' if case_id.strip() else 'TF-IDF 相似度'}（演示，不计分）")

    for rank, (row, score) in enumerate(matches, start=1):
        _render_result_card(rank, row, score)


def _render_result_card(rank: int, row: pd.Series, score: float) -> None:
    """渲染搜索结果卡。"""
    anchor_id = row.get("anchor_id", "")
    doc_id = row.get("doc_id", "")
    para_id = row.get("para_id", "")
    span = str(row.get("citation_span", ""))
    cited = str(row.get("cited_case_short", ""))
    in_fn = str(row.get("in_footnote", "")).lower() == "true"

    # Gold 标签
    gold_val = load_gold_val()
    gold_label = ""
    gold_match = gold_val[gold_val["anchor_id"] == anchor_id]
    if len(gold_match):
        gold_label = str(gold_match.iloc[0].get("function_label", ""))

    badge_html = badge(gold_label) if gold_label else '<span class="wto-muted">未标注</span>'
    fn_tag = '<span class="wto-fn-tag">脚注</span>' if in_fn else ""

    body = (
        f'<div class="wto-search-card">'
        f'<div class="wto-search-title">'
        f'{rank}. {escape(doc_id)} §{escape(str(para_id))} · {badge_html} {fn_tag}'
        f'</div>'
        f'<div class="wto-search-snippet">"{escape(span[:100])}"</div>'
        f'<div class="wto-search-meta">'
        f'<span>被引：{escape(cited)}</span>'
        f'<span>相似度 {score:.3f}</span>'
        f'<span>{escape(anchor_id)}</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(body, unsafe_allow_html=True)

    # 跳转按钮
    col_btn = st.columns([1, 4])
    if col_btn[0].button("查看证据", key=f"jump_{rank}_{anchor_id}"):
        st.session_state["evidence_anchor"] = anchor_id
        st.session_state["nav_target"] = "证据"
        st.session_state["nav_jump_msg"] = f"已跳转到证据页：{anchor_id}"
        st.rerun()


def _render_empty_state(anchors: pd.DataFrame) -> None:
    """空状态提示。"""
    st.markdown(
        '<div class="wto-card" style="text-align:center;padding:36px;">'
        '<div style="color:#5B6B85;font-size:15px;">'
        "输入案件号或英文描述开始检索"
        "</div>"
        '<div style="color:#5B6B85;font-size:13px;margin-top:6px;">'
        f"锚点池 {len(anchors):,} 条 · 支持 DSxxx 案件号与文本检索"
        "</div></div>",
        unsafe_allow_html=True,
    )
