"""证据层：包装 AnchorLocator，统一提供切片、高亮、页码。

所有页面都通过这里取证据，不直接调 AnchorLocator，避免偏移基准选择散落。
"""
from __future__ import annotations

import sys
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "extract"))

from anchor_locator import AnchorLocator  # noqa: E402

import streamlit as st


@st.cache_resource(show_spinner=False)
def _get_locator() -> AnchorLocator:
    """单例 AnchorLocator（加载 anchors + parsed，约 1s）。"""
    return AnchorLocator()


@st.cache_resource(show_spinner=False)
def _get_locator_v3() -> AnchorLocator:
    """v3 版定位器（给检索页用）。"""
    return AnchorLocator(str(ROOT / "data" / "anchors" / "anchors_v3.csv"))


def resolve_anchor(anchor_id: str, version: str = "v2") -> dict:
    """解析锚点：返回文本、切片、高亮 HTML、页码。

    返回:
        {
            "anchor_id", "doc_id", "para_id", "citation_span",
            "in_footnote", "basis", "footnote_index", "footnote_fn_id",
            "text", "slice", "ok", "page_pdf", "page_pdf_start",
            "page_pdf_end", "page_printed", "page_printed_start",
            "highlighted_html", "context_pre", "context_post",
        }
    """
    loc = _get_locator_v3() if version == "v3" else _get_locator()
    r = loc.resolve(anchor_id)
    ev = loc.evidence(anchor_id) if anchor_id in loc.anchors.index else {}

    # 高亮 HTML
    base_text = r.get("text") or ""
    span = r.get("citation_span") or ""
    char_start = r.get("char_start", 0)
    char_end = r.get("char_end", 0)

    if base_text and span and base_text[char_start:char_end] == span:
        pre = escape(base_text[:char_start])
        mid = escape(base_text[char_start:char_end])
        post = escape(base_text[char_end:])
        highlighted = f"{pre}<mark class='wto-highlight'>{mid}</mark>{post}"
    else:
        highlighted = escape(base_text)

    # 页码
    page_info: dict = {}
    if r.get("in_footnote"):
        page_info["page_pdf"] = r.get("page_pdf", 0)
        page_info["page_printed"] = r.get("page_printed", "")
    else:
        page_info["page_pdf_start"] = r.get("page_pdf_start", 0)
        page_info["page_pdf_end"] = r.get("page_pdf_end", 0)
        page_info["page_printed_start"] = r.get("page_printed_start", "")
        page_info["page_printed_end"] = r.get("page_printed_end", "")

    return {
        **r,
        **page_info,
        "highlighted_html": highlighted,
        "context_pre": ev.get("context_pre", ""),
        "context_post": ev.get("context_post", ""),
    }


def get_page_text(anchor_id: str) -> str:
    """取锚点所在段落/脚注的原文（用于证据页展示）。"""
    r = resolve_anchor(anchor_id)
    return r.get("text") or ""


def format_page_label(resolved: dict) -> str:
    """格式化页码展示文案。"""
    if resolved.get("in_footnote"):
        pg = resolved.get("page_pdf", 0)
        printed = resolved.get("page_printed", "")
        if pg == 0:
            return "页码未定位"
        s = f"PDF 第 {pg} 页"
        if printed:
            s += f"（报告标注 Page {printed}）"
        return s
    else:
        pg_s = resolved.get("page_pdf_start", 0)
        pg_e = resolved.get("page_pdf_end", 0)
        printed = resolved.get("page_printed_start", "")
        if pg_s == 0:
            return "页码未定位"
        if pg_e > pg_s:
            s = f"PDF 第 {pg_s}–{pg_e} 页"
        else:
            s = f"PDF 第 {pg_s} 页"
        if printed:
            s += f"（报告标注 Page {printed}）"
        return s


def pdf_exists(doc_id: str) -> bool:
    """PDF 文件是否存在。"""
    return (ROOT / "data" / "raw" / f"{doc_id}.pdf").exists()
