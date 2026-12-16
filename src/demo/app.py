"""WTO 先例引用功能识别 · 精简演示工作台。"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui.theme import inject_theme, topbar
from ui.page_judge import render as render_judge
from ui.page_compare import render as render_compare
from ui.page_evidence import render as render_evidence
from ui.page_search import render as render_search
from ui.page_failures import render as render_failures
from ui.page_eval import render as render_eval
from ui.page_home import render as render_home, render_dashboard, render_chat_page

PAGE_TITLES = ["研究总览", "动态看板", "对话查询", "检索", "证据", "判定", "对比", "失败库", "评测"]
RENDERERS = {
    "研究总览": render_home,
    "动态看板": render_dashboard,
    "对话查询": render_chat_page,
    "检索": render_search,
    "证据": render_evidence,
    "判定": render_judge,
    "对比": render_compare,
    "失败库": render_failures,
    "评测": render_eval,
}


def main() -> None:
    st.set_page_config(
        page_title="WTO 先例引用分析工作台",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()

    target = st.session_state.pop("nav_target", None)
    if target in PAGE_TITLES:
        st.session_state["demo_navigation"] = target
    if st.session_state.get("demo_navigation") not in PAGE_TITLES:
        st.session_state["demo_navigation"] = "研究总览"

    topbar("")
    page = st.segmented_control(
        "演示模块",
        options=PAGE_TITLES,
        key="demo_navigation",
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch",
    )

    if not page:
        page = "判定"
    RENDERERS[page]()

    


if __name__ == "__main__":
    main()
