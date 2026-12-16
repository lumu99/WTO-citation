"""任务导向的研究入口：从统计概览进入可核查的引用案例。"""
from __future__ import annotations

import re

import altair as alt
import pandas as pd
import streamlit as st

from data_access import load_anchors, load_gold, load_stratified
from ui.theme import page_header

DEMO_ANCHOR = "DS523_PANEL_2018#7.10#01"


def _go(page: str, anchor: str | None = None) -> None:
    if anchor:
        st.session_state["evidence_anchor"] = anchor
    st.session_state["nav_target"] = page
    st.rerun()


def render() -> None:
    anchors = load_anchors("v2")
    gold = load_gold()
    st.markdown(
        '<div class="wto-home-hero"><div class="wto-eyebrow">WTO PRECEDENT RESEARCH</div>'
        '<h1>从一处引用，追到判断与原文证据</h1>'
        '<p>帮助研究者核查 WTO 报告中的先例如何被使用，并快速发现模型判断与原文之间的差异。</p>'
        '</div>', unsafe_allow_html=True,
    )
    st.markdown("### 从这里开始")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**01 · 查找已有引用**")
        st.caption("按案件号或引用描述定位报告段落。")
        if st.button("打开引用检索", use_container_width=True):
            _go("检索")
    with c2:
        st.markdown("**02 · 试判一段真实文本**")
        st.caption("载入项目中的裁决原文，让本机模型现场预测五类功能标签。")
        if st.button("试判示例文本", type="primary", use_container_width=True):
            from data_access import get_sample_anchors
            sample = next((s for s in get_sample_anchors() if not s["in_footnote"]), get_sample_anchors()[0])
            st.session_state["judge_demo_anchor"] = sample["anchor_id"]
            st.session_state["judge_auto_run"] = True
            _go("判定")
    with c3:
        st.markdown("**03 · 试判一段新文本**")
        st.caption("本机 B1 分类器现场推理；结果没有 Gold。")
        if st.button("打开新文本判定", use_container_width=True):
            _go("判定")

    st.markdown("### 当前研究范围")
    k1, k2, k3 = st.columns(3)
    k1.metric("官方报告", f"{anchors['doc_id'].nunique()}", "覆盖 20 个争端")
    k2.metric("引用锚点", f"{len(anchors):,}", "正文与脚注")
    k3.metric("五类 Gold 标签", f"{len(gold)}", "人工标注样本")

    st.markdown("### 动态数据面板")
    st.caption("筛选年份与协定，图表会即时更新。Gold 分布只统计人工标注样本；趋势图统计引用锚点。")
    years = anchors["report_year"].dropna().astype(int)
    yr_min, yr_max = int(years.min()), int(years.max())
    year_range = st.slider("报告年份", yr_min, yr_max, (yr_min, yr_max), key="home_year_range")
    areas = ["全部"] + sorted(anchors["agreement_area"].dropna().astype(str).unique().tolist())
    selected_area = st.selectbox("协定领域", areas, key="home_area_filter")
    base = anchors[anchors["report_year"].between(*year_range)].copy()
    if selected_area != "全部":
        base = base[base["agreement_area"].astype(str) == selected_area]
    gold_base = gold[["anchor_id", "function_label"]].merge(
        anchors[["anchor_id", "report_year", "agreement_area"]], on="anchor_id", how="left"
    )
    gold_base = gold_base[gold_base["report_year"].between(*year_range)]
    if selected_area != "全部":
        gold_base = gold_base[gold_base["agreement_area"].astype(str) == selected_area]
    a, b = st.columns(2)
    with a:
        st.markdown("**引用功能分布 · Gold 子集**")
        dist = gold_base["function_label"].value_counts().rename_axis("功能").reset_index(name="数量")
        if not dist.empty:
            chart = alt.Chart(dist).mark_bar(cornerRadiusEnd=5).encode(
                x=alt.X("数量:Q", title="标注数"),
                y=alt.Y("功能:N", sort="-x", title=None),
                color=alt.Color("功能:N", legend=None),
                tooltip=["功能", "数量"],
            ).properties(height=250)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("当前筛选条件下没有 Gold 标注。")
        st.caption(f"当前 n={len(gold_base)}；总 Gold={len(gold)}。")
    with b:
        st.markdown("**引用锚点年度趋势 · 全量锚点**")
        trend = base.dropna(subset=["report_year"]).groupby("report_year").size().reset_index(name="锚点数")
        chart = alt.Chart(trend).mark_area(line={"color": "#A65E2E"}, color="#D9A675", opacity=0.32).encode(
            x=alt.X("report_year:O", title="报告年份"),
            y=alt.Y("锚点数:Q", title="锚点数"),
            tooltip=[alt.Tooltip("report_year:O", title="年份"), "锚点数"],
        ).properties(height=250)
        st.altair_chart(chart, use_container_width=True)
        st.caption(f"当前 n={len(base):,}；筛选变化只改变展示范围，不改变冻结评测集。")

    _render_chat(anchors, gold)

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### 你可以用它回答")
        st.markdown(
            "- 这处引用来自哪份报告、哪个段落或脚注？\n"
            "- 裁决者是在沿用、区分、背离、转述还是中性提及先例？\n"
            "- 标签依据是什么原文？模型看到的文本是否包含被引案件名？"
        )
    with right:
        st.markdown("### 研究流程")
        st.markdown(
            '<div class="wto-flow">报告 PDF <span>→</span> 引用锚点 <span>→</span> 人工 Gold / 模型判断 '
            '<span>→</span> 原文证据核查</div>', unsafe_allow_html=True,
        )
        st.caption("范围说明：语料统计、Gold 标注和模型评测使用不同数据子集，查看实验页时请以各图表标注的分母为准。")

    st.markdown("### 深入核查示例")
    st.info("如果模型结果需要追溯，再从判定页跳转到报告原文、脚注与 PDF 页码。")


def render_dashboard() -> None:
    anchors = load_anchors("v2")
    gold = load_gold()
    st.markdown("# WTO 引用数据动态看板")
    st.caption("按年份和协定领域筛选，观察引用功能分布与引用锚点年度变化。")
    years = anchors["report_year"].dropna().astype(int)
    yr_min, yr_max = int(years.min()), int(years.max())
    year_range = st.slider("报告年份", yr_min, yr_max, (yr_min, yr_max), key="dashboard_year_range")
    areas = ["全部"] + sorted(anchors["agreement_area"].dropna().astype(str).unique().tolist())
    selected_area = st.selectbox("协定领域", areas, key="dashboard_area_filter")
    base = anchors[anchors["report_year"].between(*year_range)].copy()
    if selected_area != "全部":
        base = base[base["agreement_area"].astype(str) == selected_area]
    gold_base = gold[["anchor_id", "function_label"]].merge(
        anchors[["anchor_id", "report_year", "agreement_area"]], on="anchor_id", how="left"
    )
    gold_base = gold_base[gold_base["report_year"].between(*year_range)]
    if selected_area != "全部":
        gold_base = gold_base[gold_base["agreement_area"].astype(str) == selected_area]
    a, b = st.columns(2)
    with a:
        st.markdown("### 引用功能分布 · Gold 子集")
        dist = gold_base["function_label"].value_counts().rename_axis("功能").reset_index(name="数量")
        if not dist.empty:
            chart = alt.Chart(dist).mark_bar(cornerRadiusEnd=5).encode(
                x=alt.X("数量:Q", title="标注数"), y=alt.Y("功能:N", sort="-x", title=None),
                color=alt.Color("功能:N", legend=None), tooltip=["功能", "数量"],
            ).properties(height=340)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("当前筛选条件下没有 Gold 标注。")
        st.caption(f"当前 n={len(gold_base)}；Gold 总样本={len(gold)}。")
    with b:
        st.markdown("### 引用锚点年度趋势 · 全量锚点")
        trend = base.dropna(subset=["report_year"]).groupby("report_year").size().reset_index(name="锚点数")
        chart = alt.Chart(trend).mark_area(line={"color": "#A65E2E"}, color="#D9A675", opacity=0.32).encode(
            x=alt.X("report_year:O", title="报告年份"), y=alt.Y("锚点数:Q", title="锚点数"),
            tooltip=[alt.Tooltip("report_year:O", title="年份"), "锚点数"],
        ).properties(height=340)
        st.altair_chart(chart, use_container_width=True)
        st.caption(f"当前 n={len(base):,}；此图统计锚点，不是 Gold 或模型评测样本。")

    st.markdown("### 模型在正文与脚注上的表现")
    strat = load_stratified()
    model_names = {
        "b0_logreg": "B0 结构基线", "b1_tfidf_svm": "B1 TF-IDF + SVM",
        "b2_bert": "B2 LegalBERT", "b3_late_legalbert": "B3 Late Fusion",
    }
    available = strat["model"].dropna().unique().tolist()
    selected_model = st.selectbox("查看模型", available, format_func=lambda x: model_names.get(x, x), key="dashboard_model")
    perf = strat[strat["model"] == selected_model].copy()
    perf["文本位置"] = perf["in_footnote"].map({True: "脚注", False: "正文"})
    perf["Macro-F1"] = perf["macro_f1_5label"]
    chart = alt.Chart(perf).mark_bar(cornerRadiusEnd=6).encode(
        x=alt.X("文本位置:N", title=None), y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 1]), title="Macro-F1"),
        color=alt.Color("文本位置:N", scale=alt.Scale(domain=["正文", "脚注"], range=["#9B8B76", "#A65E2E"]), legend=None),
        tooltip=[alt.Tooltip("文本位置:N"), alt.Tooltip("Macro-F1:Q", format=".3f"), alt.Tooltip("n:Q", title="验证样本数")],
    ).properties(height=260)
    st.altair_chart(chart, use_container_width=True)
    st.caption("冻结 val=59：正文 n=27、脚注 n=32。此图解释输入位置差异，不与全量 3,155 锚点统计混算。")


def render_chat_page() -> None:
    st.markdown("# 对话式引用查询")
    _render_chat(load_anchors("v2"), load_gold())


def _render_chat(anchors: pd.DataFrame, gold: pd.DataFrame) -> None:
    st.markdown("### 对话式引用查询")
    st.caption("本地规则查询，不调用外部 AI 服务。可问：`DS523 的脚注引用有哪些？`、`2018 年 SCM 下 ADOPT 有多少条？`")
    with st.form("home_chat_form", clear_on_submit=True):
        prompt = st.text_input("你的问题", placeholder="例如：2018 年 SCM 下 ADOPT 有哪些引用？")
        submitted = st.form_submit_button("查询引用", type="primary")
    if submitted and prompt.strip():
        result, answer = _answer_query(prompt, anchors, gold)
        st.session_state.setdefault("home_chat_history", []).append({"q": prompt, "a": answer})
        st.session_state["home_chat_result"] = result
    for turn in st.session_state.get("home_chat_history", [])[-4:]:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            st.write(turn["a"])
    result = st.session_state.get("home_chat_result")
    if isinstance(result, pd.DataFrame) and not result.empty:
        st.dataframe(result[[c for c in ["doc_id", "para_id", "cited_case_short", "agreement_area", "function_label", "in_footnote", "anchor_id"] if c in result.columns]].head(12), hide_index=True, use_container_width=True)
        options = result["anchor_id"].astype(str).tolist()[:50]
        chosen = st.selectbox("选择一条打开证据", options, key="home_chat_anchor")
        if st.button("打开该引用证据", key="home_chat_open"):
            _go("证据", chosen)


def _answer_query(query: str, anchors: pd.DataFrame, gold: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df = anchors.merge(gold[["anchor_id", "function_label"]], on="anchor_id", how="left")
    q = query.casefold()
    ds = re.search(r"ds\s?(\d{2,4})", q)
    year = re.search(r"(?:19|20)\d{2}", q)
    para = re.search(r"(?:第\s*)?(\d+\.\d+)", q)
    area = next((code for key, code in [("scm", "SCM"), ("ada", "ADA"), ("sa", "SA"), ("补贴", "SCM"), ("反倾销", "ADA"), ("保障", "SA")] if key in q), None)
    labels = {"adopt": "ADOPT", "沿用": "ADOPT", "distinguish": "DISTINGUISH", "区分": "DISTINGUISH", "depart": "DEPART", "背离": "DEPART", "recite": "RECITE", "转述": "RECITE", "neutral": "NEUTRAL", "中性": "NEUTRAL"}
    label = next((value for key, value in labels.items() if key in q), None)
    footnote = any(k in q for k in ("脚注", "footnote"))
    if ds:
        code = ds.group(1)
        df = df[df["doc_id"].astype(str).str.contains(f"DS{code}", case=False, regex=False) | df["cited_case_id"].astype(str).str.contains(code, case=False, regex=False)]
    if year:
        df = df[df["report_year"].astype("Int64") == int(year.group(0))]
    if para:
        df = df[df["para_id"].astype(str) == para.group(1)]
    if area:
        df = df[df["agreement_area"].astype(str).str.upper() == area]
    if label:
        df = df[df["function_label"] == label]
    if footnote:
        df = df[df["in_footnote"].astype(str).str.lower().isin(["true", "1"])]
    result = df.head(50).copy()
    scope = "、".join(x for x in [f"DS{ds.group(1)}" if ds else "", year.group(0) if year else "", area or "", label or "", "脚注" if footnote else ""] if x) or "未识别到具体筛选条件"
    if result.empty:
        return result, f"按“{scope}”筛选没有找到匹配引用。可以试试案件号（如 DS523）、年份、协定领域（SCM/ADA/SA）、功能标签或“脚注”。"
    return result, f"按“{scope}”找到 {len(df):,} 条匹配引用。下方列出最多 12 条；可选一条打开原文证据页。查询基于项目锚点与 Gold 表，不生成法律结论。"
