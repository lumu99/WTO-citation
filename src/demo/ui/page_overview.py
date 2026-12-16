"""总览页：KPI + 语料看板 + 争端矩阵。"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from data_access import load_gold, load_anchors, load_metrics_all, load_model_summary, ROOT
from ui.theme import page_header, ALL_LABELS, LABEL_COLORS, LABEL_CN

BASELINE_F1 = 0.1774
TERRA = "#A65E2E"


def _kpi_card(value: str, label: str, sub: str = "") -> str:
    return (f'<div class="wto-kpi"><div class="wto-kpi-value">{value}</div>'
            f'<div class="wto-kpi-label">{label}</div>'
            f'<div class="wto-kpi-sub">{sub}</div></div>')


def _chart_title(title: str) -> None:
    st.markdown(f'<div class="wto-chart-title">{title}</div>', unsafe_allow_html=True)


def _donut_labels(gold: pd.DataFrame) -> alt.Chart:
    order = ["ADOPT", "NEUTRAL", "RECITE", "DISTINGUISH", "DEPART"]
    counts = gold["function_label"].value_counts().reindex(order).reset_index()
    counts.columns = ["标签", "计数"]
    counts["标签"] = counts["标签"].map(lambda x: f"{x} {LABEL_CN.get(x, '')}")
    counts["标注"] = counts["标签"].str.split(" ").str[0] + " " + counts["计数"].astype(str)
    base = alt.Chart(counts).encode(
        theta=alt.Theta("计数:Q", stack=True),
        color=alt.Color("标签:N",
            scale=alt.Scale(domain=list(counts["标签"]), range=[LABEL_COLORS[k] for k in order]),
            legend=None),
    )
    arc = base.mark_arc(outerRadius=82, innerRadius=44)
    txt = base.mark_text(radius=100, fontSize=10).encode(text="标注:N")
    return (arc + txt).properties(height=240)


def _area_label_heatmap(gold: pd.DataFrame) -> alt.Chart:
    g = gold.groupby(["agreement_area", "function_label"], dropna=False).size().reset_index(name="计数")
    g["agreement_area"] = g["agreement_area"].fillna("未知")
    chart = alt.Chart(g).mark_rect(stroke="#FFFFFF", strokeWidth=1).encode(
        x=alt.X("function_label:O", sort=ALL_LABELS, title=None),
        y=alt.Y("agreement_area:O", title=None),
        color=alt.Color("计数:Q", scale=alt.Scale(scheme="oranges"), legend=None),
    )
    text = chart.mark_text(fontSize=10).encode(
        text="计数:Q",
        color=alt.condition(alt.datum["计数"] > 25, alt.value("white"), alt.value("#2B2118")),
    )
    return (chart + text).properties(height=240)


def _doc_label_stack(gold: pd.DataFrame) -> alt.Chart:
    g = gold.groupby(["doc_type", "function_label"], dropna=False).size().reset_index(name="计数")
    return alt.Chart(g).mark_bar().encode(
        x=alt.X("doc_type:N", title=None),
        y=alt.Y("计数:Q", title=None),
        color=alt.Color("function_label:N", sort=ALL_LABELS,
            scale=alt.Scale(domain=ALL_LABELS, range=[LABEL_COLORS[k] for k in ALL_LABELS]),
            legend=None),
    ).properties(height=240)


def _year_trend(anchors: pd.DataFrame) -> alt.Chart:
    g = anchors.dropna(subset=["report_year"]).groupby("report_year").size().reset_index(name="锚点数")
    return alt.Chart(g).mark_line(point=True, color=TERRA).encode(
        x=alt.X("report_year:Q", title=None),
        y=alt.Y("锚点数:Q", title=None),
    ).properties(height=240)


def _footnote_split(anchors: pd.DataFrame) -> alt.Chart:
    g = anchors["in_footnote"].value_counts().reset_index()
    g.columns = ["类型", "计数"]
    g["类型"] = g["类型"].map({True: "脚注", False: "正文"})
    g["标注"] = g["类型"] + " " + g["计数"].astype(str)
    base = alt.Chart(g).encode(
        theta=alt.Theta("计数:Q", stack=True),
        color=alt.Color("类型:N",
            scale=alt.Scale(domain=["正文", "脚注"], range=[TERRA, "#C99B6B"]),
            legend=None),
    )
    arc = base.mark_arc(outerRadius=82, innerRadius=44)
    txt = base.mark_text(radius=100, fontSize=10).encode(text="标注:N")
    return (arc + txt).properties(height=240)


def _cited_top(anchors: pd.DataFrame) -> alt.Chart:
    top = anchors["cited_case_short"].fillna("未解析").value_counts().head(10).reset_index()
    top.columns = ["被引案件", "次数"]
    return alt.Chart(top).mark_bar(color=TERRA, cornerRadiusEnd=4).encode(
        x=alt.X("次数:Q", title=None),
        y=alt.Y("被引案件:N", sort="-x", title=None),
    ).properties(height=240)


def _dispute_matrix(anchors: pd.DataFrame) -> alt.Chart:
    a = anchors.dropna(subset=["complainant", "respondent"])
    g = a.groupby(["complainant", "respondent"]).size().reset_index(name="段落数")
    rows = g.groupby("complainant")["段落数"].sum().sort_values(ascending=False).index.tolist()
    cols = g.groupby("respondent")["段落数"].sum().sort_values(ascending=False).index.tolist()
    chart = alt.Chart(g).mark_rect(stroke="#FFFFFF", strokeWidth=1.5).encode(
        x=alt.X("respondent:N", title="被申诉方", sort=cols,
                axis=alt.Axis(labelAngle=0, labelFontSize=10)),
        y=alt.Y("complainant:N", title="申诉方", sort=rows),
        color=alt.Color("段落数:Q", scale=alt.Scale(scheme="oranges"), legend=None),
    )
    text = chart.mark_text(fontSize=10).encode(
        text="段落数:Q",
        color=alt.condition(alt.datum["段落数"] > 120, alt.value("white"), alt.value("#2B2118")),
    )
    return (chart + text).properties(height=alt.Step(44)).configure_view(stroke=None, fill="transparent")


def render() -> None:
    page_header("一屏看清这 25 份报告：语料规模、五类分布、协定与文书、被引案件与当事方。")
    gold = load_gold()
    anchors = load_anchors("v2")
    metrics = load_metrics_all()
    summary = load_model_summary()

    ymin, ymax = st.slider("年份范围（拖动即时更新下方图表）", 2000, 2023, (2000, 2023))
    af = anchors[anchors["report_year"].between(ymin, ymax)]

    n_reports = anchors["doc_id"].nunique()
    n_anchors = len(anchors)
    n_gold = len(gold)
    fn_pct = f"{anchors['in_footnote'].mean() * 100:.0f}%"
    best = f"{summary['macro_f1_mean'].max():.3f}"
    n_below = int((metrics["macro_f1"] <= BASELINE_F1 + 1e-9).sum())

    kpis = [
        _kpi_card(str(n_reports), "官方报告", "20 个争端"),
        _kpi_card(f"{n_anchors:,}", "引用锚点", "正文 + 脚注"),
        _kpi_card(str(n_gold), "金标样本", "五类功能"),
        _kpi_card(fn_pct, "脚注锚点占比", "输入常缺引用"),
        _kpi_card(best, "头条 macro-F1", f"基线 {BASELINE_F1}"),
        _kpi_card(f"{n_below}/39", "组 ≤ 平凡基线", "验证集"),
    ]
    st.markdown('<div class="wto-kpi-row">' + "".join(kpis) + "</div>", unsafe_allow_html=True)

    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        _chart_title("五类功能分布（Gold 341）")
        st.altair_chart(_donut_labels(gold), use_container_width=True)
    with r1c2:
        _chart_title("协定 × 功能（Gold 341）")
        st.altair_chart(_area_label_heatmap(gold), use_container_width=True)
    with r1c3:
        _chart_title("文书类型 × 功能（Gold 341）")
        st.altair_chart(_doc_label_stack(gold), use_container_width=True)

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        _chart_title("锚点年份趋势（3,155）")
        st.altair_chart(_year_trend(af), use_container_width=True)
    with r2c2:
        _chart_title("正文 vs 脚注（3,155）")
        st.altair_chart(_footnote_split(af), use_container_width=True)
    with r2c3:
        _chart_title("被引案件 Top 10（3,155）")
        st.altair_chart(_cited_top(af), use_container_width=True)

    st.markdown("### 争端当事方矩阵（谁告谁）")
    _chart_title("按申诉方 × 被申诉方的段落数（3,155 条锚点）")
    st.altair_chart(_dispute_matrix(af), use_container_width=True)

    st.markdown("### 系统流程")
    gif = ROOT / "results" / "figures" / "gif" / "anim01_pipeline.gif"
    if gif.exists():
        st.image(str(gif), use_container_width=True)
    st.caption("官方 PDF → 解析 → 锚点 → Gold → 模型 → 审计 → 演示（动图）")

    st.markdown("### 动态：被引案件累积引用")
    race = ROOT / "results" / "figures" / "gif" / "anim04_citation_race.gif"
    if race.exists():
        st.image(str(race), width=760)
    st.caption("2000–2023 累积被引 Top 8 的逐帧动画；拖动上方年份滑块不改变该动图（它自带时间轴）。")
