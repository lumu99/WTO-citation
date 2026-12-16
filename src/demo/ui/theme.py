"""CSS 主题与颜色 token。所有页面共用这一套变量。

标签色色盲友好，且不与中国股市红绿混用。
"""
from __future__ import annotations

import base64
from pathlib import Path
import streamlit as st

# ── 颜色 token ──────────────────────────────────────────────
PRIMARY = "#A65E2E"
TEXT_DARK = "#2B2118"
TEXT_MUTED = "#6B5A48"
BG_CARD = "#FFFFFF"
BG_SECONDARY = "#F3ECE2"
BG_TABLE_HEADER = "#F7F1E8"
BORDER = "#E7DCCB"
BAR_TRACK = "#EDE4D6"
SUCCESS = "#15803D"
WARNING = "#B45309"
DANGER = "#B91C1C"

# 五类标签色
LABEL_COLORS: dict[str, str] = {
    "ADOPT": "#1F6FEB",
    "DISTINGUISH": "#B45309",
    "DEPART": "#B91C1C",
    "RECITE": "#6D28D9",
    "NEUTRAL": "#6B7280",
}

LABEL_CN: dict[str, str] = {
    "ADOPT": "沿用",
    "DISTINGUISH": "区分",
    "DEPART": "背离",
    "RECITE": "转述",
    "NEUTRAL": "中性",
}

ALL_LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]

_CSS = """
<style>
/* 隐藏 Streamlit 自带界面（Deploy / 菜单 / 底部徽章） */
header, [data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stStatusWidget"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], .stAppDeployButton,
#MainMenu, footer { display: none !important; }

/* ── 全局 ── */
.stApp { background-color: #FAF6F0; }
.block-container { max-width: 1200px; margin: 0 auto; padding-top: 1.0rem; }
section[data-testid="stSidebar"] { background: #F7F1E8; }
section[data-testid="stSidebar"] * { color: #10213B; }

/* ── 排版 ── */
.wto-page-title {
    font-size: 24px; font-weight: 700; color: #10213B;
    margin: 0 0 4px 0; line-height: 1.3;
}
.wto-claim {
    font-size: 20px; color: #10213B; font-weight: 500;
    margin: 0 0 16px 0; line-height: 1.45;
}
.wto-muted { font-size: 13px; color: #5B6B85; line-height: 1.6; }
.wto-mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

/* ── 顶栏 ── */
.wto-topbar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 14px 22px; border-radius: 14px; margin-bottom: 22px;
    background: linear-gradient(135deg, #6B4A2E 0%, #A65E2E 100%);
    box-shadow: 0 3px 10px rgba(107, 74, 46, 0.18);
}
.wto-topbar-title {
    font-size: 17px; font-weight: 700; color: #FFFFFF;
    display: flex; align-items: center; gap: 10px;
}
.wto-topbar-title::before {
    content: ""; display: inline-block; width: 72px; height: 72px;
    margin-right: 18px; vertical-align: middle; flex: 0 0 auto;
    background-image: url("data:image/png;base64,__LOGO_B64__");
    background-size: contain; background-position: center; background-repeat: no-repeat;
}
.wto-topbar-meta { font-size: 12px; color: #F3ECE2; }

/* ── 演示导航 ── */
section[data-testid="stSidebar"] { display: none !important; }
[data-testid="stSegmentedControl"] {
    margin: 0 0 22px 0; padding: 5px; border: 1px solid #E7DCCB;
    border-radius: 12px; background: #FFFFFF;
    box-shadow: 0 1px 4px rgba(43, 33, 24, 0.05);
}
[data-testid="stSegmentedControl"] button {
    min-height: 40px; border-radius: 8px; color: #6B5A48;
    font-size: 14px; font-weight: 600;
}
[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
    color: #FFFFFF; background: #6B4A2E;
}
.wto-app-footer {
    border-top: 1px solid #E7DCCB; margin-top: 28px; padding: 12px 2px 4px;
    color: #6B5A48; font-size: 12px; line-height: 1.6;
}
@media (max-width: 760px) {
    .block-container { padding: 0.65rem 0.9rem 2rem; }
    .wto-topbar { padding: 10px 14px; border-radius: 10px; }
    .wto-topbar-title { font-size: 14px; }
    .wto-topbar-title::before { width: 36px; height: 36px; margin-right: 8px; }
    .wto-topbar-meta { font-size: 10px; text-align: right; }
    [data-testid="stSegmentedControl"] { overflow-x: auto; }
}

/* ── 卡片 ── */
.wto-card {
    background: #FFFFFF; border: 1px solid #E7DCCB; border-radius: 12px;
    padding: 18px 20px; margin-bottom: 16px;
    box-shadow: 0 1px 4px rgba(43, 33, 24, 0.06);
}
.wto-card-label {
    font-size: 12px; font-weight: 600; color: #5B6B85;
    text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px;
}
.wto-card-title { font-size: 15px; font-weight: 600; color: #10213B; margin-bottom: 8px; }

/* ── 徽章 ── */
.wto-badge {
    display: inline-flex; align-items: center; gap: 6px;
    height: 28px; padding: 0 12px; border-radius: 6px;
    border-left: 4px solid; font-size: 13px; font-weight: 600;
    color: #10213B; background: #F6F8FC;
}
.wto-badge-cn { font-size: 12px; font-weight: 400; color: #5B6B85; }
.wto-badge-sm { height: 22px; padding: 0 8px; font-size: 12px; }

/* ── 分数条 ── */
.wto-score-row { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.wto-score-label { width: 110px; font-size: 13px; font-weight: 500; color: #10213B; }
.wto-score-track {
    flex: 1; height: 10px; background: #E6ECF7; border-radius: 5px; overflow: hidden;
}
.wto-score-fill { height: 100%; border-radius: 5px; }
.wto-score-value {
    width: 55px; text-align: right; font-size: 13px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #10213B;
}

/* ── 口径框 ── */
.wto-caveat {
    background: #EEF3FF; border-left: 3px solid #0B4DFF; border-radius: 4px;
    padding: 10px 14px; margin: 8px 0; font-size: 13px; color: #10213B; line-height: 1.6;
}
.wto-warning-box {
    background: #FEF3C7; border-left: 3px solid #B45309; border-radius: 4px;
    padding: 10px 14px; margin: 8px 0; font-size: 13px; color: #10213B; line-height: 1.6;
}

/* ── 表格 ── */
.wto-table { width: 100%; border-collapse: collapse; font-size: 14px; }
.wto-table th {
    background: #F6F8FC; color: #10213B; font-weight: 600;
    text-align: left; padding: 8px 12px; border-bottom: 1px solid #D8E1F2;
}
.wto-table th.num { text-align: right; }
.wto-table td {
    padding: 7px 12px; border-bottom: 1px solid #EEF0F6; color: #10213B;
}
.wto-table td.num { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.wto-table tr.baseline td { font-weight: 700; background: #F6F8FC; }
.wto-table tr:hover td { background: #FAFBFE; }

/* ── 高亮 ── */
.wto-highlight {
    background: #FEF08A; padding: 1px 3px; border-radius: 2px; font-weight: 500;
}
.wto-fn-tag {
    display: inline-block; font-size: 11px; font-weight: 600; color: #6D28D9;
    background: #F3E8FF; padding: 1px 6px; border-radius: 3px; margin-right: 4px;
}

/* ── 搜索结果卡 ── */
.wto-search-card {
    background: #FFFFFF; border: 1px solid #D8E1F2; border-radius: 8px;
    padding: 14px 16px; margin-bottom: 10px; cursor: default;
}
.wto-search-card:hover { border-color: #0B4DFF; }
.wto-search-title { font-size: 14px; font-weight: 600; color: #10213B; margin-bottom: 4px; }
.wto-search-snippet { font-size: 13px; color: #5B6B85; line-height: 1.5; margin-bottom: 6px; }
.wto-search-meta { font-size: 12px; color: #5B6B85; display: flex; gap: 12px; }

/* ── 模型对比（P2） ── */
.wto-cmp-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px; margin: 14px 0 8px;
}
@media (max-width: 900px) { .wto-cmp-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.wto-cmp-cell {
    border: 1px solid #D8E1F2; border-radius: 10px; padding: 14px 16px; background: #FFFFFF;
}
.wto-cmp-cell.ok { border-color: #15803D; }
.wto-cmp-cell.bad { border-color: #B91C1C; background: #FEF2F2; }
.wto-cmp-model { font-size: 11px; font-weight: 700; color: #5B6B85; letter-spacing: .6px; }
.wto-cmp-name { font-size: 13px; font-weight: 600; color: #10213B; margin: 2px 0 10px 0; line-height: 1.35; }
.wto-cmp-conf {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; color: #5B6B85; margin-top: 8px;
}
.wto-cmp-flag { font-size: 12px; font-weight: 600; margin-top: 6px; }
.wto-cmp-tag {
    display: inline-block; font-size: 11px; font-weight: 600; padding: 1px 6px;
    border-radius: 3px; background: #FEF3C7; color: #B45309; margin-top: 6px;
}

/* ── 失败案例库（P4） ── */
.wto-fail-card {
    background: #FFFFFF; border: 1px solid #D8E1F2; border-radius: 10px;
    padding: 16px 18px; margin-bottom: 12px;
}
.wto-fail-head {
    display: flex; justify-content: space-between; align-items: center;
    gap: 12px; flex-wrap: wrap; margin-bottom: 10px;
}
.wto-fail-anchor { font-size: 14px; font-weight: 600; color: #10213B; }
.wto-mode-chip {
    display: inline-block; font-size: 12px; font-weight: 600; padding: 2px 9px;
    border-radius: 999px; border: 1px solid #D8E1F2; background: #EEF3FF; color: #0B4DFF;
}
.wto-fail-quote {
    font-size: 14px; line-height: 1.6; color: #10213B;
    border-left: 3px solid #D8E1F2; padding-left: 10px; margin: 10px 0;
}
.wto-fail-note { font-size: 13px; color: #5B6B85; line-height: 1.65; margin: 6px 0; }
.wto-fail-note b { color: #10213B; font-weight: 600; }
.wto-fail-meta { font-size: 12px; color: #5B6B85; display: flex; gap: 14px; flex-wrap: wrap; }


/* ── 侧栏导航（竖排 pill） ── */
.wto-side-label { font-size: 11px; font-weight: 700; color: #9B8B76;
    letter-spacing: 1.5px; margin: 4px 0 8px 2px; }
.wto-side-foot { font-size: 11px; color: #9B8B76; margin-top: 18px; line-height: 1.7; }
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] {
    display: flex; flex-direction: column; gap: 4px;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: #FFFFFF; border: 1px solid #E7DCCB; border-radius: 10px;
    padding: 8px 14px !important; margin: 0 !important; width: 100%;
    transition: all .15s ease;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:hover { border-color: #A65E2E; }
section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: #A65E2E !important; border-color: #A65E2E;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) * { color: #FFFFFF !important; }

/* ── 页眉 ── */
.wto-topbar { min-height: 62px; }

/* ── KPI 卡片 ── */
.wto-kpi-row {
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 12px; margin-bottom: 18px;
}
@media (max-width: 960px) { .wto-kpi-row { grid-template-columns: repeat(3, 1fr); } }
.wto-kpi {
    background: #FFFFFF; border: 1px solid #E7DCCB; border-radius: 12px;
    padding: 14px 16px; box-shadow: 0 1px 4px rgba(43,33,24,0.06);
}
.wto-kpi-value { font-size: 24px; font-weight: 700; color: #2B2118;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.wto-kpi-label { font-size: 12px; color: #6B5A48; margin-top: 2px; }
.wto-kpi-sub { font-size: 11px; color: #9B8B76; margin-top: 2px; }

/* ── 图表卡 ── */
.wto-chart-title { font-size: 14px; font-weight: 600; color: #2B2118; margin: 4px 0 8px 0; }

/* ── 任务导向首页 ── */
.wto-home-hero {
    padding: 30px 34px; margin: 0 0 24px 0; border-radius: 18px;
    color: #fff; background: linear-gradient(120deg, #3D342B 0%, #765331 56%, #A65E2E 100%);
}
.wto-home-hero h1 { color: #fff; font-size: 31px; margin: 8px 0; line-height: 1.3; }
.wto-home-hero p { color: #F4E9DC; font-size: 16px; max-width: 760px; margin: 0; line-height: 1.6; }
.wto-eyebrow { color: #E7C9A8; font-size: 11px; letter-spacing: .14em; font-weight: 700; }
.wto-flow { padding: 16px; border-radius: 12px; background: #fff; border: 1px solid #E7DCCB;
    color: #2B2118; font-weight: 600; line-height: 2; }
.wto-flow span { color: #A65E2E; padding: 0 4px; }

/* ── 页脚 ── */
.wto-footer {
    margin-top: 40px; padding: 18px 6px 10px 6px; border-top: 1px solid #E7DCCB;
    font-size: 12px; color: #9B8B76; line-height: 1.6;
    display: flex; justify-content: space-between; align-items: center;
}
</style>
"""


def inject_theme() -> None:
    """在页面顶部注入全局 CSS（含 logo base64）。每个 app.py 启动时调一次。"""
    css = _CSS
    b64 = _logo_b64()
    if b64:
        css = css.replace("__LOGO_B64__", b64)
    st.markdown(css, unsafe_allow_html=True)


def _logo_b64() -> str:
    p = Path(__file__).resolve().parents[3] / "results" / "figures" / "logo" / "logo.png"
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def topbar(meta_text: str) -> None:
    """渲染顶栏：logo（CSS 背景图）+ 标题，可选右侧说明。"""
    extra = f'<span class="wto-topbar-meta">{meta_text}</span>' if meta_text else ""
    st.markdown(
        f'<div class="wto-topbar">'
        f'<span class="wto-topbar-title">WTO 先例引用功能识别</span>'
        f'{extra}'
        f"</div>",
        unsafe_allow_html=True,
    )


def page_header(claim: str) -> None:
    """每页第一行：一句话结论。"""
    st.markdown(f'<p class="wto-claim">{claim}</p>', unsafe_allow_html=True)


def caveat_box(text: str) -> None:
    """口径框（浅蓝底，左主色边）。"""
    st.markdown(f'<div class="wto-caveat">{text}</div>', unsafe_allow_html=True)


def warning_box(text: str) -> None:
    """警示框（浅黄底，左棕边）。"""
    st.markdown(f'<div class="wto-warning-box">{text}</div>', unsafe_allow_html=True)


def footer() -> None:
    """页脚（简洁版权）。"""
    st.markdown(
        '<div class="wto-footer">' +
            '<span>© 2026 WTO 先例引用分析</span>' +
            '<span>25 份报告 · 3,155 条锚点 · 341 条金标</span>' +
            '</div>',
        unsafe_allow_html=True,
    )
