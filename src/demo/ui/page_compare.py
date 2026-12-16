"""P2 模型对比页：59 条 val 上 B0/B1/B2/B3 逐条并排，标出分歧样本。

大纲（项目技术文档表 21）要求：选定样例集 → 并排展示四个模型的判定 →
标出分歧样本 → 可切换到任一样例。本页只做 val 回放，不产生新预测。
"""
from __future__ import annotations

from collections import Counter
from html import escape

import streamlit as st

from data_access import COMPARE_MODELS, load_model_comparison
from ui.theme import page_header, caveat_box, SUCCESS, DANGER
from ui.components import badge, render_html_table

TAGS = [t for t, _, _ in COMPARE_MODELS]
DESC = {t: d for t, _, d in COMPARE_MODELS}
VIEWS = ["只看有错", "只看分歧", "只看全错", "全部"]
GROUPS = ["全部", "正文", "脚注"]


def render() -> None:
    df = load_model_comparison()
    n = len(df)
    correct = {t: int(df[f"{t}_ok"].sum()) for t in TAGS}
    n_perfect = int((df["n_correct"] == 4).sum())
    n_zero = int((df["n_correct"] == 0).sum())
    split = df[df["n_distinct"] > 1]
    n_split = len(split)
    split_fn = int(split["in_footnote"].sum())
    perfect_fn = int(df.loc[df["n_correct"] == 4, "in_footnote"].sum())

    page_header(
        f"{n} 条 val：{n_perfect} 条四模型全对（正文 {n_perfect - perfect_fn} / 脚注 {perfect_fn}），"
        f"{n_split} 条模型之间判得不一样，其中 {split_fn} 条是脚注；"
        f"另有 {n_zero} 条四个模型全错。"
    )

    caveat_box(
        "val n=59（曾用于早停，非 blind test）· 四个模型均为 seed42 · "
        "置信度是决策值的相对 softmax，不是校准概率。"
    )

    _render_metric_strip(df, correct, n)

    # ── 筛选 + 样例切换 ──
    st.markdown("### 逐条对照")
    col_view, col_group = st.columns([3, 2])
    view = col_view.segmented_control("视图", VIEWS, default=VIEWS[0]) or VIEWS[0]
    group = col_group.segmented_control("组别", GROUPS, default=GROUPS[0]) or GROUPS[0]

    sub = df
    if view == "只看分歧":
        sub = sub[sub["n_distinct"] > 1]
    elif view == "只看有错":
        sub = sub[sub["n_correct"] < 4]
    elif view == "只看全错":
        sub = sub[sub["n_correct"] == 0]
    if group == "正文":
        sub = sub[~sub["in_footnote"]]
    elif group == "脚注":
        sub = sub[sub["in_footnote"]]

    if sub.empty:
        st.warning("当前筛选下没有样本，请放宽视图或组别。")
        return

    options = [_option_label(row) for row in sub.itertuples()]
    preset_anchor = st.session_state.pop("cmp_preset_anchor", None)
    if preset_anchor:
        preset_option = next((item for item in options if item.split(" · ")[0] == preset_anchor), None)
        if preset_option:
            st.session_state["cmp_sel"] = preset_option
    if st.session_state.get("cmp_sel") not in options:
        st.session_state["cmp_sel"] = options[0]

    current = options.index(st.session_state["cmp_sel"])
    col_prev, col_sel, col_next = st.columns([1, 4, 1])
    col_prev.button(
        "← 上一条", on_click=_step, args=(-1, options),
        disabled=current == 0, use_container_width=True,
    )
    with col_sel:
        st.selectbox(f"样本（{len(options)} 条）", options, key="cmp_sel",
                     label_visibility="collapsed")
    col_next.button(
        "下一条 →", on_click=_step, args=(1, options),
        disabled=current == len(options) - 1, use_container_width=True,
    )

    row = sub[sub["anchor_id"] == st.session_state["cmp_sel"].split(" · ")[0]].iloc[0]
    _render_sample(row)

    # ── 分歧清单 ──
    st.markdown("### 分歧样本清单")
    _render_split_table(df)

    with st.expander("口径与读法"):
        st.markdown(
            "- 每格显示该模型对同一条锚点的判定；**红框 = 与 Gold 不一致**，绿框 = 一致。\n"
            "- `≠ 多数` 表示该模型与四模型中的多数判定不同；`≠ B0` 表示与 B0 基线判得不一样。\n"
            "- 全对的 21 条里正文 15 / 脚注 6；分歧集中在脚注（模型输入不含主文的采纳句）。\n"
            "- 本页不报告 test 分数、不做显著性判断；四个模型共享同一份冻结 split。"
        )


def _option_label(row) -> str:
    wrong = 4 - int(row.n_correct)
    kind = "脚注" if row.in_footnote else "正文"
    return f"{row.anchor_id} · Gold {row.gold} · {kind} · 错 {wrong}"


def _step(delta: int, options: list[str]) -> None:
    cur = options.index(st.session_state["cmp_sel"])
    st.session_state["cmp_sel"] = options[max(0, min(len(options) - 1, cur + delta))]


def _render_metric_strip(df, correct: dict[str, int], n: int) -> None:
    cells = []
    for tag in TAGS:
        err = n - correct[tag]
        cells.append(
            f'<div class="wto-cmp-cell">'
            f'<div class="wto-cmp-model">{tag}</div>'
            f'<div class="wto-cmp-name">{escape(DESC[tag])}</div>'
            f'<div style="font-family:ui-monospace,monospace;font-size:20px;color:#10213B;">'
            f'{correct[tag] / n:.4f}</div>'
            f'<div class="wto-cmp-conf">val 准确率 · 错 {err}/{n}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="wto-cmp-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def _render_sample(row) -> None:
    """四条判定并排 + Gold 对照 + 原文。"""
    gold = row["gold"]
    preds = [row[f"{t}_pred"] for t in TAGS]
    majority = Counter(preds).most_common(1)[0][0]
    b0 = row["B0_pred"]

    cells = []
    for tag in TAGS:
        pred = row[f"{tag}_pred"]
        ok = bool(row[f"{tag}_ok"])
        conf = float(row[f"{tag}_conf"])
        cls = "ok" if ok else "bad"
        color = SUCCESS if ok else DANGER
        mark = "✓ 与 Gold 一致" if ok else "✗ 与 Gold 不一致"
        flags = []
        if pred != majority:
            flags.append("≠ 多数")
        if tag != "B0" and pred != b0:
            flags.append("≠ B0")
        flags_html = "".join(f'<span class="wto-cmp-tag">{f}</span> ' for f in flags)
        cells.append(
            f'<div class="wto-cmp-cell {cls}">'
            f'<div class="wto-cmp-model">{tag}</div>'
            f'<div class="wto-cmp-name">{escape(DESC[tag])}</div>'
            f'{badge(pred, "sm")}'
            f'<div class="wto-cmp-flag" style="color:{color};">{mark}</div>'
            f'<div class="wto-cmp-conf">置信度 {conf:.4f}</div>'
            f'<div>{flags_html}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="wto-cmp-grid">{"".join(cells)}</div>', unsafe_allow_html=True)

    kind = "脚注引用" if row["in_footnote"] else "正文引用"
    st.markdown(
        f'<div class="wto-fail-meta" style="margin:4px 0 10px;">'
        f'<span>Gold · {badge(gold, "sm")}</span>'
        f'<span>{kind}</span>'
        f'<span>{escape(str(row["doc_id"]))} §{escape(str(row["para_id"]))}</span>'
        f'<span>被引：{escape(str(row["cited_case_short"]))}</span>'
        f'<span>{escape(str(row["agreement_area"]))} · {escape(str(row["section"]))}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    quote = str(row["evidence_quote"] or "").strip()
    if quote:
        st.markdown(
            f'<div class="wto-fail-quote">"{escape(quote)}"</div>', unsafe_allow_html=True
        )

    note = str(row["note"] or "").strip()
    if note:
        st.markdown(
            f'<div class="wto-fail-note"><b>Gold 理由：</b>{escape(note)}</div>',
            unsafe_allow_html=True,
        )

    with st.expander("原文上下文与各模型证据句"):
        ctx = str(row["context_window"] or "").strip()
        st.markdown(
            f'<div class="wto-fail-note" style="max-height:180px;overflow:auto;">'
            f"{escape(ctx)}</div>",
            unsafe_allow_html=True,
        )
        for tag in TAGS:
            sent = str(row[f"{tag}_evidence"] or "").strip()
            st.markdown(
                f'<div class="wto-fail-note"><b>{tag} 证据句：</b>{escape(sent[:300])}</div>',
                unsafe_allow_html=True,
            )

    col_a, col_b, _ = st.columns([1, 1, 3])
    if col_a.button("查看证据页", key=f"cmp_ev_{row['anchor_id']}"):
        st.session_state["evidence_anchor"] = row["anchor_id"]
        st.session_state["nav_target"] = "证据"
        st.session_state["nav_jump_msg"] = f"已跳转到证据页：{row['anchor_id']}"
        st.rerun()
    if int(row["n_correct"]) < 4:
        if col_b.button("在失败库查看", key=f"cmp_fm_{row['anchor_id']}"):
            st.session_state["fail_preset_anchor"] = row["anchor_id"]
            st.session_state["nav_target"] = "失败库"
            st.session_state["nav_jump_msg"] = f"已跳转到失败案例库：{row['anchor_id']}"
            st.rerun()


def _render_split_table(df) -> None:
    split = df[df["n_distinct"] > 1].sort_values(["n_correct", "anchor_id"])
    if split.empty:
        st.info("本批 val 中四个模型判定完全一致，没有分歧样本。")
        return

    rows = []
    for row in split.itertuples():
        cells = [
            f'<span style="font-family:ui-monospace,monospace;">{escape(row.anchor_id)}</span>',
            "脚注" if row.in_footnote else "正文",
            badge(row.gold, "sm"),
        ]
        for tag in TAGS:
            label = getattr(row, f"{tag}_pred")
            ok = label == row.gold
            color = SUCCESS if ok else DANGER
            cells.append(
                f'<span style="color:{color};font-weight:{400 if ok else 600};">'
                f"{escape(label)}{' ✓' if ok else ' ✗'}</span>"
            )
        cells.append(str(4 - row.n_correct))
        rows.append(cells)

    render_html_table(
        headers=["锚点", "组别", "Gold", *TAGS, "错数"],
        rows=rows,
        num_cols={7},
    )
    st.caption(
        f"共 {len(split)} 条分歧样本（四模型判出 ≥2 种标签）· "
        "✗ 为与 Gold 不一致；红字不代表 test 结论。"
    )
