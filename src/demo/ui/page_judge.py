"""判定页：输入英文论证 → 五类标签 + 分数条 + 人工复核提示。"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from data_access import load_gold_val, load_predictions, get_sample_anchors, ROOT
from evidence import resolve_anchor
import classifier
from ui.theme import page_header, caveat_box, warning_box, BG_CARD, WARNING
from ui.components import badge, score_bars, render_badge, render_score_bars

REVIEW_LOG = ROOT / "results/logs/demo_human_reviews.jsonl"


def render() -> None:
    page_header("这段文字表达的引用功能是五类之一；分数是相对的，需要人工复核。")

    gold_val = load_gold_val()
    samples = get_sample_anchors()
    predictions = load_predictions()

    left, right = st.columns([5, 7])

    with left:
        # 样例载入
        reset_counter = st.session_state.get("judge_reset_counter", 0)
        preset_anchor = st.session_state.pop("judge_demo_anchor", None)
        sample_options = ["（自行输入文本）"] + [
            f"项目示例 {i + 1} · Gold {s['label']} · {'脚注引用' if s['in_footnote'] else '正文引用'}"
            for i, s in enumerate(samples)
        ]
        preset_index = next((i + 1 for i, s in enumerate(samples) if s["anchor_id"] == preset_anchor), 0)
        sample_choice = st.selectbox(
            "选择一段真实裁决文本", sample_options, index=preset_index,
            key=f"judge_sample_choice_{reset_counter}",
        )
        sample_index = sample_options.index(sample_choice) - 1
        selected_sample = samples[sample_index] if sample_index >= 0 else None
        if st.session_state.get("judge_last_choice") != sample_choice:
            st.session_state["judge_last_choice"] = sample_choice
            st.session_state["judge_result"] = None

        user_text = st.text_area(
            "英文裁决文本 / 引用上下文",
            height=220, max_chars=12000,
            value=selected_sample["context_window"] if selected_sample else "",
            key=f"judge_input_{reset_counter}_{sample_index}",
            placeholder="粘贴一段英文裁决论证，或从上方载入样例…",
        )
        if st.session_state.get("judge_last_text") != user_text:
            st.session_state["judge_last_text"] = user_text
            st.session_state["judge_result"] = None
        sample_loaded = (
            selected_sample if selected_sample and user_text == selected_sample["context_window"]
            else None
        )
        cited_case = st.text_input(
            "被引先例名称（可选，仅显示用）", key="judge_cited",
            placeholder="例如 US – Softwood Lumber V",
        )

        # 输入诊断
        char_count = len(user_text.strip())
        if char_count > 0:
            st.caption(f"输入长度 {char_count:,} 字符")
        if char_count > 12000:
            warning_box("输入超过 12,000 字符，请缩短到一个引用上下文。")

        col_btn = st.columns([1, 1])
        auto_run = bool(st.session_state.pop("judge_auto_run", False))
        run_clicked = col_btn[0].button("判定", type="primary",
                                        disabled=char_count == 0 or char_count > 12000) or (auto_run and sample_loaded is not None)
        if col_btn[1].button("清空"):
            st.session_state["judge_reset_counter"] = reset_counter + 1
            st.session_state["judge_result"] = None
            st.rerun()

    with right:
        # 空状态
        if char_count == 0 and not sample_loaded:
            st.markdown(
                f'<div class="wto-card" style="text-align:center;padding:48px;">'
                f'<div style="color:#5B6B85;font-size:15px;">'
                f"粘贴一段英文裁决论证，或载入样例"
                f"</div></div>",
                unsafe_allow_html=True,
            )
            return

        # 样例模式：显示 Gold 对照
        if sample_loaded and not run_clicked:
            _render_sample_result(sample_loaded, gold_val, predictions)
        elif run_clicked or st.session_state.get("judge_result"):
            _run_prediction(user_text, cited_case)
            if run_clicked and sample_loaded:
                st.caption(f"参考人工 Gold：{sample_loaded['label']} · 该文本来自项目验证样例；上方结果由本机 B1 现场推理。")
        else:
            st.markdown(
                '<div class="wto-card" style="text-align:center;padding:48px;">'
                '<div style="color:#5B6B85;font-size:15px;">点击「判定」查看结果</div>'
                '</div>',
                unsafe_allow_html=True,
            )


def _render_sample_result(sample: dict, gold_val, predictions) -> None:
    """样例模式：显示 Gold 标签 + 模型预测对照。"""
    anchor_id = sample["anchor_id"]
    gold_label = sample["label"]
    in_fn = sample["in_footnote"]

    # 取模型预测
    pred_label = ""
    pred_probs = {}
    model_name = "b1_tfidf_svm_seed42"
    if model_name in predictions:
        pred_df = predictions[model_name]
        match = pred_df[pred_df["anchor_id"] == anchor_id]
        if len(match):
            row = match.iloc[0]
            pred_label = row.get("function_label", "")
            pred_probs = row.get("class_probs", {})
            if isinstance(pred_probs, str):
                pred_probs = json.loads(pred_probs)

    st.markdown(
        f'<div class="wto-card-label">判定结果（样例回放）</div>'
        f'<div style="margin-bottom:12px;">{badge(gold_label)} {"= Gold" if gold_label else ""}</div>',
        unsafe_allow_html=True,
    )

    if pred_label:
        st.markdown(
            f'<div style="margin-bottom:8px;">{badge(pred_label)} = 模型预测</div>',
            unsafe_allow_html=True,
        )
        # 一致性
        match = gold_label == pred_label
        color = "#15803D" if match else "#B91C1C"
        symbol = "✓" if match else "✗"
        st.markdown(
            f'<div style="font-size:14px;margin-bottom:12px;color:{color};font-weight:600;">'
            f"{symbol} {'一致' if match else '不一致'}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # 分数条
    if pred_probs:
        st.markdown(
            score_bars(pred_probs, highlight_label=pred_label),
            unsafe_allow_html=True,
        )

    # 脚注提示
    if in_fn:
        caveat_box(
            "⚠ 这是脚注锚点——模型输入（context_window）可能不含被引案件名，"
            "模型只能看到上下文标记特征。"
        )

    st.caption(f"模型 {model_name} · 样例 {anchor_id} · 仅 val 回放，非 test")

    st.markdown("**继续核查这条引用**")
    actions = st.columns(3)
    if actions[0].button("四模型对比 →", key="judge_to_compare"):
        st.session_state["cmp_preset_anchor"] = anchor_id
        st.session_state["nav_target"] = "对比"
        st.rerun()
    if actions[1].button("查看原文证据 →", key="judge_to_evidence"):
        st.session_state["evidence_anchor"] = anchor_id
        st.session_state["nav_target"] = "证据"
        st.rerun()
    if actions[2].button("查看失败原因 →", key="judge_to_failure"):
        st.session_state["fail_preset_anchor"] = anchor_id
        st.session_state["nav_target"] = "失败库"
        st.rerun()


def _run_prediction(user_text: str, cited_case: str) -> None:
    """实时预测模式。"""
    text = user_text.strip()
    if not text:
        warning_box("请输入一段英文裁决文本。")
        return

    try:
        result = classifier.predict_text(text)
    except ValueError as exc:
        msg = str(exc)
        if "词表" in msg or "英文" in msg:
            warning_box("输入中没有命中训练词表的英文词项，请粘贴英文裁决论证上下文。")
        elif "12,000" in msg:
            warning_box(msg)
        else:
            warning_box(msg)
        return
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        warning_box(f"模型未就绪：{exc}")
        return

    st.session_state["judge_result"] = result

    label = result["function_label"]
    scores = result["class_scores"]

    st.markdown(
        f'<div class="wto-card-label">判定结果</div>'
        f'<div style="margin-bottom:16px;">{badge(label)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(score_bars(scores, highlight_label=label), unsafe_allow_html=True)

    caveat_box(
        "⚠ 相对分数，非校准概率；需人工复核。"
    )

    st.caption(
        f"模型 {result['model_id']} · "
        f"输入 {result['input_char_count']:,} 字符 · "
        f"命中词表 {result['matched_features']} 项 · "
        f"权重 SHA-256 {result['model_artifact_sha256'][:8]}…"
    )

    # 人工复核表单
    with st.expander("人工复核（可选）"):
        with st.form("review_form"):
            decision = st.radio("复核结论", ["认可", "不认可", "不确定"], horizontal=True)
            suggested = st.selectbox("若不认可，建议标签", ["（无）", "ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"])
            note = st.text_area("备注", max_chars=500)
            if st.form_submit_button("保存本机复核记录"):
                REVIEW_LOG.parent.mkdir(parents=True, exist_ok=True)
                record = {
                    "review_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                    "model_id": result["model_id"],
                    "predicted_label": label,
                    "review_decision": decision,
                    "suggested_label": "" if suggested == "（无）" else suggested,
                    "note": note.strip(),
                }
                with REVIEW_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                st.success("已保存到本机复核日志。")
