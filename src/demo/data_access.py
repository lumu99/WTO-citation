"""缓存数据加载层。所有页面通过这里读数据，避免重复 I/O。

用 @st.cache_data 缓存首次加载；切换页面不重载。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = Path(__file__).resolve().parent

# ── 数据路径 ──
GOLD = ROOT / "data/annotations/gold/gold_341_labeled_v1.jsonl"
SPLIT = ROOT / "data/splits/split_dsgroup_v1.csv"
ANCHORS_V2 = ROOT / "data/anchors/anchors_v2.csv"
ANCHORS_V3 = ROOT / "data/anchors/anchors_v3.csv"
PARSED = ROOT / "data/parsed/parsed_v1.jsonl"
PRED_DIR = ROOT / "results/predictions/week3_val"
AUDIT_DIR = ROOT / "results/tables/week4_backend_audit_2026-12-07"
A5_DIR = ROOT / "results/tables/week4_footnote_aware"
WEEK3_AUDIT = ROOT / "results/tables/week3_val_audit"
WEEK3_METRICS = ROOT / "results/tables/week3_val_audit/C_metrics_all.csv"
ERRORS = ROOT / "results/error_cases/week3_val_error_cases_v1.csv"
FAILURE_LIB = ROOT / "results/error_cases/failure_mode_library_v1.csv"
FAILURE_SUM = ROOT / "results/error_cases/failure_mode_summary_v1.csv"

# P2 模型对比的四个代表模型（均 seed42）
COMPARE_MODELS: list[tuple[str, str, str]] = [
    ("B0", "b0_logreg_seed42", "LogReg + 结构特征"),
    ("B1", "b1_tfidf_svm_seed42", "TF-IDF 1-2gram + LinearSVC"),
    ("B2", "b2_legalbert_seed42", "LegalBERT 微调"),
    ("B3", "b3_late_legalbert_seed42", "B2 概率 + 结构特征 late fusion"),
]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@st.cache_data(show_spinner=False)
def load_gold() -> pd.DataFrame:
    """Gold 341 标注，按 anchor_id 索引。"""
    records = _read_jsonl(GOLD)
    df = pd.DataFrame(records)
    df["in_footnote"] = df["in_footnote"].astype(str).str.lower() == "true"
    return df


@st.cache_data(show_spinner=False)
def load_gold_val() -> pd.DataFrame:
    """Gold val 子集（59 条）。"""
    gold = load_gold()
    split = pd.read_csv(SPLIT)[["doc_id", "split"]]
    merged = gold.merge(split, on="doc_id", how="inner")
    return merged[merged["split"] == "val"].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_anchors(version: str = "v2") -> pd.DataFrame:
    """锚点表。version='v2' 给证据页/检索页，'v3' 给检索页备选。"""
    path = ANCHORS_V2 if version == "v2" else ANCHORS_V3
    df = pd.read_csv(path, dtype={"para_id": str})
    df["in_footnote"] = df["in_footnote"].astype(str).str.lower() == "true"
    return df


@st.cache_data(show_spinner=False)
def load_parsed_index() -> dict[tuple[str, str], dict]:
    """parsed_v1.jsonl 按 (doc_id, para_id) 索引。约 8,617 段。"""
    index: dict[tuple[str, str], dict] = {}
    for rec in _read_jsonl(PARSED):
        index[(rec["doc_id"], str(rec["para_id"]))] = rec
    return index


@st.cache_data(show_spinner=False)
def load_predictions() -> dict[str, pd.DataFrame]:
    """week3_val 预测，按 model name 索引。"""
    data: dict[str, pd.DataFrame] = {}
    for path in sorted(PRED_DIR.glob("*_val.jsonl")):
        name = path.stem.removesuffix("_val")
        data[name] = pd.DataFrame(_read_jsonl(path))
    return data


@st.cache_data(show_spinner=False)
def load_baselines() -> pd.DataFrame:
    """B1_trivial_baselines：所有模型 + 全判 ADOPT 基线。"""
    return pd.read_csv(AUDIT_DIR / "B1_trivial_baselines.csv")


@st.cache_data(show_spinner=False)
def load_stratified() -> pd.DataFrame:
    """B2_footnote_stratified_val：正文 vs 脚注分层。"""
    return pd.read_csv(AUDIT_DIR / "B2_footnote_stratified_val.csv")


@st.cache_data(show_spinner=False)
def load_a5_aggregate() -> pd.DataFrame:
    """A5 脚注感知消融汇总。"""
    return pd.read_csv(A5_DIR / "A5_aggregate.csv")


@st.cache_data(show_spinner=False)
def load_a5_bootstrap() -> pd.DataFrame:
    """A5 delta bootstrap（CI 区间）。"""
    return pd.read_csv(A5_DIR / "A5_delta_bootstrap.csv")


@st.cache_data(show_spinner=False)
def load_model_summary() -> pd.DataFrame:
    """C_model_summary：各模型 macro-F1 均值。"""
    return pd.read_csv(WEEK3_AUDIT / "C_model_summary.csv")


@st.cache_data(show_spinner=False)
@st.cache_data(show_spinner=False)
@st.cache_data(show_spinner=False)
def load_anchor_gold() -> pd.DataFrame:
    """锚点表 + Gold 功能标签（左连接；未标注为 NaN）。"""
    anchors = load_anchors("v2")
    gold = load_gold()[["anchor_id", "function_label", "evidence_quote"]]
    return anchors.merge(gold, on="anchor_id", how="left")


@st.cache_data(show_spinner=False)
def load_metrics_all() -> pd.DataFrame:
    """39 组 val 逐 run 的 macro-F1 等指标。"""
    return pd.read_csv(WEEK3_METRICS)


@st.cache_data(show_spinner=False)
def load_confusion(model_seed: str) -> pd.DataFrame:
    """混淆矩阵 5×5。model_seed 如 'b1_tfidf_svm_seed42'。"""
    path = WEEK3_AUDIT / "confusion" / f"{model_seed}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0)


@st.cache_data(show_spinner=False)
def load_error_cases() -> pd.DataFrame:
    """30 条错误案例。"""
    return pd.read_csv(ERRORS)


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    """P2：59 条 val 上 B0/B1/B2/B3 的逐条判定 + Gold，用于并排对照。

    返回列：anchor_id, doc_id, para_id, section, in_footnote, agreement_area,
    cited_case_short, gold, context_window, evidence_quote, note,
    {tag}_pred / {tag}_conf / {tag}_evidence / {tag}_ok,
    n_correct（四模型对几个）, n_distinct（四模型判出几种标签）, models_wrong。
    """
    gold_val = load_gold_val()
    preds = load_predictions()

    cols = [
        "anchor_id", "doc_id", "para_id", "section", "in_footnote",
        "agreement_area", "cited_case_short", "function_label",
        "context_window", "evidence_quote", "note",
    ]
    df = gold_val[cols].copy().rename(columns={"function_label": "gold"})
    df["in_footnote"] = df["in_footnote"].astype(bool)

    for tag, key, _desc in COMPARE_MODELS:
        pred = preds[key].set_index("anchor_id")
        df[f"{tag}_pred"] = df["anchor_id"].map(pred["function_label"])
        df[f"{tag}_conf"] = df["anchor_id"].map(pred["confidence"])
        df[f"{tag}_evidence"] = df["anchor_id"].map(pred["evidence_sentence"])
        df[f"{tag}_ok"] = df[f"{tag}_pred"] == df["gold"]

    tags = [t for t, _, _ in COMPARE_MODELS]
    df["n_correct"] = df[[f"{t}_ok" for t in tags]].sum(axis=1).astype(int)
    df["n_distinct"] = df[[f"{t}_pred" for t in tags]].nunique(axis=1).astype(int)
    df["models_wrong"] = df.apply(
        lambda r: "/".join(t for t in tags if not r[f"{t}_ok"]), axis=1
    )
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_failure_library() -> pd.DataFrame:
    """P4：失败案例库（锚点 × 模型，90 条 / 38 个锚点），含 E1–E6 归并与依据。"""
    df = pd.read_csv(FAILURE_LIB, dtype={"case_id": str})
    df["in_footnote"] = df["in_footnote"].astype(str).str.lower() == "true"
    df["reviewed"] = df["reviewed"].astype(str).str.lower() == "true"
    for col in ("triage_note", "gold_note", "mode_basis", "context_window",
                "evidence_quote", "model_evidence_sentence", "cited_case_short"):
        df[col] = df[col].fillna("").astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_failure_summary() -> pd.DataFrame:
    """P4：失败模式汇总（记录数 / 锚点数 / 涉及模型）。"""
    return pd.read_csv(FAILURE_SUM)


@st.cache_data(show_spinner=False)
def load_available_docs() -> list[str]:
    """可选文书列表。"""
    anchors = load_anchors("v2")
    return sorted(anchors["doc_id"].unique().tolist())


@st.cache_data(show_spinner=False)
def get_sample_anchors() -> list[dict]:
    """判定页的样例锚点：2 正文 + 2 脚注，从 Gold val 选。"""
    gold_val = load_gold_val()
    samples: list[dict] = []
    body = gold_val[~gold_val["in_footnote"]].head(2)
    foot = gold_val[gold_val["in_footnote"]].head(2)
    for _, row in pd.concat([body, foot]).iterrows():
        samples.append({
            "anchor_id": row["anchor_id"],
            "label": row["function_label"],
            "in_footnote": bool(row["in_footnote"]),
            "doc_id": row["doc_id"],
            "citation_span": row.get("citation_span", ""),
            "context_window": row.get("context_window", ""),
        })
    return samples
