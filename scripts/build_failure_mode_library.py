"""生成 val 失败案例库 v1（E1–E6 规则归并）。

输入
----
- data/annotations/gold/gold_341_labeled_v1.jsonl（Gold 341）
- data/splits/split_dsgroup_v1.csv（val 59）
- results/predictions/week3_val/{b0,b1,b2,b3_late}_*_seed42_val.jsonl
- results/error_cases/week3_val_error_cases_v1.csv（30 条已初筛案例，用于打 reviewed 标记）

输出
----
- results/error_cases/failure_mode_library_v1.csv  每条错误记录一行（锚点 × 模型）
- results/error_cases/failure_mode_summary_v1.csv  模式 × 模型汇总

口径
----
- 只覆盖 59 条 val，不含 test；失败模式是**规则归并**，不是双人标注，
  判据说明见 docs/failure_modes.md。
- 规则优先级 E3 > E2 > E4 > E5 > E1 > E6，先命中先归类；mode_basis 记录命中依据。
- E1–E5 沿用项目技术文档表 20 的定义；E6 为本次审计增列（复述/沿用语气边界，
  原 E1–E5 无对应判据），在报告与页面上单独标注，不与 E1–E5 混计。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/annotations/gold/gold_341_labeled_v1.jsonl"
SPLIT = ROOT / "data/splits/split_dsgroup_v1.csv"
PRED_DIR = ROOT / "results/predictions/week3_val"
SEED42_CASES = ROOT / "results/error_cases/week3_val_error_cases_v1.csv"
OUT_LIB = ROOT / "results/error_cases/failure_mode_library_v1.csv"
OUT_SUM = ROOT / "results/error_cases/failure_mode_summary_v1.csv"

MODELS = [
    ("B0", "b0_logreg_seed42"),
    ("B1", "b1_tfidf_svm_seed42"),
    ("B2", "b2_legalbert_seed42"),
    ("B3", "b3_late_legalbert_seed42"),
]

MODE_CN = {
    "E1": "窗口截断",
    "E2": "DISTINGUISH/DEPART 共现混淆",
    "E3": "跨领域语义漂移",
    "E4": "否定范围误判",
    "E5": "脚注与列表引用",
    "E6": "复述–沿用–中性边界混淆（审计增列）",
    "UNK": "未归类",
}

# E4：否定对象是当事方主张或证据链，而不是先例命题本身
E4_RE = re.compile(
    r"not persuaded by [^.]{0,60}(argument|claim|assertion)"
    r"|do not consider that [^.]{0,80}(provided|provides|constitutes|support)"
    r"|does not comport with [^.]{0,120}(standard|requirement)",
    re.I,
)
# 纯出处列表：以报告名 + 段号堆叠、无实质论证
LIST_RE = re.compile(r"(Appellate Body Report|Panel Report|Reports?,|paras?\.)", re.I)


def _is_citation_list(quote: str) -> bool:
    q = quote or ""
    return len(q) < 260 and len(LIST_RE.findall(q)) >= 2 and (";" in q or q.count("para") >= 2)
MINORITY = {"DISTINGUISH", "DEPART"}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cross_area_map(gold: dict[str, dict], val_ids: list[str]) -> dict[str, list[str]]:
    """被引案件在同一 val 集里跨协定领域、Gold 不同的对照，返回 anchor -> 说明列表。"""
    by_case: dict[str, list[tuple[str, str, str]]] = {}
    for aid in val_ids:
        rec = gold[aid]
        by_case.setdefault(rec["cited_case_id"], []).append(
            (aid, rec["agreement_area"], rec["function_label"])
        )
    out: dict[str, list[str]] = {}
    for aid in val_ids:
        rec = gold[aid]
        peers = [
            (p, area, label)
            for p, area, label in by_case[rec["cited_case_id"]]
            if p != aid and area != rec["agreement_area"] and label != rec["function_label"]
        ]
        if peers:
            out[aid] = [f"{rec['cited_case_id']}: {rec['agreement_area']}={rec['function_label']}"
                        f" / {area}={label}" for _, area, label in peers]
    return out


def _classify(row: dict) -> tuple[str, str]:
    g, p, foot = row["gold"], row["prediction"], row["in_footnote"]
    ctx = row["context_window"] or ""

    if row["cross_area"] and (g in MINORITY or p in MINORITY):
        pair = row["cross_area"][0]
        return "E3", f"被引案件跨协定 Gold 不同（{pair}）；本锚点 Gold={g} / 预测={p}"

    if g in MINORITY or p in MINORITY:
        return "E2", f"Gold={g} / 预测={p}：少数类方向混淆，Gold 或预测属 DISTINGUISH/DEPART"

    if g == "ADOPT" and p == "NEUTRAL" and E4_RE.search(ctx):
        m = E4_RE.search(ctx)
        snippet = ctx[max(0, m.start() - 20): m.end() + 40].replace("\n", " ")
        return "E4", f"窗口否定对象为当事方主张/证据链，非先例命题：「…{snippet}…」"

    if g == "NEUTRAL" and p in {"ADOPT", "RECITE", "DISTINGUISH", "DEPART"} and (
        foot or _is_citation_list(row["evidence_quote"])
    ):
        where = "脚注锚点" if foot else "正文中的出处列表"
        return "E5", f"{where} Gold=NEUTRAL / 预测={p}：Gold 判为无实质论证的出处引用，模型读成实质功能"

    if foot and g in {"ADOPT", "RECITE"} and p == "NEUTRAL":
        return "E1", f"脚注锚点 Gold={g} / 预测=NEUTRAL：采纳句落在主文，输入只覆盖脚注块"

    if g in {"ADOPT", "RECITE", "NEUTRAL"} and p in {"ADOPT", "RECITE", "NEUTRAL"}:
        return "E6", f"Gold={g} / 预测={p}：单句断言语气与「是否用于本案」的边界，原 E1–E5 无对应判据"

    return "UNK", f"Gold={g} / 预测={p}：未命中现有判据"


def main() -> int:
    gold = {r["anchor_id"]: r for r in _read_jsonl(GOLD)}
    split = pd.read_csv(SPLIT)
    val_docs = set(split.loc[split["split"] == "val", "doc_id"])
    val_ids = [aid for aid, r in gold.items() if r["doc_id"] in val_docs]
    val_ids.sort()

    cross = _cross_area_map(gold, val_ids)

    preds: dict[str, dict[str, dict]] = {}
    for tag, name in MODELS:
        preds[tag] = {
            r["anchor_id"]: r
            for r in _read_jsonl(PRED_DIR / f"{name}_val.jsonl")
        }

    triaged = pd.read_csv(SEED42_CASES)
    reviewed = {
        (r.anchor_id, r.model): r.triage_note
        for r in triaged.itertuples()
    }

    rows: list[dict] = []
    for aid in val_ids:
        rec = gold[aid]
        g = rec["function_label"]
        wrong_models = [t for t, _ in MODELS if preds[t][aid]["function_label"] != g]
        for tag, name in MODELS:
            if tag not in wrong_models:
                continue
            pred = preds[tag][aid]
            row = {
                "anchor_id": aid,
                "model": name,
                "model_tag": tag,
                "gold": g,
                "prediction": pred["function_label"],
                "error_pair": f"{g}→{pred['function_label']}",
                "confidence": pred.get("confidence", ""),
                "in_footnote": str(rec["in_footnote"]).lower() == "true",
                "section": rec["section"],
                "agreement_area": rec["agreement_area"],
                "cited_case_short": rec["cited_case_short"],
                "n_models_wrong": len(wrong_models),
                "reviewed": (aid, name) in reviewed,
                "triage_note": reviewed.get((aid, name), ""),
                "context_window": (rec.get("context_window") or "")[:600],
                "evidence_quote": rec.get("evidence_quote") or "",
                "gold_note": rec.get("note") or "",
                "model_evidence_sentence": pred.get("evidence_sentence") or "",
                "cross_area": cross.get(aid, []),
            }
            mode, basis = _classify(row)
            row["failure_mode"] = mode
            row["failure_mode_cn"] = MODE_CN[mode]
            row["mode_basis"] = basis
            rows.append(row)

    lib = pd.DataFrame(rows)
    lib.insert(0, "case_id", [f"FM{i:03d}" for i in range(1, len(lib) + 1)])
    lib = lib.drop(columns=["cross_area"])
    OUT_LIB.parent.mkdir(parents=True, exist_ok=True)
    lib.to_csv(OUT_LIB, index=False, encoding="utf-8")

    summary = (
        lib.groupby("failure_mode")
        .agg(
            failure_mode_cn=("failure_mode_cn", "first"),
            n_records=("anchor_id", "size"),
            n_anchors=("anchor_id", "nunique"),
            models=("model_tag", lambda s: "/".join(sorted(set(s)))),
        )
        .reindex(["E1", "E2", "E3", "E4", "E5", "E6", "UNK"])
        .dropna(how="all")
        .reset_index()
    )
    summary.to_csv(OUT_SUM, index=False, encoding="utf-8")

    print(f"records={len(lib)} anchors={lib['anchor_id'].nunique()} models={len(MODELS)}")
    print(summary.to_string(index=False))
    unknown = lib[lib["failure_mode"] == "UNK"]
    if len(unknown):
        print("\n未归类：")
        print(unknown[["anchor_id", "model_tag", "gold", "prediction"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
