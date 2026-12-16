"""Backend audit tables for the 2026-12-07 revision (descriptive, read-only on data).

Generates the backend audit tables and the
report. Nothing here retrains a model, changes a label, or touches test.

Run:
  .venv/Scripts/python.exe src/eval/backend_audit_v1.py

Outputs (all CSV/JSON, SHA256SUMS at the end):
  A1_anchor_offset_reproducibility.csv     anchor-by-anchor offset check, 3155 rows
  A2_footnote_share.csv                    in_footnote share by split and label
  A3_footnote_visibility.csv               does the citation appear in context_window
  A4_boundary_mechanical.csv               objective boundary flags for 339 verified anchors
  A4_boundary_review_sample30.csv          30-row human review worksheet (columns left blank)
  A5_gold_proportion_estimate.csv           weighted class shares + doc-cluster bootstrap CI
  B1_trivial_baselines.csv                 majority-class baseline vs every val model
  B2_footnote_stratified_val.csv           val accuracy by in_footnote for every model
  B3_late_vs_b0_identity.csv               late fusion vs B0: agreement and metric delta
  B4_error_by_footnote.csv                 error pairs x in_footnote for the late model
  B5_transformer_collapse.csv              per-seed prediction distribution for transformer models
  C1_nllp_two_class_baseline.csv           trivial baseline for the NLLP two-class diagnostic
  C2_test_support_profile.csv              which test46 classes can and cannot be scored
  audit_summary.json                       key numbers + input hashes
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/tables/week4_backend_audit_2026-12-07"
LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]
PRED = ROOT / "results/predictions/week3_val"
GOLD = ROOT / "data/annotations/gold/gold_341_labeled_v1.jsonl"
ANCHORS = ROOT / "data/anchors/anchors_v1.csv"
PARSED = ROOT / "data/parsed/parsed_v1.jsonl"
SPLIT = ROOT / "data/splits/split_dsgroup_v1.csv"
STRATA = ROOT / "data/sampling/strata_v1.csv"
NLLP = ROOT / "data/external/nllp239/nllp239_crosswalk_A_review_v1.csv"
E4 = ROOT / "results/tables/week3_analysis/C_E4_external_results.csv"
ERRORS = ROOT / "results/error_cases/week3_val_error_cases_v1.csv"
TEST_SUMMARY = ROOT / "results/tables/week3_test_exploratory/C_audit/C_independent_test_summary.csv"

WS_RE = re.compile(r"\s+")


# --------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_true(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def norm(text: str) -> str:
    return WS_RE.sub(" ", str(text)).strip()


def load_parsed() -> dict[tuple[str, str], dict]:
    out = {}
    with PARSED.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[(rec["doc_id"], str(rec["para_id"]))] = rec
    return out


def load_split() -> dict[str, str]:
    frame = pd.read_csv(SPLIT, dtype=str)
    return dict(zip(frame["doc_id"], frame["split"]))


def macro_f1_5(y_true, y_pred) -> float:
    """Project convention: macro over all five labels, absent classes score 0."""
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def per_class_f1(y_true, y_pred) -> dict[str, float]:
    values = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {label: float(values[i]) for i, label in enumerate(LABELS)}


def resolve_base(row, parsed) -> tuple[str, str, str, str]:
    """Return (base_kind, full_text, match_type, located_text).

    Offsets use different bases: body anchors index the paragraph `text`;
    footnote anchors index a single footnote block `text`. Verified empirically.
    """
    rec = parsed.get((row.doc_id, str(row.para_id)))
    if rec is None:
        return "missing_paragraph", "", "fail", ""
    if not is_true(row.in_footnote):
        text = rec.get("text") or ""
        start, end = int(row.char_start), int(row.char_end)
        if 0 <= start <= end <= len(text) and text[start:end] == str(row.citation_span):
            return "paragraph", text, "exact", text[start:end]
        if 0 <= start <= end <= len(text) and norm(text[start:end]) == norm(row.citation_span):
            return "paragraph", text, "whitespace_normalised", text[start:end]
        return "paragraph", text, "fail", ""

    for fn in rec.get("footnotes") or []:
        text = fn.get("text") or ""
        start, end = int(row.char_start), int(row.char_end)
        if 0 <= start <= end <= len(text) and text[start:end] == str(row.citation_span):
            return "footnote", text, "exact", text[start:end]
        if 0 <= start <= end <= len(text) and norm(text[start:end]) == norm(row.citation_span):
            return "footnote", text, "whitespace_normalised", text[start:end]
    for fn in rec.get("footnotes") or []:
        text = fn.get("text") or ""
        pos = text.find(str(row.citation_span))
        if pos >= 0:
            return "footnote", text, "relocated", text[pos:pos + len(str(row.citation_span))]
    return "footnote", "", "fail", ""


def cluster_bootstrap_share(frame: pd.DataFrame, weight_col: str, n_boot: int = 2000,
                           seed: int = 20261207) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    rng = np.random.default_rng(seed)
    docs = frame["doc_id"].unique()
    point, intervals = {}, {}
    for label in LABELS:
        flag = (frame["function_label"] == label).to_numpy(dtype=float)
        w = frame[weight_col].to_numpy(dtype=float)
        point[label] = float((flag * w).sum() / w.sum())
        doc_index = [np.where(frame["doc_id"].to_numpy() == d)[0] for d in docs]
        samples = np.empty(n_boot)
        for b in range(n_boot):
            picked = rng.integers(0, len(docs), len(docs))
            idx = np.concatenate([doc_index[i] for i in picked])
            samples[b] = (flag[idx] * w[idx]).sum() / w[idx].sum()
        intervals[label] = (float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)))
    return point, intervals


# ------------------------------------------------------------------------- A
def audit_anchors(parsed: dict, summary: dict) -> None:
    anchors = pd.read_csv(ANCHORS, dtype={"para_id": str})
    records = []
    for row in anchors.itertuples(index=False):
        base_kind, text, match, located = resolve_base(row, parsed)
        start, end = int(row.char_start), int(row.char_end)
        before = text[start - 1] if 0 < start <= len(text) else ""
        after = text[end] if 0 <= end < len(text) else ""
        body_len = max(len(str(row.citation_span)), 1)
        records.append({
            "anchor_id": row.anchor_id,
            "doc_id": row.doc_id,
            "para_id": row.para_id,
            "in_footnote": is_true(row.in_footnote),
            "base_kind": base_kind,
            "match_type": match,
            "span_len_chars": body_len,
            "starts_mid_word": bool(before and before.isalnum()),
            "ends_mid_word": bool(after and after.isalnum()),
            "ends_with_bracket": str(row.citation_span).rstrip().endswith(")"),
            "span_contains_ds": bool(re.search(r"DS\d+", str(row.citation_span))),
        })
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "A1_anchor_offset_reproducibility.csv", index=False, encoding="utf-8")

    counts = frame["match_type"].value_counts().to_dict()
    by_kind = frame.groupby(["in_footnote", "match_type"]).size().to_dict()
    summary["A1_anchors_total"] = int(len(frame))
    summary["A1_match_type_counts"] = {k: int(v) for k, v in counts.items()}
    summary["A1_match_type_by_footnote"] = {f"{k[0]}|{k[1]}": int(v) for k, v in by_kind.items()}
    summary["A1_start_mid_word"] = int(frame["starts_mid_word"].sum())
    summary["A1_end_mid_word"] = int(frame["ends_mid_word"].sum())
    summary["A1_mechanical_defects"] = int((frame["starts_mid_word"] | frame["ends_mid_word"]).sum())

    # 30-row human review worksheet, stratified by in_footnote, fixed seed.
    exact = frame[frame["match_type"].isin(["exact", "whitespace_normalised"])].copy()
    picks = []
    for flag in (False, True):
        pool = exact[exact["in_footnote"] == flag]
        picks.append(pool.sample(n=min(15, len(pool)), random_state=20261207))
    sample = pd.concat(picks).merge(
        anchors[["anchor_id", "doc_id", "para_id", "char_start", "char_end", "citation_span",
                 "cited_raw", "cited_case_id", "trigger_word"]], on=["anchor_id", "doc_id", "para_id"]
    )
    plain = parsed_text = {k: v for k, v in parsed.items()}
    sample["base_text_excerpt"] = [
        (plain.get((r.doc_id, str(r.para_id)), {}).get("text") or "")[
            max(0, int(r.char_start) - 120): int(r.char_end) + 120]
        for r in sample.itertuples()
    ]
    sample["review_verdict"] = ""
    sample["reviewer"] = ""
    sample["review_note"] = ""
    sample = sample[["anchor_id", "doc_id", "para_id", "in_footnote", "citation_span", "cited_raw",
                     "cited_case_id", "trigger_word", "char_start", "char_end", "span_len_chars",
                     "starts_mid_word", "ends_mid_word", "base_text_excerpt",
                     "review_verdict", "reviewer", "review_note"]]
    sample.to_csv(OUT / "A4_boundary_review_sample30.csv", index=False, encoding="utf-8")
    summary["A4_sample_rows"] = int(len(sample))

    flags = exact.copy()
    flags.to_csv(OUT / "A4_boundary_mechanical.csv", index=False, encoding="utf-8")


def audit_boundary_resolution(anchors: pd.DataFrame, summary: dict) -> None:
    """Objective boundary check: is the span a strict prefix of the canonical case name?

    A prefix that is materially shorter than the canonical name is a likely
    truncation (usually caused by a PDF line break). Only case_id-resolved
    anchors can be checked mechanically; the rest need the human worksheet.
    """
    meta = pd.read_csv(ROOT / "data/lexicon/case_metadata.csv")[["case_id", "case_short"]]

    def squash(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()

    frame = anchors.merge(meta, left_on="cited_case_id", right_on="case_id", how="left")
    frame["canonical_resolved"] = frame["case_short"].notna()
    frame["is_strict_prefix"] = [
        bool(c) and bool(s) and s != c and c.startswith(s)
        for s, c in zip(frame["citation_span"].map(squash), frame["case_short"].map(squash))
    ]
    frame["len_ratio_to_canonical"] = [
        round(len(s) / len(c), 3) if c else None
        for s, c in zip(frame["citation_span"].map(squash), frame["case_short"].map(squash))
    ]
    out = frame[["anchor_id", "doc_id", "para_id", "in_footnote", "citation_span", "cited_case_id",
                 "case_short", "canonical_resolved", "is_strict_prefix", "len_ratio_to_canonical"]]
    out.to_csv(OUT / "A4b_boundary_vs_canonical.csv", index=False, encoding="utf-8")

    summary["A4_resolved_share"] = round(float(frame["canonical_resolved"].mean()), 4)
    summary["A4_strict_prefix"] = int(frame["is_strict_prefix"].sum())
    summary["A4_strict_prefix_share"] = round(float(frame["is_strict_prefix"].mean()), 5)
    summary["A4_strict_prefix_short"] = int(
        ((frame["is_strict_prefix"]) & (frame["len_ratio_to_canonical"] < 0.75)).sum()
    )
    summary["A4_unresolved"] = int((~frame["canonical_resolved"]).sum())


def audit_footnote(gold: pd.DataFrame, parsed: dict, summary: dict) -> None:
    gold = gold.copy()
    gold["is_footnote"] = gold["in_footnote"].map(is_true)
    gold["span_in_window"] = [
        str(r.citation_span) in str(r.context_window) for r in gold.itertuples(index=False)
    ]

    rows = []
    for split, part in gold.groupby("split"):
        for flag, sub in part.groupby("is_footnote"):
            rows.append({
                "split": split,
                "in_footnote": bool(flag),
                "n": int(len(sub)),
                "share_of_split": round(len(sub) / len(part), 4),
                "span_in_window": int(sub["span_in_window"].sum()),
                "span_missing": int((~sub["span_in_window"]).sum()),
                "mean_context_chars": round(float(sub["context_window"].astype(str).str.len().mean()), 1),
            })
    pd.DataFrame(rows).to_csv(OUT / "A2_footnote_share.csv", index=False, encoding="utf-8")

    vis = gold.groupby(["split", "is_footnote", "span_in_window"]).size().reset_index(name="n")
    vis.to_csv(OUT / "A3_footnote_visibility.csv", index=False, encoding="utf-8")

    overall = gold.groupby("is_footnote").agg(n=("anchor_id", "size"),
                                              span_in_window=("span_in_window", "sum"))
    label_mix = pd.crosstab(gold["is_footnote"], gold["function_label"], normalize="index").round(4)
    label_mix.to_csv(OUT / "A2b_footnote_label_mix.csv", encoding="utf-8")

    summary["A2_footnote_total"] = int(overall.loc[True, "n"]) if True in overall.index else 0
    summary["A2_body_total"] = int(overall.loc[False, "n"]) if False in overall.index else 0
    summary["A2_footnote_span_missing"] = int(overall.loc[True, "n"] - overall.loc[True, "span_in_window"])
    summary["A2_body_span_missing"] = int(overall.loc[False, "n"] - overall.loc[False, "span_in_window"])
    summary["A2_label_mix_fn_true"] = {k: float(v) for k, v in label_mix.loc[True].items()}
    summary["A2_label_mix_fn_false"] = {k: float(v) for k, v in label_mix.loc[False].items()}

    # per-split visibility, short form used in the report
    summary["A2_val"] = {
        str(k): int(v) for k, v in gold[gold.split == "val"].groupby("is_footnote").size().items()
    }


def audit_proportions(gold: pd.DataFrame, summary: dict) -> None:
    strata = pd.read_csv(STRATA)
    strata = strata[strata["doc_type"] != "TOTAL"].copy()
    strata["sample_rate"] = strata["gold350_alloc"] / strata["pool_count"]
    gold = gold.copy()
    if "agreement_area" not in gold:
        raise KeyError("gold lacks agreement_area")
    gold["agreement_area"] = gold["agreement_area"].fillna("").astype(str)
    merged = gold.merge(strata[["doc_type", "agreement_area", "pool_count", "gold350_alloc", "sample_rate"]],
                        on=["doc_type", "agreement_area"], how="left")
    unmatched = int(merged["sample_rate"].isna().sum())
    merged["sample_rate"] = merged["sample_rate"].fillna(merged["sample_rate"].median())
    merged["design_weight"] = 1.0 / merged["sample_rate"]
    merged["unweighted_weight"] = 1.0

    point_w, ci_w = cluster_bootstrap_share(merged, "design_weight")
    point_u, ci_u = cluster_bootstrap_share(merged, "unweighted_weight")
    rows = []
    for label in LABELS:
        rows.append({
            "function_label": label,
            "n_sample": int((merged["function_label"] == label).sum()),
            "sample_share": round(float((merged["function_label"] == label).mean()), 4),
            "design_weighted_share": round(point_w[label], 4),
            "ci95_low": round(ci_w[label][0], 4),
            "ci95_high": round(ci_w[label][1], 4),
            "unweighted_share": round(point_u[label], 4),
            "unweighted_ci95_low": round(ci_u[label][0], 4),
            "unweighted_ci95_high": round(ci_u[label][1], 4),
        })
    frame = pd.DataFrame(rows)
    frame["note"] = (
        "Target population = 688-anchor deduplicated in_scope pool of the 25 sampled reports; "
        "not all WTO documents, not mention-weighted. CI = doc_id cluster bootstrap, 2000 reps."
    )
    frame.to_csv(OUT / "A5_gold_proportion_estimate.csv", index=False, encoding="utf-8")

    summary["A5_pool_rows"] = int(strata["pool_count"].sum())
    summary["A5_sample_rate_min"] = round(float(strata["sample_rate"].min()), 4)
    summary["A5_sample_rate_max"] = round(float(strata["sample_rate"].max()), 4)
    summary["A5_unmatched_strata_rows"] = unmatched
    summary["A5_shares"] = {r["function_label"]: [r["sample_share"], r["design_weighted_share"],
                                                 r["ci95_low"], r["ci95_high"]] for r in rows}
    summary["A5_n_docs"] = int(merged["doc_id"].nunique())


# ------------------------------------------------------------------------- B
def audit_models(gold: pd.DataFrame, summary: dict) -> None:
    val = gold[gold.split == "val"].reset_index(drop=True)
    y_true = val["function_label"].tolist()
    majority_label = gold[gold.split == "train"]["function_label"].value_counts().idxmax()
    majority_pred = [majority_label] * len(y_true)
    base_macro = macro_f1_5(y_true, majority_pred)
    base_acc = accuracy_score(y_true, majority_pred)

    rows, strat_rows, collapse_rows = [], [], []
    train = gold[gold.split == "train"].copy()
    train["is_footnote"] = train["in_footnote"].map(is_true)
    group_prior = {}
    for flag, sub in train.groupby("is_footnote"):
        label = sub["function_label"].value_counts().idxmax()
        group_prior[bool(flag)] = label
    for path in sorted(PRED.glob("*_val.jsonl")):
        name = path.name.replace("_val.jsonl", "")
        model = re.sub(r"_seed\d+$", "", name)
        seed = re.search(r"seed(\d+)", name).group(1)
        pred = pd.read_json(path, lines=True)
        merged = val.merge(pred[["anchor_id", "function_label"]], on="anchor_id",
                           how="left", suffixes=("", "_pred"))
        if merged["function_label_pred"].isna().any():
            raise ValueError(f"{name}: prediction does not cover all val anchors")
        y_pred = merged["function_label_pred"].tolist()
        macro = macro_f1_5(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        shares = merged["function_label_pred"].value_counts(normalize=True).round(4).to_dict()
        rows.append({
            "model": model, "seed": seed, "n": len(y_true),
            "macro_f1_5label": round(macro, 4),
            "accuracy": round(acc, 4),
            "majority_macro_f1": round(base_macro, 4),
            "majority_accuracy": round(base_acc, 4),
            "delta_macro_f1_vs_majority": round(macro - base_macro, 4),
            "delta_accuracy_vs_majority": round(acc - base_acc, 4),
            "n_distinct_pred_labels": int(merged["function_label_pred"].nunique()),
            "pred_share_ADOPT": round(float(shares.get("ADOPT", 0.0)), 4),
            "raw_macro": macro,
        })
        for flag, sub in merged.groupby(merged["in_footnote"].map(is_true)):
            if len(sub):
                prior_label = group_prior[bool(flag)]
                prior_pred = [prior_label] * len(sub)
                strat_rows.append({
                    "model": model, "seed": seed,
                    "in_footnote": bool(flag), "n": int(len(sub)),
                    "group_prior_label": prior_label,
                    "group_prior_accuracy": round(accuracy_score(sub["function_label"], prior_pred), 4),
                    "group_prior_macro_f1": round(macro_f1_5(sub["function_label"].tolist(), prior_pred), 4),
                    "correct": int((sub["function_label"] == sub["function_label_pred"]).sum()),
                    "accuracy": round(float((sub["function_label"] == sub["function_label_pred"]).mean()), 4),
                    "macro_f1_5label": round(macro_f1_5(sub["function_label"].tolist(),
                                                        sub["function_label_pred"].tolist()), 4),
                    "delta_macro_f1_vs_group_prior": round(
                        macro_f1_5(sub["function_label"].tolist(), sub["function_label_pred"].tolist())
                        - macro_f1_5(sub["function_label"].tolist(), prior_pred), 4),
                })
        collapse_rows.append({
            "model": model, "seed": seed, "n": len(y_true),
            "n_distinct_pred_labels": int(merged["function_label_pred"].nunique()),
            "distinct_labels": "|".join(sorted(merged["function_label_pred"].unique())),
            "macro_f1_5label": round(macro, 4),
            "equals_majority_baseline": bool(abs(macro - base_macro) < 1e-9),
        })
    base_table = pd.DataFrame(rows).drop(columns=["raw_macro"])
    base_table.to_csv(OUT / "B1_trivial_baselines.csv", index=False, encoding="utf-8")
    pd.DataFrame(strat_rows).to_csv(OUT / "B2_footnote_stratified_val.csv", index=False, encoding="utf-8")
    pd.DataFrame(collapse_rows).to_csv(OUT / "B5_transformer_collapse.csv", index=False, encoding="utf-8")

    summary["B1_majority_label"] = majority_label
    summary["B1_majority_macro_f1"] = round(base_macro, 4)
    summary["B1_majority_accuracy"] = round(base_acc, 4)
    summary["B1_best_model"] = max(rows, key=lambda r: r["macro_f1_5label"])
    summary["B1_models_at_majority"] = [r["model"] + "_s" + r["seed"] for r in rows
                                        if abs(r["raw_macro"] - base_macro) < 1e-9]
    summary["B1_at_or_below_majority"] = [r["model"] + "_s" + r["seed"] for r in rows
                                          if r["raw_macro"] <= base_macro + 1e-9]

    # late fusion vs B0, paired at identical seed.
    b0 = pd.read_json(PRED / "b0_logreg_seed42_val.jsonl", lines=True).set_index("anchor_id")["function_label"]
    compare = []
    for path in sorted(PRED.glob("b3_late_*_val.jsonl")):
        name = path.name.replace("_val.jsonl", "")
        model, seed = re.match(r"(b3_late_.+)_seed(\d+)$", name).groups()
        pred = pd.read_json(path, lines=True).set_index("anchor_id")["function_label"]
        common = b0.index.intersection(pred.index)
        agree = int((b0.loc[common] == pred.loc[common]).sum())
        cfg = pd.read_csv(ROOT / f"results/tables/week3_val_audit/{name}.csv")
        cfg0 = pd.read_csv(ROOT / "results/tables/week3_val_audit/b0_logreg_seed42.csv")
        compare.append({
            "model": model, "seed": seed, "n_val": int(len(common)),
            "agreement_with_b0": agree,
            "agreement_share": round(agree / len(common), 4),
            "macro_f1_late": round(float(cfg["macro_f1"].iloc[0]), 4),
            "macro_f1_b0": round(float(cfg0["macro_f1"].iloc[0]), 4),
            "delta_macro_f1": round(float(cfg["macro_f1"].iloc[0] - cfg0["macro_f1"].iloc[0]), 4),
            "pr_auc_late": round(float(cfg["pr_auc"].iloc[0]), 4),
            "pr_auc_b0": round(float(cfg0["pr_auc"].iloc[0]), 4),
        })
    pd.DataFrame(compare).to_csv(OUT / "B3_late_vs_b0_identity.csv", index=False, encoding="utf-8")
    summary["B3_late_vs_b0"] = compare

    # error pairs by footnote for the headline late model
    errors = pd.read_csv(ERRORS)
    if "in_footnote" not in errors:
        errors = errors.merge(val[["anchor_id", "in_footnote"]], on="anchor_id", how="left")
    errors["is_footnote"] = errors["in_footnote"].map(is_true)
    cross = pd.crosstab(errors["error_pair"], errors["is_footnote"]).reset_index()
    cross.to_csv(OUT / "B4_error_by_footnote.csv", index=False, encoding="utf-8")
    summary["B4_error_rows"] = int(len(errors))
    summary["B4_error_in_footnote"] = int(errors["is_footnote"].sum())
    summary["B4_pairs"] = errors["error_pair"].value_counts().to_dict()

    # headline subgroup accuracy for b3_late_legalbert_seed42
    pred = pd.read_json(PRED / "b3_late_legalbert_seed42_val.jsonl", lines=True)
    m = val.merge(pred[["anchor_id", "function_label"]], on="anchor_id", suffixes=("", "_pred"))
    m["is_footnote"] = m["in_footnote"].map(is_true)
    m["hit"] = m["function_label"] == m["function_label_pred"]
    summary["B2_headline"] = {
        str(k): {"n": int(g.shape[0]), "correct": int(g["hit"].sum()),
                 "accuracy": round(float(g["hit"].mean()), 4)}
        for k, g in m.groupby("is_footnote")
    }


# ------------------------------------------------------------------------- C
def audit_reproducibility(summary: dict) -> None:
    """Can the archived val numbers be rebuilt from the code shipped here?

    The archived prediction files are the audited record. This check asks a
    narrower question: does re-running the local implementation with the local
    config reproduce them? It does not for B0, so the report must not claim
    retrain-level reproducibility.
    """
    a5 = ROOT / "results/tables/week4_footnote_aware/A5_metrics.csv"
    archived = pd.read_csv(ROOT / "results/tables/week3_val_audit/C_metrics_all.csv")
    rows = []
    if a5.exists():
        local = pd.read_csv(a5)
        local = local[local["condition"] == "base_input"]
        for r in local.itertuples(index=False):
            name = {"b0_logreg": "b0_logreg", "b1_tfidf_svm": "b1_tfidf_svm"}[r.model]
            old = archived[(archived["model"] == name) & (archived["seed"] == 42)]
            if old.empty:
                continue
            rows.append({
                "model": r.model,
                "archived_macro_f1": round(float(old["macro_f1"].iloc[0]), 4),
                "archived_accuracy": None,
                "local_replay_macro_f1": r.macro_f1_5label,
                "local_replay_accuracy": r.accuracy,
                "delta_macro_f1": round(r.macro_f1_5label - float(old["macro_f1"].iloc[0]), 4),
                "same_config_file": "exp/configs/week3_val_candidates/",
                "verdict": "not reproduced" if abs(r.macro_f1_5label - float(old["macro_f1"].iloc[0])) > 0.005 else "reproduced",
            })
    frame = pd.DataFrame(rows)
    frame["note"] = ("Archived prediction files remain the audited record (C recomputed them). "
                     "Retrain-level reproduction is limited by pipeline drift; archive config, "
                     "code hash and seed for every future run.")
    frame.to_csv(OUT / "A6_archived_vs_local_replay.csv", index=False, encoding="utf-8")

    # archived b0 vs late: hard-label identity and probability distance
    b0 = pd.read_json(PRED / "b0_logreg_seed42_val.jsonl", lines=True).set_index("anchor_id")
    pairs = []
    for name in ["b3_late_roberta_seed1", "b3_late_roberta_seed2", "b3_late_roberta_seed42",
                 "b3_late_legalbert_seed42", "b3_late_bert_seed42", "b1_tfidf_svm_seed42"]:
        other = pd.read_json(PRED / f"{name}_val.jsonl", lines=True).set_index("anchor_id")
        idx = b0.index.intersection(other.index)
        p0 = np.array([list(b0.loc[i, "class_probs"].values()) for i in idx])
        p1 = np.array([list(other.loc[i, "class_probs"].values()) for i in idx])
        pairs.append({
            "model": name,
            "n": int(len(idx)),
            "label_agreement": int((b0.loc[idx, "function_label"] == other.loc[idx, "function_label"]).sum()),
            "max_abs_prob_diff": round(float(np.abs(p0 - p1).max()), 4),
        })
    pd.DataFrame(pairs).to_csv(OUT / "A6b_archived_probability_identity.csv", index=False,
                               encoding="utf-8")
    summary["A6_replay"] = rows
    summary["A6_prob_identity"] = pairs


def audit_external(summary: dict) -> None:
    cov = json.loads((ROOT / "results/tables/week3_analysis/C_E4_coverage_summary.json").read_text(encoding="utf-8"))
    ext = pd.read_csv(E4)
    rows = []
    trivial = {}
    for target, support in cov["candidate_support"].items():
        pred = [("DISTINGUISH" if True else "")] * support
        # all-DISTINGUISH baseline scored per class against the observed support
        di_support = cov["candidate_support"].get("DISTINGUISH", 0)
        de_support = cov["candidate_support"].get("DEPART", 0)
        total = di_support + de_support
        f1_di = 2 * (di_support / total) * 1.0 / ((di_support / total) + 1.0) if total else 0.0
        f1_de = 0.0
        baseline_macro = (f1_di + f1_de) / 2
        trivial = {"DISTINGUISH": round(f1_di, 4), "DEPART": round(f1_de, 4),
                   "macro_over_two": round(baseline_macro, 4),
                   "accuracy": round(di_support / total, 4)}
        break
    for r in ext.itertuples(index=False):
        rows.append({
            "target": r.target,
            "support": int(r.support),
            "b1_precision": r.precision,
            "b1_recall": r.recall,
            "b1_f1": r.f1,
            "constant_baseline_label": "DISTINGUISH",
            "baseline_f1_this_class": trivial.get(r.target, 0.0),
            "baseline_macro_two_class": trivial["macro_over_two"],
            "b1_macro_two_class": round(float(ext["f1"].mean()), 4),
            "delta_vs_baseline": round(float(r.f1) - trivial.get(r.target, 0.0), 4),
        })
    frame = pd.DataFrame(rows)
    frame["note"] = "239 -> 137 approved rows -> 113 unique-input rows; two approximate classes only."
    frame.to_csv(OUT / "C1_nllp_two_class_baseline.csv", index=False, encoding="utf-8")
    summary["C1"] = {"funnel": {"source_rows": cov["source_rows"],
                                "approved_label_subset": cov["mapping_status"]["approved_label_subset"],
                                "candidate_input_rows": cov["candidate_input_rows"]},
                     "support": cov["candidate_support"],
                     "baseline": trivial,
                     "b1_macro_two_class": round(float(ext["f1"].mean()), 4)}

    test = pd.read_csv(TEST_SUMMARY)
    summary_rows = []
    for label in LABELS:
        support = int(test[f"support_{label}"].iloc[0])
        f1 = test[f"f1_{label}"].iloc[0]
        summary_rows.append({
            "label": label,
            "support_test46": support,
            "scorable": bool(support > 0),
            "f1_first_row": f1,
            "note": "" if support > 0 else "no positive example; F1 undefined and must not be reported",
        })
    pd.DataFrame(summary_rows).to_csv(OUT / "C2_test_support_profile.csv", index=False, encoding="utf-8")
    summary["C2"] = {"n": int(test["n"].iloc[0]),
                     "supports": {r["label"]: r["support_test46"] for r in summary_rows},
                     "models": test["model"].nunique()}


# ------------------------------------------------------------------------ main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parsed = load_parsed()
    split = load_split()
    gold = pd.read_json(GOLD, lines=True, dtype={"para_id": str})
    gold = gold.merge(pd.DataFrame({"doc_id": list(split), "split": list(split.values())}),
                      on="doc_id", how="left")
    if gold["split"].isna().any():
        raise ValueError("gold docs missing from the frozen split file")

    summary: dict = {}
    audit_anchors(parsed, summary)
    audit_boundary_resolution(pd.read_csv(ANCHORS, dtype={"para_id": str}), summary)
    audit_footnote(gold, parsed, summary)
    audit_proportions(gold, summary)
    audit_models(gold, summary)
    audit_reproducibility(summary)
    audit_external(summary)
    summary["generated_at"] = "2026-12-07"
    summary["script"] = "src/eval/backend_audit_v1.py"
    summary["inputs_sha256"] = {
        p.name: sha256(p) for p in [GOLD, ANCHORS, PARSED, SPLIT, STRATA, E4, ERRORS]
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                            encoding="utf-8")

    lines = []
    for path in sorted(OUT.glob("*")):
        if path.name.startswith("SHA256SUMS"):
            continue
        lines.append(f"{sha256(path)}  {path.name}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k.startswith(("A1", "A2", "B1", "B3", "C1"))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
