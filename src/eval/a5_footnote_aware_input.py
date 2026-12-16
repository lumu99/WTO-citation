"""A5: does making the citation visible to the model change val performance?

Motivation: 170 of 175 footnote anchors in Gold never contain their own
citation_span inside context_window. A5 rebuilds the input for exactly those
anchors by appending the footnote block that holds the citation, retrains B0
(structural) and B1 (TF-IDF + LinearSVC) on the frozen train split, and compares
them with the unchanged baseline on the frozen val split.

What changes: only the input text of footnote anchors. Labels, split, seeds,
feature groups, vectoriser settings and class weights are unchanged.

Variance note: B0 (lbfgs logistic regression) and B1 (LinearSVC) are
deterministic given the data, so extra seeds are a *determinism check*, not a
variance estimate. Real uncertainty for this 59-row comparison comes from a
document-clustered paired bootstrap, which is computed here as well.

Run:
  .venv/Scripts/python.exe src/eval/a5_footnote_aware_input.py

Outputs:
  results/predictions/week4_footnote_aware/{b0,b1}_{base_input,footnote_aware}_seed{42,1,2024}_val.jsonl
  results/tables/week4_footnote_aware/A5_metrics.csv          per seed x condition x model
  results/tables/week4_footnote_aware/A5_aggregate.csv        mean/sd/min/max across seeds
  results/tables/week4_footnote_aware/A5_by_group.csv         body vs footnote accuracy
  results/tables/week4_footnote_aware/A5_flips.csv            per-seed label flips
  results/tables/week4_footnote_aware/A5_delta_bootstrap.csv  doc-clustered paired bootstrap
  results/tables/week4_footnote_aware/A5_manifest.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from features.structural import ALL_GROUPS, StructuralFeatureExtractor  # noqa: E402

LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]
SEEDS = (42, 1, 2024)
PRIMARY_SEED = 42
N_BOOT = 2000
BOOT_SEED = 20261207
GOLD = ROOT / "data/annotations/gold/gold_trainval_only_v3_v1.jsonl"
SPLIT = ROOT / "data/splits/split_dsgroup_v1.csv"
PARSED = ROOT / "data/parsed/parsed_v1.jsonl"
OUT_T = ROOT / "results/tables/week4_footnote_aware"
OUT_P = ROOT / "results/predictions/week4_footnote_aware"
B0_CFG = ROOT / "exp/configs/week3_val_candidates/b0_logreg_seed42.yaml"
B1_CFG = ROOT / "exp/configs/week3_val_candidates/b1_tfidf_svm_seed42.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_true(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_parsed() -> dict[tuple[str, str], dict]:
    out = {}
    with PARSED.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[(rec["doc_id"], str(rec["para_id"]))] = rec
    return out


def footnote_text(rec: dict, span: str, start: int, end: int) -> str | None:
    if not rec:
        return None
    for fn in rec.get("footnotes") or []:
        text = fn.get("text") or ""
        if 0 <= start <= end <= len(text) and text[start:end] == span:
            return text
    for fn in rec.get("footnotes") or []:
        text = fn.get("text") or ""
        if span and span in text:
            return text
    return None


def augment(records: list[dict], parsed: dict) -> tuple[list[dict], dict]:
    out, stats = [], {"total": len(records), "footnote": 0, "augmented": 0, "failed": 0, "body": 0}
    for rec in records:
        new = dict(rec)
        if not is_true(rec.get("in_footnote")):
            stats["body"] += 1
            out.append(new)
            continue
        stats["footnote"] += 1
        anchor = parsed.get((rec["doc_id"], str(rec["para_id"])))
        found = None
        if anchor:
            start, end = rec.get("_char_start"), rec.get("_char_end")
            if start is not None:
                found = footnote_text(anchor, str(rec["citation_span"]), int(start), int(end))
        if found:
            new["context_window"] = str(rec.get("context_window") or "") + "\n\n" + found.strip()
            stats["augmented"] += 1
        else:
            stats["failed"] += 1
        out.append(new)
    return out, stats


def macro5(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def macro_supported(y_true, y_pred) -> float:
    present = sorted(set(y_true))
    values = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return float(np.mean(values))


def per_class(y_true, y_pred) -> dict[str, float]:
    values = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {label: round(float(values[i]), 4) for i, label in enumerate(LABELS)}


def class_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(float)
    weights = np.zeros(len(LABELS))
    present = counts > 0
    weights[present] = 1.0 / np.sqrt(counts[present])
    weights[present] *= present.sum() / weights[present].sum()
    return weights


def run_b0(train, val, cfg, seed) -> tuple[np.ndarray, list[str], dict]:
    extractor = StructuralFeatureExtractor(groups=cfg["features"]["groups"],
                                           parsed_path=ROOT / cfg["features"]["parsed_path"])
    scaler = StandardScaler()
    x_train = scaler.fit_transform(np.asarray(extractor.transform(train), dtype=float))
    x_val = scaler.transform(np.asarray(extractor.transform(val), dtype=float))
    y_train = np.asarray([LABELS.index(r["function_label"]) for r in train])
    weights = class_weights(y_train)
    clf = LogisticRegression(C=float(cfg["model"]["C"]), max_iter=int(cfg["model"]["max_iter"]),
                             random_state=seed)
    clf.fit(x_train, y_train, sample_weight=weights[y_train])
    probs = np.zeros((len(val), len(LABELS)))
    probs[:, clf.classes_] = clf.predict_proba(x_val)
    return probs, [LABELS[i] for i in probs.argmax(axis=1)], {"n_features": len(extractor.feature_names)}


def run_b1(train, val, cfg, seed) -> tuple[np.ndarray, list[str], dict]:
    vec = TfidfVectorizer(ngram_range=tuple(cfg["tfidf"]["ngram_range"]),
                          min_df=int(cfg["tfidf"]["min_df"]),
                          max_features=int(cfg["tfidf"]["max_features"]),
                          sublinear_tf=bool(cfg["tfidf"]["sublinear_tf"]),
                          lowercase=True)
    x_train = vec.fit_transform([r["context_window"] for r in train])
    x_val = vec.transform([r["context_window"] for r in val])
    y_train = np.asarray([LABELS.index(r["function_label"]) for r in train])
    weights = class_weights(y_train)
    clf = LinearSVC(C=float(cfg["model"]["C"]), max_iter=int(cfg["model"]["max_iter"]),
                    random_state=seed)
    clf.fit(x_train, y_train, sample_weight=weights[y_train])
    scores = clf.decision_function(x_val)
    shifted = scores - scores.max(axis=1, keepdims=True)
    probs = np.exp(np.clip(shifted, -60, 0))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs, [LABELS[i] for i in probs.argmax(axis=1)], {"n_features": int(x_train.shape[1])}


def evaluate(seed: int, condition: str, model: str, val, y_pred) -> dict:
    y_true = [r["function_label"] for r in val]
    return {
        "seed": seed, "condition": condition, "model": model, "n": len(y_true),
        "macro_f1_5label": round(macro5(y_true, y_pred), 4),
        "macro_f1_supported": round(macro_supported(y_true, y_pred), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        **{f"f1_{k}": v for k, v in per_class(y_true, y_pred).items()},
    }


def by_group(seed: int, condition: str, model: str, val, y_pred) -> list[dict]:
    frame = pd.DataFrame({"gold": [r["function_label"] for r in val], "pred": y_pred,
                          "footnote": [is_true(r.get("in_footnote")) for r in val]})
    out = []
    for flag, sub in frame.groupby("footnote"):
        out.append({
            "seed": seed, "condition": condition, "model": model,
            "in_footnote": bool(flag), "n": int(len(sub)),
            "correct": int((sub["gold"] == sub["pred"]).sum()),
            "accuracy": round(float((sub["gold"] == sub["pred"]).mean()), 4),
            "macro_f1_supported": round(macro_supported(sub["gold"].tolist(), sub["pred"].tolist()), 4),
        })
    return out


def doc_cluster_bootstrap(val, base_pred, aware_pred, n_boot: int = N_BOOT) -> dict:
    """Paired bootstrap over documents (dispute groups), not over rows."""
    gold = np.asarray([r["function_label"] for r in val])
    docs = np.asarray([r["doc_id"] for r in val])
    base = np.asarray(base_pred)
    aware = np.asarray(aware_pred)
    unique = np.unique(docs)
    by_doc = {d: np.where(docs == d)[0] for d in unique}
    rng = np.random.default_rng(BOOT_SEED)

    point_base, point_aware = macro5(gold, base), macro5(gold, aware)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([by_doc[d] for d in pick])
        deltas[i] = macro5(gold[rows], aware[rows]) - macro5(gold[rows], base[rows])

    return {
        "n_docs": int(len(unique)), "n_rows": int(len(gold)), "n_boot": n_boot,
        "base_macro_f1": round(point_base, 4),
        "aware_macro_f1": round(point_aware, 4),
        "delta_point": round(point_aware - point_base, 4),
        "delta_mean": round(float(deltas.mean()), 4),
        "delta_ci95": [round(float(np.percentile(deltas, 2.5)), 4),
                       round(float(np.percentile(deltas, 97.5)), 4)],
        "share_resamples_delta_le_0": round(float((deltas <= 0).mean()), 4),
    }


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_P.mkdir(parents=True, exist_ok=True)
    parsed = load_parsed()
    split = pd.read_csv(SPLIT, dtype=str)
    split_map = dict(zip(split["doc_id"], split["split"]))
    anchors = pd.read_csv(ROOT / "data/anchors/anchors_v1.csv", dtype={"para_id": str})
    offsets = anchors.set_index("anchor_id")[["char_start", "char_end"]]

    records = [json.loads(line) for line in GOLD.open(encoding="utf-8") if line.strip()]
    for rec in records:
        rec["split"] = split_map.get(rec["doc_id"])
        if rec["anchor_id"] in offsets.index:
            rec["_char_start"] = int(offsets.loc[rec["anchor_id"], "char_start"])
            rec["_char_end"] = int(offsets.loc[rec["anchor_id"], "char_end"])

    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    if (len(train), len(val)) != (236, 59):
        raise ValueError(f"expected train/val = 236/59, got {len(train)}/{len(val)}")

    b0_cfg = yaml.safe_load(B0_CFG.read_text(encoding="utf-8"))
    b1_cfg = yaml.safe_load(B1_CFG.read_text(encoding="utf-8"))
    train_aware, stats_train = augment(train, parsed)
    val_aware, stats_val = augment(val, parsed)
    conditions = {"base_input": (train, val), "footnote_aware": (train_aware, val_aware)}

    metrics, groups, flips, preds = [], [], [], {}
    for seed in SEEDS:
        for model, runner, cfg in (("b0_logreg", run_b0, b0_cfg), ("b1_tfidf_svm", run_b1, b1_cfg)):
            for condition, (tr, va) in conditions.items():
                probs, y_pred, extra = runner(tr, va, cfg, seed)
                metrics.append(evaluate(seed, condition, model, va, y_pred))
                groups += by_group(seed, condition, model, va, y_pred)
                preds[(model, condition, seed)] = (y_pred, probs)
                print(f"[A5] seed={seed} {model:12s} {condition:15s} "
                      f"macro5={metrics[-1]['macro_f1_5label']:.4f} "
                      f"acc={metrics[-1]['accuracy']:.4f} {extra}")

    # determinism check: identical hard labels across seeds?
    determinism = {}
    for model in ("b0_logreg", "b1_tfidf_svm"):
        for condition in conditions:
            base = preds[(model, condition, SEEDS[0])][0]
            same = all(preds[(model, condition, s)][0] == base for s in SEEDS[1:])
            determinism[f"{model}|{condition}"] = bool(same)

    # flips vs base within each seed
    for seed in SEEDS:
        for model in ("b0_logreg", "b1_tfidf_svm"):
            base = preds[(model, "base_input", seed)][0]
            aware = preds[(model, "footnote_aware", seed)][0]
            for rec, p0, p1 in zip(val, base, aware):
                if p0 != p1:
                    flips.append({
                        "seed": seed, "model": model, "anchor_id": rec["anchor_id"],
                        "in_footnote": is_true(rec.get("in_footnote")),
                        "gold": rec["function_label"], "base_pred": p0, "aware_pred": p1,
                        "base_correct": p0 == rec["function_label"],
                        "aware_correct": p1 == rec["function_label"],
                    })

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUT_T / "A5_metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(groups).to_csv(OUT_T / "A5_by_group.csv", index=False, encoding="utf-8")
    pd.DataFrame(flips).to_csv(OUT_T / "A5_flips.csv", index=False, encoding="utf-8")

    agg = (metrics_df.groupby(["model", "condition"])[
        ["macro_f1_5label", "macro_f1_supported", "accuracy"]]
        .agg(["mean", "std", "min", "max"]).round(4))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n_seeds"] = len(SEEDS)
    agg.to_csv(OUT_T / "A5_aggregate.csv", index=False, encoding="utf-8")

    boot = []
    for model in ("b0_logreg", "b1_tfidf_svm"):
        for seed in SEEDS:
            row = {"model": model, "seed": seed,
                   **doc_cluster_bootstrap(val, preds[(model, "base_input", seed)][0],
                                           preds[(model, "footnote_aware", seed)][0])}
            boot.append(row)
    pd.DataFrame(boot).to_csv(OUT_T / "A5_delta_bootstrap.csv", index=False, encoding="utf-8")

    # Leave-one-document-out: the val split has only 5 reports, so dependence on a
    # single report is the dominant source of uncertainty and must be visible.
    docs = [r["doc_id"] for r in val]
    lodo = []
    for model in ("b0_logreg", "b1_tfidf_svm"):
        for condition in conditions:
            y_pred = preds[(model, condition, PRIMARY_SEED)][0]
            for doc in sorted(set(docs)):
                keep_rows = [i for i, d in enumerate(docs) if d != doc]
                y_true_sub = [val[i]["function_label"] for i in keep_rows]
                pred_sub = [y_pred[i] for i in keep_rows]
                lodo.append({
                    "model": model, "condition": condition, "dropped_doc": doc,
                    "n_remaining": len(keep_rows),
                    "macro_f1_5label": round(macro5(y_true_sub, pred_sub), 4),
                    "accuracy": round(accuracy_score(y_true_sub, pred_sub), 4),
                })
    pd.DataFrame(lodo).to_csv(OUT_T / "A5_leave_one_doc_out.csv", index=False, encoding="utf-8")

    for (model, condition, seed), (y_pred, probs) in preds.items():
        with (OUT_P / f"{model}_{condition}_seed{seed}_val.jsonl").open("w", encoding="utf-8") as fh:
            for rec, pred, prob in zip(val, y_pred, probs):
                fh.write(json.dumps({
                    "anchor_id": rec["anchor_id"],
                    "function_label": pred,
                    "confidence": round(float(prob.max()), 4),
                    "class_probs": {label: round(float(prob[i]), 4) for i, label in enumerate(LABELS)},
                    "citation_span": rec.get("citation_span", ""),
                    "in_footnote": is_true(rec.get("in_footnote")),
                    "condition": f"{model}_{condition}",
                    "seed": seed,
                }, ensure_ascii=False) + "\n")

    primary = {r["model"]: r for r in boot if r["seed"] == PRIMARY_SEED}
    manifest = {
        "experiment": "A5 footnote-aware input",
        "seeds": list(SEEDS), "primary_seed": PRIMARY_SEED,
        "train_rows": len(train), "val_rows": len(val),
        "augmentation": "footnote anchors: context_window + '\\n\\n' + footnote block text",
        "augmentation_stats": {"train": stats_train, "val": stats_val},
        "unchanged": ["labels", "split", "feature groups", "tfidf settings", "class weights"],
        "deterministic_across_seeds": determinism,
        "val_flips_per_seed": pd.DataFrame(flips).groupby(["seed", "model"]).size().to_dict()
                              if flips else {},
        "doc_cluster_bootstrap": {"n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                                  "primary_seed_rows": primary},
        "inputs_sha256": {p.name: sha256(p) for p in [GOLD, SPLIT, PARSED, B0_CFG, B1_CFG]},
        "script_sha256": sha256(Path(__file__)),
        "note": "B0/B1 are deterministic given the data, so seed spread is a determinism check, "
                "not a variance estimate; uncertainty comes from the document-clustered "
                "paired bootstrap over the 59 val rows / 33 documents.",
    }
    manifest["val_flips_per_seed"] = {f"{k[0]}|{k[1]}": int(v)
                                      for k, v in manifest["val_flips_per_seed"].items()}
    (OUT_T / "A5_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({"determinism": determinism, "bootstrap": primary,
                      "augmentation": manifest["augmentation_stats"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
