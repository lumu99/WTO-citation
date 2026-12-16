"""Train/load the frozen B1 demo classifier on train Gold only."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]
GOLD = ROOT / "data/annotations/gold/gold_341_labeled_v1.jsonl"
SPLIT = ROOT / "data/splits/split_dsgroup_v1.csv"
CONFIG = ROOT / "exp/configs/week3_val_candidates/b1_tfidf_svm_seed42.yaml"
ARTIFACT_DIR = ROOT / "src/demo/artifacts"
ARTIFACT = ARTIFACT_DIR / "b1_tfidf_svm_seed42.joblib"
METADATA = ARTIFACT_DIR / "b1_tfidf_svm_seed42.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_artifact() -> dict[str, Any]:
    """Fit B1 on the frozen train split and save a versioned local artifact."""
    import csv
    import yaml

    with SPLIT.open(encoding="utf-8-sig", newline="") as f:
        split = {r["doc_id"]: r["split"] for r in csv.DictReader(f)}
    with GOLD.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    train = [r for r in records if split.get(r["doc_id"]) == "train"]
    if len(train) != 236:
        raise ValueError(f"Expected frozen train=236; found {len(train)}")
    missing = sorted(set(LABELS) - {r["function_label"] for r in train})
    if missing:
        raise ValueError(f"Frozen train is missing classes: {missing}")

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(cfg["tfidf"]["ngram_range"]),
        min_df=int(cfg["tfidf"]["min_df"]),
        max_features=int(cfg["tfidf"]["max_features"]),
        sublinear_tf=bool(cfg["tfidf"]["sublinear_tf"]),
        lowercase=True,
    )
    x = vectorizer.fit_transform([r["context_window"] for r in train])
    y = np.asarray([LABELS.index(r["function_label"]) for r in train])
    clf = LinearSVC(C=float(cfg["model"]["C"]), max_iter=int(cfg["model"]["max_iter"]), random_state=42)
    # Match the project B1 inv_sqrt weighting.
    counts = np.bincount(y, minlength=len(LABELS)).astype(float)
    class_weights = 1 / np.sqrt(counts)
    class_weights *= len(LABELS) / class_weights.sum()
    clf.fit(x, y, sample_weight=class_weights[y])

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": clf, "labels": LABELS}, ARTIFACT)
    meta = {
        "model_id": "b1_tfidf_svm_seed42_demo",
        "training_rows": len(train),
        "train_class_support": {label: int((y == i).sum()) for i, label in enumerate(LABELS)},
        "split": "frozen train only",
        "labels": LABELS,
        "config_sha256": _sha(CONFIG),
        "gold_sha256": _sha(GOLD),
        "split_sha256": _sha(SPLIT),
        "classifier_source_sha256": _sha(Path(__file__).resolve()),
        "artifact_sha256": _sha(ARTIFACT),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "score_note": "LinearSVC decision scores transformed for display; not calibrated probabilities.",
    }
    METADATA.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_artifact() -> tuple[dict[str, Any], dict[str, Any]]:
    if not ARTIFACT.is_file() or not METADATA.is_file():
        raise FileNotFoundError("Demo classifier artifact is missing; run scripts/build_demo_model.py")
    meta = json.loads(METADATA.read_text(encoding="utf-8"))
    if _sha(ARTIFACT) != meta.get("artifact_sha256"):
        raise ValueError("Demo classifier artifact hash does not match its metadata")
    if _sha(Path(__file__).resolve()) != meta.get("classifier_source_sha256"):
        raise ValueError("Classifier source has changed; rebuild the demo artifact")
    if sklearn.__version__ != meta.get("scikit_learn_version"):
        raise ValueError("Artifact sklearn version differs from the active environment; rebuild with the current dependencies")
    if np.__version__ != meta.get("numpy_version"):
        raise ValueError("Artifact NumPy version differs from the active environment; rebuild with the current dependencies")
    if list(platform.python_version_tuple()[:2]) != meta.get("python_version", "").split(".")[:2]:
        raise ValueError("Artifact Python minor version differs from the active environment; rebuild with the current dependencies")
    return joblib.load(ARTIFACT), meta


def predict_text(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("请输入一段英文裁决文本。")
    if len(text) > 12000:
        raise ValueError("输入超过 12,000 个字符，请缩短到一个引用上下文。")
    bundle, meta = load_artifact()
    vector = bundle["vectorizer"].transform([text])
    if vector.nnz == 0:
        raise ValueError("输入中没有命中训练词表的英文词项，请粘贴英文裁决论证上下文。")
    scores = bundle["classifier"].decision_function(vector)[0]
    # Display relative, uncalibrated scores; the transformation is not a probability calibration.
    shifted = scores - np.max(scores)
    weights = np.exp(np.clip(shifted, -60, 0))
    relative = weights / weights.sum()
    order = np.argsort(relative)[::-1]
    return {
        "function_label": bundle["labels"][int(order[0])],
        "class_scores": {bundle["labels"][i]: float(relative[i]) for i in range(len(relative))},
        "model_id": meta["model_id"],
        "model_artifact_sha256": meta["artifact_sha256"],
        "input_char_count": len(text),
        "matched_features": int(vector.nnz),
        "truncated": False,
        "human_review_required": True,
        "score_note": meta["score_note"],
    }
