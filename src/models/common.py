"""Shared plumbing for B0-B4: CLI, config, data loading, splits, outputs.

Every model script accepts the frozen CLI (CONVENTIONS 6):
  --config PATH  --split-file PATH  --seed INT  --output PATH  [--dry-run]
plus --eval-split {val,test}; reading test also requires --final and tags the
run as final_only (CONVENTIONS 7).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
DEFAULT_SPLIT_FILE = PROJECT_ROOT / "data" / "splits" / "split_dsgroup_v1.csv"
LOG_DIR = PROJECT_ROOT / "results" / "logs"


# ------------------------------------------------------------------------ CLI
def build_arg_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True, help="prediction JSONL for --eval-split")
    ap.add_argument("--dry-run", action="store_true", help="small-sample smoke run")
    ap.add_argument("--eval-split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required to read the sealed test split")
    return ap


def check_test_access(args: argparse.Namespace) -> str:
    if args.eval_split == "test" and not args.final:
        sys.exit("refusing to read split=test without --final (CONVENTIONS 7)")
    return "final_only" if args.eval_split == "test" else "dev"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: Path) -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f) if path.suffix in (".yaml", ".yml") else json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------------- data
def read_jsonl(path: Path) -> list[dict]:
    with open(resolve(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: Path) -> None:
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split_map(split_file: Path) -> dict[str, str]:
    with open(resolve(split_file), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_ds: dict[str, set[str]] = {}
    for r in rows:
        by_ds.setdefault(r["ds_number"], set()).add(r["split"])
    leaking = {ds: s for ds, s in by_ds.items() if len(s) > 1}
    if leaking:
        sys.exit(f"split file puts one DS in several splits: {leaking}")
    return {r["doc_id"]: r["split"] for r in rows}


def load_datasets(cfg: dict, split_file: Path, dry_run: bool = False) -> dict[str, list[dict]]:
    """Return {'train': [...], 'val': [...], 'test': [...]}.

    Splits come from the split file (by doc_id), never from the record's own
    'split' field. Pre-labelled (LLM) records are only kept for train docs and
    never override a human/arbitrated label for the same anchor_id.
    """
    data_cfg = cfg["data"]
    fixture = cfg.get("dry_run", {}).get("fixture")
    if dry_run and fixture and not all(resolve(p).exists() for p in data_cfg.get("gold", [])):
        print(f"[data] WARNING: gold data missing, dry run uses synthetic fixture {fixture['gold']}")
        data_cfg = {"gold": [fixture["gold"]], "prelabel": []}
        split_file = Path(fixture["split_file"])
    cfg["_effective_split_file"] = str(split_file)
    split_map = load_split_map(split_file)
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seen: set[str] = set()
    dropped = Counter()

    for path in data_cfg.get("gold", []):
        for r in read_jsonl(path):
            split = split_map.get(r["doc_id"])
            if split is None:
                dropped["gold_doc_not_in_split_file"] += 1
                continue
            if r.get("function_label") not in LABEL2ID:
                dropped["gold_bad_label"] += 1
                continue
            seen.add(r["anchor_id"])
            out[split].append(r)

    for path in data_cfg.get("prelabel", []) or []:
        for r in read_jsonl(path):
            split = split_map.get(r["doc_id"])
            if split != "train":
                dropped[f"prelabel_in_{split or 'unknown'}_dropped"] += 1
                continue
            if r["anchor_id"] in seen or r.get("function_label") not in LABEL2ID:
                dropped["prelabel_duplicate_or_bad_label"] += 1
                continue
            seen.add(r["anchor_id"])
            out["train"].append(r)

    if dropped:
        print(f"[data] dropped: {dict(dropped)}")
    if dry_run:
        n = int(cfg.get("dry_run", {}).get("max_samples_per_split", 40))
        rng = random.Random(0)
        out = {k: rng.sample(v, min(n, len(v))) for k, v in out.items()}
    print("[data] " + ", ".join(f"{k}={len(v)}" for k, v in out.items()))
    return out


def labels_of(records: list[dict]) -> np.ndarray:
    return np.array([LABEL2ID[r["function_label"]] for r in records])


def class_weights(train_labels: np.ndarray, scheme: str = "inv_sqrt") -> np.ndarray:
    """Per-class weights; inv_sqrt = 1/sqrt(freq), normalised to mean 1 over present classes."""
    counts = np.bincount(train_labels, minlength=len(LABELS)).astype(float)
    if scheme == "none":
        return np.ones(len(LABELS))
    w = np.zeros(len(LABELS))
    present = counts > 0
    w[present] = 1.0 / np.sqrt(counts[present]) if scheme == "inv_sqrt" else 1.0 / counts[present]
    w[present] *= present.sum() / w[present].sum()
    return w


def sample_weights(records: list[dict], cfg: dict) -> np.ndarray:
    """Class weight x source weight (pre-label noise down-weighting)."""
    y = labels_of(records)
    cw = class_weights(y, cfg.get("training", {}).get("class_weight", "inv_sqrt"))
    pre_w = float(cfg.get("data", {}).get("prelabel_weight", 1.0))
    src = np.array([pre_w if r.get("label_source") == "llm_prelabel" else 1.0 for r in records])
    return cw[y] * src


# -------------------------------------------------------------------- outputs
def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def full_probs(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Expand sklearn probs over seen classes to all five labels."""
    out = np.zeros((probs.shape[0], len(LABELS)))
    out[:, classes] = probs
    return out


def prediction_rows(records: list[dict], probs: np.ndarray, evidence_fn=None) -> list[dict]:
    """CONVENTIONS 5 single-prediction JSON, one per record."""
    rows = []
    for r, p in zip(records, probs):
        k = int(np.argmax(p))
        rows.append({
            "anchor_id": r["anchor_id"],
            "citation_span": r.get("citation_span", ""),
            "function_label": LABELS[k],
            "confidence": round(float(p[k]), 4),
            "class_probs": {label: round(float(v), 4) for label, v in zip(LABELS, p)},
            "evidence_sentence": evidence_fn(r) if evidence_fn else "",
            "section": r.get("section", ""),
            "cited_case_id": r.get("cited_case_id", ""),
            "cited_case_short": r.get("cited_case_short", ""),
        })
    return rows


def quick_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """For logging / early stopping only; reported numbers come from code/evaluate/evaluate.py."""
    from sklearn.metrics import f1_score

    y_pred = probs.argmax(axis=1)
    per = f1_score(y_true, y_pred, labels=range(len(LABELS)), average=None, zero_division=0)
    present = sorted(set(y_true.tolist()))
    return {
        "macro_f1": float(np.mean([per[i] for i in present])) if present else 0.0,
        **{f"f1_{label}": float(per[i]) for i, label in enumerate(LABELS)},
        "n": int(len(y_true)),
    }


def save_run(args, cfg: dict, experiment: str, model: str, metrics: dict, started: float) -> Path:
    """Snapshot config + metrics under results/logs/<experiment>_<model>_seed<seed>/."""
    prefix = "dryrun" if args.dry_run else experiment
    run_dir = LOG_DIR / f"{prefix}_{model}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(resolve(args.config), run_dir / Path(args.config).name)
    info = {
        "experiment": experiment,
        "model": model,
        "seed": args.seed,
        "split": args.eval_split,
        "split_file": cfg.get("_effective_split_file", str(args.split_file)),
        "output": str(args.output),
        "dry_run": args.dry_run,
        "run_time": round(time.time() - started, 1),
        "metrics_quick": metrics,
    }
    (run_dir / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir
