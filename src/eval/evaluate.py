"""Unified evaluator for the WTO citation-function project.

Classification:
  python code/evaluate/evaluate.py --pred <pred.jsonl> --gold <gold.jsonl> --out <result.csv>

Annotation agreement (use the two raw, pre-adjudication annotation files):
  python code/evaluate/evaluate.py --metric cohen_kappa --pred <C.jsonl> --gold <A.jsonl> --out <kappa.csv>

Hard-label metrics align on anchor_id and read function_label. PR-AUC additionally
reads the five class_probs scores, calculates one-vs-rest trapezoidal areas, and
reports their macro average plus the per-class areas.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    auc,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)

LABELS = ["ADOPT", "DISTINGUISH", "DEPART", "RECITE", "NEUTRAL"]

RESULT_FIELDS = [
    "experiment", "model", "seed", "split",
    "macro_f1", "macro_precision", "macro_recall", "pr_auc",
    *[f"pr_auc_{label}" for label in LABELS],
    *[f"f1_{label}" for label in LABELS],
    *[f"precision_{label}" for label in LABELS],
    *[f"recall_{label}" for label in LABELS],
    *[f"support_{label}" for label in LABELS],
    "confusion_matrix_path", "config_path", "run_time",
]


class EvaluationError(ValueError):
    """Raised when evaluation inputs do not satisfy the project contract."""


def read_jsonl(path: Path, role: str) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise EvaluationError(f"{role} file does not exist: {path}")

    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                raise EvaluationError(f"blank JSONL line at {path}:{line_number}")
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise EvaluationError(
                    f"invalid JSON at {path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise EvaluationError(f"JSONL row must be an object at {path}:{line_number}")

            anchor_id = record.get("anchor_id")
            label = record.get("function_label")
            if not isinstance(anchor_id, str) or not anchor_id.strip():
                raise EvaluationError(f"missing/invalid anchor_id at {path}:{line_number}")
            if label not in LABELS:
                raise EvaluationError(
                    f"invalid function_label at {path}:{line_number}; expected one of {LABELS}"
                )
            if anchor_id in records:
                raise EvaluationError(f"duplicate anchor_id {anchor_id!r} in {path}")
            records[anchor_id] = record

    if not records:
        raise EvaluationError(f"no records found in {path}")
    return records


def align_by_anchor_id(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    left_name: str,
    right_name: str,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    left_ids, right_ids = set(left), set(right)
    if left_ids != right_ids:
        only_left = sorted(left_ids - right_ids)[:5]
        only_right = sorted(right_ids - left_ids)[:5]
        raise EvaluationError(
            "anchor_id sets differ; "
            f"only in {left_name} (first 5): {only_left}; "
            f"only in {right_name} (first 5): {only_right}"
        )

    # Keep gold/input order deterministic; never rely on file row order matching.
    ids = list(right)
    return ids, [left[key] for key in ids], [right[key] for key in ids]


def number_or_blank(value: float | int | None) -> str | float | int:
    if value is None:
        return ""
    numeric = float(value)
    if not math.isfinite(numeric):
        return ""
    return numeric


def relative_display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def write_confusion_matrix(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["gold/pred", *LABELS])
        for label, row in zip(LABELS, matrix):
            writer.writerow([label, *[int(value) for value in row]])


def load_class_scores(records: list[dict[str, Any]]) -> np.ndarray:
    rows: list[list[float]] = []
    for index, record in enumerate(records, start=1):
        score_object = record.get("class_probs")
        if not isinstance(score_object, dict):
            raise EvaluationError(
                f"row {index} has no class_probs object; PR-AUC requires continuous class scores"
            )
        row: list[float] = []
        for label in LABELS:
            value = score_object.get(label)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EvaluationError(f"class_probs.{label} must be numeric at row {index}")
            value = float(value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise EvaluationError(
                    f"class_probs.{label} must be finite and within [0, 1] at row {index}"
                )
            row.append(value)
        rows.append(row)
    return np.asarray(rows, dtype=float)


def macro_ovr_trapezoid_pr_auc(
    y_true: list[str], score_matrix: np.ndarray
) -> tuple[float, dict[str, float]]:
    """Return one-vs-rest trapezoidal PR areas and their five-class macro mean."""
    per_class: dict[str, float] = {}
    for column, label in enumerate(LABELS):
        binary_true = np.asarray([value == label for value in y_true], dtype=int)
        positives = int(binary_true.sum())
        negatives = int(len(binary_true) - positives)
        if positives == 0 or negatives == 0:
            raise EvaluationError(
                f"PR-AUC for {label} is undefined because the evaluation set "
                "must contain both positive and negative examples"
            )
        precision, recall, _ = precision_recall_curve(binary_true, score_matrix[:, column])
        per_class[label] = float(auc(recall, precision))
    return float(np.mean(list(per_class.values()))), per_class


def write_classification_result(
    out_path: Path,
    confusion_path: Path,
    y_true: list[str],
    y_pred: list[str],
    pred_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    score_matrix = load_class_scores(pred_rows)
    pr_auc_macro, pr_auc_by_class = macro_ovr_trapezoid_pr_auc(y_true, score_matrix)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    write_confusion_matrix(confusion_path, matrix)

    per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )

    row: dict[str, Any] = {
        "experiment": args.experiment or "",
        "model": args.model or "",
        "seed": args.seed or "",
        "split": args.split or "",
        "macro_f1": number_or_blank(macro_f1),
        "macro_precision": number_or_blank(macro_precision),
        "macro_recall": number_or_blank(macro_recall),
        "pr_auc": number_or_blank(pr_auc_macro),
        "confusion_matrix_path": relative_display_path(confusion_path),
        "config_path": args.config_path or "",
        "run_time": args.run_time or "",
    }
    for index, label in enumerate(LABELS):
        row[f"f1_{label}"] = number_or_blank(per_f1[index])
        row[f"support_{label}"] = int(support[index])
        row[f"precision_{label}"] = number_or_blank(per_precision[index])
        row[f"recall_{label}"] = number_or_blank(per_recall[index])
        row[f"pr_auc_{label}"] = number_or_blank(pr_auc_by_class[label])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def write_kappa_result(
    out_path: Path,
    confusion_path: Path,
    labels_a: list[str],
    labels_c: list[str],
    annotator_a: str,
    annotator_c: str,
) -> None:
    matrix = confusion_matrix(labels_a, labels_c, labels=LABELS)
    write_confusion_matrix(confusion_path, matrix)
    kappa = cohen_kappa_score(labels_a, labels_c, labels=LABELS)
    value = number_or_blank(kappa)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["metric", "value", "sample_count", "confusion_matrix_path", "annotator_a", "annotator_c"]
        )
        writer.writerow(
            ["cohen_kappa", value, len(labels_a), relative_display_path(confusion_path), annotator_a, annotator_c]
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate WTO citation-function labels.")
    parser.add_argument("--pred", type=Path, required=True, help="prediction or annotator C JSONL")
    parser.add_argument("--gold", type=Path, required=True, help="gold or annotator A JSONL")
    parser.add_argument("--out", type=Path, required=True, help="CSV result/report path")
    parser.add_argument(
        "--metric", choices=["classification", "cohen_kappa"], default="classification",
        help="Use cohen_kappa only with two raw, pre-adjudication annotator files.",
    )
    parser.add_argument("--confusion-out", type=Path, help="optional confusion matrix CSV path")
    parser.add_argument("--experiment", help="results-table experiment value")
    parser.add_argument("--model", help="results-table model value")
    parser.add_argument("--seed", help="results-table seed value")
    parser.add_argument("--split", help="results-table split value")
    parser.add_argument("--config-path", help="results-table config_path value")
    parser.add_argument("--run-time", help="results-table run_time value, supplied by the model run")
    parser.add_argument("--annotator-a", default="A", help="name recorded in Kappa report")
    parser.add_argument("--annotator-c", default="C", help="name recorded in Kappa report")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        pred = read_jsonl(args.pred, "pred")
        gold = read_jsonl(args.gold, "gold")
        _, pred_rows, gold_rows = align_by_anchor_id(pred, gold, "pred", "gold")
        y_pred = [row["function_label"] for row in pred_rows]
        y_gold = [row["function_label"] for row in gold_rows]
        confusion_path = args.confusion_out or args.out.with_name(f"{args.out.stem}_confusion_matrix.csv")

        if args.metric == "cohen_kappa":
            write_kappa_result(
                args.out, confusion_path, y_gold, y_pred, args.annotator_a, args.annotator_c
            )
            print(f"Kappa report written to {args.out}")
            return 0

        if (args.split or "").lower() == "test" and "final_only" not in (args.experiment or ""):
            raise EvaluationError(
                "test split evaluation must include final_only in --experiment, per the interface contract"
            )

        write_classification_result(args.out, confusion_path, y_gold, y_pred, pred_rows, args)
        print(f"Classification metrics and PR-AUC written to {args.out}")
        return 0
    except (OSError, EvaluationError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
