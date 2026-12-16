"""B1: TF-IDF (word 1-2 grams) over context_window -> linear SVM.

class_probs are a softmax over SVM decision scores (uncalibrated; used for
PR-AUC ranking and the demo interface only).

python code/models/b1_tfidf_svm.py --config code/models/configs/b1_tfidf_svm.yaml \
    --seed 42 --output results/predictions/b1_seed42_val.jsonl [--dry-run]
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from common import (
    LABELS, build_arg_parser, check_test_access, labels_of, load_config, load_datasets,
    prediction_rows, quick_metrics, sample_weights, save_run, set_seed, softmax, write_jsonl,
)
from features.structural import StructuralFeatureExtractor


def main() -> None:
    args = build_arg_parser(__doc__).parse_args()
    experiment = check_test_access(args)
    started = time.time()
    cfg = load_config(args.config)
    set_seed(args.seed)

    data = load_datasets(cfg, args.split_file, args.dry_run)
    train, evals = data["train"], data[args.eval_split]
    vec_cfg = cfg.get("tfidf", {})
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(vec_cfg.get("ngram_range", [1, 2])),
        min_df=vec_cfg.get("min_df", 2) if not args.dry_run else 1,
        max_features=vec_cfg.get("max_features", 50000),
        sublinear_tf=vec_cfg.get("sublinear_tf", True),
        lowercase=True,
    )
    x_train = vectorizer.fit_transform([r["context_window"] for r in train])
    x_eval = vectorizer.transform([r["context_window"] for r in evals])
    y_train = labels_of(train)
    print(f"[b1] vocab={len(vectorizer.vocabulary_)}")

    model_cfg = cfg.get("model", {})
    clf = LinearSVC(C=float(model_cfg.get("C", 1.0)), max_iter=int(model_cfg.get("max_iter", 5000)),
                    random_state=args.seed)
    clf.fit(x_train, y_train, sample_weight=sample_weights(train, cfg))

    scores = np.full((x_eval.shape[0], len(LABELS)), -1e4)
    decision = clf.decision_function(x_eval)
    if decision.ndim == 1:  # only two classes seen in train
        decision = np.stack([-decision, decision], axis=1)
    scores[:, clf.classes_] = decision
    probs = softmax(scores)

    evidence = StructuralFeatureExtractor(groups=["marker"]).evidence_sentence
    write_jsonl(prediction_rows(evals, probs, evidence), args.output)
    metrics = quick_metrics(labels_of(evals), probs)
    run_dir = save_run(args, cfg, experiment, cfg.get("name", "b1_tfidf_svm"), metrics, started)
    print(f"[b1] {args.eval_split} quick macro_f1={metrics['macro_f1']:.4f} -> {args.output}; log {run_dir}")


if __name__ == "__main__":
    main()
