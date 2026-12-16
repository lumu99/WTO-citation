"""B0: structural features (marker + section + cited-object) -> logistic regression.

python code/models/b0_logreg.py --config code/models/configs/b0_logreg.yaml \
    --seed 42 --output results/predictions/b0_seed42_val.jsonl [--dry-run]
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (
    LABELS, build_arg_parser, check_test_access, full_probs, labels_of, load_config, load_datasets,
    prediction_rows, quick_metrics, resolve, sample_weights, save_run, set_seed, write_jsonl,
)
from features.structural import ALL_GROUPS, StructuralFeatureExtractor


def main() -> None:
    args = build_arg_parser(__doc__).parse_args()
    experiment = check_test_access(args)
    started = time.time()
    cfg = load_config(args.config)
    set_seed(args.seed)

    data = load_datasets(cfg, args.split_file, args.dry_run)
    train, evals = data["train"], data[args.eval_split]
    feat_cfg = cfg.get("features", {})
    parsed = feat_cfg.get("parsed_path")
    extractor = StructuralFeatureExtractor(groups=feat_cfg.get("groups"),
                                           parsed_path=resolve(parsed) if parsed else None)
    print(f"[b0] {len(extractor.feature_names)} features, groups={extractor.groups}")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(np.array(extractor.transform(train)))
    x_eval = scaler.transform(np.array(extractor.transform(evals)))
    y_train = labels_of(train)

    model_cfg = cfg.get("model", {})
    clf = LogisticRegression(C=float(model_cfg.get("C", 1.0)), max_iter=int(model_cfg.get("max_iter", 2000)),
                             random_state=args.seed)
    clf.fit(x_train, y_train, sample_weight=sample_weights(train, cfg))
    probs = full_probs(clf.predict_proba(x_eval), clf.classes_)

    write_jsonl(prediction_rows(evals, probs, extractor.evidence_sentence), args.output)
    metrics = quick_metrics(labels_of(evals), probs)
    model_name = cfg.get("name", "b0_logreg")
    dropped = [g for g in ALL_GROUPS if g not in extractor.groups]
    if dropped:
        model_name += "_no_" + "_".join(dropped)
    run_dir = save_run(args, cfg, experiment, model_name, metrics, started)
    print(f"[b0] {args.eval_split} quick macro_f1={metrics['macro_f1']:.4f} -> {args.output}; log {run_dir}")

    if model_cfg.get("print_top_features", True) and clf.coef_.shape[0] == len(clf.classes_):
        names = extractor.feature_names
        for k, label in enumerate(clf.classes_):
            top = np.argsort(-clf.coef_[k])[:5]
            print(f"  {LABELS[label]:12s} " + ", ".join(f"{names[i]}({clf.coef_[k][i]:+.2f})" for i in top))


if __name__ == "__main__":
    main()
