"""B3: fuse structural features with a text encoder.

early: concatenate the [CLS] vector with the structural features, then a
two-layer MLP.
late: fine-tune the text classifier, then train logistic regression on its
five class probabilities plus the structural features.

python code/models/b3_fusion.py --config code/models/configs/b3_early_legalbert.yaml \
    --seed 42 --output results/predictions/b3_early_legalbert_seed42_val.jsonl [--dry-run]

Ablations A1-A3 turn feature groups off in the config. A4 uses bert-base
instead of Legal-BERT (configs/b3_early_bert.yaml).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from b2_transformer import PairDataset, collate, encode, pick_device, predict as predict_text
from common import (
    LABELS, build_arg_parser, check_test_access, class_weights, full_probs, labels_of, load_config,
    load_datasets, prediction_rows, quick_metrics, resolve, sample_weights, save_run, set_seed, write_jsonl,
)
from features.structural import StructuralFeatureExtractor


class EarlyFusion(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module, n_features: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size + n_features
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(width, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, len(LABELS)),
        )

    def forward(self, input_ids, attention_mask, features):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.mlp(torch.cat([cls, features], dim=-1))


class FeatureDataset(Dataset):
    def __init__(self, encodings: list[dict], features: np.ndarray, labels: np.ndarray):
        self.encodings = encodings
        self.features = features.astype(np.float32)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, i: int) -> dict:
        return {**self.encodings[i], "features": self.features[i], "labels": int(self.labels[i])}


def collate_features(tokenizer):
    def fn(batch: list[dict]) -> dict:
        labels = torch.tensor([b.pop("labels") for b in batch])
        features = torch.tensor(np.stack([b.pop("features") for b in batch]))
        padded = tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = labels
        padded["features"] = features
        return padded
    return fn


def feature_matrix(extractor: StructuralFeatureExtractor, records: list[dict], scaler: StandardScaler,
                   fit: bool) -> np.ndarray:
    raw = np.array(extractor.transform(records), dtype=np.float64)
    return scaler.fit_transform(raw) if fit else scaler.transform(raw)


def apply_training_overrides(cfg: dict, dry_run: bool) -> tuple[str, int, dict]:
    tr_cfg = dict(cfg["training"])
    model_name = cfg["model"]["name"]
    max_len = int(cfg["model"].get("max_len", 512))
    if cfg["model"].get("truncation", "stride_symmetric") != "stride_symmetric":
        raise ValueError("truncation must be stride_symmetric")
    if dry_run:
        dr = cfg.get("dry_run", {})
        model_name = dr.get("model_name", model_name)
        max_len = int(dr.get("max_len", max_len))
        tr_cfg["epochs"] = int(dr.get("epochs", 1))
    return model_name, max_len, tr_cfg


def train_encoder(model, loader, val_loader, val_labels, device, tr_cfg, y_train, predict_fn) -> float:
    weights = torch.tensor(class_weights(y_train, tr_cfg.get("class_weight", "inv_sqrt")), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg.get("lr", 2e-5)),
                                  weight_decay=float(tr_cfg.get("weight_decay", 0.01)))
    epochs = int(tr_cfg.get("epochs", 5))
    total = max(1, epochs * len(loader))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(float(tr_cfg.get("warmup_ratio", 0.1)) * total), total)
    best_f1, best_state, bad = -1.0, None, 0
    patience = int(tr_cfg.get("patience", 2))
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            output = model(**batch)
            logits = output if torch.is_tensor(output) else output.logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += float(loss.item())
        val_f1 = quick_metrics(val_labels, predict_fn(model, val_loader, device))["macro_f1"] if len(val_labels) else 0.0
        print(f"[b3] epoch {epoch} loss={running / max(1, len(loader)):.4f} val macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, bad = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[b3] early stop at epoch {epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_f1


@torch.no_grad()
def predict_early(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        out.append(torch.softmax(model(**batch).float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


def run_early(cfg, args, train, val, evals, model_name, max_len, tr_cfg, extractor) -> tuple[np.ndarray, float]:
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name)
    scaler = StandardScaler()
    x_train = feature_matrix(extractor, train, scaler, fit=True)
    x_val = feature_matrix(extractor, val, scaler, fit=False)
    x_eval = feature_matrix(extractor, evals, scaler, fit=False)
    model = EarlyFusion(encoder, x_train.shape[1], hidden=int(cfg["model"].get("mlp_hidden", 128))).to(device)
    bs = int(tr_cfg.get("batch_size", 16))
    y_train, y_val = labels_of(train), labels_of(val)
    train_loader = DataLoader(FeatureDataset(encode(tokenizer, train, max_len), x_train, y_train), batch_size=bs,
                              shuffle=True, collate_fn=collate_features(tokenizer),
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(FeatureDataset(encode(tokenizer, val, max_len), x_val, y_val), batch_size=bs,
                            collate_fn=collate_features(tokenizer))
    eval_loader = val_loader if args.eval_split == "val" else DataLoader(
        FeatureDataset(encode(tokenizer, evals, max_len), x_eval, labels_of(evals)), batch_size=bs,
        collate_fn=collate_features(tokenizer))
    best = train_encoder(model, train_loader, val_loader, y_val, device, tr_cfg, y_train, predict_early)
    return predict_early(model, eval_loader, device), best


def run_late(cfg, args, train, val, evals, model_name, max_len, tr_cfg, extractor) -> tuple[np.ndarray, float]:
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    text_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)
    bs = int(tr_cfg.get("batch_size", 16))
    y_train, y_val = labels_of(train), labels_of(val)
    train_loader = DataLoader(PairDataset(encode(tokenizer, train, max_len), y_train), batch_size=bs, shuffle=True,
                              collate_fn=collate(tokenizer), generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(PairDataset(encode(tokenizer, val, max_len), y_val), batch_size=bs, collate_fn=collate(tokenizer))
    best = train_encoder(text_model, train_loader, val_loader, y_val, device, tr_cfg, y_train, predict_text)
    text_train = predict_text(text_model, DataLoader(
        PairDataset(encode(tokenizer, train, max_len), y_train), batch_size=bs, collate_fn=collate(tokenizer)), device)
    eval_records = evals
    eval_loader = DataLoader(PairDataset(encode(tokenizer, eval_records, max_len), labels_of(eval_records)),
                             batch_size=bs, collate_fn=collate(tokenizer))
    text_eval = predict_text(text_model, eval_loader, device)
    scaler = StandardScaler()
    feat_train = feature_matrix(extractor, train, scaler, fit=True)
    feat_eval = feature_matrix(extractor, eval_records, scaler, fit=False)
    clf = LogisticRegression(C=float(cfg.get("fusion", {}).get("C", 1.0)), max_iter=2000, random_state=args.seed)
    clf.fit(np.hstack([text_train, feat_train]), y_train, sample_weight=sample_weights(train, cfg))
    return full_probs(clf.predict_proba(np.hstack([text_eval, feat_eval])), clf.classes_), best


def main() -> None:
    args = build_arg_parser(__doc__).parse_args()
    experiment = check_test_access(args)
    started = time.time()
    cfg = load_config(args.config)
    set_seed(args.seed)
    fusion = cfg.get("fusion", {}).get("mode", "early")
    if fusion not in ("early", "late"):
        raise SystemExit("fusion.mode must be early or late")
    model_name, max_len, tr_cfg = apply_training_overrides(cfg, args.dry_run)
    data = load_datasets(cfg, args.split_file, args.dry_run)
    train, val, evals = data["train"], data["val"], data[args.eval_split]
    feat_cfg = cfg.get("features", {})
    parsed = feat_cfg.get("parsed_path")
    extractor = StructuralFeatureExtractor(groups=feat_cfg.get("groups"), parsed_path=resolve(parsed) if parsed else None)
    print(f"[b3] {fusion} model={model_name} features={len(extractor.feature_names)} device={pick_device()}")
    if fusion == "early":
        probs, best = run_early(cfg, args, train, val, evals, model_name, max_len, tr_cfg, extractor)
    else:
        probs, best = run_late(cfg, args, train, val, evals, model_name, max_len, tr_cfg, extractor)
    evidence = StructuralFeatureExtractor(groups=["marker"]).evidence_sentence
    write_jsonl(prediction_rows(evals, probs, evidence), args.output)
    metrics = quick_metrics(labels_of(evals), probs)
    metrics["best_val_macro_f1"] = best
    name = cfg.get("name", f"b3_{fusion}")
    run_dir = save_run(args, cfg, experiment, name, metrics, started)
    print(f"[b3] {args.eval_split} quick macro_f1={metrics['macro_f1']:.4f} -> {args.output}; log {run_dir}")


if __name__ == "__main__":
    main()
