"""B2: fine-tune BERT / RoBERTa / Legal-BERT on (meta prefix, context window).

Input = text pair: a short prefix built from the cited object and document
metadata, and the context window truncated to max_len tokens with
truncation=stride_symmetric (keep the tokens around the citation span,
cut both sides evenly; CONVENTIONS 3.5). Class-weighted cross-entropy,
AdamW + linear warmup, early stopping on val macro_f1.

python code/models/b2_transformer.py --config code/models/configs/b2_legalbert.yaml \
    --seed 42 --output results/predictions/b2_legalbert_seed42_val.jsonl [--dry-run]

Mainland China: export HF_ENDPOINT=https://hf-mirror.com before the first download.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import (
    LABELS, build_arg_parser, check_test_access, class_weights, labels_of, load_config, load_datasets,
    prediction_rows, quick_metrics, save_run, set_seed, write_jsonl,
)
from features.structural import StructuralFeatureExtractor, locate_anchor

PREFIX_MAX_TOKENS = 64


def meta_prefix(r: dict) -> str:
    cited = r.get("cited_case_short") or r.get("cited_case_id") or r.get("citation_span", "")
    return (f"cited: {cited} ({r.get('cited_report_type') or 'UNKNOWN'}) | "
            f"section: {r.get('section') or 'OTHER'} | area: {r.get('agreement_area', '')}")


def stride_symmetric_window(tokenizer, window: str, anchor_char: int, budget: int) -> str:
    """Return the substring of `window` covering `budget` tokens centred on anchor_char."""
    enc = tokenizer(window, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets = enc["offset_mapping"]
    if len(offsets) <= budget:
        return window
    anchor_tok = next((i for i, (_, end) in enumerate(offsets) if end > anchor_char), len(offsets) - 1)
    start = max(0, anchor_tok - budget // 2)
    end = min(len(offsets), start + budget)
    start = max(0, end - budget)
    return window[offsets[start][0]:offsets[end - 1][1]]


def encode(tokenizer, records: list[dict], max_len: int) -> list[dict]:
    specials = tokenizer.num_special_tokens_to_add(pair=True)
    encoded = []
    for r in records:
        prefix_ids = tokenizer(meta_prefix(r), add_special_tokens=False)["input_ids"][:PREFIX_MAX_TOKENS]
        prefix = tokenizer.decode(prefix_ids)
        budget = max_len - len(prefix_ids) - specials
        _, anchor_char = locate_anchor(r)
        text = stride_symmetric_window(tokenizer, r["context_window"], anchor_char, budget)
        enc = tokenizer(prefix, text, truncation="only_second", max_length=max_len)
        encoded.append({k: enc[k] for k in ("input_ids", "attention_mask")})
    return encoded


class PairDataset(Dataset):
    def __init__(self, encodings: list[dict], labels: np.ndarray):
        self.encodings, self.labels = encodings, labels

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, i: int) -> dict:
        return {**self.encodings[i], "labels": int(self.labels[i])}


def collate(tokenizer):
    def fn(batch: list[dict]) -> dict:
        labels = torch.tensor([b.pop("labels") for b in batch])
        padded = tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = labels
        return padded
    return fn


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        out.append(torch.softmax(model(**batch).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


def main() -> None:
    args = build_arg_parser(__doc__).parse_args()
    experiment = check_test_access(args)
    started = time.time()
    cfg = load_config(args.config)
    set_seed(args.seed)

    tr_cfg = dict(cfg["training"])
    model_name = cfg["model"]["name"]
    max_len = int(cfg["model"].get("max_len", 512))
    if cfg["model"].get("truncation", "stride_symmetric") != "stride_symmetric":
        raise ValueError("CONVENTIONS 3.5/6 fix truncation to stride_symmetric")
    if args.dry_run:
        dr = cfg.get("dry_run", {})
        model_name = dr.get("model_name", model_name)
        max_len = int(dr.get("max_len", max_len))
        tr_cfg["epochs"] = int(dr.get("epochs", 1))

    data = load_datasets(cfg, args.split_file, args.dry_run)
    train, val, evals = data["train"], data["val"], data[args.eval_split]
    device = pick_device()
    print(f"[b2] model={model_name} max_len={max_len} device={device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)

    bs = int(tr_cfg.get("batch_size", 16))
    y_train = labels_of(train)
    train_loader = DataLoader(PairDataset(encode(tokenizer, train, max_len), y_train), batch_size=bs,
                              shuffle=True, collate_fn=collate(tokenizer),
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(PairDataset(encode(tokenizer, val, max_len), labels_of(val)), batch_size=bs,
                            collate_fn=collate(tokenizer))
    eval_loader = val_loader if args.eval_split == "val" else DataLoader(
        PairDataset(encode(tokenizer, evals, max_len), labels_of(evals)), batch_size=bs,
        collate_fn=collate(tokenizer))

    weights = torch.tensor(class_weights(y_train, tr_cfg.get("class_weight", "inv_sqrt")), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg.get("lr", 2e-5)),
                                  weight_decay=float(tr_cfg.get("weight_decay", 0.01)))
    epochs = int(tr_cfg.get("epochs", 5))
    total = max(1, epochs * len(train_loader))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(float(tr_cfg.get("warmup_ratio", 0.1)) * total), total)

    best_f1, best_state, patience, bad = -1.0, None, int(tr_cfg.get("patience", 2)), 0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
        val_f1 = quick_metrics(labels_of(val), predict(model, val_loader, device))["macro_f1"] if val else 0.0
        print(f"[b2] epoch {epoch} loss={running / max(1, len(train_loader)):.4f} val macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, bad = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[b2] early stop at epoch {epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    probs = predict(model, eval_loader, device)
    evidence = StructuralFeatureExtractor(groups=["marker"]).evidence_sentence
    write_jsonl(prediction_rows(evals, probs, evidence), args.output)
    metrics = quick_metrics(labels_of(evals), probs)
    metrics["best_val_macro_f1"] = best_f1
    run_dir = save_run(args, cfg, experiment, cfg.get("name", "b2"), metrics, started)
    print(f"[b2] {args.eval_split} quick macro_f1={metrics['macro_f1']:.4f} -> {args.output}; log {run_dir}")


if __name__ == "__main__":
    main()
