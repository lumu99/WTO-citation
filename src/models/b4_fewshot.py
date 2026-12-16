"""B4 upper bound: few-shot prompting of a causal language model.

The model must be a text-generation checkpoint (config.model.name). Each eval
record is shown up to shots_per_class training examples and must answer with
one of the five labels. class_probs puts 0.84 on the parsed label and 0.04 on
the others so C's PR-AUC can read them; these scores are not calibrated.

python code/models/b4_fewshot.py --config code/models/configs/b4_fewshot.yaml \
    --seed 42 --output results/predictions/b4_fewshot_seed42_val.jsonl

This does not run until a causal model is available. It does not invent labels.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    LABELS, build_arg_parser, check_test_access, labels_of, load_config, load_datasets,
    prediction_rows, quick_metrics, save_run, set_seed, write_jsonl,
)
from features.structural import StructuralFeatureExtractor

PROMPT = """You classify how a WTO report uses a cited case. Reply with exactly one label:
ADOPT, DISTINGUISH, DEPART, RECITE, NEUTRAL.

{examples}
Passage: {text}
Label:"""


def example_block(records: list[dict], per_class: int, seed: int) -> str:
    rng = random.Random(seed)
    chosen = []
    for label in LABELS:
        pool = [r for r in records if r["function_label"] == label]
        rng.shuffle(pool)
        chosen.extend(pool[:per_class])
    rng.shuffle(chosen)
    lines = []
    for r in chosen:
        snippet = " ".join(r.get("context_window", "").split())[:400]
        lines.append(f"Passage: {snippet}\nLabel: {r['function_label']}")
    return "\n\n".join(lines)


def parse_label(text: str) -> str:
    upper = text.upper()
    hits = [(upper.find(label), label) for label in LABELS if label in upper]
    hits = [(pos, label) for pos, label in hits if pos >= 0]
    return min(hits)[1] if hits else ""


def probs_for(label: str) -> np.ndarray:
    probs = np.full(len(LABELS), 0.04)
    if label in LABELS:
        probs[LABELS.index(label)] = 0.84
    else:
        probs[:] = 1.0 / len(LABELS)
    return probs


def main() -> None:
    args = build_arg_parser(__doc__).parse_args()
    experiment = check_test_access(args)
    started = time.time()
    cfg = load_config(args.config)
    set_seed(args.seed)
    model_name = cfg["model"]["name"]
    per_class = int(cfg.get("fewshot", {}).get("shots_per_class", 2))
    max_new = int(cfg.get("fewshot", {}).get("max_new_tokens", 8))
    data = load_datasets(cfg, args.split_file, args.dry_run)
    train, evals = data["train"], data[args.eval_split]
    if not train or not evals:
        raise SystemExit("few-shot needs both train and eval records with function_label")
    examples = example_block(train, per_class, args.seed)
    print(f"[b4] model={model_name} shots_per_class={per_class} eval={len(evals)}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    rows_probs = []
    for record in evals:
        text = " ".join(record.get("context_window", "").split())[:800]
        prompt = PROMPT.format(examples=examples, text=text)
        tokens = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=int(cfg["model"].get("max_len", 1024)))
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.no_grad():
            generated = model.generate(**tokens, max_new_tokens=max_new, do_sample=False)
        new_tokens = generated[0, tokens["input_ids"].shape[1]:]
        label = parse_label(tokenizer.decode(new_tokens, skip_special_tokens=True))
        rows_probs.append(probs_for(label))
    probs = np.vstack(rows_probs)
    evidence = StructuralFeatureExtractor(groups=["marker"]).evidence_sentence
    write_jsonl(prediction_rows(evals, probs, evidence), args.output)
    metrics = quick_metrics(labels_of(evals), probs)
    run_dir = save_run(args, cfg, experiment, cfg.get("name", "b4_fewshot"), metrics, started)
    print(f"[b4] {args.eval_split} quick macro_f1={metrics['macro_f1']:.4f} -> {args.output}; log {run_dir}")


if __name__ == "__main__":
    main()
