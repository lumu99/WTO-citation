# Model and checkpoint record

This page documents the pretrained checkpoints used in the experiments, the generative few-shot diagnostic, their source pages, license metadata, and the settings recorded in the project. License labels below reflect the linked model cards as checked on 2026-12-15. Always consult the upstream terms before redistributing model weights or derivatives. The project does not bundle pretrained model weights.

## Checkpoints

| Experiment | Checkpoint identifier in config | Use | Upstream source and license |
|---|---|---|---|
| B2/B3 BERT | `bert-base-uncased` (currently resolves to `google-bert/bert-base-uncased`) | Fine-tuned text encoder and fusion backbone | [Hugging Face model card](https://huggingface.co/google-bert/bert-base-uncased), Apache-2.0 |
| B2/B3 RoBERTa | `roberta-base` (currently resolves to `FacebookAI/roberta-base`) | Fine-tuned text encoder and fusion backbone | [Hugging Face model card](https://huggingface.co/FacebookAI/roberta-base), MIT |
| B2/B3 Legal-BERT | `nlpaueb/legal-bert-base-uncased` | Fine-tuned legal-domain text encoder and fusion backbone | [Hugging Face model card](https://huggingface.co/nlpaueb/legal-bert-base-uncased), CC-BY-SA-4.0 |
| B4 few-shot | `Qwen/Qwen2.5-0.5B-Instruct` | Single-run generative classification diagnostic | [Hugging Face model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0 |

The saved experiment configs identify the model repositories but do not pin the Hub commit or weight-file checksum used at training time. The table therefore records the checkpoint identifiers and current upstream license metadata, not a claim that a future download will reproduce the exact historical weight snapshot. The model identifiers and training settings used by each run are preserved under `results/logs/formal_runs/validation_matrix/configs/` and `results/logs/formal_runs/validation_matrix/runs/`.

## Fine-tuning settings for B2 and B3

The archived run configs use a maximum input length of 512 tokens, batch size 16, learning rate `2e-5`, up to 3 epochs, early-stopping patience 2, warmup ratio 0.1, weight decay 0.01, and inverse-square-root class weights. B2/B3 comparisons use seeds 1, 2, and 42 where listed in the archived run matrix. The archived validation set has 59 samples and was also used for early stopping, so those results are validation results rather than a held-out test estimate.

## B4 prompt and generation settings

B4 is a one-run diagnostic with `Qwen/Qwen2.5-0.5B-Instruct`, seed 42, two in-context examples per class, a 1,024-token input limit, and at most 8 generated tokens. Sampling is disabled with `do_sample=False`; no temperature, top-p, or top-k override is set. The prompt tells the model to classify how a WTO report uses a cited case and to return exactly one of `ADOPT`, `DISTINGUISH`, `DEPART`, `RECITE`, or `NEUTRAL`.

The examples are drawn only from the training split. Each example passage is whitespace-normalized and clipped to 400 characters. The evaluation passage is whitespace-normalized and clipped to 800 characters. The assembled prompt uses the format below.

```text
You classify how a WTO report uses a cited case. Reply with exactly one label:
ADOPT, DISTINGUISH, DEPART, RECITE, NEUTRAL.

{examples}
Passage: {text}
Label:
```

The generated label is parsed from the returned text and evaluated against the human-annotated validation labels. This is a closed-set classification diagnostic, not a generated legal explanation. The output is a label only and is not legal advice. The code does not perform a separate factuality review of a free-form explanation because it generates no explanation. Parse failures remain unclassified.

The class score vector written for B4 is a placeholder used by the shared prediction format: 0.84 for the parsed label and 0.04 for each other label. It is not a model probability. B4 is reported by hard-label macro-F1 only and excluded from PR-AUC comparison.

## Reproduction pointers

- Core model IDs and fine-tuning settings: `exp/configs/b2_bert.yaml`, `exp/configs/b2_roberta.yaml`, `exp/configs/b2_legalbert.yaml`.
- B4 checkpoint, shot count, and generation cap: `exp/configs/week3_val_candidates/b4_fewshot_seed42.yaml`.
- Full prompt, example selection, input clipping, deterministic generation, and label parsing: `src/models/b4_fewshot.py`.
- Formal per-run configs and metadata: `results/logs/formal_runs/validation_matrix/`.
