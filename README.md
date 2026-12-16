# WTO precedent citation function classification

This project builds a reproducible NLP workflow for classifying how WTO trade-remedy reports use cited prior reports. It includes a Streamlit demo, a five-class text classifier, evidence lookup, archived model comparisons, evaluation outputs, and error analysis.

The system is a research prototype. Predictions are decision-support signals and require human review. They are not legal advice.

## Quick start

The demo is supported on Windows with Python 3.12. From the repository root, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/build_demo_model.py
.\.venv\Scripts\python.exe -m streamlit run src/demo/app.py
```

Open the local address printed by Streamlit. The build step fits the demo B1 model on the frozen training split and writes the model artifact under `src/demo/artifacts/`. The application does not download models or call an external language-model service at startup.

For a concise page guide and input/output description, see [`src/demo/README.md`](src/demo/README.md).

## What the demo does

- **Judge**: classify a user-provided English passage into ADOPT, DISTINGUISH, DEPART, RECITE, or NEUTRAL. The displayed class scores are relative model scores, not calibrated probabilities.
- **Search and evidence**: find citation records and inspect citation text, surrounding paragraph or footnote, and source PDF location.
- **Compare**: review archived predictions from four models on the validation samples. This page replays stored predictions and does not run four models live.
- **Failure library and evaluation**: inspect grouped error examples, summary metrics, confusion matrices, and the footnote-aware input analysis.

## Project structure

```text
src/                 Parsing, citation extraction, models, evaluation, and demo
scripts/             Rebuild the demo model and derived figures
data/raw/            Public WTO report PDFs used by the project
data/parsed/         Parsed report text and page maps
data/anchors/        Citation-anchor tables
data/annotations/    Gold labels and annotation metadata
data/splits/         Frozen document-level train/validation/test split
exp/configs/         Model configurations
results/predictions/ Archived validation predictions used by the demo
results/tables/      Evaluation tables used by the demo and experiments
results/error_cases/ Error examples and failure-mode summaries
results/reports/   Concise experimental result report
results/logs/      Formal and smoke run records, configs, and run metadata
```

## Data and reproducibility

The source corpus consists of publicly available WTO dispute reports. `data/manifest.csv` now contains the official WTO PDF URL, local file name, inclusion status, and SHA-256 checksum for each report record. The acquisition and integrity-check procedure is described in [`docs/data_sources.md`](docs/data_sources.md). The demo uses the packaged report, parsed-text, anchor, annotation, split, prediction, and evaluation files. Keep their relative paths unchanged.

The annotated task has five labels: ADOPT (adopt prior reasoning), DISTINGUISH (limit it based on differences), DEPART (reject or depart from it), RECITE (substantively describe it without a clear treatment position), and NEUTRAL (refer to it without substantive use). Annotation guidance is in [`docs/annotation_rules_gold_v1.md`](docs/annotation_rules_gold_v1.md).

The demo classifier is B1, TF-IDF word 1–2 grams with LinearSVC. Its rebuild uses the frozen training split. Archived model comparisons and evaluation pages read the included validation predictions and tables. Experiment configurations are in `exp/configs/`. Pretrained checkpoint identifiers, license links, fine-tuning settings, and the B4 prompt and output checks are documented in [`docs/model_catalog.md`](docs/model_catalog.md).

The model-comparison report is in [`results/reports/model_comparison_validation.md`](results/reports/model_comparison_validation.md). Its full per-run metrics, model configurations, run metadata, and available console records are retained under `results/tables/` and `results/logs/formal_runs/`. The reported main comparison uses the validation set, which was also used for early stopping. It is not a held-out test result.

Exploratory test predictions and summaries are kept separately from primary validation results and must be interpreted as exploratory outputs. Formal and smoke-run records are retained in separate folders. Internal planning notes are excluded.

## Requirements

- Python 3.12 for the documented Windows demo environment
- Full project environment: `requirements.txt` (Windows x64, Python 3.12, exact package versions)

## Privacy and contents

This repository excludes presentation files, project-book/report drafts, personal work plans, meeting recordings with identifiable overlays, local environments, editor settings, and temporary editing files. Do not add names, student numbers, school identifiers, private paths, or unredacted screen recordings to commits.
