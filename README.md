<a id="top"></a>

<p align="center">
  <img src="results/figures/logo/logo.png" alt="WTO Citation Research Workbench" width="112">
</p>

<h1 align="center">⚖️ WTO precedent citation function classification</h1>

<p align="center">
  A reproducible NLP workflow and Streamlit workbench for analyzing how WTO trade-remedy reports use cited prior reports.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/NLP-Text%20Classification-4C8EDA?style=flat-square" alt="NLP text classification">
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-7A5AF8?style=flat-square" alt="Research prototype">
</p>

> [!IMPORTANT]
> The system is a research prototype. Predictions are decision-support signals and require human review. They are not legal advice.

---

<a id="contents"></a>

## 📑 Contents

- [Project overview](#project-overview)
- [Quick start](#quick-start)
- [Demo capabilities](#demo-capabilities)
- [Project structure](#project-structure)
- [Data and reproducibility](#data-and-reproducibility)
- [Models and experiments](#models-and-experiments)
- [Experiment records](#experiment-records)
- [Requirements and privacy](#requirements-and-privacy)

---

<a id="project-overview"></a>

## 📌 Project overview

This project builds a reproducible NLP workflow for classifying how WTO trade-remedy reports use cited prior reports. It includes a Streamlit demo, a five-class text classifier, evidence lookup, archived model comparisons, evaluation outputs, and error analysis.

The workflow connects citation classification with evidence lookup and experimental error analysis. The demo supports live classification of a user-provided passage, while its comparison and evaluation pages display archived experiment results.

[⬆ Back to contents](#contents)

---

<a id="quick-start"></a>

## 🚀 Quick start

The demo is supported on Windows with Python 3.12. From the repository root, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/build_demo_model.py
.\.venv\Scripts\python.exe -m streamlit run src/demo/app.py
```

Open the local address printed by Streamlit. The build step fits the demo B1 model on the frozen training split and writes the model artifact under `src/demo/artifacts/`. The application does not download models or call an external language-model service at startup.

For a concise page guide and input/output description, see [`src/demo/README.md`](src/demo/README.md).

[⬆ Back to contents](#contents)

---

<a id="demo-capabilities"></a>

## 🧭 Demo capabilities

| Page | What it shows |
|---|---|
| **Judge** | Classify a user-provided English passage into ADOPT, DISTINGUISH, DEPART, RECITE, or NEUTRAL. The displayed class scores are relative model scores, not calibrated probabilities. |
| **Search and evidence** | Find citation records and inspect citation text, surrounding paragraph or footnote, and source PDF location. |
| **Compare** | Review archived predictions from four models on the validation samples. This page replays stored predictions and does not run four models live. |
| **Failure library and evaluation** | Inspect grouped error examples, summary metrics, confusion matrices, and the footnote-aware input analysis. |

[⬆ Back to contents](#contents)

---

<a id="project-structure"></a>

## 📁 Project structure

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
results/reports/     Concise experimental result report
results/logs/        Formal and smoke run records, configs, and run metadata
```

[⬆ Back to contents](#contents)

---

<a id="data-and-reproducibility"></a>

## 📊 Data and reproducibility

The source corpus consists of publicly available WTO dispute reports. `data/manifest.csv` contains the official WTO PDF URL, local file name, inclusion status, and SHA-256 checksum for each report record. The acquisition and integrity-check procedure is described in [`docs/data_sources.md`](docs/data_sources.md). The demo uses the packaged report, parsed-text, anchor, annotation, split, prediction, and evaluation files. Keep their relative paths unchanged.

The annotated task has five labels:

| Label | Meaning |
|---|---|
| **ADOPT** | Adopt prior reasoning |
| **DISTINGUISH** | Limit it based on differences |
| **DEPART** | Reject or depart from it |
| **RECITE** | Substantively describe it without a clear treatment position |
| **NEUTRAL** | Refer to it without substantive use |

Annotation guidance is in [`docs/annotation_rules_gold_v1.md`](docs/annotation_rules_gold_v1.md).

[⬆ Back to contents](#contents)

---

<a id="models-and-experiments"></a>

## 🤖 Models and experiments

The demo classifier is B1, TF-IDF word 1–2 grams with LinearSVC. Its rebuild uses the frozen training split. Archived model comparisons and evaluation pages read the included validation predictions and tables. Experiment configurations are in `exp/configs/`.

Pretrained checkpoint identifiers, license links, fine-tuning settings, and the B4 prompt and output checks are documented in [`docs/model_catalog.md`](docs/model_catalog.md).

[⬆ Back to contents](#contents)

---

<a id="experiment-records"></a>

## 📈 Experiment records

The model-comparison report is in [`results/reports/model_comparison_validation.md`](results/reports/model_comparison_validation.md). Its full per-run metrics, model configurations, run metadata, and available console records are retained under `results/tables/` and `results/logs/formal_runs/`. The reported main comparison uses the validation set, which was also used for early stopping. It is not a held-out test result.

Exploratory test predictions and summaries are kept separately from primary validation results and must be interpreted as exploratory outputs. Formal and smoke-run records are retained in separate folders. Internal planning notes are excluded.

[⬆ Back to contents](#contents)

---

<a id="requirements-and-privacy"></a>

## 🛠️ Requirements and privacy

- Python 3.12 for the documented Windows demo environment
- Full project environment: `requirements.txt` (Windows x64, Python 3.12, exact package versions)

This repository excludes presentation files, project-book/report drafts, personal work plans, meeting recordings with identifiable overlays, local environments, editor settings, and temporary editing files. Do not add names, student numbers, school identifiers, private paths, or unredacted screen recordings to commits.

[⬆ Back to contents](#contents)

---

<p align="center"><a href="#top">⬆ Back to top</a></p>
