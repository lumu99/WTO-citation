# Streamlit demo

The demo connects a live text-classification page with searchable project records, source evidence, archived model comparisons, and error analysis.

## Start the application

From the repository root in Windows PowerShell, create the Python 3.12 environment and install the demo dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Build the local B1 model artifact and start Streamlit:

```powershell
.\.venv\Scripts\python.exe scripts/build_demo_model.py
.\.venv\Scripts\python.exe -m streamlit run src/demo/app.py
```

The model is fitted from the included frozen training data. The application uses local files and does not require an API key or a model download at startup.

## Pages

- **Research overview and dashboard** summarize the corpus and label distribution.
- **Query and search** locate report citations using a short question, case identifier, or text description.
- **Evidence** shows the cited report reference, the matching paragraph or footnote, and its PDF location.
- **Judge** runs the B1 classifier on user-entered English text and displays the predicted label, relative class scores, and human-review form.
- **Compare** shows stored validation predictions from four models alongside the Gold label. It is a replay of archived predictions, not live inference by all four models.
- **Failure library and evaluation** show grouped errors, example records, metrics, and validation analyses.

## Inputs and outputs

The Judge page accepts an English passage up to 12,000 characters. It returns one of five labels: ADOPT, DISTINGUISH, DEPART, RECITE, or NEUTRAL. Score bars indicate relative model scores and are not calibrated probabilities. Review the original report before relying on a prediction.

The optional review form appends local review records to `results/logs/demo_human_reviews.jsonl`. These entries do not modify the Gold annotations.

## Local data files

The app reads project data by relative path from `data/` and archived predictions, evaluation tables, and error records from `results/`. Preserve the repository's directory structure when running the demo. The app does not upload report text or review entries to an external service.
