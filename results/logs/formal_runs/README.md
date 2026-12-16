# Formal experiment records

This directory preserves the run evidence behind the reported experiments. It contains completed validation runs and a cross-domain diagnostic. Planning notes, smoke-test logs, and early test-set exploration records are excluded.

- `validation_matrix/` contains the 39 validation runs, their configs and run metadata, run summaries, and the available console/epoch records. All results are validation results. Some console and environment records were reconstructed from the run-day console or inspected afterward. See `RUN_RECORDS.md` for the provenance limits.
- `legalbert_full512_seed42/` contains the complete three-epoch Legal-BERT run record reused as one member of the validation matrix.
- `cross_domain_diagnostic/` contains structured metrics for the external ordinary-law diagnostic.

The run metadata uses relative filenames in place of machine-specific paths. Model weights are not included because the demo rebuilds its local model from the frozen training split.
