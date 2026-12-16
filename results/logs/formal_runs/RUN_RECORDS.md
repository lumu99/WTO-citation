# Run-record provenance

The validation matrix contains 39 model runs on the frozen 59-item validation split. The split was also used for early stopping, so these scores are validation results rather than a held-out final test. The individual configs, run metadata, prediction files, aggregate tables, and console records are retained for audit.

The per-run text logs were reconstructed from the run-day console output. B0, B1, and B4 do not report per-epoch logs. The environment inventory was recorded after the runs from the same environment, rather than captured during training. The B2 Legal-BERT seed-42 record is the original full 512-token, three-epoch run reused in the matrix, not an additional retraining. These provenance limits are stated to make the evidence transparent.

Local machine paths have been replaced with repository-relative paths.
