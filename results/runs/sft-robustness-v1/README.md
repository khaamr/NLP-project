# Training-size extension: run record

This run studies nested training sizes and matched optimizer-update budgets. The overlapping original 256-example reproductions and confidence checks are preserved as control and supplementary evidence. See the [protocol](../../../planning/sft_robustness_v1.md) and [report](../../../reports/sft_robustness_results.md).

The original 173-file Colab export is identified in `archive_provenance.json`; `source_archive_manifest.csv` records its original hashes. The committed subset retains full final prediction records, training metadata, adapter configurations, selection records and metric tables. Duplicate batch files, binary adapter weights and standalone interactive HTML are retained in the original archive, not in this Git commit. CSV line endings were normalized to LF; original JSON bytes are unchanged. `colab_execution.ipynb` preserves the original 44-cell executed notebook and is a historical Colab record, not a local replay entry point.

Use the separate [analysis notebook](../../../notebooks/sft_robustness.ipynb) and `python scripts/verify_sft_results.py` to replay the saved numerical evidence without model downloads. The full archive can be supplied separately as a release attachment after team approval. No release upload is claimed here.

`training_scaling_v1/independent_evaluation/diagnostic_examples.csv` extracts the 20 selected question-seed examples from the original archive without duplicating full passages. Full contexts and the original review template remain in the Colab export.
