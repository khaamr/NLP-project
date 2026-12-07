# Reproducing the preference extension

The [registered experiment](../planning/preference_extension_v1.md) compares base, SFT, continued SFT and DPO for Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct. The [preference results](preference_extension_results.md) and [joint-policy results](joint_policy_results.md) are complete saved-record studies. The [status note](preference_extension_status.md) distinguishes the original execution from the local replay. No new claims about risk guarantees or human clarification ratings are included.

## Read and reproduce

Use the existing project environment and [setup instructions](../REPRODUCING.md). Install Matplotlib separately for the figures. From the repository root:

```sh
python scripts/verify_preference_addon.py
python -m unittest tests.test_preference_extension
python scripts/replay_joint_policy.py ../joint-replay
python scripts/plot_preference_extension.py --output ../preference-figures
```

The [extension manifest](../planning/preference_extension_release.json) records the new files separately from the existing project manifest. The original manifest and shared documentation are unchanged. The six original CRLF summary CSVs have scoped Git attributes to preserve their bytes.

## Replay the preference study

The saved predictions, training and mining records, adapter configurations and hashes are included. The 18 binary LoRA weights, their generated placeholder cards and the separate draft defense deck remain in the local archive (`NLP_full_LTT.zip`, also named `NLP-project-full-ltt-v1.zip`). They are not distributed in this Git update. The original archive is needed for the full adapter-hash replay. The helper validates the weights, reconstructs the run in a temporary directory, runs the unchanged audit and writes new results outside the repository:

```sh
python scripts/verify_preference_addon.py --archive /path/to/NLP_full_LTT.zip --output ../preference-replay
```

This replay checks stored labels, confidence calculations, registered adapter hashes, chunk identities, metrics and context/template bootstrap contrasts. It does not independently reconstruct source gold spans, reference-model log probabilities, article-level bootstrap groups or GPU inference. Original article-level results are retained.

For source-level verification, use a separate working copy with the full run export and the exact source files in [data provenance](../planning/data_provenance.json). The registered runner exposes `prepare`, `preflight`, `train`, `evaluate`, `summarize` and `verify`. The historical [Colab notebook](../notebooks/preference_extension.ipynb) is retained unchanged, expects its original source archive and uses a GPU. Start any new experiment in a fresh run directory; do not overwrite registered results. See the [frozen protocol](../planning/preference_extension_v1.md) for all settings.

## Sources and scope

The pinned [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) checkpoints, [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) and [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) are credited here and in the registered provenance. The source licenses and redistribution conditions for saved records, including any source-derived text, should be reviewed before a public merge. No new repository-wide license is assigned by this update.
