# Full LTT saved outputs

Imported from `NLP-full-ltt-completed.zip` without changing the saved file contents.
The source archive SHA-256 is `20944ecaa40066a027ada413812247ed0ab64da5cb7550a6d6388c6bd3dba80b`.

| Location | Contents |
|---|---|
| [MPS run](mps/) | Completed Qwen2.5-0.5B-Instruct run: 6,401 records, registration, environment, frozen policy, calibration decisions, result tables and SVG plots. The original directory was `NLP-full-ltt-results-v1-mps/`. |
| [CUDA archive](archived-cuda/NLP-full-ltt-results-v1-partial-1.5b.zip) | Original nested archive, retained unchanged. It contains 6,401 records for 1.5B with analysis outputs and 2,018 records for the unfinished 0.5B run. |

The MPS [registration](mps/registration.json) records the model revisions, split selection, source hashes and analysis package versions. The [environment](mps/0.5b/environment.json) records the execution settings. Start with the [policy results](mps/0.5b/policy_results.csv), [ranking](mps/0.5b/ranking.csv) and [calibration decisions](mps/0.5b/calibration_decision.json) when inspecting the saved analysis.

Before import, both ZIP files passed CRC checks and their JSON files parsed successfully. All 6,401 MPS record hashes and all 6,401 CUDA 1.5B record hashes matched their respective `record_manifest.json` files. The two environments remain separate; these checks establish file integrity and do not rerun inference or validate the statistical conclusions.

This package contains saved outputs. The registered CUDA runner and its historical source dependencies are available in the [frozen source snapshot](../../../reproducibility/full-ltt-v1-cuda-source.zip). The exact MPS runner is not supplied. See the [reproduction guide](../../../REPRODUCING.md#quacltt) for the saved-record verifier and source-level replay instructions. This package is not a standalone inference reproduction package.
