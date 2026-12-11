# Project 5 submission guide

| Deliverable | Location |
|---|---|
| Earlier technical report | [PDF](reports/technical_report.pdf), [LaTeX](reports/technical_report.tex) |
| Updated extended report | [LaTeX](reports/technical_report_extended.tex); original figures and bibliography required, compiled PDF not included |
| Main experiments | [Assignment](notebooks/abstention_assignment.ipynb), [policy diagnostics](notebooks/policy_diagnostics.ipynb), [SFT analysis](notebooks/sft_robustness.ipynb) |
| Preference study | [Report](reports/preference_extension_results.md), [reproduction](reports/preference_extension_reproduction.md), [joint policy](reports/joint_policy_results.md) |
| Results and contributions | [Index](reports/README.md) |
| Reproduction | [Guide](REPRODUCING.md), [verification](PROOF_CHECK.md) |
| Trained adapters and policies | [Hugging Face](https://huggingface.co/llm-abstention-research/abstention-study), [loading instructions](REPRODUCING.md#trained-adapters-and-policies) |
| Supplementary LTT | [Summary](reports/full_ltt_results.md), [frozen CUDA source](reproducibility/full-ltt-v1-cuda-source.zip), [verification](REPRODUCING.md#quacltt) |

## Notebooks

The assignment, policy diagnostics and SFT analysis notebooks have sequential saved execution counts and outputs. The preference training notebook is a launch template without saved outputs. The [historical preference Colab](results/runs/preference-extension-v1/colab_execution.ipynb) and [historical SFT Colab](results/runs/sft-robustness-v1/colab_execution.ipynb) preserve original execution records, including resumed sessions. These records are not claimed to be top-to-bottom executions from the current checkout. See [execution notes](REPRODUCING.md#notebook-execution-records).
