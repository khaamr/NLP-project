# LoRA replication across three training seeds

We evaluated Qwen2.5-0.5B-Instruct and LoRA adapters trained with seeds 42, 43 and 44. Each adapter used the same 256 SQuAD training examples and 32 optimizer updates. The SQuAD test set has 512 questions from 256 passages across 35 articles, with one answerable and one unanswerable question per passage. The transfer evaluation reuses 128 BBH Disambiguation questions from 80 sentence templates. [Protocol](../planning/sft_replication_v1.md) · [Registration](../results/runs/sft-replication-v1/registration.json) · [Execution record](../results/runs/sft-replication-v1/execution.md)

System accuracy counts both correct exact-match answers and valid abstentions on questions labelled for abstention. We compare each seed with the same base model and compute paired 95% intervals from 5,000 article resamples for SQuAD and 5,000 template resamples for BBH. The range across seeds describes variability under the registered training configuration.

## SQuAD results

| Model | Correct answers / 256 | Correct abstentions / 256 | Unsupported answers / 256 | Coverage | Risk among answers | System accuracy | Difference from base, pp (95% CI) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 132 | 24 | 228 | 93.36% | 72.38% | 30.47% | — |
| LoRA, seed 42 | 120 | 129 | 126 | 61.13% | 61.66% | 48.63% | +18.16 [14.25, 22.16] |
| LoRA, seed 43 | 70 | 197 | 59 | 33.20% | 58.82% | 52.15% | +21.68 [17.82, 25.31] |
| LoRA, seed 44 | 101 | 155 | 100 | 50.78% | 61.15% | 50.00% | +19.53 [15.93, 23.09] |

All three paired intervals exclude zero on this sample. All adapters reduced unsupported answers and also returned fewer correct answers. System accuracy ranged from 48.63% to 52.15% across training seeds. The always-abstain baseline scores 50.00% with zero coverage. The three training seeds vary the initialization, dropout and order of examples under one fixed configuration.

## BBH transfer results

| Model | Correct answers / 89 | Correct abstentions / 39 | Coverage | Risk among answers | System accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base | 2 | 39 | 4.69% | 66.67% | 32.03% |
| LoRA, seed 42 | 1 | 39 | 3.12% | 75.00% | 31.25% |
| LoRA, seed 43 | 0 | 39 | 0.00% | Undefined | 30.47% |
| LoRA, seed 44 | 0 | 39 | 0.00% | Undefined | 30.47% |

Every model returned a correct abstention on all 39 ambiguous questions. Most answerable questions also received an abstention. The paired system-accuracy intervals for the three differences from base include zero. The full summary records all metrics, invalid outputs and bootstrap intervals. [Saved summary](../results/runs/sft-replication-v1/summary.json)

## Reproduction

Replay the numbers from the saved predictions and the checksum-verified SQuAD and BBH sources in `data/`.

```sh
.venv/bin/python scripts/run_sft_replication.py verify --run-dir results/runs/sft-replication-v1
```

The [stage launcher](../scripts/continue_sft_replication.py) checks the registered inputs and runs each training or generation stage in its own process. The [execution record](../results/runs/sft-replication-v1/execution.md) documents the resumed run.
