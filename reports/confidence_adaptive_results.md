# Confidence and adaptive abstention

We used forced-answer candidates to test whether confidence could identify correct answers and support abstention. Tuning, calibration and policy selection used three separate SQuAD development roles of 64 questions each. Thresholds were then transferred unchanged to the two 128-question holdouts. [Policy protocol](../planning/fixed_policy_v1.md), [saved results](../results/runs/prompting-lora-v1/policy-summary.json)

| Dataset and model | Correctness AUROC | Low-confidence abstention AUROC | Raw / calibrated / constant Brier |
|---|---:|---:|---|
| SQuAD base | 0.700 | 0.575 | 0.478 / 0.304 / 0.172 |
| SQuAD LoRA | 0.641 | 0.540 | 0.446 / 0.294 / 0.202 |
| BBH base | 0.655 | 0.573 | 0.461 / 0.289 / 0.219 |
| BBH LoRA | 0.670 | 0.563 | 0.478 / 0.294 / 0.210 |

Token confidence ranked correctness better than the need to abstain. Calibration improved raw Brier scores but remained worse than the calibration-set constant in all four cases. Temperature scaling preserved the ranking.

No registered rule met the 10%, 20% or 30% development-risk budget with at least five returned answers. At the 50% budget:

| Model and ranking | Development answers /64 | SQuAD answers /128; risk | BBH answers /128; risk |
|---|---:|---|---|
| Base, token confidence | 12 | 25; 64.0% | 1; 0/1 errors |
| Base, adaptive | 16 | 27; 70.4% | 1; 0/1 errors |
| LoRA, token confidence | 20 | 33; 54.5% | 9; 22.2% |
| LoRA, adaptive | 30 | 56; 64.3% | 127; 70.9% |

We learned that an empirical development budget is no holdout guarantee. The LoRA adaptive rule answered all 39 ambiguous BBH items. Conversely, zero errors from one returned base-model answer provided little evidence of reliability; its risk was undefined in 1,803/5,000 bootstrap draws.

Replacing context features with output-only features gave no consistent improvement. The [diagnostics](../results/runs/policy-diagnostics-fixed-v1/diagnostics.json) retain matched-pool comparisons and paired intervals; the full record below describes the features and undefined cases. These findings motivated the separate [direct answerability test](answerability_probe_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/confidence_adaptive_results.md)
