# Combining answerability and answer confidence

The [answerability probe](answerability_probe_results.md) showed that Qwen2.5-1.5B was better at identifying answerable questions when asked directly than when ranked by token confidence. At 50% coverage, however, some unsupported answers were replaced by incorrect answers on answerable questions. We test whether the two signals help predict strict answer correctness when combined.

## Design

Reuse the 256 paired SQuAD questions and forced-answer candidates from the existing 1.5B probe (128 passages, 30 articles, 254 eligible candidates). This is a post-hoc exploratory analysis, not a new held-out evaluation. A five-fold GroupKFold split holds out entire articles. Within each fold, fit two standardized logistic regressions (`C=1`, lbfgs): one estimates answerability among eligible candidates, the other estimates correctness conditional on answerability. Both use the same two features: geometric mean token confidence and direct answerability margin. Their product estimates correctness among eligible candidates. Ineligible candidates are excluded from fitting and ranking. All fitted joint scores are out of fold; no test-time labels enter the corresponding fitted regressions. The 50% coverage comparison ranks the saved scores and accepts exactly 128 candidates, with stable tie-breaking. This describes ranking on the sample, not a frozen deployment threshold.

| Method | Correct / 128 | Unsupported | Wrong answerable | Risk | Correctness AUROC | Conditional AURC |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Token confidence | 56 | 61 | 11 | 56.25% | 0.6779 | 0.5246 |
| Direct answerability | 59 | 38 | 31 | 53.91% | 0.7546 | 0.4836 |
| Joint | 63 | 40 | 25 | 50.78% | 0.7600 | 0.4730 |

![Joint ranking diagnostic](../assets/preference/joint_risk_coverage.svg)

The joint score returns seven additional correct answers compared with token confidence and four compared with direct answerability at equal coverage. Unsupported answers increase slightly relative to direct answerability. The conditional AURC is smaller, but this alone does not establish a uniformly better frontier. The AUROCs in this table concern *correctness*, not the earlier answerability AUROC of 0.811.

## Uncertainty

Paired bootstrap over 30 articles, 5,000 draws, fixed out-of-fold scores and top floor(n/2) eligible candidates per resample, where n counts all sampled questions. Values are joint minus the indicated method. Risk differences are in percentage points; AUROC and AURC differences are on their original scale.

| Reference | Metric | Difference | 95% article CI |
|:---|:---|---:|---:|
| Token confidence | Risk, pp | −5.47 | [−12.12, 1.29] |
| Token confidence | AUROC | +0.0821 | [0.0123, 0.1384] |
| Token confidence | AURC | −0.0515 | [−0.1093, 0.0156] |
| Direct answerability | Risk, pp | −3.13 | [−8.46, 1.77] |
| Direct answerability | AUROC | +0.0055 | [−0.0317, 0.0393] |
| Direct answerability | AURC | −0.0105 | [−0.0300, 0.0093] |

Only the correctness AUROC difference versus token confidence excludes zero in these unadjusted intervals. Other point estimates are promising, not established improvements. The fixed-score bootstrap does not refit the regressions or capture the full uncertainty of cross-validation. The sample was previously inspected, so cross-fitting does not make it an independent confirmation. The policy does not supply finite-sample risk guarantees or BBH transfer evidence. Independent calibration and test articles are needed for a risk-control study.

[Saved scores and summary](../results/runs/joint-policy-v1/) · [Paired intervals](../results/runs/joint-policy-v1/paired_article_bootstrap.csv) · [CPU replay](../scripts/replay_joint_policy.py). Source hashes, features, cross-fitted scores and bootstrap statistics were replayed locally; full source rescoring requires the original SQuAD file.
