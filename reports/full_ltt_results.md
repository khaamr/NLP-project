# QuAC and Learn-then-Test: saved results

This supplementary experiment uses the registered article-disjoint QuAC design with gold history. It is a span-only adaptation, not the official end-to-end QuAC task. Success requires a valid grounded answer with token F1 at least 0.80. SQuAD transfer and the reused 98-question BBH sensitivity slice are secondary; no certificate transfers to them.

The saved registrations agree on all 6,401 selected questions. The primary calibration set contains 1,341 articles, and the primary test set 597. The completed runs use different devices and registered runner hashes.

| Model | Device | Record hashes matched | Candidates | Finite-population certificates | i.i.d. certificates |
|---|---|---:|---:|---:|---:|
| 0.5b | MPS | 6401 | 36 | 0 | 0 |
| 1.5b | CUDA | 6401 | 36 | 0 | 0 |

No candidate received a certificate under either registered calibration procedure. Zero coverage does not imply zero selective risk: risk is undefined when no answer is accepted. The result is negative evidence about these candidate rules and settings, not a universal impossibility result.

## Primary test ranking (saved tables)

| Model | Method | Eligible / total | Conditional AURC | Correctness AUROC |
|---|---|---:|---:|---:|
| 0.5b | token_confidence | 566/597 | 0.8902 | 0.8093 |
| 0.5b | direct_answerability | 566/597 | 0.9423 | 0.5473 |
| 0.5b | joint | 566/597 | 0.8888 | 0.8045 |
| 0.5b | joint_logistic | 566/597 | 0.8907 | 0.8044 |
| 1.5b | token_confidence | 578/597 | 0.8659 | 0.8104 |
| 1.5b | direct_answerability | 578/597 | 0.9199 | 0.5880 |
| 1.5b | joint | 578/597 | 0.8700 | 0.8113 |
| 1.5b | joint_logistic | 578/597 | 0.8698 | 0.8122 |

These are recorded descriptive rankings on each model's eligible support. Different eligibility and device environments limit direct checkpoint comparisons. Neither a low Brier score nor an improvement in ranking establishes a risk-control guarantee.

[Original saved runs](../results/runs/full-ltt-v1/README.md). The CUDA source snapshot is retained separately and matches the registered code hashes; the exact MPS runner is not included. These checks establish record integrity, not statistical replay or model inference. This extension is not part of the consolidated five-page report.
