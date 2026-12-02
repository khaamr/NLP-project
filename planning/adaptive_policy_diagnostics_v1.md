# Adaptive development policy diagnosis

December 2, 2026. This contribution fills the adaptive-ranking gap in the [raw-confidence diagnosis](policy_diagnostics_v1.md). It uses saved development predictions and the checksum-verified SQuAD training source. It generates no answers and accesses no evaluation predictions.

## Reconstruction

`scripts/audit_adaptive_policy.py` first reproduces the complete historical raw-confidence diagnostic and requires exact equality with its saved JSON. It then verifies unique, ordered tuning, calibration and policy IDs against their original context-separated partitions. Context groups cannot cross these roles.

For each model family, the historical adaptive estimator is reconstructed with the existing implementation: standardize confidence logit, log context word count and answer-in-context features, then fit logistic regression on the 32 saved **tuning** questions. Calibration questions select temperature from the original grid. Policy questions supply the diagnostic frontier. Both the reconstructed temperature and the original 10% threshold must match the historical calibration record. No settings are searched or changed.

The recorded temperatures match: 1.0 for base and 0.5 for LoRA. Both historical adaptive thresholds remain absent, meaning abstain on every question. The report saves estimator coefficients, scaler parameters, policy features, scores, correctness, eligibility, role IDs, software versions and source/code hashes for replay. It does not assert that floating-point results are identical across arbitrary dependency versions.

Each distinct calibrated score defines a threshold. Complete score ties remain together; only valid, definitive answers count as accepted. Coverage uses all 32 policy questions. Selective risk uses accepted answers and is undefined when none are accepted. The minimum accepted count remains five. The diagnostic budgets remain 0%, 10%, 20%, 30%, 50% and 100%.

## Executed findings

| model | ranking | lowest risk with at least five answers | coverage at 30% budget | coverage at 50% budget |
|---|---|---:|---:|---:|
| base | raw confidence | 37.5% | infeasible | 50.0% |
| base | adaptive | 28.6% (2 errors / 7 answers) | 31.25% (10/32) | 43.75% (14/32) |
| LoRA | raw confidence | 30.0% | 31.25% (10/32) | 50.0% |
| LoRA | adaptive | 28.6% (2 errors / 7 answers) | 21.875% (7/32) | 43.75% (14/32) |

Neither adaptive ranking can meet the 10% criterion with five answers. Each model has only 31 eligible responses, so maximum coverage remains 31/32 even at a 100% budget. A lower minimum observed risk does not imply uniformly higher useful coverage: LoRA's raw ranking accepts more questions than its adaptive ranking at the 30% budget, and both raw rankings accept more at 50%.

These are retrospective development comparisons. The budgets are diagnostic and no new operating point is selected. Thirty-two questions per role, one generation model size and one training seed cannot establish a method ranking, generalization, or a population-risk guarantee. This study does not assess calibration quality on fresh data, semantic correctness beyond the existing exact-match rule, or variability from new model training. The reserved SQuAD, disambiguation and AmbigQA evaluation sets remain untested.

## Reproduce and inspect

Use the Python 3.12 environment and pinned dependencies in the repository:

```sh
python scripts/audit_adaptive_policy.py --data-dir /path/to/data --output /tmp/new-adaptive-diagnostic.json
python -m unittest discover -s tests -v
python scripts/verify_project.py --data-dir /path/to/data
```

Existing output paths are rejected before reconstruction; a second exclusive-create check protects the write. Compare a reproduced report with `results/adaptive_policy_diagnostics_v1.json`; the software section records the environment and may differ on other supported installations.

The [notebook](../notebooks/adaptive_policy_diagnostics.ipynb) replays frontiers and sweeps, displays the paired table, and plots attainable risk versus coverage. It reads recorded evidence and needs no model weights or dataset download.

Twelve new tests cover independent estimator arithmetic, saved frontier/sweep replay, paired historical comparators, provenance, ordered unique IDs, role restrictions, context leakage, single-class tuning failure, calibration mismatch, policy-label isolation from fitting, output preservation and source corruption. The full suite passes 79 tests. All three code cells in the new notebook execute in a fresh Jupyter kernel. The full verifier checks original data hashes, answer spans, context splits, notebook schemas, syntax, comment style and artifact hashes.

## Contribution and review

The commit credits `v-ostrovskaya` using the account-linked address already in repository history. Co-authorship does not assert independent approval. This focused contribution is prepared on a branch for pull-request review; no reviewer approval or fresh-evaluation authorization is claimed.
