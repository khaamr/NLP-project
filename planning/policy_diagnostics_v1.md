# Development policy diagnosis

November 26, 2026. This stage explains the earlier zero-coverage finding using saved SQuAD **policy-selection** predictions. It creates no new model outputs and does not score or tune on the reserved evaluation sets.

## Procedure and rationale

The script verifies the original training file by SHA-256, replays the context-group partitions, and checks that each saved training, tuning, calibration and policy ID belongs to its intended role. It aligns the 32 policy predictions with their source questions and reconstructs candidate correctness. The earlier raw predictions and reported results remain unchanged.

For each distinct raw confidence score, accept responses at or above that score only if they are valid definitive answers. Ties stay together. Invalid or explicitly abstaining responses do not count as answered, even when their confidence is high. Calculate coverage over all 32 questions and risk over accepted answers. If nothing is accepted, risk is undefined.

For each risk budget, find the greatest attainable coverage with at least five answers. The grid is 0%, 10%, 20%, 30%, 50% and 100%. It keeps the original 10% reference and includes progressively looser diagnostic values. Five is retained from the original rule rather than optimized after inspecting these results. Neither the grid nor its empirical error rates provide a population-risk guarantee. No new deployment threshold is selected.

Only saved raw generation confidence is used. The adaptive estimator's development scores were not saved and are not reconstructed here. A positive temperature preserves mathematical score ordering; clipping and numerical saturation can introduce ties in implementations. A regression fixture checks ordering for ordinary interior probabilities. This diagnostic does not claim to reproduce every calibrated floating-point threshold.

The original threshold helper counts all score-selected candidates before validity filtering. The new diagnostic counts actual eligible answers at every point. It is a separate analysis, not a retroactive repair of published results or a change to the existing inference rule. Both original raw-confidence 10% selections also have no finite threshold on these records.

## Executed findings

| model | eligible answers | lowest risk with at least five answers | coverage at a 30% budget | coverage at a 50% budget |
|---|---:|---:|---:|---:|
| base | 31/32 | 37.5% | infeasible | 50.0% |
| LoRA | 31/32 | 30.0% | 31.25% | 50.0% |

The 10% budget is unattainable for both models on this policy sample. Each has one invalid response, so even an unrestricted empirical risk budget returns at most 31/32 questions. These counts explain a development constraint; they are not new evaluation performance or evidence that 30% or 50% is acceptable for an application. The previous adaptive policy is outside this stage's scope.

## Use cases

- A document assistant requiring at most 10% error and at least five useful answers should be reported as failing this empirical requirement. It should not be presented as reliable simply because the selected policy refuses everything.
- A support dashboard should exclude malformed or truncated responses from its useful-answer count. High confidence does not make an invalid response eligible.
- A research comparison should disclose the coverage cost of a risk limit before choosing future operating points. Relaxing the limit is a separate decision requiring review and untouched evaluation.

## Reproduce and proof-check

```sh
python scripts/audit_policy.py --data-dir /path/to/data --output /tmp/new-policy-diagnostics.json
python -m unittest discover -s tests -v
python scripts/verify_project.py --data-dir /path/to/data
```

The command rejects existing output paths. The JSON records source/run/code hashes, policy IDs, raw score vectors, reconstructed labels, every threshold point and every budget result. The notebook reads this evidence, verifies its reconstruction and displays two Plotly white-theme figures. Ten new regression tests cover the numerical and provenance contracts. The primary assignment, literature-review PDF, original predictions and frozen holdouts are preserved.

## Collaboration

The user requested co-authorship credit for `v-ostrovskaya` on this stage. The commit uses the same account-linked no-reply address already present in repository history. This credit does not assert that an independent review has occurred. PR #7 remains the review location; no human approval has been recorded. Review tasks: check valid-answer denominators, the five-answer constraint, the full-tie frontier, and the distinction between retrospective diagnostics and prospective evaluation. Vlad's earlier review request remains pending.
