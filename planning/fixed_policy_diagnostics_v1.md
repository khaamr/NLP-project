# Supplementary policy diagnostics

We reuse saved candidates and operating points to compare answer correctness with the need to abstain. No new generations or holdout fitting are allowed. Keep invalid candidates ineligible and compare AURC on the same eligible pool.

The output-only feature variant replaces context features with confidence logit, `log1p` non-EOS token count and minimum token log probability; missing logs use `log(1e-7)`. Fit only on the designated SQuAD development roles. Compare calibration against a constant and all registered risk budgets, preserving undefined zero-coverage risk.

Use 5,000 paired whole-passage or BBH sentence-template resamples, seed 42, and disclose undefined replicates. The intervals condition on the saved candidates and fitted rules; do not refit within draws. These exploratory checks do not turn development budgets into reliability guarantees. [Results](../reports/confidence_adaptive_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/fixed_policy_diagnostics_v1.md)
