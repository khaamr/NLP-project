# Paired uncertainty audit

We reconstructed the historical run from checksum-verified sources and paired predictions, then resampled whole groups 5,000 times with seed 42. SQuAD uses passages; BBH uses normalized sentence templates. Keep unequal group sizes and repeated draws intact, and reuse each draw across methods.

Report 95% percentile intervals for points and paired differences, together with undefined-replicate counts. Risk is undefined when a draw returns no answers; do not replace it with zero or silently remove its count. No model is rerun and no policy is refitted.

The [saved audit](../results/group_uncertainty_v1.json) records code hashes and the historical input. These intervals describe sampling uncertainty conditional on that run, not training variability or full-benchmark generalization.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/uncertainty_audit_v1.md)
