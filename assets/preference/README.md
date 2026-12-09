# Preference optimization and joint scoring

**SQuAD · Qwen2.5-0.5B and 1.5B · Saved experimental results**

These supplementary views explain the trade-off between answering correctly and abstaining appropriately. They complement the original figures and use no new model training or inference.

## Where is the reliability and utility trade-off?

![Separate scatter plots for 0.5B and 1.5B. SFT reduces unsupported answers; DPO increases answerable accuracy and unsupported answers compared with SFT.](preference_reliability_utility.svg)

The horizontal axis measures the fraction of unanswerable questions receiving an unsupported answer. The vertical axis measures strict exact-match accuracy on answerable questions. Higher and further left is preferable. Both supervised continuations originate from the corresponding SFT checkpoint.

DPO moves both models towards more correct answers and more unsupported answers relative to SFT. The plot displays arithmetic means over three seeds, except the single base run. The two axes measure different subsets of questions. These are point estimates, not evidence of a causal trajectory or statistical dominance.

[Preference optimization report](../../reports/preference_extension_results.md) · [Per-seed results](../../results/runs/model-size-comparison-v1/per_seed.csv)

## What kinds of errors remain at the same coverage?

![At 50% coverage, token confidence gives 56 correct, 11 wrong answerable and 61 unsupported answers; direct answerability gives 59, 31 and 38; joint gives 63, 25 and 40.](joint_error_composition.svg)

Each policy accepts exactly 128 candidates from the same 256 questions. Joint scoring gives seven more correct answers than token confidence, while direct answerability accepts the fewest unsupported answers. This shows why predicting answerability alone is insufficient to evaluate the quality of accepted answers.

The joint score has the lowest observed risk here, but both paired 95% article bootstrap intervals for the risk difference include zero. The scores are out of fold on a previously inspected sample, not an independent deployment test or risk guarantee.

[Joint scoring report](../../reports/joint_policy_results.md) · [Saved scores](../../results/runs/joint-policy-v1/cross_fitted_scores.csv) · [Paired uncertainty](../../results/runs/joint-policy-v1/paired_article_bootstrap.csv)

## Does DPO improve on supervised training?

![Four paired context bootstrap contrasts of DPO against SFT and continued SFT. Both 0.5B intervals are negative; both 1.5B intervals include zero.](dpo_control_contrasts.svg)

Balanced score is the mean of answerable exact-match accuracy and abstention recall. At 0.5B, both contrasts are negative and their unadjusted intervals exclude zero. At 1.5B, neither contrast establishes an improvement. The matched continuation controls use chosen completions and matched update budgets, not equal compute.

The intervals use 5,000 paired context bootstrap resamples conditional on the fixed trained adapters. They are exploratory and unadjusted. The existing interaction figure separately compares the gains between checkpoints, and should not be interpreted as isolating a causal effect of parameter count.

[Full report and article sensitivity](../../reports/preference_extension_results.md) · [Existing interaction plot](interaction.svg)

## Related figures

[Checkpoint comparison](size_comparison.svg) · [Interaction of effects](interaction.svg) · [Preference pair composition](pair_composition.svg) · [Joint risk and coverage](joint_risk_coverage.svg)

[Figure index and reproduction](../research-overview/README.md)
