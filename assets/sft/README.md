# Supervised fine-tuning

**SQuAD · Qwen2.5-0.5B · Nested training sizes**

This supplementary figure shows how individual outcomes change as the SFT training set grows. The analysis uses the saved predictions; no additional training or inference was performed.

## What changes when SFT becomes more cautious?

![Complete paired outcome flow from 256 to 512 training examples. Justified abstentions rise from 464 to 558; correct answers fall from 292 to 238.](sft_outcome_transitions.svg)

Across 512 evaluation questions and three seeds, expanding the training set from 256 to 512 examples was associated with 94 more justified abstentions and 54 fewer correct answers. The diagram includes all 1,536 matched question and seed pairs, including invalid outputs. Teal and raspberry flows highlight four selected transitions; the other flows remain visible in grey.

| From | To | Pairs |
|---|---|---:|
| Unsupported answer | Justified abstention | 114 |
| Justified abstention | Unsupported answer | 20 |
| Correct answer | Unnecessary abstention | 71 |
| Unnecessary abstention | Correct answer | 21 |

Training size and optimizer updates both change in this comparison. The counts are descriptive, not independent observations. The gain over always abstaining was not established by the reported interval.

[Training size report](../../reports/sft_robustness_results.md) · [Complete transition matrix](../../results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/transition_counts.csv)

## Related figures

[Training size](training_size.svg) · [Reliability and utility](reliability_utility.svg) · [Seed robustness](seed_robustness.svg)

[Figure index and reproduction](../research-overview/README.md)
