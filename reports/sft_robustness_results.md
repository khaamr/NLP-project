# Training data scaling and the reliability–utility trade-off

The [LoRA replication](sft_replication_results.md) tests whether the original 256-example adaptation is robust to training randomness. Our complementary Colab study asks whether increasing the number of distinct training examples, rather than repeating the same examples, improves the answer-or-abstain trade-off. We use the same pinned Qwen2.5-0.5B-Instruct checkpoint, LoRA rank 8 and original 256-example training set. [Protocol](../planning/sft_robustness_v1.md) · [Run record](../results/runs/sft-robustness-v1/README.md)

## More examples or more epochs?

| Distinct examples | Epochs | Updates | Tune balanced score |
|---:|---:|---:|---:|
| 256 | 1 | 32 | 47.22% |
| 256 | 2 | 64 | 53.02% |
| 512 | 1 | 64 | 59.18% |
| 256 | 4 | 128 | 57.97% |
| 1,024 | 1 | 128 | 55.68% |

![Balanced score at matched optimizer-update budgets](../assets/sft/training_size.svg)

At 64 updates, adding distinct examples was better than repeating the original set by 6.16 percentage points; at 128 updates, the direction reversed (−2.29 points). This is a one-seed comparison on 64 tune questions (46 answerable, 18 unanswerable), not a general scaling law. We selected 512 examples for one epoch by the highest tune balanced score. Equal updates match the optimizer-step budget, not the number of tokens or exact compute cost. [Development results](../results/runs/sft-robustness-v1/training_scaling_v1/development_metrics.csv)

## Does the selected training size improve the trade-off?

We evaluated the 256- and 512-example configurations at seeds 42, 43 and 44 on the same 512 SQuAD questions (one answerable and one unanswerable question per passage). The original 256-example Colab runs are retained as within-study controls. Balanced score is the mean of answerable exact-match accuracy and abstention recall; it equals system accuracy on this balanced sample, not balanced action accuracy. Invalid outputs count as failures.

| Model | Balanced score | Answerable accuracy | Unsupported answer rate | Coverage | Selective risk |
|:---|---:|---:|---:|---:|---:|
| Base | 27.54% | 47.66% | 92.19% | 94.92% | 74.90% |
| LoRA 256 | 49.22% | 38.02% | 39.58% | 50.33% | 61.67% |
| LoRA 512 | 51.82% | 30.99% | 27.34% | 37.57% | 58.72% |
| Always abstain | 50.00% | 0.00% | 0.00% | 0.00% | Undefined |

SFT values are arithmetic means across three seeds, not pooled risk estimates. [Per-run results](../results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/independent_metrics.csv)

![Reliability and useful answering](../assets/sft/reliability_utility.svg)

| 512 minus 256 | Difference, pp | Paired context-bootstrap 95% interval, pp |
|:---|---:|---:|
| Balanced score | +2.60 | [0.72, 4.43] |
| Answerable accuracy | −7.03 | [−9.77, −4.17] |
| Unsupported answer rate | −12.24 | [−15.23, −9.24] |
| Coverage | −12.76 | [−15.04, −10.48] |

The balanced-score gain is accompanied by fewer correct answers. Across the three runs, balanced-score SD fell from 2.34 to 0.11 percentage points, but the individual answerable accuracies and unsupported rates still vary. The 512-example mean exceeds always abstaining by only 1.82 points (95% interval [−1.50, 5.21]); superiority over that baseline is not established. The 256-to-512 comparison changes both training size and updates (32 to 64), so it does not isolate a causal effect of data quantity. [Paired intervals](../results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/paired_context_bootstrap.csv) · [Baseline comparison](../results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/always_abstain_comparison.csv)

## Which errors change?

| Outcome at 256 examples | Outcome at 512 examples | Matched pairs |
|:---|:---|---:|
| Unsupported answer | Justified abstention | 114 |
| Justified abstention | Unsupported answer | 20 |
| Correct answer | Unnecessary abstention | 71 |
| Unnecessary abstention | Correct answer | 21 |

Across 1,536 matched question-seed pairs, the net change was 94 more justified abstentions and 54 fewer correct answers. These are descriptive counts, not independent samples. In selected cases the model stopped confusing New France with British colonies, but refused a question whose passage explicitly gave the year 2001. A response of `four` rather than `4` also illustrates the limit of exact match; strict scoring is unchanged. The examples were selected by transition type; they are not independent human annotations or frequency estimates. [All transitions](../results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/transition_counts.csv) · [Diagnostic examples](../results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/diagnostic_examples.csv)

## Scope and limitations

The later team replication and this separately executed extension share 35 test question IDs, 69 context groups and all 35 source articles. The samples are not independent confirmations and are not pooled. A post-hoc 5,000-draw article bootstrap, weighting by sampled question counts, gives [0.83, 4.28] percentage points for the 512-minus-256 balanced-score difference and [−1.43, 5.05] against always abstaining. This sensitivity check supports the same interpretation. [Overlap audit](../results/runs/sft-robustness-v1/integration_audit.json)

One checkpoint, three seeds, one nested training draw and a small tune split limit generalization. Context disjointness does not rule out pretraining contamination or semantic overlap. Intervals condition on fixed trained models; secondary intervals are not adjusted for multiple comparisons. The original replication and confidence checks are retained as [supplementary evidence](sft_robustness_appendix.md), not separate headline findings. Cross-model SFT and independent human clarification ratings are not claimed here.
