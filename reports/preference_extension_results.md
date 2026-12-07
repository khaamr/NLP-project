# Preference optimization and checkpoint size

The [training-size study](sft_robustness_results.md) did not establish superiority over always abstaining. We asked whether using a stronger checkpoint and adding direct preference optimization (DPO) could change that result. The matched continuation control helps distinguish the preference objective from another pass over the chosen answers; it matches examples and updates, not tokens or compute. [Frozen protocol](../planning/preference_extension_v1.md) · [Run record](../results/runs/preference-extension-v1/README.md) · [Colab notebook](../notebooks/preference_extension.ipynb)

## Design

We trained Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct on the same 512 registered SQuAD training questions at seeds 42, 43 and 44. Initial LoRA uses rank 8, alpha 16, one epoch, 64 optimizer updates and learning rate `1e-4`. Each adapter then generates responses for a separate 512-question training-pool slice (322 answerable, 190 unanswerable). A valid unsupported answer is paired with `ABSTAIN`; a valid unnecessary refusal is paired with the first gold answer. Wrong answers on answerable items and invalid outputs are not mined as preferences. We do not claim human preference labels.

DPO follows [Rafailov et al. (2023)](https://arxiv.org/abs/2305.18290), with beta 0.1 and summed completion log probabilities, including EOS. The frozen reference is the corresponding SFT adapter. Continued SFT uses the same chosen completions, example order and optimizer-step budget, but a supervised token NLL objective. Both continuations use one epoch, learning rate `1e-5` and dropout disabled. The objectives need not have equal token counts or compute. Preference sets depend on the checkpoint and seed. Both sizes ran in the registered Tesla T4 float32 environment. This is a new matched rerun, not a reuse of the previous 0.5B training outputs: the earlier 512-example SFT balanced score was 51.82%, whereas the new SFT rerun is 51.56%. The implementation is mathematically aligned with the previous SFT objective, not guaranteed numerically identical. The two evaluation sets are reused: 512 SQuAD questions (256 paired passages) and 128 BBH Disambiguation questions. The 98-item BBH sensitivity excludes known prompt-development template overlap.

## Does DPO improve the answer policy?

Balanced score is the mean of answerable exact-match accuracy and abstention recall. Invalid outputs remain failures. Report arithmetic means over three seeds, not pooled risk estimates; the base is a single deterministic run. Always abstaining scores 50% on this metric, with zero coverage and undefined selective risk.

| Checkpoint / method | Balanced score | Answerable accuracy | Unsupported rate | Coverage | Selective risk |
|:---|---:|---:|---:|---:|---:|
| 0.5B Base | 27.54% | 47.66% | 92.19% | 94.92% | 74.90% |
| 0.5B SFT | 51.56% | 30.21% | 27.08% | 37.11% | 59.27% |
| 0.5B Continued SFT | 52.21% | 39.32% | 34.90% | 47.66% | 58.74% |
| 0.5B DPO | 48.44% | 45.83% | 48.96% | 61.33% | 62.61% |
| 1.5B Base | 44.73% | 67.19% | 76.95% | 87.50% | 61.61% |
| 1.5B SFT | 60.09% | 47.66% | 27.34% | 45.44% | 46.78% |
| 1.5B Continued SFT | 59.18% | 44.79% | 26.43% | 42.71% | 47.56% |
| 1.5B DPO | 60.68% | 54.56% | 33.07% | 52.93% | 48.47% |

![Matched checkpoint comparison](../assets/preference/size_comparison.svg)

Error bars show the standard deviation across three training seeds, not confidence intervals. The base is a single run.

| Contrast | Difference, pp | 95% context CI, pp | 95% article CI, pp |
|:---|---:|---:|---:|
| 0.5B DPO minus always abstain | −1.56 | [−5.47, 2.48] | [−4.63, 1.55] |
| 0.5B DPO minus SFT | −3.13 | [−6.18, −0.07] | [−5.67, −0.40] |
| 0.5B DPO minus continued SFT | −3.78 | [−5.92, −1.63] | [−5.50, −1.89] |
| 1.5B DPO minus always abstain | +10.68 | [7.29, 14.19] | [6.98, 14.27] |
| 1.5B DPO minus SFT | +0.59 | [−0.85, 2.08] | [−0.98, 2.13] |
| 1.5B DPO minus continued SFT | +1.50 | [−0.26, 3.26] | [−0.26, 3.29] |

The 0.5B DPO mean is below always abstaining, but its interval does not establish inferiority to that baseline. Both DPO-minus-SFT and DPO-minus-continued-SFT intervals are negative. At 1.5B, DPO exceeds always abstaining; it does not establish superiority over either supervised control. In a separate exploratory contrast, SFT alone exceeds always abstaining by 10.09 points (context CI [7.03, 13.28]); continued SFT by 9.18 points ([5.73, 12.83]). Thus the stronger checkpoint already clears the baseline without DPO. At 0.5B, neither supervised configuration establishes superiority over 50%. [Per-run and aggregate results](../results/runs/model-size-comparison-v1/aggregate.csv) · [Additional contrasts](../results/runs/preference-extension-v1/integration-audit/additional_baseline_contrasts.csv)

## Does the effect differ between checkpoints?

The difference-in-differences uses the same test questions and averages the fixed training seeds before resampling. It compares `(DPO − supervised control)` at 1.5B with the corresponding difference at 0.5B. It is an exploratory contrast, not an isolated causal effect of parameter count.

| 1.5B minus 0.5B | Difference, pp | 95% context CI, pp | 95% article CI, pp |
|:---|---:|---:|---:|
| Base | +17.19 | [12.89, 21.48] | [12.55, 22.06] |
| SFT | +8.53 | [4.69, 12.37] | [4.57, 12.71] |
| Continued SFT | +6.97 | [2.60, 11.33] | [3.02, 11.05] |
| DPO | +12.24 | [7.81, 16.54] | [8.48, 15.87] |
| Difference in DPO gain vs. SFT | +3.71 | [0.33, 7.10] | [0.71, 6.69] |
| Difference in DPO gain vs. continued SFT | +5.27 | [2.54, 8.07] | [2.77, 7.89] |

![Paired differences in preference gains](../assets/preference/interaction.svg)

Both interaction intervals exclude zero under both grouping choices. This supports a difference in the observed DPO effect between these checkpoints. It does not show that DPO improves the 1.5B model, nor that model size alone causes the difference: different checkpoints and mined examples change together. [Paired contrast table](../results/runs/model-size-comparison-v1/paired_size_contrasts.csv)

## Which errors change?

| Checkpoint | Seed | Unnecessary abstention pairs | Unsupported answer pairs | Total |
|:---|---:|---:|---:|---:|
| 0.5B | 42 | 187 | 42 | 229 |
| 0.5B | 43 | 141 | 61 | 202 |
| 0.5B | 44 | 168 | 59 | 227 |
| 1.5B | 42 | 170 | 36 | 206 |
| 1.5B | 43 | 115 | 52 | 167 |
| 1.5B | 44 | 53 | 82 | 135 |

![Mining composition and change in answerable accuracy](../assets/preference/pair_composition.svg)

At 0.5B the mined pairs are dominated by unnecessary refusals for all seeds. Relative to SFT, DPO increases answerable accuracy by 15.63 points and unsupported answers by 21.88 points. Across 1,536 matched question-seed outcomes this corresponds to 120 more correct answers and 168 more unsupported answers. At 1.5B the changes are +6.90 and +5.73 points (53 more correct answers and 44 more unsupported answers). Seeds 42 and 43 at 1.5B have more unnecessary-refusal pairs and gain answerable accuracy; seed 44 has more unsupported-answer pairs and loses answerable accuracy. This is a descriptive association in six training runs, not evidence that balancing the pair classes would necessarily improve the result. [Full transition counts](../results/runs/preference-extension-v1/integration-audit/error_transitions.csv) · [Pair counts](../results/runs/preference-extension-v1/integration-audit/pair_counts.csv)

## Confidence ranking and BBH transfer

Conditional AURC on common valid forced-answer support (mean across seeds; smaller is better):

| Checkpoint | Eligible per seed | Base | SFT | Continued SFT | DPO |
|:---|---:|---:|---:|---:|---:|
| 0.5B | 503 / 512 | 0.5913 | 0.5371 | 0.5353 | 0.5368 |
| 1.5B | 508 / 512 | 0.4841 | 0.4416 | 0.4406 | 0.4408 |

DPO does not establish a consistently better risk–coverage frontier than SFT; continued SFT has the lowest mean conditional AURC in both comparisons. The forced-answer pool differs from the free abstention policy and from the joint-policy study. These are descriptive ranking results, not risk-control guarantees. [Eligibility and AURC](../results/runs/preference-extension-v1/integration-audit/risk_coverage_metrics.csv)

| Checkpoint | Method | BBH balanced score (128) | Template sensitivity (98) |
|:---|:---|---:|---:|
| 0.5B | Base | 51.12% | 50.00% |
| 0.5B | SFT | 50.00% | 50.00% |
| 0.5B | Continued SFT | 50.00% | 50.00% |
| 0.5B | DPO | 50.00% | 50.00% |
| 1.5B | Base | 54.26% | 53.63% |
| 1.5B | SFT | 58.59% | 58.87% |
| 1.5B | Continued SFT | 59.02% | 58.63% |
| 1.5B | DPO | 58.91% | 59.61% |

On the 98-item BBH sensitivity, all 0.5B methods have zero answerable accuracy and perfect abstention recall, not necessarily literal always-abstention (invalid and wrong outputs remain). The 1.5B DPO-minus-base difference is +5.98 points, template bootstrap CI [0.76, 11.79]; DPO versus SFT and continued SFT intervals include zero. Transfer relative to base is supported on this small scenario slice, not the full BBH benchmark or an independent OOD confirmation.

## Scope and reproducibility

Three training seeds per checkpoint, a single nested training draw, reused evaluation questions, two checkpoint-specific mining distributions and unadjusted intervals limit the claims. The 5,000 paired whole-passage bootstrap resamples condition on fixed trained adapters. Article grouping is a sensitivity analysis, not independent data; BBH uses normalized templates. The extra contrasts and error analyses are exploratory. We did not tune on the reused holdout, rebalance the pairs or run GRPO. A fresh, preregistered evaluation with independent article groups and balanced preference weights would test the proposed mechanism.

The [integration audit](../results/runs/preference-extension-v1/integration-audit/audit.json) replayed saved decisions, token-confidence calculations, adapter and chunk hashes, metrics and context/template bootstrap contrasts on CPU. The original source-checked Colab article intervals are preserved. Raw source texts and base weights were unavailable in the integration environment, so source-span scoring, reference log probabilities, article grouping and GPU inference were not independently regenerated there. [Reproduction guide](preference_extension_reproduction.md)
