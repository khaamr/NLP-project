# Supplementary evidence for the training-size study

This appendix preserves the overlapping 256-example reproduction and confidence checks from the executed Colab notebook. The main result is the [training-size comparison](sft_robustness_results.md); the team's [LoRA replication](sft_replication_results.md) is the primary report for the fixed 256-example configuration. The two 512-question SQuAD samples overlap and are not pooled.

## Reproduction controls

On the original SQuAD forced-answer holdout, all three 256-example adapters improved exact-match answerable accuracy relative to base. With abstention allowed, all reduced unsupported answers but lost correct answers. BBH still showed excessive abstention. These runs are retained as provenance and within-study controls rather than additional independent evidence for the same finding. [Seed metrics](../results/runs/sft-robustness-v1/all_seed_results.csv) · [Original Colab execution](../results/runs/sft-robustness-v1/colab_execution.ipynb)

![Balanced-score variation across seeds at both training sizes](../assets/sft/seed_robustness.svg)

## Conditional confidence ranking

| Dataset | Configuration | Correctness AUROC | Abstention AUROC | Conditional AURC | Gain over random |
|:---|:---|---:|---:|---:|---:|
| SQuAD | Base | 0.698 | 0.578 | 0.677 | 0.099 |
| SQuAD | LoRA 256, mean | 0.674 | 0.539 | 0.634 | 0.107 |
| BBH | Base | 0.655 | 0.573 | 0.538 | 0.150 |
| BBH | LoRA 256, mean | 0.675 | 0.560 | 0.551 | 0.152 |

Confidence ranks eligible forced candidates on the original 128-question holdouts. It contains information about candidate correctness, but answerability ranking is close to chance. Conditional AURC depends on the eligible pool; gain over random compares against the expected risk within that pool. These descriptive comparisons do not establish calibration, a significance difference in ranking quality or performance of the 512-example adapters. See the team's [confidence report](confidence_adaptive_results.md) for the primary calibration and policy analysis. [Metrics](../results/runs/sft-robustness-v1/confidence_robustness_metrics.csv) · [Curves](../results/runs/sft-robustness-v1/confidence_robustness_curves.csv)

## Reproduction

The [analysis notebook](../notebooks/sft_robustness.ipynb) and [verification script](../scripts/verify_sft_results.py) replay the saved numerical results. The [run record](../results/runs/sft-robustness-v1/README.md) describes the original full archive and the committed subset. No new model execution was performed for this editorial revision.
