# Supplementary metrics and literature

We declared these analyses on December 3, 2026, after inspecting the original results. They reuse saved generations and preserve all primary scores. [Results](../reports/evaluation_metrics_results.md)

The BBH sensitivity check accepts only a complete bare `A` or `B` for an existing option-format failure. It does not repair explanations or truncations. Balanced action accuracy averages valid answering on answerable items and valid abstention on unanswerable items; action macro F1 also keeps invalid outputs as false negatives. Neither metric checks answer content. Always answering or always abstaining gives 50% balanced action accuracy when both classes exist.

For AmbigQA, add token F1 at unchanged budgets of 0, 6, 12, 24 and 48 queries. The primary supplementary contrast is semantic minus token confidence at 12 queries. Use 5,000 paired 95% percentile draws, seed 42, keeping SQuAD passages and BBH templates together. AmbigQA resamples within ambiguity strata and reselects the same budget. Report undefined cases and retain the original rankings.

## What the papers contributed

| Source | How it informed our work |
|---|---|
| [Zhou et al., IFEval](https://arxiv.org/abs/2311.07911v1) | Separate strict format compliance from relaxed diagnostics; later use official IFEval checks. Our bare-option relaxation is not IFEval. |
| [Gao et al., NLG evaluation](https://aclanthology.org/2025.cl-2.9/) | Separate correctness and question quality, disclose judge limits and prepare human review. |
| [Hu and Zhou, evaluation metrics](https://arxiv.org/abs/2404.09135v1) | Avoid MRR/top-five accuracy without ranked candidates. |
| [Cao et al., evaluation beyond benchmarks](https://arxiv.org/abs/2504.18838v1) | Test distinct capabilities and document evaluator limitations. |
| [Guo et al., evaluation survey](https://arxiv.org/abs/2310.19736v3) | Treat prompt perturbations as future robustness work, not completed experiments. |
| [Shi et al., decoding methods](https://arxiv.org/abs/2402.06925v1) | Keep decoding comparisons and their quality/cost budgets as future work. |
| [Bhushan et al., short-answer detection](https://arxiv.org/abs/2506.17196v1) | Use classwise reporting and independent annotation principles without equating authorship with answerability. |

BERTScore was not added as a correctness metric. Its original contextual token matching differs from the mean-pooled cosine in equations 21–22 of the metrics survey. Follow [Zhang et al.](https://arxiv.org/abs/1904.09675) and the original implementation if adding it later. Neither overlap nor embedding similarity alone establishes support.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/evaluation_metrics_v1.md)
