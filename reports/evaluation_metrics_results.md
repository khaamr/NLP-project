# Checking what the metrics hide

After inspecting the original results, we reused saved generations to separate formatting, answer quality and action selection. This is post-hoc analysis, with the original strict scores preserved. [Analysis plan](../planning/evaluation_metrics_v1.md), [saved results](../results/runs/evaluation-metrics-v1/summary.json)

On BBH, accepting a complete bare `A` or `B` recovered ten correct 1.5B outputs, taking correct answers from 19/89 to 29/89. Coverage rose from 18.8% to 26.6% and returned-answer error fell from 20.8% to 14.7%. Correct abstentions stayed at 34/39. The same rule changed no 0.5B score; explanations, truncations and other labels stayed invalid.

On SQuAD, LoRA's combined accuracy improved from 24.2% to 42.2% but remained below always abstaining at 53.9%. Balanced action accuracy increased from 51.0% to 55.4%; on BBH it decreased from 53.4% to 52.2%. These action metrics check the decision to answer or abstain, not answer content. Always abstaining has zero useful-answer coverage and undefined selective risk.

At the unchanged AmbigQA budget of 12/48 queries, token F1 was 9.07 for token confidence, 9.40 for lexical entropy and 9.86 for semantic entropy. The semantic-minus-token difference of 0.79 points had a 95% interval of [-0.49, 2.67]. Partial overlap revealed small differences hidden by exact match without establishing a semantic-entropy advantage.

We learned to keep format validity, balanced action metrics, answer accuracy, coverage and error among returned answers together. Token overlap alone cannot establish a supported answer. The [completed CLAMBER human review](clamber_human_evaluation.md) separately evaluates clarification quality using three reviewers' labels and reasons for all 46 valid questions.

## References

1. Zhou et al. *Instruction-Following Evaluation for Large Language Models*. 2023, sections 2.2–3. https://arxiv.org/abs/2311.07911v1
2. Gao et al. *LLM-based NLG Evaluation: Current Status and Challenges*. Computational Linguistics, 2025, sections 3.6 and 5. https://aclanthology.org/2025.cl-2.9/
3. Hu and Zhou. *Unveiling LLM Evaluation Focused on Metrics: Challenges and Solutions*. 2024. https://arxiv.org/abs/2404.09135v1
4. Cao et al. *Toward Generalizable Evaluation in the LLM Era: A Survey Beyond Benchmarks*. 2025. https://arxiv.org/abs/2504.18838v1

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/evaluation_metrics_results.md)
