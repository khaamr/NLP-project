# Supplementary evaluation metrics

**Declared December 3, 2026, after inspecting the original results.** This is an exploratory analysis plan, not a preregistration. It reuses saved generations and preserves every registered score, prompt, threshold and prediction file.

## Questions and evidence

1. How much does output formatting contribute to the BBH checkpoint comparison? Recheck original scoring against the checksum-verified BBH source. As a secondary diagnostic, allow only a complete bare `A` or `B` to mean `(A)` or `(B)`. Recover only `option_format` failures. Truncated outputs, explanations, other labels and unrecognized refusals remain invalid. Apply the same rule to both checkpoints, without looking at whether a repaired option is correct.
2. Does the system choose between answering and abstaining better than trivial policies? Report the two-by-three confusion table: answerable/unanswerable ground truth versus answer/abstain/invalid output. Balanced action accuracy averages valid-answer recall on answerable items and valid-abstention recall on unanswerable items. Action macro F1 averages the answer and abstain F1 scores; invalid outputs count as false negatives for the relevant class. Both metrics are undefined when a class is absent. Neither metric checks answer content. Retain answer exact match, coverage, selective risk and unsupported-answer rate beside them.
3. Does token F1 reveal differences hidden by exact match in the public clarification comparison? Reuse the saved per-query scores and identical rank orders, stable ties and ask budgets of 0, 6, 12, 24 and 48. Average the two intents within an ambiguous question before averaging across queries. The primary supplementary contrast is semantic minus token confidence at 12 queries; it does not replace the registered exact-match contrast.

Always abstaining has zero coverage, undefined selective risk and system accuracy equal to the unanswerable proportion. Always answering and always abstaining both have 50% balanced action accuracy when both classes are present. The always-answer action baseline specifies no answer text and therefore has no answer-accuracy claim.

## Uncertainty and reproduction

Use 5,000 paired percentile resamples, seed 42, confidence level 95%. Keep SQuAD passages together and use the existing pronoun-normalized BBH sentence-template groups. Reuse each draw across strict/relaxed conditions or base/LoRA. Count undefined replicates explicitly. For AmbigQA, resample queries within ambiguity strata and reselect 12 queries from each resampled pool using the original priorities. These intervals condition on the saved checkpoints and are exploratory, including because the supplementary outcomes were selected after inspection.

Run from the project root, with the original `disambiguation_qa.json` in `data/`:

```sh
.venv/bin/python scripts/analyze_evaluation_metrics.py --output results/runs/evaluation-metrics-replay/summary.json
.venv/bin/python scripts/analyze_evaluation_metrics.py --verify results/runs/evaluation-metrics-v1/summary.json
```

The runner verifies artifact hashes, registration IDs and original metric values. It source-replays the BBH strict labels. SQuAD correctness and AmbigQA alias-level scores are taken from the verified existing exports, not independently rejudged in this analysis. New files are written exclusively; existing result paths are rejected. No checkpoint is loaded.

## Literature and metric choices

- Zhou et al., *Instruction-Following Evaluation for Large Language Models*, 2023, sections 2.2–3. The strict/loose distinction motivates a format sensitivity check. Our bare-option relaxation is not an official IFEval score. https://arxiv.org/abs/2311.07911v1
- Gao et al., *LLM-based NLG Evaluation: Current Status and Challenges*, 2025, sections 3.6 and 5. Separate correctness, format and question quality; use human review rather than assuming a model judge is reliable. https://aclanthology.org/2025.cl-2.9/
- Hu and Zhou, *Unveiling LLM Evaluation Focused on Metrics: Challenges and Solutions*, 2024, section 3.3. Ranked-candidate measures such as MRR or top-five accuracy need actual ranked candidates, which the single greedy answer does not supply. https://arxiv.org/abs/2404.09135v1
- Cao et al., *Toward Generalizable Evaluation in the LLM Era: A Survey Beyond Benchmarks*, 2025, sections 3.4 and 4. Evaluate distinct capabilities and document evaluator limitations. https://arxiv.org/abs/2504.18838v1
- Guo et al., *Evaluating Large Language Models: A Comprehensive Survey*, 2023, section 5.1. Prompt perturbations are a possible future robustness test, not executed here. https://arxiv.org/abs/2310.19736v3
- Shi et al., *A Thorough Examination of Decoding Methods in the Era of LLMs*, 2024, sections 4–5. A future decoder comparison must report quality and cost at explicit sampling budgets; this analysis changes no decoding. https://arxiv.org/abs/2402.06925v1
- Bhushan et al., *Detecting LLM-Generated Short Answers and Effects on Learner Performance*, 2025, section 2.2 and Table 3. Classwise reporting and independent annotation are relevant, but authorship detection and question answerability are different tasks. https://arxiv.org/abs/2506.17196v1

BERTScore is not introduced as a replacement correctness score. The original method matches contextual token embeddings; equations 21–22 in the metrics survey instead describe mean-pooled sentence cosine similarity. Follow the original method and implementation if this metric is added later: Zhang et al., https://arxiv.org/abs/1904.09675. Token overlap or embedding similarity alone does not establish a correct, supported answer.
