# Separating action selection, formatting and answer quality

This supplementary study reuses the saved predictions from the fixed prompting/LoRA, BBH checkpoint-size and public clarification experiments. It adds a narrow formatting sensitivity check, action-selection metrics and token F1 at equal clarification budgets. These are exploratory analyses chosen after inspecting the original results. Registered strict scoring remains primary; no model was trained, queried or retuned.

[Analysis plan and sources](../planning/evaluation_metrics_v1.md) · [Saved results](../results/runs/evaluation-metrics-v1/summary.json) · [Replay script](../scripts/analyze_evaluation_metrics.py)

## BBH: format compliance and correct referent selection

IFEval reports strict and loose instruction-following scores and cautions that loose transformations may introduce false positives [1]. We apply that distinction to one specific error: a complete bare `A` or `B` is accepted as its parenthesized label in a supplementary analysis. We do not extract labels from explanations, repair truncated generations, reinterpret other options or credit unknown refusals. The same rule is applied to both checkpoints before checking whether a recovered answer is correct. This is not the official IFEval metric.

The runner source-replays every original BBH record under the strict scorer before calculating the alternative. The input source, registrations and saved exports are checksum-verified.

| BBH abstention prompt | 0.5B strict | 0.5B relaxed | 1.5B strict | 1.5B relaxed |
|---|---:|---:|---:|---:|
| Valid outputs / 128 | 127 | 127 | 118 | 128 |
| Correct definitive answers / 89 answerable | 2 | 2 | 19 | 29 |
| Answerable exact match | 2.2% | 2.2% | 21.3% | 32.6% |
| Answer coverage / all 128 | 4.7% | 4.7% | 18.8% | 26.6% |
| Errors among returned answers | 66.7% | 66.7% | 20.8% | 14.7% |
| Correct abstentions / 39 ambiguous | 39 | 39 | 34 | 34 |

All ten 1.5B option-format failures were bare `B` responses matching the reference `(B)`. The 0.5B failure was `D` and remains invalid. The 1.5B answerable exact-match change is +11.2 percentage points, with an exploratory paired sentence-template 95% interval of +3.7 to +20.2 points. Coverage changes by +7.8 points (+2.4 to +14.2). The error rate among returned answers changes by -6.1 points (-15.9 to -0.9), comparing different returned subsets. All 5,000 replicates are defined for those contrasts.

Formatting accounts for part of the observed failure. It does not remove over-abstention: after relaxation, the 1.5B model still abstains unnecessarily on 60/89 answerable questions. The original model-size and option-order conclusions remain as reported in the [primary comparison](prompting_lora_results.md).

## Action selection and trivial baselines

Balanced action accuracy is the average of valid-answer recall on answerable questions and valid-abstention recall on unanswerable questions. Invalid outputs receive no action credit. An accepted answer can have the correct action and the wrong content. Action macro F1 averages the two action-class F1 scores, counting invalid outputs as false negatives for their true class. The saved summary includes the full answer/abstain/invalid confusion tables.

| Dataset, 0.5B abstention prompt | Base balanced action accuracy | LoRA balanced action accuracy | Base action macro F1 | LoRA action macro F1 |
|---|---:|---:|---:|---:|
| SQuAD | 51.0% | 55.4% | 0.391 | 0.548 |
| BBH | 53.4% | 52.2% | 0.307 | 0.284 |

Always answering and always abstaining both have 50% balanced action accuracy when both benchmark classes are present. On SQuAD, LoRA minus base is +4.4 points with a paired passage-bootstrap 95% interval of -4.0 to +13.2 points. This small sample does not establish a clear gain in balanced action selection. The BBH change is -1.1 points (-2.9 to 0.0), consistent with the earlier over-abstention finding.

The project's system accuracy credits correct definitive answers and correct abstentions equally. Its value depends on class prevalence:

| SQuAD, 128 questions | Correct answers plus correct abstentions | System accuracy |
|---|---:|---:|
| Base, abstention prompt | 25 + 6 | 24.2% |
| LoRA, abstention prompt | 22 + 32 | 42.2% |
| Always abstain | 0 + 69 | 53.9% |

LoRA improves over the base model but remains below always abstaining on this particular combined score. The trivial policy returns no useful answers and has undefined selective risk. This baseline exposes the limitations of reading system accuracy alone. Retain answerable exact match, answer coverage, unsupported-answer rate and selective risk alongside the action metrics. Neither the new action scores nor the combined score establishes a useful reliable system.

## AmbigQA: token F1 at unchanged inquiry budgets

The existing public-question run has one greedy answer, a neutral second-turn control and answers after supplied intent rewrites. The original exact-match comparison is sparse. Following the distinction between lexical overlap and broader response quality [2,3], this supplementary analysis adds token F1 to the same fixed budget comparison. It reuses the saved alias-level scores; no new semantic labels or model judgments are introduced.

| Queries receiving clarification / 48 | Token-confidence F1 | Lexical-entropy F1 | Meaning-cluster-entropy F1 |
|---:|---:|---:|---:|
| 0 | 8.20 | 8.20 | 8.20 |
| 6 | 8.78 | 8.49 | 8.56 |
| 12 | 9.07 | 9.40 | 9.86 |
| 24 | 10.51 | 9.85 | 11.25 |
| 48 | 11.62 | 11.62 | 11.62 |

F1 is displayed on a 0-100 scale. Both intents of an ambiguous query are averaged first, then each of the 48 queries receives equal weight. Rank orders, stable tie handling and selected IDs are identical to the registered analysis. Exact match remains 2.08% for all three strategies at budgets 6, 12 and 24.

At 12 queries, meaning-cluster entropy minus token confidence is +0.79 F1 points, with an exploratory paired, ambiguity-stratified 95% interval of -0.49 to +2.67 points. The 5,000 query resamples reapply the same priority rankings at the same budget. The interval includes zero. We cannot conclude that semantic entropy is better. F1 reveals differences in partial overlap that exact match missed, but overlap can reward an answer with the wrong entity, quantity or intent. Selecting this supplementary outcome after observing the exact-match tie further limits inference.

## Independent clarification review

The existing question ratings were produced by a single project assistant. They do not constitute independent human validation. The new [review workflow](../planning/independent_clarification_review.md) prepares two blank, separately shuffled CSVs for all 46 valid public CLAMBER questions. Reviewers see the original context, request and generated question, but no previous rating, model condition or benchmark ambiguity label. A coordinator keeps the mapping separate.

**Human ratings remain pending.** After two people submit complete sheets, the comparison reports raw agreement, a category confusion matrix and nominal Cohen's kappa before adjudication. It rejects blank or partial sheets and checks that reviewed texts and sources have not changed. The workflow evaluates clarification quality only, not final-answer correctness. Human oversight and evaluator limitations are central concerns in the NLG evaluation literature [2,4].

## Reproduce and interpret

```sh
.venv/bin/python scripts/analyze_evaluation_metrics.py --verify results/runs/evaluation-metrics-v1/summary.json
.venv/bin/python scripts/analyze_evaluation_metrics.py --output results/runs/evaluation-metrics-replay/summary.json
.venv/bin/python scripts/review_public_clarifications.py prepare --output-dir data/independent-review-v1
```

The analysis requires only the checksum-verified BBH source and committed outputs; the human-review preparation additionally requires the pinned CLAMBER source. Neither command needs model weights. Existing output paths are rejected. Uncertainty uses one model family, the existing fitted checkpoints and the existing evaluation samples. It does not cover training-seed variability. The [analysis plan](../planning/evaluation_metrics_v1.md) discusses the seven reviewed papers, including why ranked-candidate metrics and a new decoding experiment are not claimed here.

## References

1. Zhou et al. *Instruction-Following Evaluation for Large Language Models*. 2023, sections 2.2–3. https://arxiv.org/abs/2311.07911v1
2. Gao et al. *LLM-based NLG Evaluation: Current Status and Challenges*. Computational Linguistics, 2025, sections 3.6 and 5. https://aclanthology.org/2025.cl-2.9/
3. Hu and Zhou. *Unveiling LLM Evaluation Focused on Metrics: Challenges and Solutions*. 2024. https://arxiv.org/abs/2404.09135v1
4. Cao et al. *Toward Generalizable Evaluation in the LLM Era: A Survey Beyond Benchmarks*. 2025. https://arxiv.org/abs/2504.18838v1
