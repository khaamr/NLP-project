# Clarification on public questions

We moved beyond controlled sheets to 32 CLAMBER requests and 48 AmbigQA queries using Qwen2.5-1.5B. This separated question quality from the decision about which requests receive clarification. [Protocol](../planning/public_clarification_protocol_v1.md), [saved results](../results/runs/public-clarification-v2/summary.json)

## CLAMBER

| Condition | Queries | Valid asks | Resolving | Narrowing | Unhelpful |
|---|---:|---:|---:|---:|---:|
| Optional prompt, ambiguous label | 16 | 14 | 0 | 1 | 13 |
| Optional prompt, clear label | 16 | 16 | 0 | 0 | 16 |
| Instructed question, ambiguous label | 16 | 16 | 4 | 2 | 10 |

The model asked even on clear requests. None of its optional questions on ambiguous items resolved the ambiguity; explicitly requesting a question produced four resolving questions. The table above preserves the original ratings from one project assistant reviewing all 46 valid questions in shuffled condition-blind order.

The [completed human follow-up](clamber_human_evaluation.md) contains ratings and reasons from Amira, Vlad and Victoria for all 46 questions. Human majority labels found six resolving and three narrowing instructed questions, compared with zero resolving and one narrowing optional question on ambiguous requests. Helpful clarification occurred in 9/16 instructed outputs versus 1/16 optional outputs, counting the direct answer and invalid output as not producing a helpful clarification. All three reviewers agreed on 41/46 questions. The two prompts differ in both supplied ambiguity information and instruction, so this descriptive contrast does not isolate autonomous ambiguity detection. The original assistant labels and all human labels remain available separately.

## AmbigQA

We selected 24 clear and 24 two-intent queries, drew six answers per query and ranked them by token confidence, lexical entropy or meaning-cluster entropy. The same checkpoint supplied the semantic judgments and passed eight known fixtures; it was not an independent evaluator. Sampled output validity was 285/288.

All three methods scored 2.08% exact match when clarifying 0, 6, 12 or 24 of the 48 queries, and 3.12% when clarifying all 48. Expected uniform-selection scores were 2.08%, 2.21%, 2.34%, 2.60% and 3.12%, respectively. Exact-match gains were concentrated in one query.

At 12 clarifications, token F1 was 9.07, 9.40 and 9.86 for token, lexical and semantic ranking. The semantic-minus-token difference was 0.79 points, with a paired 95% interval of [-0.49, 2.67]. Semantic ranking selected three ambiguous queries, versus five for each alternative. We found no established advantage for semantic entropy.

The follow-up supplied ideal intent rewrites, checked for reference-alias leakage, and used a neutral-turn control. It measured the value of supplied intent information, not an end-to-end ability to generate useful clarification. See the [metric diagnostics](evaluation_metrics_results.md) and [five-model extension](benchmark_extensions_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/public_clarification_results.md)
