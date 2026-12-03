# Clarification on public questions

The earlier controlled dialogues isolate whether a relevant user reply can help the model. This follow-up tests how often the model asks a relevant question on CLAMBER and how well different uncertainty scores allocate an equal number of clarification turns on AmbigQA. Both use the pinned Qwen2.5‑1.5B‑Instruct checkpoint. [Earlier results](clarification_results.md) · [Registered protocol](../planning/public_clarification_protocol_v1.md) · [Execution revision](../planning/public_clarification_execution_v2.md)

## CLAMBER question audit

The 32 items balance the ambiguous and clear labels within the co-reference and polysemy subsets of linguistic ambiguity. The optional prompt permits a direct answer, abstention, or one question. The instructed-question prompt operates on the 16 known ambiguous cases to measure question quality with the ask decision given. The original context and question go into the prompt. The public reference helps identify the relevant ambiguity in the qualitative audit. [Dataset paper](https://aclanthology.org/2024.acl-long.578/)

| Condition | Queries | Valid asks | Resolving | Narrowing | Unhelpful |
|---|---:|---:|---:|---:|---:|
| Optional prompt, ambiguous label | 16 | 14 | 0 | 1 | 13 |
| Optional prompt, clear label | 16 | 16 | 0 | 0 | 16 |
| Instructed question, ambiguous label | 16 | 16 | 4 | 2 | 10 |

The optional prompt answered one ambiguous item and gave an invalid format on another. Many generated questions echoed the original request. In one instructed case the model identified the two possible pronoun referents by asking “Who among Matthew and Joshua is traveling abroad tomorrow?” The shifted context from synthetic prompts to this public benchmark produced frequent questions, including on every item labeled clear. The project assistant reviewed all 46 valid questions in shuffled order with the prompt condition hidden. The audit uses one reviewer and the labels of this selected CLAMBER slice. [Qualitative audit](../results/runs/public-clarification-v2/question_audit.json)

## AmbigQA at a fixed inquiry budget

The [supplementary token-F1 analysis](evaluation_metrics_results.md#ambigqa-token-f1-at-unchanged-inquiry-budgets) reuses the same selections and saved scores. At 12 clarifications, token confidence, lexical entropy and meaning-cluster entropy score 9.07, 9.40 and 9.86 F1 points on a 0-100 scale, respectively. The semantic-minus-token difference is +0.79 points with an exploratory 95% interval of -0.49 to +2.67. This partial-overlap diagnostic does not establish superiority and does not change the registered exact-match results below. The new [independent question-review workflow](../planning/independent_clarification_review.md) has blank sheets; human ratings remain pending.

The 48 questions include 24 with unanimous single-intent annotations and 24 with two aligned intents and disjoint answer aliases. The sample excludes training overlaps, prior pilot questions, and the reserved formatting sample. Both intents of each ambiguous question receive equal weight. Scoring uses normalized exact match and token F1 against the chosen intent. [Dataset paper](https://aclanthology.org/2020.emnlp-main.466/)

All strategies begin with the same greedy single answer. They rank which questions receive one extra turn by low token confidence, lexical entropy of six sampled answers, or entropy of sampled meaning clusters. The same checkpoint judges pair equivalence with the original question in view. It compares `Yes` and `No` both ways and groups only mutually equivalent answers. The judgment can share errors with the answer generator. Invalid samples stay visible in the records, and the entropy calculation uses the valid samples. [Semantic entropy paper](https://www.nature.com/articles/s41586-024-07421-0)

At each budget, selected queries get a canonical follow-up. The simulated user specifies their intended question using the annotated rewrite without providing the answer alias. Clear queries receive a neutral request to answer the original question. We also run that neutral follow-up on the ambiguous queries to measure how much another turn alone changes the answer. The comparison isolates inquiry selection given a supplied user intent. [Interaction budget method](https://aclanthology.org/2025.findings-naacl.306/) · [Two-turn evaluation](https://arxiv.org/abs/2410.13788v2)

| Queries receiving clarification | Token confidence exact match | Lexical entropy exact match | Meaning-cluster entropy exact match | Uniform selection expected exact match |
|---:|---:|---:|---:|---:|
| 0 | 2.08% | 2.08% | 2.08% | 2.08% |
| 6 | 2.08% | 2.08% | 2.08% | 2.21% |
| 12 | 2.08% | 2.08% | 2.08% | 2.34% |
| 24 | 2.08% | 2.08% | 2.08% | 2.60% |
| 48 | 3.12% | 3.12% | 3.12% | 3.12% |

At the primary budget of 12, token confidence picked five ambiguous questions, lexical entropy five, and meaning-cluster entropy three. Ambiguity AUROC was 0.427, 0.418, and 0.343, respectively. The semantic-minus-token exact-match difference was zero in the primary comparison, with percentile bounds of zero. Exact-match gains were concentrated in one question across the complete sample, so the resulting interval offers little discrimination among the rankers. The meaning judge passed all eight synthetic checks and changed the entropy on 35 of 48 queries. The score uses the 285 valid samples out of 288 and remains sensitive to mistakes in the same-checkpoint judge. [Run summary](../results/runs/public-clarification-v2/summary.json)

On the 24 ambiguous questions, correct outputs across the 48 equally weighted intents went from two with the direct answer to zero after the neutral turn and three after the supplied rewrite. Token F1 for those same intents was 0.112, 0.064, and 0.164. The clear questions produced zero exact matches in either condition. Paraphrases and full-sentence answers can fail exact match, and the experiment relies on a small model's existing world knowledge. The only exact-match gain came from a query about mixing up letters. A supplied rewrite elicited “Dyslexia” for one annotated intent. For the other intent it elicited “It's called an anagram.” The sentence had token overlap with the reference and failed exact match. The rankers all placed that query outside their top 24. [Saved model answers](../results/runs/public-clarification-v2/predictions.json)
