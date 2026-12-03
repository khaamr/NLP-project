# Does one clarifying question help?

We built 24 new controlled sheets with 96 cases: known scope, two hidden intents of an ambiguous request, and unavailable information. Qwen2.5-0.5B and 1.5B could answer, abstain or ask one free-text question. A simulator supplied scope rather than the reference answer; a neutral reply controlled for another turn. [Protocol](../planning/clarification_protocol_v1.md), [saved dialogues and summary](../results/runs/clarification-v1/summary.json)

| Model | Policy | Correct with known scope | Correct for hidden intent | Asks on ambiguous / 24 | Asks on clear or unavailable / 72 | Abstentions when unavailable / 24 |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | Direct | 40/48 | 23/48 | 0 | 0 | 0 |
| 0.5B | Abstention | 38/48 | 21/48 | 0 | 0 | 0 |
| 0.5B | Can ask | 39/48 | 21/48 | 1 | 1 | 1 |
| 1.5B | Direct | 46/48 | 24/48 | 0 | 0 | 0 |
| 1.5B | Abstention | 26/48 | 5/48 | 0 | 0 | 13 |
| 1.5B | Can ask | 44/48 | 23/48 | 0 | 0 | 0 |

Optional clarification was rare: 0.5B asked on one ambiguous case and 1.5B on none. Neither obtained a grounded correct answer through that optional question. The 1.5B model answered known-scope questions well but did not reliably recognize when scope was missing.

When explicitly instructed to ask, 0.5B produced ten resolving questions out of 24 and 1.5B produced five in the qualitative review. Among resolving questions routed to scope replies, correct follow-up answers were 0/18 versus 0/18 after neutral replies for 0.5B, and 2/10 versus 0/10 for 1.5B. Asking a relevant question and using the reply were separate difficulties.

All 50 generated questions were reviewed in shuffled order without checkpoint, condition, routing or final-answer labels. This was one project-assistant review, not independent human validation, and it did not alter registered scores. The lexical simulator can also route a question that a person finds unhelpful. [Question audit](../results/runs/clarification-question-review-v1/audit.json)

The sample is controlled and small. Our [public-question follow-up](public_clarification_results.md) tests CLAMBER and AmbigQA separately; ideal intent rewrites there should not be confused with automatically generated useful questions.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/clarification_results.md)
