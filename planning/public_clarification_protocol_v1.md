# Clarification on CLAMBER and AmbigQA

We extend the controlled study with Qwen2.5-1.5B, without training or external inference APIs. CLAMBER uses 32 requests, balanced between 16 ambiguous and 16 clear labels, covering coreference and polysemy. Compare optional questions with explicitly instructed questions on ambiguous items. Review whether questions resolve, narrow or fail to address ambiguity separately from automatic routing.

AmbigQA uses 48 queries: 24 clear and 24 with two intents. Draw six answers per query and compare token confidence, lexical entropy and meaning-cluster entropy at identical budgets of 0, 6, 12, 24 and 48 clarifications. Use the same-checkpoint semantic judge, report fixture accuracy and output validity, and keep it distinct from independent human evaluation.

Supplied intent rewrites must not contain normalized reference answer aliases. Retain neutral-turn controls and average within query before comparing methods. Save raw answers, samples, judge logits, ranks, source hashes and registrations. No holdout-based reranking or scorer changes are allowed. [Results](../reports/public_clarification_results.md), [execution note](public_clarification_execution_v2.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/public_clarification_protocol_v1.md)
