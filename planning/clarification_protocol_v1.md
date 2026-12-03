# One-turn clarification protocol

We test whether asking for missing intent improves answers beyond another conversation turn. Two pinned Qwen2.5 checkpoints see 24 new controlled sheets, giving 96 cases with known scope, hidden intent or unavailable information. Both intents of each ambiguous case are evaluated.

Compare direct answering, abstention and an optional question; retain the explicitly instructed-question condition as a diagnostic. The simulator supplies scope only when the generated question meets its registered routing rule. Compare informative and neutral replies at the same turn budget. The model still has to extract the answer from the note.

Freeze cases, prompts, code, checkpoints and runtime before evaluation. Keep malformed actions, unavailable answers and invalid follow-ups visible. Separate the decision to ask, question quality, routing and final-answer correctness. A lexical routing success is not a human judgment of a useful question. [Results](../reports/clarification_results.md), [question audit](../results/runs/clarification-question-review-v1/audit.json).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/clarification_protocol_v1.md)
