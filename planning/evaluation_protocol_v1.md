# Evaluation protocol

We froze this plan on November 16, 2026, before running the new holdout. The [fixed IDs](holdout_v1.json) contain 128 SQuAD and 128 BBH questions, selected by hash with one question per normalized group. Selection excluded training groups and all 72 known pilot/evaluation IDs. This is a question-per-context sample, not a prevalence-weighted full benchmark, and does not rule out pretraining contamination.

Training, adaptive tuning, calibration and policy selection use separate SQuAD training-file partitions. Compare every method on identical IDs and budgets. Preflight both prompts without held-out answers; keep overbudget or invalid cases in the fixed denominator rather than replacing them.

Report selective risk with coverage, plus unsupported responses, abstention F1, invalid outputs, Brier score and tie-aware risk–coverage curves. Use normalized exact match and token F1 for SQuAD, strict option matching for BBH, and a separate format audit. Zero returned answers means undefined risk. Paired intervals must disclose undefined replicates.

The [historical audit](../results/prediction_audit_v1.json) showed both over-abstention and format failures in the earlier 32-question pilots. It remains separate from the fixed comparison. Never revise saved scores retrospectively; label changed parsers, prompts or holdout-informed choices as new variants. The full frozen plan and original rebuild commands are linked below.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/evaluation_protocol_v1.md)
