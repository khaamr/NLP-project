# SQuAD preflight

Before inference, we checked the 128 reserved SQuAD passages under both prompts. The largest input was 500 tokens for forced answering and 505 for abstention, below the 2,048-token cap. No model answers were generated or holdout IDs replaced.

The preflight also froze 256 training IDs and 64 IDs for each separate tuning, calibration and policy role, with context-group separation. [Manifest](squad_preflight_v1.json) records ordered IDs, source, code and tokenizer hashes. The linked original note preserves the full preflight conditions.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/squad_preflight_v1.md)
