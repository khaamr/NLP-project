# Literature review

The completed report is `literature_review.pdf`, with complete source in `literature_review/main.tex`. It contains a title page, table of contents, literature review only, and a nine-entry bibliography. In-text citations use numerical square brackets.

Primary-source metadata was checked on November 8, 2026. All citation keys resolve, and all six PDF pages were rendered and visually reviewed. Author names remain unspecified because they have not been supplied. Implementation decisions, hyperparameter rationales, and experimental results belong in the notebook.

The [prompting and LoRA results](prompting_lora_results.md) report covers the fixed comparison and BBH model-size follow-up. The [confidence and adaptive policy report](confidence_adaptive_results.md) covers the two targets, calibration against a constant, risk budgets, paired intervals, and the output-feature comparison. [Project 5 defense slides](project5_defense.pptx) link the main findings to the experiment setup.

The clarification reports cover the controlled dialogues and a public-question follow-up with CLAMBER and AmbigQA. [Controlled dialogues](clarification_results.md) · [Public-question results](public_clarification_results.md)

The answerability experiment compares a direct judgment with token confidence at equal coverage, on fresh SQuAD passages and BBH templates. [Answerability results](answerability_probe_results.md)

The [supplementary evaluation study](evaluation_metrics_results.md) adds strict/relaxed BBH scoring, trivial baselines, balanced action metrics and token F1 at equal AmbigQA inquiry budgets. These analyses reuse the saved generations. A [two-person clarification review](../planning/independent_clarification_review.md) is prepared; independent human ratings are still pending.

## Team contributions

- **Participant 0 — original project:** the repository foundation, literature review, original notebook, dataset and evaluation code, fixed split preparation, and the exploratory experiments already present at the start of this phase. See the history through `285933f` and the original entries in [PROOF_CHECK.md](../PROOF_CHECK.md).
- **Participant 1 — prompting and LoRA:** the larger fixed experiment, prompt checks, adapter training, and paired model outputs.
- **Participant 2 — confidence and adaptive abstention:** the calibration, operating thresholds, transfer analysis, curves, and feature comparison.
- **Joint extensions:** the BBH checkpoint-size and option-order checks and the [one-turn clarification study](clarification_results.md), with code, scoring, and raw conversations linked from the reports.

The role labels reflect the team's three-person division of work; names can be added when the team supplies them.
