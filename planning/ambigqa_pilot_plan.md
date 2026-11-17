# AmbigQA pilot plan

Keep the fixed SQuAD 2.0 holdout and the existing AbstentionBench disambiguation scenario. Add AmbigQA as a separate open-domain pilot using the authors’ [AmbigNQ light release](https://github.com/shmsw25/AmbigQA#ambignq). Use the original question as input; keep the references out of prompts. The lightweight release is question-only, so errors can reflect missing world knowledge as well as ambiguity.

- Reserve a fixed development-file pilot sample by ID, after checking for duplicate normalized questions and overlap with any AmbigQA examples used for prompt development. Record the release URL, SHA-256, selection rules and IDs before generating answers.
- Compare a single-answer baseline with a prompt that returns plausible interpretations as question–answer pairs. Measure the authors’ answer F1 on the same fixed IDs. Report edit F1 only if the authors’ scorer for it runs and is verified. Record invalid or empty outputs.
- As a separate project diagnostic, audit whether a clarification identifies what distinguishes the interpretations. Do not use generic abstention as the gold label for ambiguous questions. Keep conflicting human annotations visible when deriving any diagnostic labels.
- Report AmbigQA metrics separately from SQuAD risk–coverage metrics and AbstentionBench exact option scoring. Use Plotly with plotly_white and label exploratory results clearly.
- Preserve the SQuAD prompting, confidence and LoRA comparison as planned. Compare model variants on AmbigQA only where they use the same question-only protocol; label any transfer evaluation explicitly.

Primary source: [Min et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.466/). Dataset and scorer: [authors’ repository](https://github.com/shmsw25/AmbigQA).
