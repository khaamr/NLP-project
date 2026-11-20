# AmbigQA pilot plan

Keep the fixed SQuAD 2.0 holdout and the existing AbstentionBench disambiguation scenario. Add AmbigQA as a separate open-domain pilot using the authors’ [AmbigNQ light release](https://github.com/shmsw25/AmbigQA#ambignq). Use the original question as input; keep the references out of prompts. The lightweight release is question-only, so errors can reflect missing world knowledge as well as ambiguity.

- Reserve a fixed development-file pilot sample by ID, after checking for duplicate normalized questions and overlap with any AmbigQA examples used for prompt development. Record the release URL, SHA-256, selection rules and IDs before generating answers.
- Compare a single-answer baseline with a prompt that returns plausible interpretations as question–answer pairs. Measure the authors’ answer F1 on the same fixed IDs. Report edit F1 only if the authors’ scorer for it runs and is verified. Record invalid or empty outputs.
- As a separate project diagnostic, audit whether a clarification identifies what distinguishes the interpretations. Do not use generic abstention as the gold label for ambiguous questions. Keep conflicting human annotations visible when deriving any diagnostic labels.
- Report AmbigQA metrics separately from SQuAD risk–coverage metrics and AbstentionBench exact option scoring. Use Plotly with plotly_white and label exploratory results clearly.
- Preserve the SQuAD prompting, confidence and LoRA comparison as planned. Compare model variants on AmbigQA only where they use the same question-only protocol; label any transfer evaluation explicitly.

Primary source: [Min et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.466/). Dataset and scorer: [authors’ repository](https://github.com/shmsw25/AmbigQA).


## November 21 pilot record

The delayed November 20 milestone ran on November 21. The authors' light release contains 10,036 training and 2,002 development questions; the archive identifies CC BY-SA 3.0 Unported. The project excludes normalized-question duplicates and training-ID/question overlap, then selects 32 development IDs by a fixed hash before generation. The [manifest](ambigqa_pilot_v1.json) records the IDs, prompts, token counts and model revision; [provenance](ambigqa_provenance.json) records source hashes and the pinned authors' scorer revision.

The unmodified official answer-scorer passed eight known-score cases. It was loaded with only `F1 answer` enabled; Java-based question tokenization and edit-F1 were not run. No external evidence or retrieval was supplied. The single-answer prompt returned one string inside a JSON list; the interpretation prompt requested one to four question–answer objects inside a list. The same greedy 512-input/192-output-token budget applied to both. These are engineering settings, not tuned optima.

The [raw pilot record](../results/ambigqa_pilot_v1.json) contains all 64 completions. The baseline had 11 valid outputs of 32; its mean operational answer-F1, including zero for invalid outputs, was 0.0208333 on a 0–1 scale. None of the interpretation outputs met its list schema, giving zero operational answer-F1. A surrounding JSON code fence may be removed, but objects are not wrapped into lists or otherwise repaired. The failure of the output contract prevents a useful comparison of semantic ambiguity handling. Do not report this as evidence that interpretation-aware methods are generally worse.

The next step is to develop and test formatting instructions or constrained decoding using training examples, and reserve a fresh evaluation sample before measuring a changed pipeline. Manual review should separately inspect whether a rewrite actually distinguishes meanings. Keep all previous pilot scores unchanged.

Reproduce from the repository root with the pinned model dependencies installed:

```bash
python scripts/prepare_ambigqa.py --cache-dir /tmp/ambigqa-data
python scripts/run_ambigqa_pilot.py --data-dir /tmp/ambigqa-data --official-source-dir /tmp/ambigqa-data/official --snapshot /path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775 --output /tmp/new-ambigqa-run.json
python -m unittest discover -s tests
```

The downloader verifies archive, dataset and scorer bytes against committed provenance. It stores external data and scorer sources in the cache rather than redistributing them in this repository. Cite Min et al., *AmbigQA*, EMNLP 2020, and Kwiatkowski et al., *Natural Questions*, TACL 2019, as requested by the authors. No results are merged with SQuAD or AbstentionBench metrics.
