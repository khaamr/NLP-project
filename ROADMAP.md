# Project roadmap

- **Project:** Detecting Ambiguity and Unanswerable Questions with LLMs
- **Updated:** December 3, 2026
- **Status:** the core experiments, supplementary evaluation and five-model comparison are published on `main`. Named submission materials are prepared; exact course-rubric verification and the course hand-in remain pending.

The completed milestones below link to the experimental evidence. See [Submission checklist](#5-prepare-the-final-defense-and-release) and [Optional research extensions](#optional-research-extensions) for the remaining items.

## Delivered and checked

- [x] Jupyter assignment with theory, 18 exercises, model interfaces, and final validation: [notebook](notebooks/abstention_assignment.ipynb).
- [x] Literature-review-only report with a title page, contents, nine numerical references, and complete [LaTeX source](reports/literature_review/main.tex): [PDF](reports/literature_review.pdf).
- [x] SQuAD 2.0 and AbstentionBench disambiguation adapters, answer-span checks, context-group splits, and dataset provenance: [data checks](results/data_checks.json).
- [x] Exact-match and token-F1 implementations checked against the official SQuAD evaluator on 2,000 scores.
- [x] Prompt baselines, calibrated confidence, adaptive correctness estimation, tie-aware risk–coverage curves, and LoRA implementation.
- [x] Real local inference and LoRA engineering smoke test: [raw evidence](results/engineering_pilot.json).
- [x] Exploratory base/LoRA comparison with 32 evaluation questions per dataset and 64 training examples: [recorded results](results/small_comparison.json).
- [x] Corrective audit: prevent experiment outputs from overwriting prior evidence; check training length including target and end token; check both inference prompts. See [audit record](planning/commit_audit.md).

These checkboxes establish the existence and checks of the artifacts. They do not establish that abstention improves model reliability. In the recorded small comparison, the strict confidence policy returned no evaluation answers; zero coverage is a limitation, not a successful solution.

## 1. Freeze a stronger evaluation protocol

November 16: The [protocol](planning/evaluation_protocol_v1.md), [holdout IDs](planning/holdout_v1.json), and [historical prediction audit](results/prediction_audit_v1.json) were committed. The SQuAD sample was subsequently preflighted without generation. The December 2 section below records the later evaluation.

- [x] Register comparisons, operating points, primary metrics, and a fixed budget before evaluating the reserve.
- [x] Separate SQuAD by normalized passage and BBH by question ID and normalized question text. The later [BBH audit](reports/prompting_lora_results.md#bbh-sensitivity-to-prompt-development-overlap) found 30 final questions sharing sentence templates with the prompt pilot and repeated the analysis after filtering them out.
- [x] Audit answerability proportions, overlap, input-length exclusions, and correctness labels.
- [x] Record sample IDs, data checksums, prompts, model revision, and software versions for the fixed run.

**Completion evidence:** versioned protocols, ordered ID manifests, and registered settings for each run.

## 2. Broaden prompting and confidence evaluation

- [x] Preflight the SQuAD holdout and freeze development selections before generation. The [preflight](planning/squad_preflight_v1.md) preceded the [fixed run](results/runs/prompting-lora-v1/summary.json).
- [x] Prepare a separate [AmbigQA pilot](planning/ambigqa_pilot_plan.md) using the authors' AmbigNQ light release. Score it separately from SQuAD and the existing AbstentionBench disambiguation scenario.

- [x] Increase SQuAD and BBH evaluation from 32 pilot questions to 128 fixed questions each.
- [x] Compare operating points and attainable matched coverage; diagnose why the strict risk constraints collapse coverage.
- [x] Audit high-confidence errors and distinguish unsupported answers, answer-boundary mismatches, ambiguity, and invalid outputs.

**Completion evidence:** reproducible run records, scenario-level tables and curves, and an annotated error audit. Describe coverage loss explicitly.

November 21: The separate 32-question AmbigQA pilot is complete, with source checks, eight scorer fixtures, 35 passing tests and 17 executed notebook cells. Format failures dominate; see the [raw outputs](results/ambigqa_pilot_v1.json). Edit-F1 and manual clarification quality are not evaluated.

- [x] Diagnose AmbigQA formatting on 16 training questions and reserve 64 fresh evaluation questions: [format study](planning/ambigqa_format_study.md).
- [x] Evaluate a separate public AmbigQA sample under equal clarification budgets. The [public study](reports/public_clarification_results.md#ambigqa-at-a-fixed-inquiry-budget) excluded the 64 questions reserved for the format study.

## 3. Run and verify LoRA training

- [x] Train and reload one registered adapter using 256 SQuAD examples and seed 42. The [training record](results/runs/prompting-lora-v1/training.json) contains all 32 optimizer updates.
- [x] Track trainable parameters, loss, runtime, and resource use alongside answer quality.
- [x] Verify masking, sampled frozen weights, class balance, and adaptation-induced changes in abstention.

## 4. Quantify uncertainty and assess transfer

- [x] Implement and test paired context-group bootstrap intervals with explicit handling of zero-coverage replicates. Apply them to the [historical pilot](planning/uncertainty_audit_v1.md) and the [fixed comparison](results/runs/prompting-lora-v1/summary.json).
- [x] Report calibration, coverage, selective risk, unsupported-answer rate, abstention F1, and invalid-output rate separately.
- [x] Apply SQuAD-fitted policies to BBH as a transfer test. Check an output-only feature replacement and report [the diagnostics separately](reports/confidence_adaptive_results.md#exploratory-replacement-of-context-features).
- [x] Compare the original, cleaned, and few-shot BBH prompts on the [development sample](reports/prompting_lora_results.md#prompt-development).

**Completion evidence:** tested interval calculations, paired comparisons, and results that include negative findings and scenario limits.

## 5. Prepare the final defense and release

- [x] Update the notebook's explanations and empirical results to match executed runs.
- [x] Prepare the [literature-review PDF](reports/literature_review.pdf), [experiment reports](reports/README.md), and [defense slides](reports/project5_defense.pptx). The [proof-check record](PROOF_CHECK.md#literature-review-and-pdf) documents the literature review checks.
- [x] Add the supplied author names: Amira, Victoria and Vlad. The literature-review title page, defense deck and contribution record use these names.
- [x] Execute the notebooks from fresh project kernels and rerun the relevant checks.
- [x] Commit and publish the notebooks, reports, slides and experiment records on `main`. The research releases are recorded by commits `89bcdcd` and `4621605`.
- [x] Prepare the [deliverable map](SUBMISSION.md) and [three-finding defense guide](reports/defense_guide.md).
- [ ] Verify every requirement against the actual course rubric, which has not been supplied.
- [ ] Complete the course hand-in using the required format, identifiers, destination and deadline. Publishing to GitHub does not establish course submission.

**Completion evidence:** every reported result traceable to a saved run, every important literature claim cited, and no unresolved correctness defect. Improvement is not a required result: a well-supported negative finding can complete the research question.

## Optional research extensions

- Add another AbstentionBench scenario with its documented scoring and test transfer of the frozen policies.
- Compare adapter rank and learning rate on development data, then repeat training with additional seeds.
- Obtain independent review of the AmbigQA format study before using its 64-question reserve.

## Collaboration

GitHub collaborator `avv524` has write access. The format change was merged in PR #6. The [team contribution summary](reports/README.md#team-contributions) records the division of work. The timetable in `planning/schedule.csv` is a historical record.

## Commit and evidence rules

- Commit meaningful verified changes when requested, and open focused pull requests for collaborator review.
- Store new experiment records under `results/runs/`; preserve the committed exploratory evidence.
- Update this checklist and the proof record when evidence supports completion, rather than checking off intended work.
- Use actual commit times and report blockers or failed experiments. Do not manufacture results or empty commits.
- Keep the repository private and preserve user changes.

## November 26: development operating points

- [x] Diagnose the strict raw-confidence policy on saved policy-role predictions: [audit](planning/policy_diagnostics_v1.md). Preserve all historical thresholds and fresh holdouts.
- The separate [fixed policy protocol](planning/fixed_policy_v1.md) declares the subsequent risk budgets and the adaptive comparison.

## December 2: prompting and LoRA

- [x] Replay the fixed IDs with a separate historical BBH prompt check, strict output scoring, and CUDA preflight for both held-out datasets. See the [registered protocol](planning/prompting_lora_v1.md) and [experiment report](reports/prompting_lora_results.md).
- [x] Export base forced candidates with token log-probabilities for the three fixed SQuAD development roles. These are inputs to the [confidence and adaptive analysis](planning/fixed_policy_v1.md).
- [x] Train and reload the SQuAD adapter; generate both prompts for both models on both holdouts. Preserve 1,024 holdout and 384 development predictions and verify scoring from the source data.
- [x] Compare fixed budgets and paired outcomes; document BBH option-order sensitivity and selected high-confidence errors. See the [main summary](results/runs/prompting-lora-v1/summary.json) and [policy summary](results/runs/prompting-lora-v1/policy-summary.json).
- [x] Execute the experiment notebook with the completed summaries and prepare [defense slides](reports/project5_defense.pptx).
- [x] Compare Qwen2.5 0.5B and 1.5B on the same BBH questions, and audit 127 paired option swaps. See the [exploratory checkpoint comparison](reports/prompting_lora_results.md#exploratory-bbh-comparison-05b-vs-15b).

## December 2: confidence and adaptive abstention

- [x] Replay the scored candidates and the 10%, 20%, 30%, and 50% operating points for both models on both datasets.
- [x] Compare confidence as a signal for correctness and for benchmark answerability; report reliability diagrams and a calibration-set constant reference.
- [x] Compare policy transfer with paired intervals, eligibility-normalized AURC, and an exploratory output-only feature replacement. See the [policy report](reports/confidence_adaptive_results.md).

## One-turn clarification extension

- [x] Register 24 new paired text sheets with separate development cases; run both checkpoints under three policies and an instructed-question diagnostic.
- [x] Replay the raw dialogues, compare scope and neutral replies, audit question quality separately, and update the notebook and slides. See the [clarification report](reports/clarification_results.md).
- [x] Record the [three-person contribution split](reports/README.md#team-contributions), including the original project foundation.

## Public question follow-up

- [x] Recompute main BBH metrics on the 98 evaluation questions whose sentence templates are absent from the prompt pilot. [Template overlap audit](reports/prompting_lora_results.md#bbh-sensitivity-to-prompt-development-overlap)
- [x] Compare question quality on CLAMBER and rank clarification candidates at equal budgets on AmbigQA. [Public-question results](reports/public_clarification_results.md)

## Direct answerability assessment

- [x] Compare answerability judgments with token confidence on 128 new matched SQuAD passages and 19 questions from previously unused BBH templates. Report paired AUROC differences and errors at equal coverage for both Qwen checkpoints. [Results and replay](reports/answerability_probe_results.md)

## December 3: supplementary evaluation metrics

- [x] Source-replay strict BBH scoring and add a narrow, explicitly post-hoc bare-option sensitivity check for both checkpoints.
- [x] Add action confusion tables, balanced action accuracy, action macro F1 and always-answer/always-abstain action baselines alongside answer correctness and coverage.
- [x] Add token F1 at the existing AmbigQA inquiry budgets, with unchanged selections and paired stratified intervals.
- [x] Integrate the [analysis report](reports/evaluation_metrics_results.md), saved diagnostics and notebook figures.
- [x] Prepare two blank, condition-blinded CLAMBER question-quality review sheets and a checked agreement calculator.
- [ ] Obtain two independent human ratings and report agreement before adjudication. Preparing the sheets does not complete this evaluation. [Review protocol](planning/independent_clarification_review.md)

## December 3: model-family comparison

- [x] Freeze five new model identities and the same-question prompting protocol; add checked generation, strict replay and resume support. [Protocol](planning/multimodel_v1.md)
- [x] Complete all five small-model runs on the Mac: 2,560 predictions with strict source replay, paired group intervals and the [results report](reports/multimodel_results.md). The team selected Llama3.2-3B for local execution; Llama4 is outside this comparison.

Keep the reused questions, unequal model sizes and different runtime explicit. This extension tests model dependence of prompting behavior, not transfer of the LoRA effect or automatic clarification quality.


## December 3: evaluations beyond extractive QA

- [x] Freeze 64 GSM8K original/missing-context pairs, preserve an input-only audit, and collect both response policies for all five models. This is a numeric-output adaptation, with invalid outputs retained.
- [x] Repeat the same 48-query AmbigQA study across all five models, including six samples per query, contextual judge fixtures, equal inquiry budgets, EM/F1 and paired intervals.
- [x] Run a separate 64-prompt IFEval diagnostic covering all 25 instruction types, with the unmodified official strict and loose checks and an appropriate longer output budget.
- [x] Preserve the math format failures and run a separately registered 16-problem control for all five models; disclose that prompt, cap and extraction change together and the questions were already evaluated.
- [x] Decode every stored token sequence, replay scores and journals, re-render all static and dynamic judge prompts, and validate both notebooks in fresh kernels. [Results](reports/benchmark_extensions_results.md) · [Template execution note](planning/chat_template_execution_note.md)

These additions broaden the evidence without converting the small diagnostic slices into official full-benchmark scores or completing the pending independent human review.
