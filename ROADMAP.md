# Project roadmap

**Project:** Detecting Ambiguity and Unanswerable Questions with LLMs  
**Updated:** December 2, 2026  
**Status:** assignment and literature review delivered; empirical research remains exploratory.

This roadmap tracks verifiable outcomes. Work now continues on explicit requests; the previous automation was removed by the user. Keep changes focused, validate them, and coordinate through contribution branches and pull-request review. Unsuccessful experiments must be reported honestly.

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

November 16: The [protocol](planning/evaluation_protocol_v1.md), [holdout IDs](planning/holdout_v1.json), and [historical prediction audit](results/prediction_audit_v1.json) are committed. The frozen SQuAD sample was subsequently preflighted without generation. No model has been run on the new holdout.

- [ ] Register hypotheses, operating points, primary metrics, and a fixed comparison budget before new final evaluation.
- [ ] Treat previously inspected exploratory questions as development evidence; reserve untouched context groups for the next final evaluation.
- [ ] Audit answerability proportions, overlap, input-length exclusions, and correctness labels.
- [ ] Record all sample ids, data checksums, prompts, model revision, and software versions in each new run.

**Completion evidence:** a versioned protocol and disjoint manifests, with no threshold or model choices based on final labels.

## 2. Broaden prompting and confidence evaluation

- [x] Preflight the SQuAD holdout and freeze development selections: [checks and settings](planning/squad_preflight_v1.md). No holdout predictions yet.
- [x] Prepare a separate [AmbigQA pilot](planning/ambigqa_pilot_plan.md) using the authors' AmbigNQ light release. Score it separately from SQuAD and the existing AbstentionBench disambiguation scenario.

- [ ] Increase SQuAD sample sizes under the declared compute budget.
- [ ] Add another AbstentionBench scenario using its documented labeling and correctness rules.
- [ ] Compare operating points and attainable matched coverage; diagnose why the current risk constraint collapses coverage.
- [ ] Audit high-confidence errors and distinguish unsupported answers, paraphrase mismatches, ambiguity, and invalid outputs.

**Completion evidence:** reproducible run records, scenario-level tables and curves, and an annotated error audit. Describe coverage loss explicitly.

November 21: The separate 32-question AmbigQA pilot is complete, with source checks, eight scorer fixtures, 35 passing tests and 17 executed notebook cells. Format failures dominate; see the [raw outputs](results/ambigqa_pilot_v1.json). Edit-F1 and manual clarification quality are not evaluated.

- [x] Diagnose AmbigQA formatting on 16 training questions and reserve 64 fresh evaluation questions: [format study](planning/ambigqa_format_study.md).
- [ ] Review the format-study pull request with avv524 before generating answers on the new reserve.

## 3. Test LoRA choices and repeatability

- [ ] Compare a small predeclared adapter-rank and learning-rate grid using tuning data only.
- [ ] Repeat selected configurations across seeds 42, 43, and 44, if resources permit.
- [ ] Track trainable parameters, loss, runtime, and resource use alongside answer quality.
- [ ] Verify masking, frozen weights, class balance, and adaptation-induced changes in abstention.

**Completion evidence:** a decision log explaining which alternatives were measured, why one was selected, and which comparisons remain unaffordable. Do not label an untested setting optimal.

## 4. Quantify uncertainty and assess transfer

- [x] Implement and test paired context-group bootstrap intervals, with explicit handling of zero-coverage replicates: [historical audit](planning/uncertainty_audit_v1.md). This does not complete fresh evaluation or training-variability analysis.
- [ ] Report calibration, coverage, selective risk, unsupported-answer rate, abstention F1, and invalid-output rate separately.
- [ ] Evaluate frozen policies on the added scenario; distinguish transfer from benchmark-specific tuning.
- [ ] Run confidence-feature and prompting ablations while preserving the evaluation protocol.

**Completion evidence:** tested interval calculations, paired comparisons, and results that include negative findings and scenario limits.

## 5. Prepare the final defense and release

- [ ] Update the notebook's explanations and empirical conclusions to match executed runs.
- [ ] Recheck citations and keep experimental methods and results outside the literature-review-only PDF.
- [ ] Add author names when supplied.
- [ ] Execute the notebook from a clean environment and rerun all relevant checks.
- [ ] Publish a release package with checksums, reproducibility instructions, and an accurate limitations statement.

**Completion evidence:** every reported result traceable to a saved run, every important literature claim cited, and no unresolved correctness defect. Improvement is not a required result: a well-supported negative finding can complete the research question.

## Collaboration

GitHub collaborator `avv524` has write access. The format change was merged in PR #6. The next contribution adds uncertainty calculations for independent review; the AmbigQA protocol still needs review before fresh evaluation. No review or approval is claimed until it appears in the pull-request record. Earlier timetable entries in `planning/schedule.csv` are historical planning records and no longer trigger work.

## Commit and evidence rules

- Commit meaningful verified changes when requested, and open focused pull requests for collaborator review.
- Store new experiment records under `results/runs/`; preserve the committed exploratory evidence.
- Update this checklist and the proof record when evidence supports completion, rather than checking off intended work.
- Use actual commit times and report blockers or failed experiments. Do not manufacture results or empty commits.
- Keep the repository private and preserve user changes.

## November 26: development operating points

- [x] Diagnose the strict raw-confidence policy on saved policy-role predictions: [audit](planning/policy_diagnostics_v1.md). Preserve all historical thresholds and fresh holdouts.
- [ ] Review the next operating points before any fresh evaluation. The adaptive ranking is not covered by this diagnostic.

## December 2: adaptive development ranking

- [x] Reconstruct the historical adaptive estimator from tuning predictions, verify calibration settings and compare valid-answer development frontiers: [adaptive audit](planning/adaptive_policy_diagnostics_v1.md).
- [x] Add an executed diagnostic notebook and regression checks for fitting-role separation, evidence replay and output preservation. All 79 tests pass.
- [ ] Review operating points and the frozen evaluation protocol before fresh generation. Both adaptive rankings still fail the 10% empirical criterion with at least five answers; this contribution selects no new policy.
