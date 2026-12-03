# Submission guide

**Authors:** Amira, Victoria, and Vlad. These names replace Participant 0/1/2 in the order supplied by the team on December 3, 2026. [Named contributions](reports/README.md#team-contributions)

The experiments and supplementary evaluation are published on `main`. The course rubric has not been supplied, so the map below identifies available evidence without certifying compliance with unknown requirements. No further experiment is necessary merely to close a completed research question.

## Deliverables and evidence

This is a project coverage map, not a reconstruction of the course rubric. Match the exact wording and weighting of each course requirement to these artifacts before handing in the project.

| Project area | Deliverable | Evidence a reviewer can inspect |
|---|---|---|
| Research question and implementation | [Assignment notebook](notebooks/abstention_assignment.ipynb) | Task definitions, exercises, model interfaces and executed analysis |
| Literature review | [Six-page PDF](reports/literature_review.pdf), [LaTeX source](reports/literature_review/main.tex) | Named title page, contents, literature review and nine numerical references |
| Data and evaluation design | [Fixed protocol](planning/prompting_lora_v1.md), [data provenance](planning/data_provenance.json), [frozen IDs](planning/holdout_v1.json) | Pinned sources, grouped splits, prompts, metrics and declared limitations |
| Prompting and LoRA | [Results report](reports/prompting_lora_results.md), [saved summary](results/runs/prompting-lora-v1/summary.json) | 128 questions per dataset, adaptation and the coverage trade-off |
| Confidence and answerability | [Confidence report](reports/confidence_adaptive_results.md), [answerability report](reports/answerability_probe_results.md) | Distinct targets, calibration, transfer, equal-coverage comparisons and uncertainty |
| Clarification | [Controlled study](reports/clarification_results.md), [public-query study](reports/public_clarification_results.md) | Action decisions, question quality, final answers and equal turn budgets |
| Supplementary evaluation | [Metric study](reports/evaluation_metrics_results.md), [saved diagnostics](results/runs/evaluation-metrics-v1/summary.json) | Format sensitivity, trivial baselines and partial overlap, labeled post-hoc |
| Model-family robustness | [Comparison report](reports/multimodel_results.md), [registered model identities](planning/multimodel_v1.json) | Five new models, 2,560 saved predictions and paired intervals on the same questions |
| Beyond extractive QA | [Complementary evaluations](reports/benchmark_extensions_results.md), [frozen protocol](planning/benchmark_extensions_protocol_v1.md) | Five models on 64 math pairs, 48 AmbigQA queries and 64 IFEval prompts, plus a disclosed 16-problem math control |
| Reproducibility | [README commands](README.md), [proof record](PROOF_CHECK.md), [artifact hashes](planning/artifact_checksums.json) | Automated tests, notebook execution, source checks and replay commands |
| Presentation and team roles | [Defense deck](reports/project5_defense.pptx), [speaking guide](reports/defense_guide.md), [contributions](reports/README.md#team-contributions) | Three central findings, numerical evidence, limitations and named roles |

The literature-review PDF intentionally contains the review only. Experimental methods and results are in the notebook and linked reports. If the course requires one combined report, assemble these sections into the required format rather than presenting the literature review alone as the full experimental report.

## Final hand-in checklist

- [x] Add Amira, Victoria and Vlad to author and contribution information.
- [x] Commit and publish the experiment records, notebook, reports and slides. Commits `89bcdcd` and `4621605` record the research releases; this follow-up finalizes submission material.
- [x] Provide a deliverable map and a defense organized around three supported findings.
- [ ] Compare the map with the actual course rubric, including exact report format, mandatory experiments, page/slide limits and marking criteria. The rubric remains unavailable.
- [ ] Check course-specific author identifiers, group number, submission destination and deadline. None have been supplied.
- [ ] Submit the required files or repository link through the course's designated channel. Publishing to GitHub does not establish that the course submission has been made.

## Optional independent review

Two-person human clarification ratings remain pending. The [prepared workflow](planning/independent_clarification_review.md) can strengthen the question-quality analysis. The existing results describe their single-assistant review accurately. Treat independent ratings as required if the rubric demands human evaluation or the final claims rely on independent human validation. Blank sheets do not complete the review.
