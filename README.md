# Detecting Ambiguity and Unanswerable Questions with LLMs

A complete NLP programming assignment and reference implementation, with a literature-review PDF and LaTeX source. Compare prompting, confidence-based abstention, an adaptive correctness estimator, and LoRA using SQuAD 2.0 and the disambiguation scenario used by AbstentionBench.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for completed outcomes, remaining research, and acceptance criteria.

## Deliverables

- `notebooks/abstention_assignment.ipynb`: 43 cells, 19 exercises, theory, decision rationales, hyperparameter alternatives, synthetic checks, real exploratory results, Plotly white-theme plots, and final validation. All 19 code cells were executed in Jupyter with the research switches off; real model runs are recorded separately.
- `reports/literature_review.pdf`: six pages containing a title page, table of contents, literature review only, and nine numerical references.
- `reports/literature_review/main.tex`: the complete LaTeX source. Author names have not been supplied and are left unspecified.
- `PROOF_CHECK.md` and `planning/verification.json`: checks actually performed and their limits.
- `results/engineering_pilot.json`: raw outputs and checks from local inference and a two-update LoRA smoke test.
- `results/small_comparison.json`: a real exploratory comparison using 32 questions in each development role, 32 evaluation questions per dataset, and 64 LoRA training examples. It includes raw predictions, ids, correctness labels, confidence vectors, calibration settings, metrics, losses, and limitations.

## Run the assignment

Use Python 3.12 in an isolated environment. From the project directory, create `.venv` with `python3.12 -m venv .venv`, then run `.venv/bin/python -m pip install -r requirements.txt`. Run the checks with `.venv/bin/python -m unittest discover -s tests -v`.

Open the notebook in a Jupyter-capable editor using this environment. If needed, register it with `.venv/bin/python -m ipykernel install --user --name nlp-abstention`. Downloads and model execution are off by default. Set `download_data = True` or point `NLP_DATA_DIR` to the existing dataset files. Install `requirements-models.txt` before enabling model cells. Versions are pinned for reproducibility, not because they are the newest releases.

Full datasets and model weights are not redistributed. Source URLs, data checksums, and a fixed model revision are recorded. Inspect dataset-specific license and attribution requirements before reuse.

## Run the real comparison

After obtaining the three data files referenced in the notebook, install the model dependencies and run:

    .venv/bin/python scripts/run_research.py --data-dir data --per-split 64 --training-examples 256 --lora

The script downloads the pinned public Qwen2.5-0.5B-Instruct revision unless you pass a local snapshot with `--model-path`. It runs locally on CPU and requires no paid inference API. It saves each new run under `results/runs/` with a UTC timestamp. You can select a new file with `--output`; existing files are rejected before model loading. The committed `results/small_comparison.json` is preserved as historical evidence.

The committed run used `--per-split 32 --training-examples 64 --input-tokens 1024 --lora`, seed 42, rank 8, and eight optimizer updates. The 10% empirical policy-risk criterion found no qualifying threshold with at least five returned answers, so the confidence policies had zero coverage. This is not proof of a useful reliable system. One small length-filtered sample cannot establish a general method ranking.

## Build the report

With TeX Live and latexmk installed, run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` from `reports/literature_review`. The checked distributed PDF is in the parent `reports` folder. The report contains published literature; methods and experimental results belong in the notebook.

## Proof-checking and limits

The initial release passed 21 automated tests. The corrective audit added five regression tests for output preservation and token-budget selection; all 26 passed. Scoring matched the official SQuAD evaluator on 1,000 string pairs, for 2,000 matching scores. All supplied SQuAD answer offsets were checked, normalized contexts were disjoint across train/development and internal partitions, and all ordinary notebook cells executed in a fresh Jupyter kernel. All six PDF pages were rendered and inspected, and all nine citation keys resolved.

Broader benchmark scenarios, larger samples, multiple seeds, hyperparameter comparisons, semantic error auditing, and context-group uncertainty intervals remain substantive research tasks. This repository provides a complete assignment and a checked small-scale implementation; it does not claim a full benchmark study or a deployment guarantee.

Run `.venv/bin/python scripts/verify_project.py` to reproduce the numerical, notebook-schema, syntax, comment, and artifact-hash checks. Add `--data-dir data` to recheck the original data hashes, answer spans, sizes, and context splits. The detailed corrective audit is in [planning/commit_audit.md](planning/commit_audit.md).


## AmbigQA pilot

The separate [AmbigQA pilot](planning/ambigqa_pilot_plan.md) now has a verified downloader, data loader, fixed 32-question sample, pinned authors' answer scorer, raw outputs, and a notebook section with Plotly summaries. Run `python scripts/prepare_ambigqa.py --cache-dir /tmp/ambigqa-data`, then follow the pilot plan. The updated suite has 35 passing tests; the official scorer also passed eight known-score fixtures. All 17 ordinary notebook code cells executed successfully.

This pilot is a negative engineering finding: only 11 of 32 baseline responses met its JSON format, and no interpretation response met the declared list format. Invalid outputs score zero in the operational mean. These small, question-only results do not establish a method ranking. Edit-F1 and manual clarification quality remain untested. The original SQuAD and AbstentionBench evidence and reserved holdouts remain unchanged.

## Format examples

The [training-only format study](planning/ambigqa_format_study.md) adds two training demonstrations while keeping the original parser and historical results unchanged. On 16 other training questions, valid one-answer lists rose from 6 to 15 and valid interpretation lists from 0 to 11. These counts measure format validity, not answer quality. Sixty-four fresh evaluation questions are reserved and remain untested. The change is proposed for independent review by GitHub collaborator avv524.

## Uncertainty audit

The [paired context-group audit](planning/uncertainty_audit_v1.md) adds exploratory intervals to the historical comparison without running a model or changing thresholds. Source-verified decisions reproduce every saved point estimate. The report uses 5,000 paired draws, counts undefined denominators explicitly, and includes Plotly notebook figures. All 54 tests pass and all 19 ordinary notebook code cells executed. Lower unsupported-answer rates must be considered alongside lost coverage and selective risk. The fresh holdouts remain untested; Vlad (`avv524`) is requested to review the calculations and the next evaluation protocol.

## Development policy diagnosis

The [policy notebook](notebooks/policy_diagnostics.ipynb) adds three exercises and two Plotly graphs explaining the strict policy’s zero coverage. On the 32 saved policy-selection questions, the lowest attainable risk with at least five answers is 37.5% for base and 30.0% for LoRA. Neither meets 10%. See [the audit](planning/policy_diagnostics_v1.md). These are retrospective development findings; no new policy or evaluation claim is adopted.

The [adaptive follow-up](planning/adaptive_policy_diagnostics_v1.md) reconstructs the existing estimator from tuning predictions and reproduces its historical calibration settings. Both adaptive rankings still fail the 10% criterion; each reaches a minimum 28.6% error rate with seven answers on the saved policy sample. Adaptive coverage is lower than raw-confidence coverage at some looser budgets. The [executed notebook](notebooks/adaptive_policy_diagnostics.ipynb) shows the paired frontiers and counts. All 79 tests pass; fresh evaluation remains pending.
