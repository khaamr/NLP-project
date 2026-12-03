# Detecting Ambiguity and Unanswerable Questions with LLMs

**Authors:** Amira, Victoria and Vlad. [Submission guide](SUBMISSION.md) · [Contributions](reports/README.md#team-contributions) · [Defense guide](reports/defense_guide.md)

A programming assignment and evaluation of when small language models should answer, abstain, or ask a clarifying question. The main comparison tests prompting, confidence-based and adaptive abstention, and LoRA on SQuAD 2.0 and BBH Disambiguation, one AbstentionBench scenario. Follow-up studies evaluate clarification in controlled dialogues, on CLAMBER, and on AmbigQA.

We compare answers against benchmark references using exact match or token F1. We report answer coverage alongside error among returned answers and the rate of definitive answers on items that require abstention. For clarification, we assess whether questions resolve the ambiguity and compare final answers at equal turn budgets.

## Key findings

- On SQuAD 2.0 with abstention prompting, LoRA reduced definitive answers on unanswerable items from 91.3% to 53.6%. Overall answer coverage fell from 92.2% to 58.6%. [Prompting and LoRA results](reports/prompting_lora_results.md#held-out-results)
- On 98 BBH questions whose templates were absent from prompt development, both the base 0.5B model and its LoRA version abstained on all 30 ambiguous items and gave zero correct answers on 68 answerable items. [BBH sensitivity check](reports/prompting_lora_results.md#bbh-sensitivity-to-prompt-development-overlap)
- On both datasets, token confidence ranked answer correctness better than the need to abstain. The adaptive estimator did not consistently improve the risk–coverage trade-off. [Confidence and adaptive abstention](reports/confidence_adaptive_results.md)
- On the CLAMBER sample, none of the optional clarifications resolved the ambiguity in the qualitative review. On AmbigQA, all three selection strategies scored 2.08% exact match at 12 clarifications out of 48 questions. The sample produced too few exact-match gains to distinguish the strategies. [Public-question results](reports/public_clarification_results.md)
- A supplementary BBH format check recovered ten correct bare `B` outputs from the 1.5B model, increasing correct answers from 19 to 29 out of 89 answerable questions. Strict scoring remains primary. At the same AmbigQA budget, token F1 revealed small differences whose paired interval did not establish a semantic-entropy advantage. [Evaluation diagnostics](reports/evaluation_metrics_results.md)
- Always abstaining scored 53.9% on SQuAD's combined system accuracy, versus 42.2% for LoRA with abstention prompting. The added action metrics and baselines expose the cost of withholding useful answers. [Baselines and balanced action accuracy](reports/evaluation_metrics_results.md#action-selection-and-trivial-baselines)

## Roadmap

See [ROADMAP.md](ROADMAP.md) for completed outcomes, remaining research, and acceptance criteria.

## Deliverables

- The [assignment notebook](notebooks/abstention_assignment.ipynb) contains exercises, theory, synthetic checks, and figures from the saved experiments. Model execution is opt-in.
- The [literature review PDF](reports/literature_review.pdf) contains six pages with a title page, table of contents, and nine references.
- `reports/literature_review/main.tex`: the complete LaTeX source. The title page names Amira, Victoria and Vlad.
- [Experiment reports and team contributions](reports/README.md) · [Defense slides](reports/project5_defense.pptx) · [Fixed comparison outputs](results/runs/prompting-lora-v1/summary.json).
- `PROOF_CHECK.md` and `planning/verification.json`: checks actually performed and their limits.
- `results/engineering_pilot.json`: raw outputs and checks from local inference and a two-update LoRA smoke test.
- `results/small_comparison.json`: a real exploratory comparison using 32 questions in each development role, 32 evaluation questions per dataset, and 64 LoRA training examples. It includes raw predictions, ids, correctness labels, confidence vectors, calibration settings, metrics, losses, and limitations.

## Run the assignment

Use Python 3.12 in an isolated environment. From the project directory, create `.venv` with `python3.12 -m venv .venv`, then run `.venv/bin/python -m pip install -r requirements.txt`. Run the checks with `.venv/bin/python -m unittest discover -s tests -v`.

Open the notebook in a Jupyter-capable editor using this environment. If needed, register it with `.venv/bin/python -m ipykernel install --user --name nlp-abstention`. Downloads and model execution are off by default. Set `download_data = True` or point `NLP_DATA_DIR` to the existing dataset files. Install `requirements-models.txt` before enabling model cells. Versions are pinned for reproducibility, not because they are the newest releases.

Full datasets and model weights are not redistributed. Source URLs, data checksums, and a fixed model revision are recorded. Inspect dataset-specific license and attribution requirements before reuse.

## Run the fixed prompting and LoRA comparison

Use the [fixed protocol](planning/prompting_lora_v1.md). Put the checksum-verified [source files](planning/data_provenance.json) in `data/` and download the pinned [Qwen snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). Qwen's [Kaggle copy of the weight file](https://www.kaggle.com/api/v1/models/qwen-lm/qwen2.5/transformers/0.5b-instruct/1/download/model.safetensors) yields the identical SHA-256 and can be placed beside the pinned Hugging Face configuration and tokenizer files if the model CDN is unavailable. The runner verifies the model weights, tokenizer files, data and ordered sample IDs before use.

On Windows with a working CUDA PyTorch 2.6 installation, the following setup reuses that build and keeps new packages in the project environment. Use new run and adapter directories for a new registration.

```powershell
python -X utf8 -m venv --system-site-packages .venv
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m pip install -r requirements-models.txt
& $python -X utf8 scripts/verify_project.py --data-dir data

$snapshot = 'path/to/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
$pilot = 'results/runs/development-bbh-prompt-replay'
$run = 'results/runs/prompting-lora-replay'
$adapter = 'checkpoints/prompting-lora-replay'
$fixedArgs = @('--snapshot', $snapshot, '--run-dir', $run)
& $python -X utf8 scripts/run_fixed_evaluation.py pilot --snapshot $snapshot --run-dir $pilot
& $python -X utf8 scripts/run_fixed_evaluation.py register @fixedArgs --pilot-record "$pilot/prompt-pilot.json"
& $python -X utf8 scripts/run_fixed_evaluation.py develop @fixedArgs --model base
& $python -X utf8 scripts/run_fixed_evaluation.py train @fixedArgs --adapter-dir $adapter
& $python -X utf8 scripts/run_fixed_evaluation.py develop @fixedArgs --model lora --adapter-dir $adapter
& $python -X utf8 scripts/run_fixed_evaluation.py evaluate @fixedArgs --model base
& $python -X utf8 scripts/run_fixed_evaluation.py evaluate @fixedArgs --model lora --adapter-dir $adapter
& $python -X utf8 scripts/summarize_fixed_evaluation.py --run-dir $run
& $python -X utf8 scripts/analyze_fixed_policies.py --run-dir $run
```

CUDA is the default; for a CPU comparison pass `--device cpu` consistently from pilot through generation. Each stage writes its own new artifact, so continue from the first missing stage after an interruption. The two `*-development.json` files contain the distinct tuning, calibration, and policy roles. The paired `*-holdout.json` files contain the fixed 128 questions per dataset under both prompts, with raw and parsed responses, IDs, labels, token log-probabilities, and validity flags. `summary.json` verifies their pairing and token confidence and reports paired intervals. BBH Disambiguation is one scenario with local exact-option scoring. The adapter weights live under `checkpoints/`, separate from the result JSON.

The [prompting and LoRA report](reports/prompting_lora_results.md) documents the experiment. The [policy replay](planning/fixed_policy_v1.md) adds calibration and risk–coverage diagnostics in `policy-summary.json`. For further policy analysis, join each export's rows to the verified sources by `id`; `records` is keyed by development role or holdout dataset, then by prompt. Use the `forced` records as candidate inputs and `correct` as the calibration target. `should_abstain` is the distinct benchmark label for abstention. A candidate is eligible for threshold selection only if `accepted` is true. The existing eligibility-aware frontier in `abstention_policy_audit.py` applies this mask before counting returned answers.

The [confidence and adaptive-policy report](reports/confidence_adaptive_results.md) compares correctness with the abstention label, adds paired intervals, and checks whether replacing the context features with output-only features helps. Recompute these supplementary diagnostics from the saved responses with a new output path:

```powershell
& $python -X utf8 scripts/analyze_policy_diagnostics.py --run-dir $run --output results/runs/policy-diagnostics-replay/diagnostics.json
```

### BBH checkpoint-size follow-up

The [follow-up protocol](planning/bbh_model_size_v1.md) compares 0.5B and 1.5B on the same BBH inputs and adds a paired option-order check. Obtain the [pinned 1.5B snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). The [official Qwen Kaggle weight file](https://www.kaggle.com/api/v1/models/qwen-lm/qwen2.5/transformers/1.5b-instruct/1/download/model.safetensors) has the same SHA-256. Use the primary run's environment and registration:

```powershell
$large = 'path/to/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
& $python -X utf8 scripts/compare_bbh_model_sizes.py --small-snapshot $snapshot --large-snapshot $large --parent-run $run --run-dir results/runs/qwen-size-bbh-replay
```

The [follow-up summary](results/runs/qwen-size-bbh-v1/summary.json) records better forced accuracy and option-order stability for 1.5B, with fewer correct abstentions under the abstention prompt. Both raw prediction files, the registration, and paired sentence-template intervals are saved alongside it. The follow-up reuses previously evaluated BBH questions, so it is exploratory.

### One-turn clarification

The [clarification study](reports/clarification_results.md) compares answering, abstaining, and asking one free-text clarification on 24 new controlled sheets (96 distinct cases). It tests both hidden intents of each ambiguous case. The simulator provides the selected scope, leaving the model to find the answer in the note. See the [protocol](planning/clarification_protocol_v1.md) and [three-person contribution summary](reports/README.md#team-contributions).

Using the pinned `$snapshot` and `$large` directories above, prepare a new run before evaluating it:

```powershell
$dialogueRun = 'results/runs/clarification-replay'
$dialogueArgs = @('--run-dir', $dialogueRun, '--small-snapshot', $snapshot, '--large-snapshot', $large)
& $python -X utf8 scripts/run_clarification.py prepare @dialogueArgs
& $python -X utf8 scripts/run_clarification.py run @dialogueArgs
& $python -X utf8 scripts/run_clarification.py verify --run-dir $dialogueRun
```

Use `--split development` with `prepare` for the separate smoke test. To replay scoring without model weights, run `scripts/run_clarification.py verify --run-dir results/runs/clarification-v1` against the saved dialogues. The experiment needs no new training or outside user-model API. The separate [question review](results/runs/clarification-question-review-v1/audit.json) is reproduced by `scripts/audit_clarification_questions.py` using the saved annotations and actual `ASK` turns.

### Clarification on public questions

The public follow-up checks question quality on 32 CLAMBER rows and compares token confidence, lexical entropy, and meaning-cluster entropy at equal question budgets on 48 AmbigQA rows. Run from the project root with the pinned `$large` snapshot and the following data files. [Report](reports/public_clarification_results.md) · [Sample and scoring protocol](planning/public_clarification_protocol_v1.md)

- Use `scripts/prepare_ambigqa.py --cache-dir data/ambigqa` to get the verified AmbigNQ files.
- Save the pinned CLAMBER release file as `data/public-clarification/clamber_benchmark.jsonl`. The runner verifies the SHA-256. [Source file](https://raw.githubusercontent.com/zt991211/CLAMBER/26ab703196cb3636e1238db33f765b0b83737e5b/clamber_benchmark.jsonl)

```powershell
$publicRun = 'results/runs/public-clarification-replay'
& $python -X utf8 scripts/run_public_clarification.py prepare --run-dir $publicRun --snapshot $large
& $python -X utf8 scripts/run_public_clarification.py run --run-dir $publicRun --snapshot $large
& $python -X utf8 scripts/run_public_clarification.py verify --run-dir $publicRun
```

Replay the BBH template sensitivity from the original predictions and prompt pilot using `scripts/audit_bbh_template_overlap.py --output results/runs/bbh-template-replay/audit.json`. The reported diagnostic filters previously seen sentence templates from the evaluated questions. [BBH results](reports/prompting_lora_results.md#bbh-sensitivity-to-prompt-development-overlap)

## Replay the supplementary evaluation metrics

The [paper-informed analysis](reports/evaluation_metrics_results.md) separates action selection, output formatting and answer quality. It preserves all registered scores and adds a strict/relaxed BBH diagnostic, always-answer/always-abstain action baselines, balanced action accuracy, action macro F1 and AmbigQA token F1 at equal inquiry budgets. These are post-hoc diagnostics, not a new held-out experiment.

With the original checksum-verified `disambiguation_qa.json` in `data/`, replay without model weights:

```sh
.venv/bin/python scripts/analyze_evaluation_metrics.py --verify results/runs/evaluation-metrics-v1/summary.json
.venv/bin/python scripts/analyze_evaluation_metrics.py --output results/runs/evaluation-metrics-replay/summary.json
```

The [independent clarification review](planning/independent_clarification_review.md) can prepare two blank, blinded rating sheets from the pinned CLAMBER source. Human ratings remain pending; preparation is not a completed evaluation.

## Reproduce the exploratory comparison

After obtaining the three data files referenced in the notebook, install the model dependencies and run:

    .venv/bin/python scripts/run_research.py --data-dir data --per-split 64 --training-examples 256 --lora

The script downloads the pinned public Qwen2.5-0.5B-Instruct revision unless you pass a local snapshot with `--model-path`. It runs locally on CPU and requires no paid inference API. It saves each new run under `results/runs/` with a UTC timestamp. You can select a new file with `--output`; existing files are rejected before model loading. The committed `results/small_comparison.json` is preserved as historical evidence.

The committed run used `--per-split 32 --training-examples 64 --input-tokens 1024 --lora`, seed 42, rank 8, and eight optimizer updates. The 10% empirical policy-risk criterion found no qualifying threshold with at least five returned answers, so the confidence policies had zero coverage. This is not proof of a useful reliable system. One small length-filtered sample cannot establish a general method ranking.

## Build the report

With TeX Live and latexmk installed, run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` from `reports/literature_review`. The checked distributed PDF is in the parent `reports` folder. The report contains published literature; methods and experimental results belong in the notebook.

## Proof-checking and limits

The current project passed 112 automated tests and both notebooks ran in fresh Python 3.12 Jupyter kernels with model execution disabled (28 assignment cells and four policy-diagnostics cells). The earlier scoring check matched the official SQuAD evaluator on 1,000 string pairs, for 2,000 matching scores. The [proof-check record](PROOF_CHECK.md) distinguishes historical checks from the current source, scoring-replay and notebook checks.

The fixed comparison uses 128 questions per dataset, one checkpoint family and one LoRA seed. The report includes paired context-group intervals and an error review. Broader benchmarking, training variability, and clarification quality remain open research questions.

Run `scripts/verify_project.py` with the project Python to reproduce the numerical, notebook-schema, syntax, comment, and artifact-hash checks. Add `--data-dir data` to recheck the original data hashes, answer spans, sizes, and context splits. The detailed corrective audit is in [planning/commit_audit.md](planning/commit_audit.md).
