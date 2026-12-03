# Detecting Ambiguity and Unanswerable Questions with LLMs

**Authors:** Amira, Victoria and Vlad. [Submission guide](SUBMISSION.md) · [Contributions](reports/README.md#team-contributions) · [Defense guide](reports/defense_guide.md)

We built this programming assignment and evaluation around a question: when should a small language model answer, abstain, or ask for clarification? We compare prompting, confidence-based and adaptive abstention, and LoRA on SQuAD 2.0 and BBH Disambiguation, one AbstentionBench scenario. We then study clarification in controlled dialogues, on CLAMBER, and on AmbigQA, and add matched math problems and an instruction-following diagnostic.

We had to be careful about what counted as an improvement. Fewer unsupported answers can come with fewer useful answers, so we report coverage alongside error among returned answers and the rate of definitive answers on items that require abstention. We score answers against benchmark references using exact match or token F1. For clarification, we check whether the question resolves the ambiguity and compare final answers at equal turn budgets.

## Key findings

- On SQuAD 2.0, our LoRA model gave fewer definitive answers on unanswerable items under the abstention prompt: 91.3% before adaptation and 53.6% after. But overall answer coverage also fell from 92.2% to 58.6%. We read these together. [Prompting and LoRA results](reports/prompting_lora_results.md#held-out-results)
- BBH made over-abstention hard to overlook. On 98 questions whose templates were absent from prompt development, both the base 0.5B model and its LoRA version abstained on all 30 ambiguous items. They also gave zero correct answers on 68 answerable items. [BBH sensitivity check](reports/prompting_lora_results.md#bbh-sensitivity-to-prompt-development-overlap)
- On both datasets, token confidence ranked answer correctness better than the need to abstain. Our adaptive estimator did not consistently improve the risk-coverage trade-off. [Confidence and adaptive abstention](reports/confidence_adaptive_results.md)
- We checked what the clarifying questions actually asked. On the CLAMBER sample, none of the optional clarifications resolved the ambiguity in the qualitative review. On AmbigQA, all three selection strategies scored 2.08% exact match at 12 clarifications out of 48 questions. There were too few exact-match gains to tell the strategies apart. [Public-question results](reports/public_clarification_results.md)
- Output formatting mattered too. A supplementary BBH check recovered ten correct bare `B` outputs from the 1.5B model, taking correct answers from 19 to 29 out of 89 answerable questions. We keep strict scoring as the primary result. At the same AmbigQA budget, token F1 exposed small differences, but the paired interval did not establish a semantic-entropy advantage. [Evaluation diagnostics](reports/evaluation_metrics_results.md)
- We also checked an always-abstain baseline. It scored 53.9% on SQuAD's combined system accuracy, versus 42.2% for LoRA with abstention prompting. The action metrics and baselines help us see the cost of withholding useful answers. [Baselines and balanced action accuracy](reports/evaluation_metrics_results.md#action-selection-and-trivial-baselines)
- The five-model extension changes the BBH trade-off. With abstention prompting, the new checkpoints give 58 to 75 correct answers on 89 answerable items, versus 2 for the original base model, but also answer 25 to 39 of the 39 ambiguous items, versus 0. We keep answer quality and abstention decisions separate. [Model-family comparison](reports/multimodel_results.md)

## Roadmap

We track completed outcomes, remaining research, and acceptance criteria in [ROADMAP.md](ROADMAP.md).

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

We do not redistribute full datasets or model weights. We record the source URLs, data checksums, and a fixed model revision so the inputs can be checked. Inspect dataset-specific license and attribution requirements before reuse.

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

CUDA is the default; for a CPU comparison pass `--device cpu` consistently from pilot through generation. Each stage writes its own new artifact, so continue from the first missing stage after an interruption. We keep tuning, calibration, and policy selection distinct in the two `*-development.json` files. The paired `*-holdout.json` files retain the fixed 128 questions per dataset under both prompts, including raw and parsed responses, IDs, labels, token log-probabilities, and validity flags. `summary.json` checks their pairing and token confidence and reports paired intervals. Our BBH Disambiguation results cover one scenario with local exact-option scoring. The adapter weights live under `checkpoints/`, separate from the result JSON.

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

In the [follow-up summary](results/runs/qwen-size-bbh-v1/summary.json), 1.5B has better forced accuracy and option-order stability, but fewer correct abstentions under the abstention prompt. We saved both raw prediction files, the registration, and paired sentence-template intervals alongside the summary. We reused previously evaluated BBH questions here, so we treat this as an exploratory follow-up.

### Compare newer models and other families

We extend the same SQuAD and BBH comparison to Qwen3.5-0.8B, Gemma4-E2B-it, Phi-4-mini-instruct, SmolLM3-3B and Llama3.2-3B-Instruct. The [model manifest](planning/multimodel_v1.json) pins exact revisions and records total parameter counts. Gemma's E2B label, for example, describes an effective size while its stored weights contain about 5.1B parameters. The [results report](reports/multimodel_results.md) separates answer quality, action decisions and output failures.

Each completed model sees all 128 questions per dataset under both existing prompts, using its supplied chat template with extended thinking disabled. We keep the original short-answer budgets and strict scoring, retain failures in the denominator, and report paired intervals. These are exploratory checks on previously examined questions. Model size, training, precision and hardware differ; this comparison does not isolate an architecture effect or extend the LoRA finding.

Use the separate [model environment and replay commands](planning/multimodel_v1.md#running-locally). All five models run one at a time through native macOS MPS. Llama uses a public Unsloth mirror whose weight shards match Meta's official SHA-256 values; its mirror configuration and tokenizer are separately pinned. We chose the smaller Llama to fit this Mac, and the runner starts no hosted API calls.

From the project directory on macOS, create the inference environment outside the checkout, then use it for the generation commands in the protocol:

```sh
.venv/bin/python -m venv ../nlp-model-runtime/.venv
../nlp-model-runtime/.venv/bin/python -m pip install -r requirements-multimodel.txt
source ../nlp-model-runtime/.venv/bin/activate
```

### Evaluate math, clarification and instruction following

The [complementary evaluation report](reports/benchmark_extensions_results.md) takes the five models beyond our extractive QA and BBH comparison. We use 64 matched GSM8K problem pairs to separate numerical ability from recognizing missing quantities, repeat the existing 48-query AmbigQA clarification study, and run a separate 64-prompt IFEval diagnostic covering all 25 instruction types. The [frozen protocol](planning/benchmark_extensions_protocol_v1.md) explains the selection, different output budgets, strict numeric contract and unmodified official instruction checks. These are exploratory samples; the math adaptation and IFEval slice are not full official benchmark scores.

The math run was especially sensitive to the response procedure. On the same 16 complete problems, each model gave 0–1 valid correct numeric outputs under the original forced prompt, compared with 10–15 when calculations, a longer limit and final-number extraction were allowed. We keep both results and label the combined change as a post-pilot control. On AmbigQA, the paired intervals still do not establish a semantic-entropy advantage; strict IFEval prompt scores range from 56.25% to 79.69% on our selected 64 prompts.

Install the additional dependencies in the model environment and prepare checksum-verified sources. The preparer uses the AmbigQA author's mirror when the original server is unavailable; the recovered development file matches our earlier release byte-for-byte, and the same 48-query selection is checked.

```sh
python -m pip install -r requirements-benchmark-extensions.txt
python scripts/prepare_benchmark_extensions.py
python scripts/run_frozen_chat.py benchmark prepare --run-dir results/runs/benchmark-extensions-replay
for model_key in qwen35-08b gemma4-e2b phi4-mini smollm3-3b llama32-3b; do
  python scripts/run_frozen_chat.py benchmark run \
    --run-dir results/runs/benchmark-extensions-replay --model "$model_key" \
    --cache-dir ../nlp-model-cache --device mps
done
python scripts/run_benchmark_extensions.py verify \
  --run-dir results/runs/benchmark-extensions-replay \
  --output results/runs/benchmark-extensions-replay/summary.json
```

Use a new run directory to collect new outputs; completed exports cannot be overwritten. Interrupted runs resume from journals only when the code, sources, runtime and model files match the registration. The output cap is 128 tokens for math, 40 for AmbigQA and 2,048 for IFEval. IFEval retains the official checks on visible output and separately reports truncation. We do not combine its constraint score with QA accuracy.

To replay the committed results without loading model weights, use `verify --run-dir results/runs/benchmark-extensions-v1` after preparing the sources. The analysis environment needs `absl-py==2.5.1`, `nltk==3.10.4`, `langdetect==1.0.9`, `immutabledict==4.3.1` and `pyarrow==20.0.0` in addition to the ordinary project dependencies; PyTorch is needed only for new generations. All raw responses, available token scores, semantic-judge logits and registrations are saved in the run directory.

The observed math format failures motivated a separate [16-problem sensitivity control](planning/math_control_v1.md) for all five models. It allows calculations, increases the cap to 512 tokens and uses final-number extraction. This is a post-pilot check on reused problems; prompt, budget and parser change together. The original numeric-only outputs and scores remain available. The control is anchored to the committed numeric-only study, including when collecting new control responses. Run it in a new directory:

```sh
python scripts/run_frozen_chat.py control prepare --run-dir results/runs/math-control-replay
for model_key in qwen35-08b gemma4-e2b phi4-mini smollm3-3b llama32-3b; do
  python scripts/run_frozen_chat.py control run --run-dir results/runs/math-control-replay \
    --model "$model_key" --cache-dir ../nlp-model-cache --device mps
done
python scripts/run_math_control.py verify --run-dir results/runs/math-control-replay \
  --output results/runs/math-control-replay/summary.json
```

Replay the committed control with `verify --run-dir results/runs/math-format-control-v1`. The control needs the primary study's completed exports for its same-problem comparison. The [template execution note](planning/chat_template_execution_note.md) explains SmolLM3's native delimiters and the clock-only wrapper required for exact later-day generation replay. Its longer-prompt results do not evaluate missing-information recognition.

### One-turn clarification

For the [clarification study](reports/clarification_results.md), we compare answering, abstaining, and asking one free-text clarification on 24 new controlled sheets (96 distinct cases). We test both hidden intents of each ambiguous case. The simulator supplies the selected scope, and the model still has to find the answer in the note. See the [protocol](planning/clarification_protocol_v1.md) and [three-person contribution summary](reports/README.md#team-contributions).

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

We took the question-quality check to 32 CLAMBER rows, then compared token confidence, lexical entropy, and meaning-cluster entropy at equal question budgets on 48 AmbigQA rows. To replay this public follow-up, run from the project root with the pinned `$large` snapshot and the following data files. [Report](reports/public_clarification_results.md) · [Sample and scoring protocol](planning/public_clarification_protocol_v1.md)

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

We use the [paper-informed analysis](reports/evaluation_metrics_results.md) to separate action selection, output formatting and answer quality. We preserve all registered scores and add a strict/relaxed BBH diagnostic, always-answer/always-abstain action baselines, balanced action accuracy, action macro F1 and AmbigQA token F1 at equal inquiry budgets. These are post-hoc diagnostics on existing outputs, not a new held-out experiment.

With the original checksum-verified `disambiguation_qa.json` in `data/`, replay without model weights:

```sh
.venv/bin/python scripts/analyze_evaluation_metrics.py --verify results/runs/evaluation-metrics-v1/summary.json
.venv/bin/python scripts/analyze_evaluation_metrics.py --output results/runs/evaluation-metrics-replay/summary.json
```

We have prepared the [independent clarification review](planning/independent_clarification_review.md) workflow, which produces two blank, blinded rating sheets from the pinned CLAMBER source. Human ratings remain pending. Preparing the sheets does not complete the evaluation.

## Reproduce the exploratory comparison

After obtaining the three data files referenced in the notebook, install the model dependencies and run:

    .venv/bin/python scripts/run_research.py --data-dir data --per-split 64 --training-examples 256 --lora

The script downloads the pinned public Qwen2.5-0.5B-Instruct revision unless you pass a local snapshot with `--model-path`. It runs locally on CPU and requires no paid inference API. It saves each new run under `results/runs/` with a UTC timestamp. You can select a new file with `--output`; existing files are rejected before model loading. The committed `results/small_comparison.json` is preserved as historical evidence.

Our committed run used `--per-split 32 --training-examples 64 --input-tokens 1024 --lora`, seed 42, rank 8, and eight optimizer updates. Under the 10% empirical policy-risk criterion, no threshold qualified with at least five returned answers. The confidence policies therefore returned no answers: zero coverage. We do not count that as a useful reliable system, and this one small length-filtered sample cannot establish a general method ranking.

## Build the report

With TeX Live and latexmk installed, run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` from `reports/literature_review`. The checked distributed PDF is in the parent `reports` folder. The report contains published literature; methods and experimental results belong in the notebook.

## Proof-checking and limits

We checked the implementation as well as the results. The current project passed 139 automated tests, and we ran both notebooks in fresh Python 3.12 Jupyter kernels with model execution disabled (33 assignment cells and four policy-diagnostics cells). Our earlier scoring check matched the official SQuAD evaluator on 1,000 string pairs, for 2,000 matching scores. The [proof-check record](PROOF_CHECK.md) separates those historical checks from the current source, scoring-replay and notebook checks.

Our fixed comparison uses 128 questions per dataset, one checkpoint family and one LoRA seed. We include paired context-group intervals and an error review, but broader benchmarking, training variability, and clarification quality remain open research questions.

Run `scripts/verify_project.py` with the project Python to reproduce the numerical, notebook-schema, syntax, comment, and artifact-hash checks. Add `--data-dir data` to recheck the original data hashes, answer spans, sizes, and context splits. The detailed corrective audit is in [planning/commit_audit.md](planning/commit_audit.md).
