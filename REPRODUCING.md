# Reproducing the project

Use Python 3.12 and the three setup commands in the [README](README.md#read-and-reproduce). The ordinary environment checks saved artifacts without downloading models. Open the notebooks with this environment; data downloads and model execution are opt-in.

## Replay saved results

Some registrations hash their protocol Markdown as well as code. The current pages are shorter summaries. The helper below exports the original source revision `58e5f91` to a temporary directory, links the local `data/` cache, and runs its unchanged checker. It preserves the saved registrations and leaves the working tree's results untouched. Use a full Git clone containing that revision.

Put the checksum-verified sources in `data/` using the [provenance records](planning/data_provenance.json). For the extended suite, install its analysis dependencies and prepare sources:

```sh
.venv/bin/python -m pip install -r requirements-replay.txt
.venv/bin/python scripts/prepare_benchmark_extensions.py
.venv/bin/python scripts/replay_registered.py scripts/run_multimodel.py summarize --run-dir results/runs/multimodel-v1 --require-all --verify
.venv/bin/python scripts/replay_registered.py scripts/run_benchmark_extensions.py verify
.venv/bin/python scripts/replay_registered.py scripts/run_math_control.py verify
```

Pass another original `scripts/name.py` and its arguments to replay other registered checks. Relative paths refer to the temporary copy; use absolute paths for an output you want to retain. The linked data cache is shared, so preparation commands may add files there. Source hashes are still enforced. No weights or GPU are needed for the score checks above.

## Replay the training-size extension

From the repository root, run:

```sh
.venv/bin/python scripts/verify_sft_results.py
```

The [analysis notebook](notebooks/sft_robustness.ipynb) reads the saved results without GPU or model downloads. For optional reference rescoring, provide the three checksum-verified SQuAD/BBH files in `data/` and use `--data-dir data`. The [run README](results/runs/sft-robustness-v1/README.md) identifies the original full archive and executed Colab notebook. The historical Colab notebook uses the original source archive, a GPU and a new Drive output directory; its environment is recorded in `experiment_config.json`. Do not rerun it into existing output paths. The current report does not claim that Colab execution was repeated in the local Python 3.12 environment.

The [overlap audit](results/runs/sft-robustness-v1/integration_audit.json) and post-hoc article bootstrap can be replayed with `python scripts/audit_sft_overlap.py --data-dir data` after downloading the original SQuAD development file.

## Generate new responses

Use a separate Python 3.12 environment with [requirements-multimodel.txt](requirements-multimodel.txt), plus [requirements-benchmark-extensions.txt](requirements-benchmark-extensions.txt) for math, AmbigQA and IFEval. Download only the pinned revisions in the [model manifest](planning/multimodel_v1.json), check the model licenses, and run one model at a time. Our five-model runs used native MPS/bfloat16 on a 24 GB Mac; the original Qwen runs used CUDA/float32.

Follow the [original generation commands](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/README.md#compare-newer-models-and-other-families) in a separate checkout of the registered revision. Use new run directories. For date-dependent prompts, use `scripts/run_frozen_chat.py`; the [template note](planning/chat_template_execution_note.md) explains why. The original LoRA workflow and exploratory CPU run are also recorded in that README. Do not overwrite historical exports or select retries by answer quality.

The full training-data audit additionally needs the original SQuAD training file, which is absent from the current cache. `scripts/verify_project.py --data-dir data` requires that file. Historical checks are distinguished in [PROOF_CHECK.md](PROOF_CHECK.md).

## Preference study

From the repository root, with the project environment activated:

```sh
python -m pip install -r requirements-preference-analysis.txt
python scripts/verify_preference_addon.py
python scripts/plot_preference_extension.py --output ../preference-figures
```

Use a new directory for the plots. For the complete saved-record replay, obtain the original team export `NLP-preference-results-both-models-v1.zip` (the external archive with all 18 adapters) from the team. It is not bundled with the repository. Extract it outside Git and run:

```sh
python scripts/audit_preference_release.py --run-dir /path/to/NLP-preference-extension-audited-v1 --output /path/to/new-audit-directory
```

This export contains `NLP-preference-extension-audited-v1/` at its root. It differs from the project-shaped archive used by `verify_preference_addon.py --archive` in the original reproduction guide. The replay checks the stored predictions, labels, training artifacts and statistical summaries. It does not independently rescore the original dataset or rerun inference. The original [training instructions](reports/preference_extension_reproduction.md) and [registered protocol](planning/preference_extension_v1.md) describe the GPU workflow. Keep external archives and weights outside Git.

## Trained adapters and policies

The [Hugging Face release](https://huggingface.co/llm-abstention-research/abstention-study) stores LoRA adapters, abstention policies and selected numerical results outside Git. The [recorded snapshot](https://huggingface.co/llm-abstention-research/abstention-study/tree/3e8387981b6bc2a380833804f0bf3d681a82df39) contains 135 files, including 31 adapter weight files: 18 preference optimization, one prompting/LoRA, three SFT replication and nine SFT robustness/scaling (three seed runs, four development scaling runs and two independent evaluation runs). The count is from the file inventory at that revision, not a claim that all weights were independently reloaded. The repository is private; reviewers need explicit access. Authenticate using a read token for an authorized account and do not commit credentials.

| Artifacts | Location |
|---|---|
| Preference optimization | [adapters/preference-optimization](https://huggingface.co/llm-abstention-research/abstention-study/tree/main/adapters/preference-optimization) |
| SFT robustness and training scaling | [adapters/sft-robustness](https://huggingface.co/llm-abstention-research/abstention-study/tree/main/adapters/sft-robustness) |
| Prompting and LoRA | [adapters/prompting-lora-v1](https://huggingface.co/llm-abstention-research/abstention-study/tree/main/adapters/prompting-lora-v1) |
| SFT replication | [adapters/sft-replication-v1](https://huggingface.co/llm-abstention-research/abstention-study/tree/main/adapters/sft-replication-v1) |
| Abstention policies | [policies](https://huggingface.co/llm-abstention-research/abstention-study/tree/main/policies) |
| Numerical results | [results](https://huggingface.co/llm-abstention-research/abstention-study/tree/main/results) |

Install the model dependencies in a separate environment using `python -m pip install -r requirements-models.txt`. Authenticate with `huggingface-cli login` (the CLI supplied by the pinned Hub version), then list the files at the recorded release revision:

```python
from huggingface_hub import HfApi

repo = "llm-abstention-research/abstention-study"
api = HfApi()
revision = "3e8387981b6bc2a380833804f0bf3d681a82df39"
files = api.list_repo_files(repo, revision=revision)
print(revision)
print("\n".join(files))
```

For example, load the released 1.5B seed-42 SFT adapter using its portable configuration. Use the same fixed revision for subsequent downloads.

```python
from pathlib import Path
import json
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

subdir = "adapters/preference-optimization/1.5b/seed-42/sft/adapter"
folder = Path(snapshot_download(repo, revision=revision,
                                allow_patterns=[subdir + "/*"])) / subdir
config = json.loads((folder / "adapter_config.json").read_text())
base = config["base_model_name_or_path"]
base_revision = config["revision"]
tokenizer = AutoTokenizer.from_pretrained(base, revision=base_revision)
model = AutoModelForCausalLM.from_pretrained(base, revision=base_revision)
model = PeftModel.from_pretrained(model, folder).eval()
```

Select other adapters from their actual directories and use the matching base model and revision. Policy files belong to their own experimental configurations and must not be applied interchangeably across models or splits. Loading weights is not a rerun of the training or evaluation. The Hub release does not replace the full historical preference export required for `audit_preference_release.py`; use that export for the complete saved-record audit until its complete contents are independently verified on the Hub.

## QuAC/LTT

The [supplementary summary](reports/full_ltt_results.md) and [saved runs](results/runs/full-ltt-v1/README.md) describe the two completed runs. From the repository root, run `python scripts/verify_ltt_saved.py` with the ordinary analysis dependencies. This checks both record manifests, registered IDs, finite-population and i.i.d. p-values and Holm adjustments from saved calibration counts, the full-abstention fallback and overlapping candidate texts. It does not reconstruct counts from original passages or rerun inference.

The [frozen CUDA source snapshot](reproducibility/full-ltt-v1-cuda-source.zip) contains the original runner, pinned analysis requirements and the historical records needed to reconstruct the prior-source exclusions. Extract it into a separate directory outside the current checkout; do not overlay its files on the current project. The archive contains historical code and records, not model weights or raw dataset files. Its manifest records the original source hashes. The exact MPS runner differs and is not supplied.

For example, on Windows CMD, from the project root (use new empty extraction directories):

```cmd
mkdir "..\ltt-cuda-source"
tar -xf "reproducibility\full-ltt-v1-cuda-source.zip" -C "..\ltt-cuda-source"
mkdir "..\ltt-cuda-records"
tar -xf "results\runs\full-ltt-v1\archived-cuda\NLP-full-ltt-results-v1-partial-1.5b.zip" -C "..\ltt-cuda-records"
cd /d "..\ltt-cuda-source"
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-full-ltt.txt
```

Install a device-compatible PyTorch in that isolated environment. With the checksum-verified source datasets available (the runner downloads missing sources), the original CUDA source supports:

```cmd
.venv\Scripts\python.exe scripts/run_full_ltt.py verify --model 1.5b --output "..\ltt-cuda-records\NLP-full-ltt-results-v1"
```

The full source-level replay has not been repeated during this release update. For fresh inference use a new output directory and the original `prepare`, `learn`, `calibrate` and `test` stages in order; do not write into the archived runs. The archived CUDA runner supports CPU and CUDA, not MPS.

## Notebook execution records

The notebooks in `notebooks/` have different roles. `abstention_assignment.ipynb`, `policy_diagnostics.ipynb` and `sft_robustness.ipynb` retain saved outputs. `preference_extension.ipynb` is the registered GPU launch template, not an executed result notebook. Its default configuration is a 1.5B seed-42 pilot; set `PILOT_ONLY = False` and `RUN_SMALL_MODEL = True` for the complete two-model, three-seed comparison, following the original source and run-directory instructions in [the preference reproduction guide](reports/preference_extension_reproduction.md).

The original [preference Colab record](results/runs/preference-extension-v1/colab_execution.ipynb) and [SFT Colab record](results/runs/sft-robustness-v1/colab_execution.ipynb) preserve their original code and saved outputs. The preference record contains outputs from multiple sessions, missing execution counts, and a failed attempt to rerun joint-policy analysis into an existing output directory. The SFT record contains nonsequential execution counts. These historical records depend on their original source snapshots and Colab paths; they are not claimed to run top to bottom from the current checkout. The registered training scripts and instructions above remain the entry points for new GPU runs. Saved-result verification is separate from fresh model inference and retraining.
