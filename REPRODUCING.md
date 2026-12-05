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
