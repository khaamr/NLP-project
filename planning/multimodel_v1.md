# Five small models across model families

We extend the Qwen2.5 experiment to ask whether its abstention and coverage problems also appear in other models. The five selected checkpoints are frozen in [the model manifest](multimodel_v1.json): Qwen3.5-0.8B, Gemma4-E2B-it, Phi-4-mini-instruct, SmolLM3-3B and Llama3.2-3B-Instruct. All run locally, one at a time. We chose the smaller Llama after checking the Mac's 24 GB memory limit; the roughly 109B-parameter Llama4 Scout is outside this comparison. Gemma4 supplies a current-generation model while the suite stays within local resource limits.

For Llama3.2, use the public Unsloth mirror at its frozen revision. Both safetensors shard SHA-256 values match the official Meta repository's public LFS metadata at the recorded upstream revision. The runner verifies those values before generation. The mirror's configuration and tokenizer are separately frozen and hashed; they are not claimed to be byte-identical to Meta's configuration. The mirror retains the [Llama3.2 license](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct). The other four checkpoints come from their developers' repositories.

## Fixed comparison

- Reuse all 128 SQuAD 2.0 and 128 BBH question IDs from the original frozen holdout, in the same order. Check the original source hashes before registration and scoring. These questions have already been examined, so this is an exploratory extension, not a fresh held-out test.
- Run the existing forced-answer and abstention prompts. Keep the three BBH demonstrations and the exact scoring contract. Use each frozen checkpoint's supplied chat template with `enable_thinking=False` and `date_string="03 Dec 2026"`; save rendered input hashes and lengths before generation. Freezing the date prevents Llama's template from silently inserting a different date on a later rerun. This compares direct-answer behavior under a shared short-answer contract, not each model's best reasoning performance.
- Use greedy decoding, a 2,048-token input limit and 32 generated tokens, seed 42, no quantization and no fine-tuning. Never truncate inputs. Overbudget inputs, empty outputs, generation-limit failures and malformed BBH answers stay in the denominator as invalid outputs. Keep the registered strict scores primary; show bare-A/B normalization separately.
- Use one model at a time. Register the actual device, precision, package versions, attention implementation, complete snapshot hashes, prompt hashes and code before collecting its predictions. Keep the original CUDA/float32 Qwen2.5 results unchanged. New Mac results use MPS with bfloat16 unless explicitly registered otherwise. Hardware, precision, parameter counts and training all differ; this cannot isolate the effect of architecture or model generation. Do not rank speed against the historical GPU run.
- Save raw text, token IDs, transition log probabilities, input/output lengths and failure flags. A row journal permits restart only at the next missing row, with the same registration and runtime. Incomplete runs are labeled incomplete and cannot be reported as five completed models.

## Analysis

For each dataset and prompt, report coverage, selective risk (undefined at zero coverage), definitive answers on unanswerable items, exact match across all answerable items, SQuAD answerable token F1, invalid-output rate, balanced action accuracy, and the always-abstain baseline. Add the existing strict/relaxed BBH diagnostic without rewriting raw outputs or primary scores.

Use the existing paired whole-group bootstrap with 5,000 resamples, seed 42 and 95% percentile intervals. SQuAD groups are passages; BBH groups collapse sentence templates with pronoun variants. Compare each new model with the original unadapted Qwen2.5-0.5B under the same prompt, and compare abstention versus forced answering within each new model. These are exploratory intervals across multiple comparisons, not multiplicity-adjusted confirmatory tests. Keep answer quality separate from the action decision; an always-abstain system can score well on combined accuracy.

We do not transfer the Qwen2.5 LoRA adapter or confidence thresholds to these models. This extension cannot establish that the LoRA effect generalizes. It also does not repeat the clarification experiment. Model quality is an empirical question here; newer releases are not assumed to be better at abstention.

## Running locally

Use a separate Python 3.12 environment with [requirements-multimodel.txt](../requirements-multimodel.txt). The historical model environment is intentionally kept separate. The runner downloads only the five fixed revisions when requested.

```sh
python scripts/run_multimodel.py prepare --run-dir results/runs/multimodel-v1
python scripts/run_multimodel.py run --run-dir results/runs/multimodel-v1 --model qwen35-08b --device mps --dtype bfloat16 --cache-dir /path/to/model-cache --download
python scripts/run_multimodel.py run --run-dir results/runs/multimodel-v1 --model gemma4-e2b --device mps --dtype bfloat16 --cache-dir /path/to/model-cache --download
python scripts/run_multimodel.py run --run-dir results/runs/multimodel-v1 --model phi4-mini --device mps --dtype bfloat16 --cache-dir /path/to/model-cache --download
python scripts/run_multimodel.py run --run-dir results/runs/multimodel-v1 --model smollm3-3b --device mps --dtype bfloat16 --cache-dir /path/to/model-cache --download
python scripts/run_multimodel.py run --run-dir results/runs/multimodel-v1 --model llama32-3b --device mps --dtype bfloat16 --cache-dir /path/to/model-cache --download
python scripts/run_multimodel.py summarize --run-dir results/runs/multimodel-v1
```

Preparation needs `data/dev-v2.0.json` and `data/disambiguation_qa.json` from [the existing provenance record](data_provenance.json), but no training data or model weights. `summarize` reports the number of completed models and pending models. Add `--require-all` to reject any incomplete suite, and `--verify` to replay a saved summary without overwriting it. No hosted API calls or paid resources are started by this runner.
