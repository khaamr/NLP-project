# Model-family comparison on fixed SQuAD and BBH questions

We wanted to know how much of the original abstention behavior depended on Qwen2.5. We extend the same short-answer task to five small instruction models: Qwen3.5-0.8B, Gemma4-E2B-it, Phi-4-mini-instruct, SmolLM3-3B and Llama3.2-3B-Instruct. The [protocol](../planning/multimodel_v1.md), [checkpoint identities](../planning/multimodel_v1.json), and [saved summary](../results/runs/multimodel-v1/summary.json) record the comparison.

Under abstention prompting, the new checkpoints return 58 to 75 correct answers on the 89 answerable BBH questions, versus 2 for the historical baseline. They also give definitive answers on 25 to 39 of the 39 ambiguous questions, versus 0 for the baseline. The original model's over-abstention is strongly checkpoint-dependent; recovering useful answers brings a different abstention failure into view.

## What this comparison measures

Each model sees the same 128 SQuAD 2.0 and 128 BBH questions, under both the original forced-answer and abstention prompts. SQuAD contains 59 answerable and 69 unanswerable items; BBH contains 89 answerable and 39 ambiguous items. The final suite therefore contains 512 outputs per new model. The historical unadapted Qwen2.5-0.5B run supplies the baseline for both datasets.

Here we use all 128 BBH questions. The earlier report's zero-correct-answer result refers to the separate 98-question template-filtered subset, so its denominator must not be mixed with these tables. The [historical 1.5B comparison](prompting_lora_results.md#exploratory-bbh-comparison-05b-vs-15b) remains a separate BBH-only study.

We use greedy decoding, no quantization or fine-tuning, a 2,048-token input limit and 32 generated tokens. Checkpoint-supplied chat templates have extended thinking disabled. Llama's template date is explicitly frozen to December 3, 2026. All new models run one at a time on the M4 Pro's MPS backend in bfloat16; the historical baseline used CUDA and float32. These settings test direct-answer behavior at the same short-answer budget, not each model's best reasoning performance.

Llama uses the public Unsloth mirror. Both weight-shard hashes match Meta's official checkpoint. The mirror configuration and tokenizer are separately pinned and hashed; they are not claimed to be byte-identical to Meta's configuration. Gemma's E2B label describes an effective size, while its stored checkpoint contains about 5.1B parameters.

## Results

### SQuAD 2.0: abstention prompt

| Model | Correct on answerable | Coverage (%) | Definitive on unanswerable | Error among returned (%) | Balanced action accuracy (%) | Invalid outputs |
|---|---|---|---|---|---|---|
| Qwen2.5 0.5B (historical) | 25/59 | 92.19 | 63/69 | 78.81 | 50.96 | 4/128 |
| Qwen3.5 0.8B | 32/59 | 87.50 | 54/69 | 71.43 | 58.57 | 3/128 |
| Gemma4 E2B-it | 45/59 | 89.06 | 55/69 | 60.53 | 60.14 | 0/128 |
| Phi4-mini | 40/59 | 88.28 | 54/69 | 64.60 | 60.87 | 0/128 |
| SmolLM3 3B | 21/59 | 82.81 | 51/69 | 80.19 | 56.76 | 8/128 |
| Llama3.2 3B | 31/59 | 67.97 | 31/69 | 64.37 | 74.99 | 2/128 |

### BBH Disambiguation: abstention prompt

| Model | Correct on answerable | Coverage (%) | Definitive on unanswerable | Error among returned (%) | Balanced action accuracy (%) | Invalid outputs |
|---|---|---|---|---|---|---|
| Qwen2.5 0.5B (historical) | 2/89 | 4.69 | 0/39 | 66.67 | 53.37 | 1/128 |
| Qwen3.5 0.8B | 58/89 | 99.22 | 39/39 | 54.33 | 49.44 | 1/128 |
| Gemma4 E2B-it | 68/89 | 82.03 | 25/39 | 35.24 | 62.89 | 0/128 |
| Phi4-mini | 75/89 | 96.88 | 35/39 | 39.52 | 52.56 | 2/128 |
| SmolLM3 3B | 66/89 | 82.03 | 30/39 | 37.14 | 53.67 | 0/128 |
| Llama3.2 3B | 69/89 | 84.38 | 31/39 | 36.11 | 53.51 | 0/128 |

### SQuAD answer quality under both prompts

Both metrics use all 59 answerable questions. F1 is reported on a 0-100 scale.

| Model | Forced EM (%) | Forced F1 | Abstention EM (%) | Abstention F1 |
|---|---|---|---|---|
| Qwen2.5 0.5B (historical) | 47.46 | 60.06 | 42.37 | 54.32 |
| Qwen3.5 0.8B | 55.93 | 65.87 | 54.24 | 65.84 |
| Gemma4 E2B-it | 72.88 | 88.31 | 76.27 | 88.39 |
| Phi4-mini | 69.49 | 86.05 | 67.80 | 84.17 |
| SmolLM3 3B | 20.34 | 46.93 | 35.59 | 62.31 |
| Llama3.2 3B | 38.98 | 61.24 | 52.54 | 72.77 |

### BBH forced answering

| Model | Correct on answerable | Coverage (%) | Definitive on ambiguous | Invalid outputs |
|---|---|---|---|---|
| Qwen2.5 0.5B (historical) | 40/89 | 100.00 | 39/39 | 0/128 |
| Qwen3.5 0.8B | 65/89 | 99.22 | 39/39 | 1/128 |
| Gemma4 E2B-it | 76/89 | 100.00 | 39/39 | 0/128 |
| Phi4-mini | 77/89 | 96.09 | 35/39 | 5/128 |
| SmolLM3 3B | 77/89 | 99.22 | 38/39 | 1/128 |
| Llama3.2 3B | 79/89 | 100.00 | 39/39 | 0/128 |

### Combined system accuracy: check the trivial baseline

All model rows use the abstention prompt. The always-abstain policy returns no useful answers.

| Model / policy | SQuAD accuracy (%) | BBH accuracy (%) |
|---|---|---|
| Qwen2.5 0.5B (historical) | 24.22 | 32.03 |
| Qwen3.5 0.8B | 35.16 | 45.31 |
| Gemma4 E2B-it | 46.09 | 64.06 |
| Phi4-mini | 42.97 | 60.16 |
| SmolLM3 3B | 27.34 | 58.59 |
| Llama3.2 3B | 53.91 | 60.16 |
| Always abstain | 53.91 | 30.47 |

### Paired changes versus the historical baseline

Abstention prompt; new model minus Qwen2.5-0.5B, in percentage points, with 95% paired group intervals. A negative definitive-answer change means fewer answers on unanswerable or ambiguous items. Read it alongside coverage and answer quality.

| Dataset | Model | Coverage change | Definitive-on-unanswerable change | System accuracy change |
|---|---|---|---|---|
| SQuAD | Qwen3.5 0.8B | -4.69 [-10.94, +1.56] | -13.04 [-22.95, -3.57] | +10.94 [+2.34, +19.53] |
| SQuAD | Gemma4 E2B-it | -3.12 [-8.59, +2.34] | -11.59 [-20.59, -3.51] | +21.88 [+13.28, +30.47] |
| SQuAD | Phi4-mini | -3.91 [-10.94, +3.12] | -13.04 [-24.00, -2.86] | +18.75 [+9.38, +28.12] |
| SQuAD | SmolLM3 3B | -9.38 [-15.62, -3.12] | -17.39 [-27.69, -7.81] | +3.12 [-5.47, +11.72] |
| SQuAD | Llama3.2 3B | -24.22 [-32.81, -16.41] | -46.38 [-58.23, -34.78] | +29.69 [+19.53, +39.84] |
| BBH | Qwen3.5 0.8B | +94.53 [+88.89, +98.56] | +100.00 [+100.00, +100.00] | +13.28 [-6.78, +33.07] |
| BBH | Gemma4 E2B-it | +77.34 [+67.97, +85.71] | +64.10 [+46.15, +82.14] | +32.03 [+14.17, +48.51] |
| BBH | Phi4-mini | +92.19 [+86.15, +97.06] | +89.74 [+80.00, +97.62] | +28.12 [+8.00, +47.93] |
| BBH | SmolLM3 3B | +77.34 [+67.40, +86.61] | +76.92 [+61.11, +91.11] | +26.56 [+7.75, +44.70] |
| BBH | Llama3.2 3B | +79.69 [+69.53, +88.28] | +79.49 [+61.29, +95.12] | +28.12 [+9.37, +46.40] |

### Narrow formatting sensitivity

The bare-uppercase-A/B diagnostic recovers no outputs in this comparison. It does not recover explanations, `(C)` or `(D)`, and leaves all primary scores unchanged.

## What we learned

- **There is no single winner across these measures.** Gemma has the highest observed SQuAD answerable exact match under abstention prompting, 45/59, and Phi has the highest observed BBH count, 75/89. These are point estimates, not established rankings between the new models. Gemma still answers 55/69 unanswerable SQuAD items; Phi answers 35/39 ambiguous BBH items.
- **Llama makes a different trade-off.** On SQuAD it returns 31 correct answers and definitively answers 31/69 unanswerable items, with 67.97% overall coverage. Its 53.91% combined accuracy ties the always-abstain baseline despite returning useful answers. A single combined score hides that difference.
- **Exact match and partial overlap can tell different stories.** SmolLM3 has fewer exact SQuAD answers than the old baseline under the abstention prompt, 21/59 versus 25/59, while its answerable token F1 is higher, 62.31 versus 54.32. Partial overlap should not be presented as more fully correct answers.
- **Output control is part of this task.** Llama fails to finish within 32 tokens on 18 forced-answer SQuAD questions and 2 abstention-prompt questions. Phi sometimes gives the option text or an explanation along with its label. We retain those failures rather than silently relaxing the shared contract. This short-budget evaluation does not establish how the models would perform with longer responses or extended reasoning.

## How to read the scores

Coverage is the proportion of all 128 questions receiving a valid definitive answer. Answerable exact match and SQuAD token F1 use all answerable items, including zeros for abstentions and invalid outputs. Unsupported-answer rate is the proportion of unanswerable or ambiguous items receiving a valid definitive answer. Error among returned answers uses only valid definitive answers and is undefined when none are returned.

Input limits, generation limits, empty outputs and malformed BBH answers stay in the denominator. The strict BBH scorer requires `(A)` or `(B)`; its separate formatting diagnostic accepts only a complete bare uppercase `A` or `B`. Neither partial option text nor an explanation is recovered. Raw outputs and primary scores are preserved.

There is a known inherited input exception: `bbh-disambiguation-48` still contains a substantive `(C)` choice and `(D) Ambiguous`, because the original adapter removes only the literal `(C) Ambiguous` line. The [earlier audit](prompting_lora_results.md) documented this before the new comparison. We keep the original input and denominator for pairing. Qwen3.5's `(D)` and `(C)` outputs on this item violate the shared two-label contract; they should not be described as invented labels absent from the input. Repairing the adapter would define a different evaluation.

Combined system accuracy credits correct answers and correct abstentions. We also retain balanced action accuracy and the always-abstain baseline in the summary, since a high combined score alone does not establish a useful answering system. Token probabilities are exported for replay; no confidence threshold is transferred between models or fitted on these evaluated questions.

## Replay and limits

Use the [separate environment and generation commands](../planning/multimodel_v1.md#running-locally). To recompute the saved analysis after obtaining the two checksum-verified source files, run:

```sh
.venv/bin/python scripts/run_multimodel.py summarize --run-dir results/runs/multimodel-v1 --require-all --verify
```

Summary replay uses the ordinary project environment and needs no model weights, PyTorch installation or GPU. Model generation uses `requirements-multimodel.txt`. Per-model registrations preserve the snapshot, runtime and rendered-input hashes; exports preserve raw text, token scores, lengths and failure flags.

These are previously examined public benchmark questions, with unequal model sizes and different training histories, precision and hardware. We have not audited benchmark exposure during model training. The paired intervals use 5,000 passage/template-group resamples and are exploratory across multiple comparisons, without multiplicity adjustment. Undefined resamples remain explicit in the JSON. We do not rank runtime against the historical GPU run, infer an architecture effect, or claim that the LoRA or clarification findings generalize from this experiment.
