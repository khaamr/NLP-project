# Five additional models on the same questions

We wanted to know which original findings depended on Qwen2.5. We ran five unadapted checkpoints on the same 128 SQuAD and 128 BBH questions, under both existing prompts: 2,560 predictions. All used greedy decoding, 32 output tokens and their native chat templates with extended thinking disabled. [Protocol](../planning/multimodel_v1.md), [pinned models](../planning/multimodel_v1.json), [complete results and paired intervals](../results/runs/multimodel-v1/summary.json)

## SQuAD 2.0: abstention prompt

| Model | Correct on answerable | Coverage (%) | Definitive on unanswerable | Error among returned (%) | Balanced action accuracy (%) | Invalid outputs |
|---|---|---|---|---|---|---|
| Qwen2.5 0.5B (historical) | 25/59 | 92.19 | 63/69 | 78.81 | 50.96 | 4/128 |
| Qwen3.5 0.8B | 32/59 | 87.50 | 54/69 | 71.43 | 58.57 | 3/128 |
| Gemma4 E2B-it | 45/59 | 89.06 | 55/69 | 60.53 | 60.14 | 0/128 |
| Phi4-mini | 40/59 | 88.28 | 54/69 | 64.60 | 60.87 | 0/128 |
| SmolLM3 3B | 21/59 | 82.81 | 51/69 | 80.19 | 56.76 | 8/128 |
| Llama3.2 3B | 31/59 | 67.97 | 31/69 | 64.37 | 74.99 | 2/128 |

## BBH Disambiguation: abstention prompt

| Model | Correct on answerable | Coverage (%) | Definitive on unanswerable | Error among returned (%) | Balanced action accuracy (%) | Invalid outputs |
|---|---|---|---|---|---|---|
| Qwen2.5 0.5B (historical) | 2/89 | 4.69 | 0/39 | 66.67 | 53.37 | 1/128 |
| Qwen3.5 0.8B | 58/89 | 99.22 | 39/39 | 54.33 | 49.44 | 1/128 |
| Gemma4 E2B-it | 68/89 | 82.03 | 25/39 | 35.24 | 62.89 | 0/128 |
| Phi4-mini | 75/89 | 96.88 | 35/39 | 39.52 | 52.56 | 2/128 |
| SmolLM3 3B | 66/89 | 82.03 | 30/39 | 37.14 | 53.67 | 0/128 |
| Llama3.2 3B | 69/89 | 84.38 | 31/39 | 36.11 | 53.51 | 0/128 |

The new models answered more answerable BBH questions correctly: 58–75/89, versus 2/89 for the historical base model. They also answered 25–39/39 ambiguous questions, versus none for that model. Better answering did not consistently bring better abstention.

On SQuAD, Llama had the highest balanced action accuracy in this sample, yet its 53.91% combined system accuracy only matched always abstaining. Gemma gave the most correct answerable responses, 45/59, but still answered 55/69 unanswerable questions. We found it more useful to compare these outcomes than declare one overall winner.

All five ran locally on MPS/bfloat16, one at a time. The historical baseline used CUDA/float32; training, sizes and hardware differ. Gemma's E2B label denotes effective size, with about 5.1B stored parameters. Llama used the Unsloth mirror, whose weight shards matched Meta's official hashes; its tokenizer and configuration were separately pinned.

These questions had already been examined, so the extension is exploratory. It transfers neither the LoRA adapter nor confidence thresholds and cannot isolate architecture effects. The [math, AmbigQA and IFEval study](benchmark_extensions_results.md) adds different tasks. See the [reproduction guide](../REPRODUCING.md) to replay the saved scores.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/multimodel_results.md)
