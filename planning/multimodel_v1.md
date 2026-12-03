# Five-model evaluation

We extended the original comparison to the five checkpoints in the [model manifest](multimodel_v1.json). The [README model table](../README.md#models-and-how-we-used-them) links their Hugging Face cards. We chose Llama3.2-3B to fit the Mac's 24 GB memory; Llama4 Scout was not evaluated. Gemma's E2B label denotes effective size, while stored weights contain about 5.1B parameters.

## Fixed comparison

Reuse all 128 SQuAD and 128 BBH IDs, both existing prompts and the strict scoring contract. Use native chat templates with extended thinking disabled, greedy decoding, seed 42, 2,048 input tokens and 32 output tokens. Save rendered input hashes and failures; never truncate inputs or replace invalid cases. The new runs use MPS/bfloat16, one model at a time, without quantization or training.

The public Llama mirror's weight shards match official Meta hashes. Its configuration and tokenizer are separately pinned, and its [license](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct) still applies. Freeze complete snapshot hashes, runtime and prompt hashes before generation. Resume only from matching journals.

Report answerable accuracy, token F1, coverage, selective risk, unsupported responses, validity, balanced action accuracy and the always-abstain baseline. Preserve strict scores and label bare-option normalization separately. Use 5,000 paired passage/template draws, seed 42, with 95% intervals and undefined counts.

## Running locally

Use the separate environment and [reproduction guide](../REPRODUCING.md). The full record below preserves exact original commands. Preparation needs development SQuAD and BBH source bytes; score replay needs no weights or GPU. New generations require new output paths.

These are previously examined questions, so the extension is exploratory. The CUDA/float32 historical baseline differs in hardware and precision. No LoRA adapter or confidence threshold is transferred, and the comparison cannot isolate architecture, size or speed effects. [Results](../reports/multimodel_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/multimodel_v1.md)
