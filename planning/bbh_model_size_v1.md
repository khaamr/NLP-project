# BBH checkpoint-size and option-order check

We compared unadapted Qwen2.5-0.5B and 1.5B on the same 128 BBH questions under both registered prompts, with CUDA/float32, greedy decoding and strict scoring. The pinned revisions are `7ae557604adf67be50417f59c2c2f167def9a775` and `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

A paired option-swap check covered 127 questions; the four-option question at index 48 was excluded. Report answer quality, abstention, invalid outputs and preservation of the underlying referent after swapping labels. Use 5,000 paired sentence-template draws, seed 42, for 95% intervals.

These questions had already been evaluated. The follow-up is exploratory and does not isolate a causal parameter-count effect. [Results](../reports/prompting_lora_results.md), [saved summary](../results/runs/qwen-size-bbh-v1/summary.json).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/bbh_model_size_v1.md)
