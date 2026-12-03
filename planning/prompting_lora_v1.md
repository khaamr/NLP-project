# Fixed prompting and LoRA comparison

We compared forced-answer and abstention prompts for base Qwen2.5-0.5B and a SQuAD-trained LoRA adapter on the [same 128 IDs per dataset](holdout_v1.json). The registered RTX 3080 run used CUDA/float32, greedy decoding, 2,048 input tokens and 32 output tokens.

LoRA used 256 fixed SQuAD examples, rank 8 on query/value projections, alpha 16, dropout 0.05, AdamW at `1e-4`, one epoch, effective batch 8 and seed 42. Training records verify target masking, adapter updates, save/load and a sampled frozen base weight. No checkpoint was selected using holdout results.

BBH prompt development used 32 historical IDs outside the reserved questions. The declared choice preferred both useful answers and correct abstentions, then system accuracy, validity and the shorter prompt. Strict BBH outputs are `(A)`, `(B)` or standalone `ABSTAIN` when allowed. Empty, truncated and malformed outputs stay invalid in the denominator.

Coverage and selective risk are primary. Also retain unsupported-answer rate, answerable accuracy, abstention F1, system accuracy, invalid rate and SQuAD F1. Use 5,000 paired context-group bootstrap draws, seed 42, with 95% percentile intervals. Zero coverage has undefined risk. Freeze prompts, code, sources and runtime before generation; disclose later changes in separate versioned records. [Results](../reports/prompting_lora_results.md)

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/prompting_lora_v1.md)
