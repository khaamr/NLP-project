# Supervised LoRA replication

Does SQuAD-supervised fine-tuning improve answer-or-abstain decisions across training seeds? We repeat the original Qwen2.5-0.5B-Instruct LoRA setup at seeds 42, 43 and 44 and run the frozen base checkpoint alongside the three adapters. All variants use the same CUDA and float32 runtime. The question budget and seeds are fixed before generation.

## Training

Use the 256 ordered SQuAD training IDs from `squad_preflight_v1.json` and the original training function. The targets are the first annotated answer span or `ABSTAIN`, with input tokens masked. Use rank 8 with alpha 16, dropout 0.05, query and value projections, AdamW at 0.0001, one pass and eight examples per update. Seed 42 repeats the original configuration. Seeds 43 and 44 change the initialization, dropout and example order together. Each seed starts from the same frozen base weights and produces a separate adapter.

## Evaluation

- Primary SQuAD sample: one answerable question and one unanswerable question from each of 256 distinct passages in the development file. Exclude normalized passages from SQuAD training, the historical and fixed run IDs and the direct-answerability run. SHA-256 ranks eligible passages and questions within each label. The draw gives 512 questions and a 50% always-abstain system baseline by construction.
- Exploratory BBH transfer: reuse the 128-question historical fixed set, including its documented four-option exception, and resample by pronoun-normalized sentence template. This set allows comparison with the earlier experiment.
- Use the original abstention prompts and strict output scoring with up to 2,048 input and 32 new tokens under greedy decoding. Each question stays in the denominator. Count an unsupported response when a model gives a valid definitive answer on an item marked unanswerable or ambiguous. Check every selected input length before generation.

## Outcomes and replay

The primary outcome is SQuAD system accuracy, the share of all questions with a correct exact-match answer or a correct abstention. For every seed, report the difference from base with a paired 95% interval from 5,000 source-article resamples. Report the range across seeds and compare scores with always abstaining. Support for a repeatable improvement on this sample requires all three paired intervals for the primary difference to lie above zero. The three seeds quantify observed training variation and the intervals quantify sampling uncertainty conditional on each adapter. Report answerable exact match, abstention recall, coverage, unsupported-answer rate, invalid responses and errors among returned answers to explain changes in system accuracy. The BBH results use the same metrics and are descriptive.

Save ordered IDs and groups, code and source hashes, runtime, prompts, training records, adapter hashes and predictions. Replay scores from raw saved text and source references. The analysis uses all three seeds and a single base run.
