# Fixed prompting and LoRA comparison

This run implements [evaluation protocol v1](evaluation_protocol_v1.md) with a versioned BBH prompt and output contract. The fixed data manifests, model revision, SQuAD prompts, and LoRA hyperparameters are inherited. CUDA with float32 is used for both model variants when registered on the RTX 3080; the earlier preflight recorded CPU with float32. The registered runtime is enforced for every model stage.

## Questions and comparisons

- Does explicit prompting reduce definitive answers on questions that require abstention? Report the change in coverage and selective risk together, and show whether answerable questions also lose coverage.
- Does supervised LoRA further change this trade-off? Compare LoRA and the base instruct model at each fixed prompt. Treat the BBH result as transfer from SQuAD-only training.
- Use the ordered 128 SQuAD IDs and 128 BBH Disambiguation IDs from `holdout_v1.json`; the unit is one question per distinct group. The held-out outcomes play no role in choosing prompts, labels, adapter settings, or which items to evaluate. Train, adaptive tuning, calibration, and policy selection use the fixed, context-separated roles in `squad_preflight_v1.json`.

## BBH prompting and format check

Use the 32 previously evaluated BBH IDs from `small_comparison.json` as prompt-development data, disjoint from the reserved groups. Compare the original, cleaned, and demonstration prompts using the same strict scorer. The cleaned variants remove only the repeated metainstruction from the input and give one clear output instruction. The demonstration variant uses three synthetic examples, with two clear referents and one ambiguous case. The original prompt is a diagnostic reference. Choose between the two new variants by these criteria in order:

1. Under the abstention prompt, both a correct definitive answer and a correct abstention must occur on the development sample to prefer a variant over one that shows only one of these behaviors.
2. Prefer higher system accuracy with the abstention prompt, then higher system accuracy with the forced prompt, then fewer invalid outputs summed across the two prompts. Prefer the shorter cleaned prompt in a tie.

BBH allows exact `(A)` and `(B)` after trimming; the abstention mode also accepts a standalone case-insensitive `ABSTAIN`. An explicit abstention under the forced instruction is logged as an off-contract output. Free text, empty and truncated outputs are invalid for BBH. SQuAD scores any nonempty definitive candidate by normalized exact match with token-F1 diagnostics; empty, truncated and off-contract forced abstentions are invalid. Invalid outputs stay in the question denominator and are neither accepted answers nor successful abstentions. Preserve raw text for format and semantic error review. The historical results use their original parser and metrics.

## Fixed run

- Before generation on either holdout, save the UTC registration time, data and model hashes, the hashed code manifest, exact prompt templates, environment, LoRA and decoding settings, and the preflight. The prompt preflight uses question and context fields only. If either prompt exceeds budget, retain that ID as unavailable for every method. The 2,048 input / 32 new token greedy limits are shared throughout.
- Fine-tune the same Qwen2.5-0.5B-Instruct revision on the 256 registered SQuAD examples, with rank 8 on query and value projections, alpha 16, dropout 0.05, AdamW at `1e-4`, one epoch, effective batch 8, seed 42. Preserve the training record and checkpoint and verify the target mask, the adapter update, and a sampled frozen base weight. Select no alternative checkpoint using holdout outcomes.
- Generate both prompts for both models on both datasets. Also export the forced candidates for each of the three SQuAD development roles per model. Save the per-token probabilities in log space without EOS and the geometric mean of those probabilities. This is a token-derived score, not a correctness probability. Fit downstream calibration and policy choices using the development exports; retain 10% as the previous empirical risk reference and 20%, 30%, 50% as additional declared budgets.
- Primary prompting/LoRA outcomes: coverage (accepted / all questions) and selective risk (incorrect / accepted). Report unsupported definitive responses among abstention-required items, answerable coverage, abstention precision/recall/F1, system accuracy, invalid rate, and mean SQuAD token-F1 on answerable examples including missed answers as zero. With zero accepted answers, selective risk is undefined. Report paired 95% context-group percentile intervals with 5,000 shared resamples, seed 42, for the prompt contrast at each model and the LoRA contrast at each prompt. Intervals condition on this training and model; they are marginal comparisons.

Do not use intermediate holdout metrics to change settings. Analyze the paired predictions after both model runs are written. Any post-registration change needs a dated explanation and separate versioned artifacts; any choice made using the holdout outcomes is exploratory.
