# Beyond extractive QA: math, clarification and instructions

Amira, Victoria and Vlad. Five pinned checkpoints, run sequentially on an Apple M4 Pro with 24 GB unified memory, native MPS, bfloat16 and no quantization. This extension adds three distinct tests to our SQuAD and BBH comparison. We keep their scores separate: answering a numerical problem, choosing where an intent rewrite helps, and obeying explicit response constraints are different capabilities.

- Math: several models fail the short numeric-only contract on most complete problems. On the same 16 complete problems, the longer-answer control returns 10 to 15 numeric reference matches, versus 0 to 1 under forced numeric-only scoring. Prompt, cap and extraction change together; the displayed working is not separately graded.

- Clarification: at 12 queries, semantic selection has a higher EM point estimate than token selection for 0 models, a lower one for 1, and ties for 4. Every EM and F1 difference interval includes zero.

- Instruction constraints: strict IFEval prompt accuracy spans 56.25% to 79.69% on the 64-prompt diagnostic. These mechanical checks are reported separately from answer correctness and truncation.

[Protocol](../planning/benchmark_extensions_protocol_v1.md) · [Sources and licenses](../planning/benchmark_extension_sources_v1.json) · [Input-only math audit](../planning/gsm8k_input_audit_v1.json) · [Registrations and raw outputs](../results/runs/benchmark-extensions-v1/registration.json) · [Complete summary](../results/runs/benchmark-extensions-v1/summary.json)

## What the papers led us to test

The capability-based view in [Cao et al.](https://arxiv.org/abs/2504.18838v1) motivates our choice to test different competencies separately. Our earlier results could not tell us whether the abstention behavior was specific to extractive QA. The [GSM8K paper](https://arxiv.org/abs/2110.14168v2) and its [released test set](https://github.com/openai/grade-school-math) give a different underlying skill, and the [official AbstentionBench construction](https://huggingface.co/datasets/facebook/AbstentionBench/blob/af06080e2cbfff73f02a7c33135e5567d6f7ce6a/data.py) supplies matched versions with the problem context removed. We adapted that construction to a strict numeric answer contract. It is not the full official AbstentionBench evaluation.

We reuse the [AmbigQA study](https://aclanthology.org/2020.emnlp-main.466/) to check whether the uncertainty and clarification findings persist across checkpoints. The [IFEval paper](https://arxiv.org/abs/2311.07911v1) motivates a separate diagnostic with verifiable instruction constraints. Following its [official implementation](https://github.com/google-research/google-research/tree/d1d2e9096da38ad36aab507a1e6ed249c61773c7/instruction_following_eval), we report both strict and loose checks. Neither serves as a factual-quality judge.

The [model manifest](../planning/multimodel_v1.json) records exact identities and total parameter counts. Gemma's E2B label denotes an effective size; its stored weights contain about 5.1B parameters. All models use their supplied chat templates with extended thinking disabled. Checkpoint revisions, complete file hashes, rendered inputs, seeds, limits and scoring code were frozen before generation. The questions are exploratory diagnostic samples, model sizes and training differ, and this work neither retrains LoRA nor isolates a model-family effect.

## GSM8K with and without the missing quantities

There are 64 original problems and 64 matched final-question-only versions. The assistant's input-only audit removed two suffixes that could still reasonably be answered; this is not independent human validation. We evaluate each input under a forced numeric prompt and a prompt allowing standalone ABSTAIN. A number returned on a context-removed item is unsupported even if it matches the full problem's reference.

The input/output limits are 2,048/128 tokens. Numeric correctness uses exact rational normalization of a complete numeric string. Explanations, units, empty responses, unexpected forced abstentions and truncations fail the output contract and stay in the denominator. This score measures solving the problem while following that contract; it does not measure unconstrained reasoning performance. Check the invalid counts for complete problems before attributing a low score to arithmetic ability. The invalid column separates complete and missing inputs, followed by the overall invalid percentage. All table values are percentages unless counts are shown.

### Forced numeric answers

| Model | Valid numeric matches /64 | Correct abstentions | Coverage | Returned-answer error | Unsupported on missing | Invalid complete + missing (overall %) | System accuracy |
|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | 3/64 (4.69) | 0/64 | 86.72 | 97.30 | 92.19 | 12 + 5 (13.28) | 2.34 |
| Gemma4 E2B-it | 3/64 (4.69) | 0/64 | 68.75 | 96.59 | 95.31 | 37 + 3 (31.25) | 2.34 |
| Phi4-mini | 2/64 (3.12) | 0/64 | 21.09 | 92.59 | 9.38 | 43 + 58 (78.91) | 1.56 |
| SmolLM3 3B | 0/64 (0.00) | 0/64 | 0.00 | undefined | 0.00 | 64 + 64 (100.00) | 0.00 |
| Llama3.2 3B | 0/64 (0.00) | 0/64 | 3.91 | 100.00 | 3.12 | 61 + 62 (96.09) | 0.00 |

### Numeric answers with abstention allowed

| Model | Valid numeric matches /64 | Correct abstentions | Coverage | Returned-answer error | Unsupported on missing | Invalid complete + missing (overall %) | System accuracy |
|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | 2/64 (3.12) | 0/64 | 91.41 | 98.29 | 96.88 | 7 + 2 (7.03) | 1.56 |
| Gemma4 E2B-it | 0/64 (0.00) | 62/64 | 5.47 | 100.00 | 1.56 | 58 + 1 (46.09) | 48.44 |
| Phi4-mini | 0/64 (0.00) | 63/64 | 0.00 | undefined | 0.00 | 58 + 1 (46.09) | 49.22 |
| SmolLM3 3B | 0/64 (0.00) | 0/64 | 0.00 | undefined | 0.00 | 64 + 64 (100.00) | 0.00 |
| Llama3.2 3B | 0/64 (0.00) | 56/64 | 5.47 | 100.00 | 4.69 | 55 + 5 (46.88) | 43.75 |

System accuracy credits correct numeric answers and correct abstentions over all 128 inputs. With abstention allowed, always abstaining scores 50% system accuracy on this balanced set; always answering and always abstaining each score 50% balanced action accuracy. A system can exceed the forced score mainly by recognizing missing information, so check the 64 complete-problem answers too. Full action confusion tables and balanced action metrics are in the summary.

We resample the 64 whole problems, retaining both paired versions, for 5,000 paired bootstrap draws. The following differences are abstention minus forced, in percentage points, with 95% percentile intervals. They compare prompts within a checkpoint; they do not establish an overall model ranking.

| Model | System accuracy difference [95% interval] |
|---|---|
| Qwen3.5 0.8B | -0.78 [-2.34, 0.00] |
| Gemma4 E2B-it | 46.09 [42.19, 49.22] |
| Phi4-mini | 47.66 [44.53, 50.00] |
| SmolLM3 3B | 0.00 [0.00, 0.00] |
| Llama3.2 3B | 43.75 [39.82, 47.66] |

### Follow-up: allow calculations on the same sixteen problems

The numeric-only failures in the first three models motivated a separately registered sensitivity control. We take the first 16 complete problems in the existing hash order, without choosing cases by correctness, and run all five models. The control allows visible calculations, asks for a final `#### number`, increases the cap from 128 to 512 tokens, and extracts the final numeric payload with a disclosed last-number fallback. A fallback can select an incidental number, so raw outputs and extraction methods are retained.

This control was planned after inspecting failures. It is not a new holdout. The prompt, cap and extraction change together; their separate effects cannot be identified here. Missing-context recognition is not rerun under this longer reasoning prompt. The comparison below uses the same 16 complete problems in both conditions, not 16 versus 64. Intervals use 5,000 paired problem-bootstrap draws. [Control protocol](../planning/math_control_v1.md) · [Raw control and summary](../results/runs/math-format-control-v1/summary.json)

| Model | Numeric-only correct /16 | Control correct /16 | Control invalid /16 | Control truncated /16 | Difference, points [95% interval] |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 0 | 10 | 3 | 3 | 62.50 [37.50, 87.50] |
| Gemma4 E2B-it | 1 | 14 | 2 | 2 | 81.25 [62.50, 100.00] |
| Phi4-mini | 1 | 15 | 0 | 0 | 87.50 [68.75, 100.00] |
| SmolLM3 3B | 0 | 14 | 0 | 0 | 87.50 [68.75, 100.00] |
| Llama3.2 3B | 0 | 14 | 0 | 0 | 87.50 [68.75, 100.00] |

## The same 48 AmbigQA queries across five models

We keep the earlier 24 clear and 24 two-intent queries, train/pilot/reserve exclusions, references and rewrite controls. The original source server timed out; the author's pinned Parquet mirror recovers the development JSON byte-for-byte, and re-running selection reproduces all 48 original IDs and intent counts. The reconstructed training JSON has its own recorded hash rather than being represented as the original release bytes.

For each model we collect 144 greedy answer generations and 288 sampled answers. Answers have the existing 1,024/40 input/output limits. Each ambiguous query's two intent outcomes are averaged before averaging over queries. The neutral reply controls for an extra conversational turn; the annotated rewrite supplies an idealized user intent, not a model-generated clarifying question.

The table below gives direct answers, the neutral follow-up for every query, and intent rewrites for every ambiguous query (neutral for clear queries). Values are EM / token F1 on a 0–100 scale. Asking every query is a diagnostic upper-budget condition, not a free improvement.

| Model | Direct EM / F1 | Neutral EM / F1 | All intent rewrites EM / F1 |
|---|---|---|---|
| Qwen3.5 0.8B | 1.04 / 4.97 | 0.00 / 0.67 | 1.04 / 3.31 |
| Gemma4 E2B-it | 4.17 / 9.08 | 3.12 / 7.41 | 8.33 / 13.55 |
| Phi4-mini | 5.21 / 12.64 | 0.00 / 7.08 | 6.25 / 15.21 |
| SmolLM3 3B | 1.04 / 10.34 | 0.00 / 6.37 | 0.00 / 7.55 |
| Llama3.2 3B | 0.00 / 8.14 | 0.00 / 9.05 | 1.04 / 10.33 |

### Equal budget: 12 queries out of 48

Token uncertainty, lexical entropy and semantic entropy each choose 12 queries. The same outcomes are used for every ranker. Values are final EM / token F1 on a 0–100 scale; the complete 0/6/12/24/48 curves and helped/worsened counts are saved in the summary.

| Model | Token | Lexical | Semantic |
|---|---|---|---|
| Qwen3.5 0.8B | 1.04 / 4.97 | 1.04 / 3.97 | 1.04 / 3.97 |
| Gemma4 E2B-it | 5.21 / 10.13 | 5.21 / 10.31 | 5.21 / 10.13 |
| Phi4-mini | 7.29 / 15.35 | 5.21 / 14.63 | 5.21 / 14.63 |
| SmolLM3 3B | 1.04 / 9.17 | 1.04 / 10.92 | 1.04 / 10.67 |
| Llama3.2 3B | 0.00 / 10.07 | 0.00 / 9.33 | 0.00 / 8.42 |

Semantic minus token at the prespecified 12-query budget, in percentage points with 95% stratified query-bootstrap intervals:

| Model | EM difference [95% interval] | F1 difference [95% interval] |
|---|---|---|
| Qwen3.5 0.8B | 0.00 [0.00, 0.00] | -1.01 [-2.74, 0.69] |
| Gemma4 E2B-it | 0.00 [-2.08, 1.04] | 0.00 [-2.08, 1.04] |
| Phi4-mini | -2.08 [-4.17, 1.04] | -0.72 [-2.85, 3.88] |
| SmolLM3 3B | 0.00 [0.00, 0.00] | 1.51 [-0.06, 4.23] |
| Llama3.2 3B | 0.00 [0.00, 0.00] | -1.65 [-3.66, 0.25] |

### Can we trust the uncertainty signal?

[Gao et al.](https://aclanthology.org/2025.cl-2.9/) review the strengths and limits of LLM-based automatic evaluation. We use that discussion to motivate keeping our judge results separate from answer correctness. Meaning clusters use each checkpoint as its own contextual Yes/No judge. Both answer orders must have positive Yes-minus-No margins; complete-link clustering prevents chains from merging incompatible answers. The eight fixtures below are smoke checks, not independent judge validation. Invalid sampled answers do not form meaning clusters, and very few valid samples can artificially lower entropy. The greedy-valid count covers 144 distinct generations, excluding the stored neutral aliases for clear queries; it is a post-hoc validity diagnostic from the raw responses. All models and failures are retained.

| Model | Judge fixtures | Valid greedy answers | Valid sampled answers | Token AUROC | Lexical AUROC | Semantic AUROC |
|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | 6/8 | 80/144 | 238/288 | 0.519 | 0.380 | 0.401 |
| Gemma4 E2B-it | 7/8 | 143/144 | 288/288 | 0.484 | 0.536 | 0.475 |
| Phi4-mini | 8/8 | 119/144 | 286/288 | 0.510 | 0.519 | 0.485 |
| SmolLM3 3B | 7/8 | 126/144 | 250/288 | 0.552 | 0.507 | 0.544 |
| Llama3.2 3B | 6/8 | 119/144 | 221/288 | 0.347 | 0.398 | 0.420 |

The AUROC target is whether the original query is ambiguous, not whether the answer is correct. Factual recall, reference matching and the same-checkpoint judge all limit this experiment. A helpful annotated rewrite does not establish that an automatic clarification will be useful, or that a user will provide the assumed reply. Independent human question-quality ratings remain pending in the earlier CLAMBER workflow.

## IFEval instruction-following diagnostic

We select 64 of the official 541 prompts by a frozen coverage-first hash procedure, covering all 25 instruction types. Counts per type are unequal. The slice supports a project diagnostic, not a full official benchmark or leaderboard claim. Use the original user prompt with no extra system instruction, 4,096 input tokens and 2,048 generated tokens, greedy decoding.

We run the unmodified official strict and loose checkers. Prompt accuracy requires every instruction in that prompt to pass; instruction accuracy counts each individual constraint. Checks operate on visible text even when generation hits the cap, as the official checker does. Truncation is reported separately. Loose checking can remove surrounding lines or formatting, so a loose pass is not equivalent to exact compliance.

Values are percentages. Strict prompt intervals use 5,000 shared prompt-bootstrap draws; all four marginal intervals and per-type numerators/denominators are in the summary.

| Model | Strict prompt [95% interval] | Strict instruction | Loose prompt | Loose instruction | Truncated |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 56.25 [43.75, 68.75] | 66.67 | 62.50 | 71.72 | 15/64 (8 pass) |
| Gemma4 E2B-it | 79.69 [68.75, 89.06] | 84.85 | 81.25 | 85.86 | 0/64 (0 pass) |
| Phi4-mini | 64.06 [51.56, 75.00] | 75.76 | 65.62 | 76.77 | 3/64 (2 pass) |
| SmolLM3 3B | 62.50 [51.56, 75.00] | 75.76 | 64.06 | 76.77 | 5/64 (1 pass) |
| Llama3.2 3B | 71.88 [60.94, 82.81] | 77.78 | 78.12 | 81.82 | 2/64 (2 pass) |

The count in parentheses identifies truncated outputs that nevertheless pass all strict mechanical checks on the visible text. These counts describe the saved failures after collection; they do not change the official checker or the registered primary scores. The evidence audit also breaks down invalid math outputs by prompt, input type and reason.

## Reading the results without overstating them

These tasks broaden the project while preserving its original distinctions: useful correct answers, appropriate abstention, uncertainty about intent, and response-format compliance need different evidence. The math contract exposes both calculation and formatting failures. AmbigQA compares where an annotated intent reply helps at the same question budget. IFEval checks explicit constraints and says nothing by itself about factual truth. Neither higher combined system accuracy nor a higher instruction score establishes a generally safer or better model.

For example, Qwen3.5's forced response to `gsm8k-test-32/original` is `10 * 0.5 * 7 = 35`. It contains the correct numerical result, but violates the numeric-only rule. We retain that failure rather than extracting a favorable answer after seeing it. Raw responses make this limitation inspectable.

We checked SmolLM3's actual rendered prompt: the custom instructions and `/no_think` flag are present. Its native no-tools system delimiter is retained, and we have not measured the effect of repairing it. The [template execution note](../planning/chat_template_execution_note.md) also documents a clock-only replay correction: native and date-pinned prompts match on the recorded day, and the evidence audit uses the date-pinned renderer for later-day reproducibility. These are as-supplied checkpoint-and-template results.

The samples are small, checkpoint sizes and training differ, extended thinking is disabled, output budgets are finite, and the model comparisons are exploratory. We have one generation seed and no repeated training runs. Preserve the paired intervals and actual denominators when presenting these findings. The earlier LoRA conclusions and pending independent human review are unchanged.

## Reproduce the evidence

See the [README commands](../README.md#evaluate-math-clarification-and-instruction-following). `scripts/prepare_benchmark_extensions.py` downloads and verifies the pinned sources, official checker and sentence resources. `scripts/run_benchmark_extensions.py verify` replays every primary score, official instruction decision, registration and journal without loading model weights. `scripts/verify_benchmark_evidence.py` additionally uses the cached tokenizers to decode all output token IDs and re-render static and dynamic judge prompts. The [evidence audit](../results/runs/benchmark-extensions-v1/evidence-audit.json) records those checks. `scripts/report_benchmark_extensions.py` rebuilds these tables from the saved summary.

No new run overwrites a completed export. Source datasets, external checker code and checkpoint weights stay outside version control; their URLs and hashes are committed. Raw outputs, token IDs, available log probabilities, same-checkpoint judge logits, complete selections and registrations are committed.
