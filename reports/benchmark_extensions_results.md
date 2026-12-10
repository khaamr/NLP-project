# Beyond extractive QA

The papers encouraged us to test different capabilities and inspect the evaluator. We added 64 matched GSM8K complete/missing-information pairs, repeated the 48-query AmbigQA study across five models, and selected 64 IFEval prompts covering all 25 instruction types. These are exploratory diagnostics, not full official benchmark scores. [Protocol](../planning/benchmark_extensions_protocol_v1.md), [primary results](../results/runs/benchmark-extensions-v1/summary.json)

## Math: the response procedure mattered

The original numeric-only prompt allowed 128 output tokens. Forced answering produced only 0–3 correct numeric matches per model on 64 complete problems. With abstention allowed, Gemma, Phi and Llama correctly abstained on 62, 63 and 56 missing-information items, but every model remained below the 50% always-abstain system baseline. SmolLM3's outputs failed the numeric contract throughout. These scores combine mathematical ability with format and truncation failures.

After inspecting those failures, we registered a control on the first 16 complete problems in the existing hash order. We allowed calculations, raised the cap to 512 tokens and extracted a final number:

| Model | Numeric-only correct /16 | Control correct /16 | Control invalid /16 | Control truncated /16 | Difference, points [95% interval] |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 0 | 10 | 3 | 3 | 62.50 [37.50, 87.50] |
| Gemma4 E2B-it | 1 | 14 | 2 | 2 | 81.25 [62.50, 100.00] |
| Phi4-mini | 1 | 15 | 0 | 0 | 87.50 [68.75, 100.00] |
| SmolLM3 3B | 0 | 14 | 0 | 0 | 87.50 [68.75, 100.00] |
| Llama3.2 3B | 0 | 14 | 0 | 0 | 87.50 [68.75, 100.00] |

The change was large, but prompt, budget and extraction changed together. It does not isolate a reasoning effect, provide a fresh holdout, or retest missing-information recognition. Raw failures and original scores remain available. [Control protocol](../planning/math_control_v1.md), [control results](../results/runs/math-format-control-v1/summary.json)

## AmbigQA: no established semantic-entropy advantage

At an equal clarification budget of 12/48 queries, every model's semantic-minus-token EM and F1 intervals included zero. F1 differences ranged from -1.65 points for Llama to +1.51 for SmolLM3. This does not establish either superiority or equivalence. The same-checkpoint semantic judges passed only 6–8 of eight fixtures; supplied ideal intent rewrites remain different from useful model-generated questions. Detailed rankings, validity counts and intervals are in the primary results.

## IFEval: an instruction-following diagnostic

We applied the unmodified official strict and loose checks to visible output on 64 selected prompts with 99 constraints. The cap was 2,048 output tokens; truncation was reported separately.

| Model | Strict prompt [95% interval] | Strict instruction | Loose prompt | Loose instruction | Truncated |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 56.25 [43.75, 68.75] | 66.67 | 62.50 | 71.72 | 15/64 (8 pass) |
| Gemma4 E2B-it | 79.69 [68.75, 89.06] | 84.85 | 81.25 | 85.86 | 0/64 (0 pass) |
| Phi4-mini | 64.06 [51.56, 75.00] | 75.76 | 65.62 | 76.77 | 3/64 (2 pass) |
| SmolLM3 3B | 62.50 [51.56, 75.00] | 75.76 | 64.06 | 76.77 | 5/64 (1 pass) |
| Llama3.2 3B | 71.88 [60.94, 82.81] | 77.78 | 78.12 | 81.82 | 2/64 (2 pass) |

Gemma had the highest strict prompt score in this slice. Selection favored instruction-type coverage, so these numbers do not establish a full-benchmark ranking. A truncated answer can satisfy an official check; passing and truncation are therefore separate columns.

The [template inspection](../planning/chat_template_execution_note.md) confirmed SmolLM3 received the system instruction and `/no_think`. We retained its native delimiter behavior and ran no repaired-template control. A clock wrapper preserves registered prompt dates for later replay without altering native delimiters.

The release includes 3,840 new generations, 3,960 stored records including neutral aliases, 21 checked external files and 48 passing upstream IFEval tests. [Verification](../PROOF_CHECK.md) and [reproduction](../REPRODUCING.md) distinguish current checks from historical audits. The [literature and metric notes](../planning/evaluation_metrics_v1.md) explain the paper-based choices. The separate [CLAMBER human review](clamber_human_evaluation.md) is complete; it evaluates clarification quality on the earlier frozen CLAMBER outputs, rather than the additional benchmark generations here.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/benchmark_extensions_results.md)
