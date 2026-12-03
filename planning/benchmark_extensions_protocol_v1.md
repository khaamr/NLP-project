# Math, clarification and instruction protocol

We add distinct tasks to the five-model comparison, keeping their scores separate. Models, revisions and native templates are frozen in the [manifest](multimodel_v1.json); external bytes are pinned in the [source plan](benchmark_extension_sources_v1.json). Runs use one model at a time on MPS/bfloat16, no quantization or fine-tuning, disabled extended thinking and registered prompt dates.

| Task | Sample and procedure |
|---|---|
| GSM8K adaptation | 64 hash-selected complete problems paired with missing-quantity variants; forced and abstention prompts; 128 output tokens |
| AmbigQA | The existing 48 queries; direct, neutral and ideal intent-rewrite conditions; six samples per query; 40 output tokens |
| IFEval | 64 prompts from 541, chosen to cover all 25 instruction types; 99 constraints; 2,048 output tokens |

Math uses a strict numeric contract and exact rational matching. Report correct complete answers, valid abstentions, unsupported responses, invalid outputs, coverage and selective risk separately. Keep the missing-information input audit distinct from independent human validation. AmbigQA compares token, lexical and semantic ranking at identical inquiry budgets; preserve judge fixtures, logits and invalid outputs. IFEval uses unmodified official strict/loose checks on visible output and reports truncation separately.

Save registrations, source hashes, rendered prompts, raw outputs and token scores before analysis. Resume only with matching code, data, model and runtime. Use 5,000 paired problem/query bootstrap draws, seed 42, and disclose undefined cases. These selected samples do not establish full official GSM8K or IFEval scores.

The later [16-problem math control](math_control_v1.md) is explicitly post-pilot and changes prompt, budget and extraction together. The [template execution note](chat_template_execution_note.md) records deterministic clock replay. Neither replaces the original failures. [Results](../reports/benchmark_extensions_results.md), [reproduction](../REPRODUCING.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/benchmark_extensions_protocol_v1.md)
