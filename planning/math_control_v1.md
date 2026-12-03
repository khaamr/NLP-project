# Math response-procedure control

We registered this exploratory follow-up after inspecting numeric-only failures and before collecting control outputs. It uses the first 16 complete problems in the existing 64-pair hash order, with the same five checkpoints. It is not a fresh holdout or an error-selected subset.

Allow visible calculations, request `#### number`, and raise the output cap from 128 to 512 tokens while retaining the 2,048-token input cap, MPS/bfloat16, greedy decoding and native templates. Extract the last `####` segment, otherwise a final simple boxed payload, otherwise the response; normalize a numeric payload or use its last numeric span. Explicit abstention, empty/no-number outputs, overbudget inputs and truncation are invalid. The heuristic can select an incidental number, so preserve raw text and extraction methods.

Compare exact rational answers with the old forced score on the same 16 problems. Report correct, invalid, truncated and improved/worsened counts, plus 5,000 paired problem draws, seed 42, with 95% intervals. Freeze code, runtime, rendered inputs and parent registration; retain append-only journals and separate exports.

Prompt, budget and parser change together. The control cannot isolate their effects, establish full GSM8K performance or test missing-information recognition under the longer prompt. [Results](../reports/benchmark_extensions_results.md#math-the-response-procedure-mattered).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/math_control_v1.md)
