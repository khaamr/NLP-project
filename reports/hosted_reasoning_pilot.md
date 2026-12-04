# Hosted reasoning access check

On December 3, 2026, we checked whether browser-hosted models could extend the [local comparison](multimodel_results.md). Two Hugging Face Spaces completed individual prompts with Qwen3.8-27B. Quota and service errors prevented a completed paired comparison. [Case manifest](../planning/hosted_reasoning_pilot_v1.json) · [Run settings](../results/runs/hosted-reasoning-pilot-v2/registration.json) · [Observed responses and errors](../results/runs/hosted-reasoning-pilot-v2/browser_observations.json)

## Completed Qwen3.8-27B responses

Both demos returned `ABSTAIN` to a synthetic warm-up where a passage described a relocation and reopening, and the question asked for the founding year. The first demo displayed `UD-Q8_K_XL` and Extra High. The second demo's code loads the official model in bfloat16, leaves the exact weight revision unspecified, and uses the Thinking checkbox. Its `Reasoning Effort` text field does not control the model generation in the observed code. The two modes use different sampling settings. [Demo source revision](https://huggingface.co/spaces/akhaliq/Qwen3.8-27B/blob/a317748123bd05de6ec3375058b2c0513a79020c/app.py)

| Planned case | Thinking On | Thinking Off |
|---|---|---|
| `annex-clear` | `ANSWER: 9:20 am` | No final response |
| `passes-missing` | `ABSTAIN` | Unattempted |
| `catalog-ambiguous` | No final response | Unattempted |
| `annex-ambiguous` | ZeroGPU quota error | Unattempted |

Both completed scheduled responses pass the project's one-line action parser and the case references. The first Space's Off attempt on `annex-clear` ended with HTTP 502 after about 600 seconds. The second Space displayed the ZeroGPU quota error during its fifth scheduled request. The planned data contain 12 cases, with four each for answer, abstain and ask. The incomplete observations provide no estimate of thinking-mode effects or clarification quality.

## Identified hosted checkpoints

OpenRouter exposes exact model IDs and offers a side-by-side playground. The initial session returned zero completions. Arena required login on submission. Qwen Chat ended with `ERR_CONNECTION_RESET` in Chromium. On the same machine, `curl` resolved Qwen Chat's DNS name and timed out while connecting. The OpenRouter control returned HTTP 200. The cause of the route failure remains unknown.

| Checkpoint | OpenRouter ID | Reasoning control |
|---|---|---|
| Qwen4 Max | `qwen/qwen4-max` | Advertised |
| Qwen3.8 Max 0902 | `qwen/qwen3.8-max-0902` | Advertised |
| Qwen3.8 Max Prime | `qwen/qwen3.8-max-prime` | Advertised |
| Llama 4 Scout | `meta-llama/llama-4-scout` | Unavailable in the verified listing |

[Playground with Qwen4 Max, Qwen3.8 Max 0902, and Scout](https://openrouter.ai/chat?models=qwen/qwen4-max,qwen/qwen3.8-max-0902,meta-llama/llama-4-scout) · [Model catalogue](https://openrouter.ai/models) · [Scout model card](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)

Use one fresh conversation per case with the recorded prompt and web tools disabled. Action choice and answer quality can be scored from the final responses. Estimate the On/Off difference on completed pairs from the same platform.
