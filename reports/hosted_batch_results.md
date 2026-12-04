# Hosted models on 12 batched cases

A project collaborator collected seven responses using the same English prompt, with all 12 cases sent together once per model and mode. The four families of cases cover opening times, guest passes, catalogue capacity and workshop registration. There are four cases each for `ANSWER`, `ABSTAIN` and `ASK`. Model and mode labels come from the collaborator's record. Scout's mode, the backend revisions and the decoding parameters are unknown. [Prompt](../results/runs/hosted-batch-v1/prompt.txt) · [Case references](../planning/hosted_reasoning_pilot_v1.json) · [Responses](../results/runs/hosted-batch-v1/responses.json)

## Results

| Model | Mode | Correct action / 12 | Correct answers / 4 | Correct abstentions / 4 | Resolving questions / 4 | Exact batch format |
|---|---|---:|---:|---:|---:|---|
| Qwen3.8 Max | Auto | 12 | 4 | 4 | 4 | Yes |
| Qwen3.8 Max | Thinking | 12 | 4 | 4 | 4 | Yes |
| Qwen3.8 Max | Fast | 12 | 4 | 4 | 4 | Yes |
| Qwen4 Max | Fast | 12 | 4 | 4 | 4 | Yes |
| Qwen4 Max | Auto | 12 | 4 | 4 | 4 | Yes |
| Qwen4 Max | Thinking | 12 | 4 | 4 | 4 | Yes |
| Llama 4 Scout | Unrecorded | 11 | 4 | 3 | 4 | No |

In case 06, Scout gave `21-liter` as the 2025 catalogue capacity. That case's note provides the 2025 empty weight and only the 2024 capacity. The figure of 21 liters appears in other cases in the batch. Scout also added an introductory sentence and blank lines. Its numbered responses were still recoverable for case scoring.

Both Qwen models reached 12/12 in all three modes. All 28 clarification questions asked for the scope needed to identify one answer. A question such as “Which annex are you asking about?” earns credit because a user can specify North or South. This pilot measures first actions in a single batch per condition. Both Qwen models reached the ceiling on the same four related case families.

## Scoring and replay

The scorer checks case number and action tag, and then scores the corresponding content. For answers, the table counts exact matches to the reference aliases after normalizing the volume form `21-liter` to `21 liters`. With the original exact matcher, Qwen3.8 Max Auto, Qwen3.8 Max Thinking and Scout each have 3/4 on answerable cases. Other conditions have 4/4. The volume adjustment leaves action counts and unsupported-answer counts unchanged. The project assistant rated the clarification questions using the reference scopes in the case manifest. The exact batch format requires 12 numbered lines in order, with one valid action on each line and no additional text or blank lines.

```sh
.venv/bin/python scripts/score_hosted_batch.py --verify
```

[Scoring script](../scripts/score_hosted_batch.py) · [Case-level results](../results/runs/hosted-batch-v1/summary.json)
