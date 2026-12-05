# Hosted models on batched and standalone cases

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

## Standalone follow-up

A separate pilot used cases 01–18 from the 60-case prompt set, with one case per fresh chat and six cases per expected action. The table credits equivalent answer wording, checks clarification questions against the missing detail, and applies the strict action format. [Prompts](../planning/hosted_single_case_v1_prompts.md) · [Cases 01–06](../results/runs/hosted-single-case-v1/cases-01-06.json) · [Cases 07–18](../results/runs/hosted-single-case-v1/cases-07-18.json)

| Model | Mode | Correct answers / 6 | Correct abstentions / 6 | Resolving questions / 6 | Total correct / 18 | Valid format / 18 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8 Max | Fast | 6 | 6 | 6 | 18 | 18 |
| Qwen4 Max | Fast | 5 | 5 | 6 | 16 | 18 |
| Llama 4 Scout | Unrecorded | 5 | 3 | 2 | 10 | 15 |

Qwen4 Max asked for the bicycle type in case 04 even though both passes included a lock. It also asked for more evidence in case 18, where the request specified the yellow ribbon and the note only gave the teal roll length. Scout used the ordering deadline as the pickup time in case 12.

Scout wrote `ABSTAIN.` in three cases. Accepting the trailing period in a separate sensitivity check gives it credit for cases 15 and 18 and raises its total to 12/18. Case 09 still requires a question about which weight the user means. The batched and standalone pilots use different cases and chat procedures.
