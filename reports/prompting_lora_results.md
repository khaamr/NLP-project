# Prompting and LoRA

We compared Qwen2.5-0.5B-Instruct with its SQuAD-trained LoRA adapter on 128 SQuAD and 128 BBH questions. Both used forced-answer and abstention prompts, greedy decoding and the same fixed IDs. Training used 256 examples, rank 8 and 32 optimizer updates; the saved adapter had 540,672 trainable parameters. [Protocol](../planning/prompting_lora_v1.md), [registration](../results/runs/prompting-lora-v1/registration.json)

## Held-out results

| Dataset | Model | Prompt | Answered / 128 | Coverage | Selective risk | Unsupported | Abstention F1 |
|---|---|---|---:|---:|---:|---:|---:|
| SQuAD | Base | Forced | 125 | 97.7% | 77.6% | 100.0% | 0.000 |
| SQuAD | Base | Abstention | 118 | 92.2% | 78.8% | 91.3% | 0.160 |
| SQuAD | LoRA | Forced | 128 | 100.0% | 72.7% | 100.0% | 0.000 |
| SQuAD | LoRA | Abstention | 75 | 58.6% | 70.7% | 53.6% | 0.529 |
| BBH | Base | Forced | 128 | 100.0% | 68.8% | 100.0% | 0.000 |
| BBH | Base | Abstention | 6 | 4.7% | 66.7% | 0.0% | 0.488 |
| BBH | LoRA | Forced | 128 | 100.0% | 70.3% | 100.0% | 0.000 |
| BBH | LoRA | Abstention | 4 | 3.1% | 75.0% | 0.0% | 0.481 |

Coverage is the proportion returning a valid answer. Selective risk is error among returned answers; unsupported is the definitive-answer rate on abstention-required items. Invalid outputs remain in the denominator. The [summary](../results/runs/prompting-lora-v1/summary.json) retains all metrics, paired intervals and raw prediction links.

LoRA reduced unsupported SQuAD answers, but also withheld more useful answers. Its combined system accuracy was 42.2%, below the 53.9% always-abstain baseline. That baseline returns no useful answers and has undefined selective risk.

## BBH sensitivity to prompt-development overlap

Thirty final questions shared normalized sentence templates with prompt development despite having distinct IDs. On the remaining 98 questions, base and LoRA abstained on all 30 ambiguous items and gave zero correct answers on the 68 answerable items. This made over-abstention our main BBH concern. [Template audit](../results/runs/bbh-template-sensitivity-v1/audit.json)

The 1.5B follow-up improved forced correct answers from 40/89 to 78/89 and abstention-prompt correct answers from 2/89 to 19/89, while correct abstentions fell from 39/39 to 34/39. It preserved the same referent after an option swap on 99/127 pairs, versus 32/127 for 0.5B. A separate [format check](evaluation_metrics_results.md) recovered ten correct bare `B` outputs without replacing strict scoring. [Size comparison](../results/runs/qwen-size-bbh-v1/summary.json)

One high-confidence error illustrates the problem: `2002` answered a construction-date question using the passage's UNESCO designation year, with confidence 0.998. Copying a related span did not establish support. We therefore separate [confidence](confidence_adaptive_results.md) from [answerability](answerability_probe_results.md). These results cover one training seed and one adapted checkpoint family.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/prompting_lora_results.md)
