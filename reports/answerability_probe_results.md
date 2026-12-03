# Directly judging answerability

We tested whether a model's judgment of answerability was more useful than confidence in its proposed answer. The fresh SQuAD sample paired one answerable and one unanswerable question for each of 128 passages, giving 256 questions. The BBH transfer check contained only 19 questions from 11 previously unused templates. [Protocol](../planning/answerability_probe_v1.md), [results](../results/runs/answerability-probe-v2/summary.json)

Both rankings used the same forced-answer candidate pool. The direct judgment averaged two label-order margins and required two additional evaluations per query.

| Model and dataset | Token-confidence AUROC | Direct-answerability AUROC |
|---|---:|---:|
| Qwen2.5 0.5B, SQuAD | 0.512 | 0.570 |
| Qwen2.5 1.5B, SQuAD | 0.551 | 0.811 |
| Qwen2.5 0.5B, BBH | 0.400 | 0.556 |
| Qwen2.5 1.5B, BBH | 0.733 | 0.600 |

For 1.5B on SQuAD, the paired AUROC gain was 0.260, with a 95% passage-bootstrap interval of [0.190, 0.329]; grouping by article gave [0.182, 0.341]. The 0.5B gain and both BBH differences had intervals spanning zero. The tiny transfer sample does not establish a general advantage.

At equal coverage of 128/256 SQuAD questions, the 1.5B direct ranking reduced unsupported answers from 61 to 38, but total errors fell only from 72 to 69 because it also selected 20 more wrong answers on answerable questions. For 0.5B, unsupported answers fell from 66 to 55 while total errors increased from 80 to 85. Better answerability ranking therefore did not automatically mean better returned answers.

A [second execution registration](../planning/answerability_probe_execution_v2.md) reduced batching after GPU memory failures and recollected both models. It preserved the prompts, data and metrics. No deployment cutoff or universal transfer claim follows from this experiment.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/answerability_probe_results.md)
