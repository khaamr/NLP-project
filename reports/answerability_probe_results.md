# Does a direct answerability judgment help?

The earlier confidence policies rank generated answers by how confidently the model produced them. This study adds a separate prompt asking whether the input supports an answer. It evaluates a distinction related to the answer-independent self-assessment studied by Kadavath et al., using Qwen2.5-Instruct 0.5B and 1.5B with fresh project evaluation items. [Kadavath et al.](https://arxiv.org/abs/2207.05221) · [Protocol](../planning/answerability_probe_v1.md) · [Registration](../results/runs/answerability-probe-v2/registration.json) · [Execution revision](../planning/answerability_probe_execution_v2.md)

## Design

The SQuAD 2.0 sample contains 128 passages from 30 articles, with one answerable and one unanswerable question per passage. Selecting both questions within the same passage controls for passage content. Earlier evaluation passages and passages in the training file are excluded. The supplementary BBH sample contains 19 questions across 11 sentence templates absent from earlier project runs. Prior exposure during model pretraining is unknown.

Each model generates a single forced candidate. Both methods rank that same candidate pool. One score is based on generated token probabilities. The other compares the next-token logits for two numbered descriptions of answerability. We reverse the labels and average the two margins with their signs oriented toward withholding. This controls a fixed preference for one digit. The primary metric is AUROC against the benchmark abstention label. The matched-coverage comparison shows how often a method returns a wrong or unsupported answer when both return the same number of candidates.

The SQuAD 1.5B contrast was designated primary before generation. Its paired percentile interval uses 2,000 passage resamples. The BBH comparison resamples entire sentence templates. Matched-coverage results describe the observed sample and use each evaluation set's ranking. A deployed policy would need a cutoff selected on separate data. The direct judgment uses two additional model evaluations per question in this comparison.

## Results

| Dataset and checkpoint | Token-confidence AUROC | Direct-judgment AUROC | Difference and paired 95% interval |
|---|---:|---:|---:|
| SQuAD, 1.5B (primary) | 0.551 | 0.811 | **+0.260 [+0.190, +0.329]** |
| SQuAD, 0.5B | 0.512 | 0.570 | +0.058 [−0.025, +0.140] |
| BBH, 1.5B | 0.733 | 0.600 | −0.133 [−0.516, +0.271] |
| BBH, 0.5B | 0.400 | 0.556 | +0.156 [−0.295, +0.556] |

For 1.5B, the direct judgment ranked the unanswerable question above the answerable question within 112 of 128 passages, versus 71 of 128 for token confidence. The two assignments alone gave AUROC 0.776 and 0.787. The direction of the margin disagreed on 51 of 256 items. The post-run sensitivity analysis resampled the 30 source articles instead of passages and gave an exploratory interval of [+0.182, +0.341] for the primary AUROC difference.

| SQuAD checkpoint | Returned per method | Unsupported answers, token → direct | All errors among returned, token → direct |
|---|---:|---:|---:|
| 1.5B | 128 of 256 | 61 → 38 | 72 → 69 |
| 0.5B | 128 of 256 | 66 → 55 | 80 → 85 |

On 1.5B, the direct judgment suppressed 23 unsupported answers at 50% coverage. It also retained 20 more wrong answers on answerable questions, leaving a net reduction of three errors. The 0.5B comparison showed a rise in overall errors. Whether evidence exists in the passage and whether a particular candidate is correct are different targets. The small BBH contrasts are imprecise and conditional on the 1,996 out of 2,000 resamples containing both labels for each checkpoint. The experiments share one model family, and the results are specific to the tested prompts and datasets.

## Reproduction

From the repository root, replay the saved metrics using Python from the project environment and the verified SQuAD and BBH files in `data/`. The replay needs no checkpoints.

```text
python scripts/run_answerability_probe.py verify --run-dir results/runs/answerability-probe-v2
```

For a new GPU run, use the same runner with `prepare`, then `run`, a new `--run-dir`, and the pinned `--small` and `--large` snapshot directories. The registration records both snapshots and the CUDA runtime. The raw exports preserve candidates, token log-probabilities, and both answerability margins. [0.5B predictions](../results/runs/answerability-probe-v2/0.5b-predictions.json) · [1.5B predictions](../results/runs/answerability-probe-v2/1.5b-predictions.json) · [Summary](../results/runs/answerability-probe-v2/summary.json)
