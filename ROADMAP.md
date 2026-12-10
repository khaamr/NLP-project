# Project status

We have completed the planned experiments and published the results. The main finding is a trade-off: reducing unsupported answers can also remove useful answers. The answerability and clarification follow-ups show why confidence and question generation need separate evaluation.

## Completed

| Work | Evidence |
|---|---|
| Data separation, frozen IDs and paired evaluation | [Protocol](planning/evaluation_protocol_v1.md) |
| Prompting, LoRA and BBH size/order checks | [Results](reports/prompting_lora_results.md) |
| Calibration, risk budgets and direct answerability | [Confidence](reports/confidence_adaptive_results.md), [answerability](reports/answerability_probe_results.md) |
| Controlled and public clarification | [Controlled](reports/clarification_results.md), [public](reports/public_clarification_results.md) |
| Three-person CLAMBER clarification review: 46 questions and 138 ratings | [Human evaluation](reports/clamber_human_evaluation.md) |
| Format sensitivity and trivial baselines | [Metrics](reports/evaluation_metrics_results.md) |
| Five additional models and three complementary tasks | [Models](reports/multimodel_results.md), [extensions](reports/benchmark_extensions_results.md) |
| Three LoRA seeds on 512 new SQuAD questions and 128 reused BBH questions | [Replication](reports/sft_replication_results.md) |
| Nested training sizes, matched updates and three seeds at 512 examples | [SFT training-size extension](reports/sft_robustness_results.md) |
| Executed notebooks, literature review, slides and named contributions | [Deliverables](SUBMISSION.md) |
| Final experiment commits published on `main` | Research releases `89bcdcd`, `4621605` and `58e5f91` |

## Remaining

The clarification review is complete: Amira, Vlad and Victoria each rated all 46 valid CLAMBER questions, with 138 labels and reasons retained. The [human evaluation](reports/clamber_human_evaluation.md) reports agreement, majority labels and limitations. Independent completion was confirmed by a participant; file checks verify the records rather than reviewer independence.

For submission, check the exact rubric, author identifiers, group number, required format and deadline. These details have not been supplied. Uploading the repository does not submit the project to the course. See the [submission checklist](SUBMISSION.md#final-checklist).

The original stage calendar and acceptance criteria remain in the full record below. We do not add empty commits or treat planned work as completed evidence.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/ROADMAP.md)
