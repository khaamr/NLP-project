# Results and team contributions

Our experiments ask when a model should answer, abstain or request missing information. We learned that these decisions need different checks: answer accuracy alone hides unnecessary abstention, while a plausible question may fail to resolve ambiguity.

| Report | Main question |
|---|---|
| [Prompting and LoRA](prompting_lora_results.md) | Does adaptation reduce unsupported answers without losing useful ones? |
| [Confidence and adaptive abstention](confidence_adaptive_results.md) | Can confidence select a reliable subset of answers? |
| [Direct answerability](answerability_probe_results.md) | Does judging answerability work better than token confidence? |
| [Controlled clarification](clarification_results.md) | Does one question help when intent is hidden? |
| [Public clarification](public_clarification_results.md) | Are the questions useful on CLAMBER and AmbigQA? |
| [CLAMBER human evaluation](clamber_human_evaluation.md) | How did three human reviewers rate all 46 valid clarification questions? |
| [Evaluation metrics](evaluation_metrics_results.md) | What do formatting and trivial baselines change? |
| [Five-model comparison](multimodel_results.md) | Do the original behaviors extend across checkpoints? |
| [Math, AmbigQA and IFEval](benchmark_extensions_results.md) | What happens beyond the original QA tasks? |
| [Hosted Qwen and Scout pilot](hosted_batch_results.md) | Which actions do the models choose on 12 batched and 18 standalone cases? |
| [LoRA replication](sft_replication_results.md) | Does the SQuAD result hold across three training seeds? |
| [Training data scaling](sft_robustness_results.md) | Do more distinct examples or repeated epochs improve the reliability–utility trade-off? |
| [Preference optimization](preference_extension_results.md) | Does DPO improve on matched supervised controls? |
| [Joint correctness ranking](joint_policy_results.md) | Do confidence and answerability jointly rank correct answers? |
| [QuAC/LTT summary](full_ltt_results.md) | Did any candidate obtain a risk-control certificate? |
| [Full LTT saved outputs](../results/runs/full-ltt-v1/README.md) | Where are the completed 0.5B MPS run and the separate CUDA archive, and which integrity checks passed? |

The [final short technical report](short_technical_report.pdf) summarizes the completed experiments in five pages. Its [LaTeX source](short_technical_report.tex) includes the eleven references from the previous short PDF; the eight vector figures in `figures/` were recovered from that PDF without redrawing. To compile, run `pdflatex short_technical_report.tex` twice from `reports/`.

The [literature review](literature_review.pdf) contains six pages and nine numerical references; its [LaTeX source](literature_review/main.tex) is included. Methods and experimental results are in the notebooks and reports. The [slides](project5_defense.pptx) cover the original findings.

## Team contributions

Amira established the repository, literature review, original notebook, datasets, evaluation code, fixed splits and early exploratory experiments. Victoria worked on prompting, the larger fixed comparison, LoRA training and paired model outputs, including the Colab nested training-size study, matched-update comparison and paired error transitions across three seeds. Vlad worked on calibration, confidence thresholds, transfer analysis, curves and adaptive feature comparisons. The BBH size/order checks and clarification study were joint extensions. This preserves the project's original three-person division of work.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/README.md)
