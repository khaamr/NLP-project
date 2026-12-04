# Defense guide

We would organize the presentation around three findings.

LoRA reduced unsupported SQuAD answers from 91.3% to 53.6%, but coverage fell from 92.2% to 58.6%. On the BBH template-disjoint subset, both base and LoRA avoided all 30 ambiguous questions and gave no correct answers on the 68 answerable ones. Explain why abstention needs a coverage measure. The training-size study compares adding distinct examples with repeating epochs at matched update budgets. Neither strategy dominates. On its partially overlapping SQuAD sample, increasing from 256 to 512 examples reduced unsupported answering by 12.24 points but lost 7.03 points of answerable accuracy; superiority over always abstaining was not established. [Extension](sft_robustness_results.md) [Evidence](prompting_lora_results.md)

Answer confidence and answerability were different targets. Qwen2.5-1.5B's direct answerability judgment improved SQuAD AUROC from 0.551 to 0.811, with a paired difference interval of [0.190, 0.329]. Our small BBH sample did not establish transfer. Development risk budgets also failed to guarantee holdout risk. [Answerability](answerability_probe_results.md), [confidence](confidence_adaptive_results.md)

Automatic clarification remained unreliable. Optional questions rarely helped in controlled dialogues, and none resolved the ambiguous CLAMBER items in the single-assistant review. Equal-budget AmbigQA results did not establish a semantic-entropy advantage. Independent human ratings are still pending. [Controlled](clarification_results.md), [public](public_clarification_results.md)

If asked about extensions, explain that the five newer checkpoints answered more BBH questions correctly but also answered more ambiguous ones. In math, changing the prompt, token budget and extraction together raised scores from 0–1 to 10–15 out of 16. The 64-prompt IFEval slice covered all 25 instruction types but was not a full benchmark ranking. [Extended results](benchmark_extensions_results.md)

Amira can introduce the question, literature and data; Victoria can explain prompting and LoRA; Vlad can explain calibration and transfer. Use the [named contributions](README.md#team-contributions) for attribution. Close with the limits: small exploratory samples, three LoRA seeds per main training size on one checkpoint, response-format sensitivity and pending human review.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/reports/defense_guide.md)
