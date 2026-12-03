# Defense guide

**Authors:** Amira, Victoria, and Vlad.

**Opening:** This project studies when small language models should answer, abstain or ask for clarification. We evaluate the decision and the answer separately, because fewer unsupported answers can come at the cost of withholding useful answers.

Use the three findings below as the presentation's main argument. The confidence-policy, checkpoint-size and formatting studies provide supporting evidence. The individual reports preserve the full methods and caveats.

## 1. LoRA changes the abstention-coverage trade-off

On the fixed SQuAD comparison, LoRA with abstention prompting reduced definitive answers on unanswerable questions from 63/69 to 37/69, or 91.3% to 53.6%. Overall coverage fell from 118/128 to 75/128, or 92.2% to 58.6%. Correct definitive answers fell from 25 to 22. The paired interval supports a reduction in unsupported answers on this sample, but that reduction alone does not establish a more useful system.

Explain the trade-off before discussing adaptation efficiency. The adapter used 256 training examples and one seed, and its behavior did not transfer usefully to the BBH abstention setting. [Primary results](prompting_lora_results.md)

**Likely question:** Did the model become more reliable simply because it answered less?

**Answer:** We report coverage and selective risk together and inspect answerable coverage. The supplementary action metrics and always-abstain baseline make the cost visible. Always abstaining scores 53.9% on SQuAD's combined system accuracy, versus 42.2% for LoRA, while returning no answers. [Baseline analysis](evaluation_metrics_results.md#action-selection-and-trivial-baselines)

## 2. Answerability and answer confidence measure different things

In the fresh SQuAD answerability experiment, 1.5B direct judgments increased AUROC against the unanswerable label from 0.551 for token confidence to 0.811. The paired difference is +0.260 with a 95% interval of +0.190 to +0.329. At equal coverage of 128 out of 256 questions, unsupported answers fell from 61 to 38, but total errors fell only from 72 to 69. Finding evidence exists and generating the correct answer are different capabilities. [Answerability results](answerability_probe_results.md)

Keep this fresh 1.5B comparison separate from the earlier 0.5B LoRA comparison. The direct judgment used two additional model evaluations per question, and the matched-coverage ranking is descriptive. A deployment threshold would need separate development data. The small fresh BBH follow-up does not establish transfer.

**Likely question:** Does 0.811 AUROC mean 81.1% answer accuracy?

**Answer:** No. AUROC measures how the score ranks answerable versus unanswerable inputs. It does not measure final-answer accuracy. The equal-coverage error counts show the practical limit.

## 3. Automatic clarification remains unreliable

In 24 controlled ambiguous prompts, 0.5B spontaneously asked once and 1.5B never asked under the optional clarification policy. Neither checkpoint achieved a correct answer grounded by newly supplied scope in that policy. On public CLAMBER questions, the optional prompt asked on 14/16 ambiguous and 16/16 clear items; the single-assistant review rated none as resolving. These studies expose both deciding when to ask and generating a useful question as limitations. [Controlled results](clarification_results.md) · [Public results](public_clarification_results.md)

At the primary AmbigQA budget of 12 queries, all three selection strategies scored 2.08% exact match. Supplementary token F1 was 9.07, 9.40 and 9.86 points for token confidence, lexical entropy and meaning-cluster entropy, respectively. The semantic-minus-token interval includes zero. We cannot conclude that one strategy is superior. Independent human question-quality ratings remain pending.

**Likely question:** Do the negative results mean clarification never helps?

**Answer:** The results concern the tested small checkpoints, prompts and samples. A targeted reply helped in a controlled example, but the models did not choose to ask reliably. The evidence supports a limitation in this setup, not a universal conclusion about clarification.

## Supporting diagnostics and closing

The BBH format analysis recovered ten correct bare `B` outputs, increasing 1.5B correct answers from 19 to 29 out of 89 answerable items under a narrow relaxation. This diagnoses output-format failure. It is post-hoc and supplements the strict score; it is not a new held-out model improvement. [Metric report](evaluation_metrics_results.md)

The 139 automated tests and fresh notebook execution check implementation and reproducibility. They do not prove the scientific hypotheses. Keep the one-family and one-seed limits tied to the LoRA experiment. The newer checkpoint comparisons span unequal sizes and training and remain exploratory.

**Closing:** The project demonstrates that abstention, answerability assessment and clarification need separate evaluation. The most useful outcome is understanding which errors decrease, which useful answers are lost, and where the evidence remains inconclusive.

## Named contribution summary

- **Amira:** original project foundation, literature review, initial notebook, dataset/scoring code, split preparation and exploratory studies.
- **Victoria:** fixed prompting and LoRA comparison, prompt checks, adapter training and paired outputs.
- **Vlad:** confidence and adaptive abstention, calibration, operating thresholds, transfer analysis, curves and feature comparison.

These names replace the existing Participant 0/1/2 roles in the supplied order. The repository records the checkpoint-size, option-order and clarification studies as joint extensions. Keep this summary consistent with [the team record](README.md#team-contributions); do not infer sole authorship from the person presenting a result.


## If asked about the broader model and dataset checks

We ran all five newer checkpoints on 64 matched GSM8K problem pairs, the existing 48 AmbigQA queries and a 64-prompt IFEval diagnostic covering 25 instruction types. These are exploratory extensions, with different output budgets and separate correctness rules. [Results and complete evidence](benchmark_extensions_results.md)

The strongest methodological lesson is the math response procedure. On the same 16 complete problems, numeric-only scoring credited 0–1 answers per model; a longer calculation-allowed control credited 10–15. Prompt, cap and extraction changed together, so we cannot isolate their effects. The control was planned after seeing failures and is not a new holdout. Neither table is a full official GSM8K or AbstentionBench score.

At 12 AmbigQA clarifications, all five semantic-minus-token EM and F1 intervals include zero. That does not prove equivalence or that clarification never helps. IFEval strict prompt scores range from 56.25% to 79.69%; those are mechanical constraint checks, with truncation reported separately. We keep these findings alongside the three central findings above, without treating them as evidence that the LoRA effect transfers across model families.
