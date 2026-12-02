# Direct answerability scores versus confidence in a generated answer

## Question and sample

Does asking the model to assess whether an answer is supported give a better abstention signal than the token confidence of its own generated answer? Compare the two signals with Qwen2.5-Instruct 0.5B and 1.5B, using the pinned local snapshots from the earlier experiments.

- SQuAD 2.0 uses 128 distinct development-file passages. Each contributes one answerable and one unanswerable question. Exclude passages shared with the training file, earlier pilot or fixed holdout. SHA-256 ranking fixes the passages and the question within each class. Pairing controls passage content and gives a balanced sample. The fixed budget is 256 questions for each checkpoint and has no data-dependent stopping rule or target precision.
- The supplementary BBH analysis uses all well-formed two-option questions from templates absent from both the historical pilot IDs and the fixed 128-question run. Templates use the existing pronoun-normalization rule. The small remaining pool is exploratory.

## Candidate answers and scores

Produce one greedy candidate per input using the existing forced prompts and the 2,048 input / 32 output token budget. Use strict existing scoring and preserve invalid candidates in the question denominator. The baseline score for withholding the candidate is one minus the geometric mean of its generated-token probabilities. Use the same candidate for both rankings.

In a separate zero-shot prompt, ask whether the passage supplies the answer on SQuAD or whether more than one referent is plausible on BBH. The prompt contains the input and two numbered class descriptions. Compare the next-token logits for `1` and `2`. Run both assignments of class meaning to digit. For each assignment take the logit for withholding minus the logit for answering. Average the two margins. Save both oriented margins so the effect of the assignment can be inspected. The score is a ranking signal. No calibration or fitting is used.

## Outcomes and quality checks

- The primary contrast is the difference in abstention-label AUROC between the averaged probe and token confidence for Qwen 1.5B on SQuAD. Positive delta favors the probe. A paired 95% percentile interval wholly above zero supports the hypothesis for this design. An interval including zero leaves the direction uncertain.
- Secondary outcomes include the same AUROC contrast for Qwen 0.5B and exploratory BBH, the within-passage fraction of correctly ordered SQuAD pairs with half credit for ties, and error among accepted candidates at equal coverage. Each method accepts the highest-ranked eligible candidates up to half the questions, rounded down. If eligibility is lower, both accept all eligible candidates. Break score ties by the same fixed question hash order. Report errors, unsupported definitive answers, and accepted count. Compare probe margins under the two assignments and report the share whose sign differs, excluding exact ties from directional disagreement.
- Resample whole SQuAD passages or BBH templates with replacement, using 2,000 shared draws with seed 42. Compute AUROC only for resamples with both classes and report undefined draws. The primary and supplementary intervals condition on the fixed checkpoints and prompt. Matched-coverage risks use point estimates on the observed sample.
- Before inference, record source and code hashes, ordered IDs and groups, exact prompts, runtime, and checkpoint file hashes. Preflight the token budgets and verify that the digit labels each have one token. Fix the sample before scoring. Reject unmatched IDs, out-of-budget inputs, and nonfinite logits. Finish both checkpoint collections before scoring outcomes. Keep raw candidates and both margins for replay.
