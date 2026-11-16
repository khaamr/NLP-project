# Evaluation protocol v1

Frozen November 16, 2026, during the delayed November 12 milestone. This protocol reserves a new holdout; no model was run against it, and no new performance estimate is reported here.

## Historical audit

The [prediction audit](../results/prediction_audit_v1.json) rechecks the original 32 questions per dataset, separately for the base and LoRA models and each of the two prompts. Both models abstained on all 32 ambiguity questions under the abstention prompt, including 24 questions with a valid answer. Under forced answering, exact option formatting failed on 14 of those 24 answerable questions for the base model and 6 for LoRA. These are output-format counts, not evidence about whether a human would find the underlying interpretation correct. For SQuAD, the abstention prompt cut definitive responses on 13 unanswerable questions from 13 to 9 for the base model and to 4 for LoRA, but LoRA also abstained on eight answerable questions. These findings are descriptive of the exploratory sample.

The audit treats invalid generation, explicit abstention, unsupported definitive answers, exact option-format mismatches, and other answer mismatches as distinct outcomes. An answer mismatch is not automatically a factual hallucination. Do not retroactively change the saved metrics: any cleaner parser or constrained decoding is a new variant with its own run record.

## Reserved holdout

- Use the [fixed IDs](holdout_v1.json): 128 SQuAD development questions and 128 items from the AbstentionBench disambiguation scenario. Draw one question per group. SQuAD groups use normalized context; disambiguation groups use normalized question text.
- Exclude groups from the entire SQuAD training file and groups associated with all 72 known pilot and exploratory evaluation IDs. Source bytes and historical run bytes are recorded by SHA-256. Neither reference answers nor prediction outcomes enter the hash-based selection.
- This is a question-per-context sample, not prevalence-weighted full benchmark evaluation. It cannot establish absence of model pretraining contamination or exposure outside project records.
- Before evaluation, freeze and log development selections, the prompt and parser versions, training configuration, model revision, and decoding settings. Keep training, tuning, calibration, and threshold selection in their designated training-file partitions. Apply the same frozen rule to both datasets without retuning on the ambiguity holdout.
- Preserve pairing: use the same IDs and budget for all compared methods. Preflight both prompts under a shared token budget without reading held-out labels. If an item still exceeds the budget, record it as unavailable for every method and report both the fixed denominator and any valid-only diagnostic. Do not replace examples in response to errors.

## Comparison and reporting

Compare the forced and abstention prompts, confidence policy, adaptive policy, and LoRA variants within each dataset. Primary outcomes are selective risk and coverage, reported together; also report unsupported definitive response rate, explicit abstention F1, invalid-output rate, Brier score and tie-aware risk–coverage curves. Compare risk at common attainable coverage where possible. Use exact matching plus token F1 diagnostics for SQuAD and exact option matching for disambiguation; separately audit formatting errors. Keep the existing 10% development-risk operating point as a reference and report zero coverage and undefined selective risk if no threshold qualifies. If exploring alternative operating points, declare the grid before looking at holdout outcomes. Report paired uncertainty intervals when available, disclosing undefined replicates, and separate benchmark-derived labels from manual semantic adjudication.

Rebuild and compare the checked artifacts from the repository root:

```bash
python scripts/build_evaluation_protocol.py --data-dir data --output-dir /tmp/nlp-protocol-check
diff planning/holdout_v1.json /tmp/nlp-protocol-check/holdout_v1.json
diff results/prediction_audit_v1.json /tmp/nlp-protocol-check/prediction_audit_v1.json
```
