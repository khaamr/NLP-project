# Verification record

We checked both the numerical analysis and the evidence behind it. An earlier experiment release passed 139 project tests, both notebook schemas and 262 artifact hashes. Both notebooks ran in fresh Python 3.12 kernels with model execution disabled: 33 assignment code cells and four policy-diagnostics cells. Earlier checks also matched the official SQuAD scorer on 1,000 string pairs, giving 2,000 matching scores.

The five-model release replayed all 2,560 SQuAD/BBH predictions, paired intervals and strict scores. The extension checked 21 external source/resource files and passed 48 upstream IFEval tests. Its evidence audit decoded 3,960 stored responses and checked 2,480 static and 4,948 judge inputs; fixture prompts are included in those counts. The original datasets, model weights, registrations and raw outputs have their own checksums.

The math, AmbigQA and IFEval study collected 3,840 new generations. Its 3,960 stored records include 120 neutral-response aliases. We also retained failed output contracts, truncations, interrupted-run records and the post-pilot 16-problem math control.

## Repeat the checks

```sh
.venv/bin/python scripts/verify_project.py
```

The command runs the current tests and checks notebook schemas, saved errors, Python syntax, comment rules and the current artifact manifest. It does not rerun inference or execute notebooks. This documentation revision passed 141 tests and replayed the five-model, extension and math-control scores exactly. For replay against the original registered prose and code, use the [reproduction guide](REPRODUCING.md). The [extension verification](results/runs/benchmark-extensions-v1/verification.json) and [token audit](results/runs/benchmark-extensions-v1/evidence-audit.json) retain the detailed evidence.

The LoRA replication checked the original SQuAD and BBH data hashes, the frozen sample and all three saved adapters. The replay matched all 2,560 saved decisions. An independent calculation checked exact match and token F1 against the official SQuAD evaluator and reproduced the six paired system-accuracy intervals. [Replication and replay command](reports/sft_replication_results.md)

PDF and slide rendering were checked in the earlier release. The CLAMBER human review is complete: three reviewers supplied 138 labels and reasons for 46 questions. `python scripts/verify_clamber_human_evaluation.py` verified 22 artifact hashes, the frozen-source mappings, 48 outputs, 16 matched pairs, agreement metrics and condition tables. This replay does not establish reviewer independence or recheck the original coordinator key and raw dataset. See the [human evaluation](reports/clamber_human_evaluation.md).

## Colab training-size extension

The separate [SFT training-size report](reports/sft_robustness_results.md) retains the original Colab protocol and predictions. The [overlap audit](results/runs/sft-robustness-v1/integration_audit.json) documents the partial overlap with the later team replication and adds a post-hoc article-level bootstrap. Run `python scripts/verify_sft_results.py --data-dir data` for source rescoring. No new model training is required for these checks. In the integration replay, all 6,400 predictions across 35 evaluations were rescored against the supplied checksum-verified sources, nine training records and the context-bootstrap and confidence statistics were checked, and all 173 original Colab archive checksums matched. All three notebook schemas, Python syntax and comment rules passed. The local ZIP checkout ran 141 tests: 137 passed, three skipped and one historical replay test could not resolve the required Git commit because the ZIP does not contain Git history. Run the full verifier in a Git clone before merging.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/PROOF_CHECK.md)

## Additional checks

Run `python scripts/verify_preference_addon.py` to check the separate preference manifest. See the [notebook status](SUBMISSION.md#notebooks) for execution details. Checksums do not establish execution order. Run `python scripts/verify_ltt_saved.py` to verify the saved LTT records and recalculate both calibration tests from recorded counts. See the [LTT summary](reports/full_ltt_results.md) and [reproduction guide](REPRODUCING.md#quacltt) for the scope of these checks and the original CUDA source. Use the current verifier output for the final test and hash counts; the counts above describe historical releases.
