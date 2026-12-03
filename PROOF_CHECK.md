# Verification record

We checked both the numerical analysis and the evidence behind it. The latest experiment release passed 139 project tests, both notebook schemas and 262 artifact hashes. Both notebooks ran in fresh Python 3.12 kernels with model execution disabled: 33 assignment code cells and four policy-diagnostics cells. Earlier checks also matched the official SQuAD scorer on 1,000 string pairs, giving 2,000 matching scores.

The five-model release replayed all 2,560 SQuAD/BBH predictions, paired intervals and strict scores. The extension checked 21 external source/resource files and passed 48 upstream IFEval tests. Its evidence audit decoded 3,960 stored responses and checked 2,480 static and 4,948 judge inputs; fixture prompts are included in those counts. The original datasets, model weights, registrations and raw outputs have their own checksums.

The math, AmbigQA and IFEval study collected 3,840 new generations. Its 3,960 stored records include 120 neutral-response aliases. We also retained failed output contracts, truncations, interrupted-run records and the post-pilot 16-problem math control.

## Repeat the checks

```sh
.venv/bin/python scripts/verify_project.py
```

The command runs the current tests and checks notebook schemas, saved errors, Python syntax, comment rules and the current artifact manifest. It does not rerun inference or execute notebooks. This documentation revision passed 141 tests and replayed the five-model, extension and math-control scores exactly. For replay against the original registered prose and code, use the [reproduction guide](REPRODUCING.md). The [extension verification](results/runs/benchmark-extensions-v1/verification.json) and [token audit](results/runs/benchmark-extensions-v1/evidence-audit.json) retain the detailed evidence.

The current data cache lacks the original SQuAD training source. Full training-file hashes, answer-span checks and split checks were verified earlier; the later extension rechecked the available development and BBH sources. PDF and slide rendering belong to earlier checks and were not repeated for this documentation edit. Independent human clarification ratings, more LoRA seeds and broader held-out tests remain open. The course rubric has not been supplied.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/PROOF_CHECK.md)
