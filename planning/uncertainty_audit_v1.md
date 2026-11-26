# Paired uncertainty audit

November 21, 2026. This audit uses the original exploratory predictions. It performs no inference, training, threshold selection, or evaluation on the reserved holdouts.

## Question and use cases

Does an apparent improvement survive changes in which observed questions are represented? A support assistant may stop inventing answers by refusing too many useful requests. A document assistant may look accurate because several questions reuse the same paragraph. An evaluation dashboard may accidentally present a policy that never answers as having zero error. Report coverage, risk, and unsupported responses together to expose these cases. This analysis supports research interpretation; it does not validate a deployed assistant.

## Calculation and decisions

The audit verifies dataset bytes, aligns prediction IDs with source rows, reconstructs correctness and every frozen policy decision, and checks every point estimate against `results/small_comparison.json`. A mismatched row, target, score, or saved metric stops the calculation. Original predictions and thresholds remain unchanged.

Draw the observed number of groups uniformly with replacement and include all observed questions in each drawn group. Repeated groups retain their multiplicity. Use exactly the same draw for all methods. Whole-group sampling follows the cluster sampling construction described by Loy and Korobova [1]; our statistics describe fixed predictions, so there is no model refit. Pairing and percentile endpoints follow the resampling principles in the SciPy documentation [2]. These references explain the procedure, not the validity of our particular small sample.

Use normalized context hashes for SQuAD and normalized question hashes for the disambiguation scenario. Both historical samples happen to contain 32 distinct groups for 32 questions, so group and question sampling coincide here. The implementation is also checked with unequal, repeated context groups. Grouping does not capture every possible dependence, including questions about the same article or model pretraining exposure.

Calculate pooled question-level metrics in each draw, rather than averaging context-level ratios. An unequal group draw can therefore change the question count. The estimand remains the saved question-weighted score under an empirical distribution of observed groups. Do not relabel it a full-benchmark estimate or the one-question-per-context estimand in the future protocol.

Use 5,000 resamples, seed 42, and two-sided 95% percentile intervals with linear quantiles. This is a reproducible, modest computation budget, not an optimized parameter choice. Percentile intervals keep the calculation transparent. They can be inaccurate in small samples and collapse at boundaries. BCa or more draws would not recover information absent from the observed sample. These are marginal intervals without multiple-comparison adjustment, not a procedure for declaring a winning method.

Risk is undefined when no answer is accepted. Rates over answerable or unanswerable questions are likewise undefined if their required class is absent. Store `null` and count these replicates explicitly. If some replicates are undefined, label the finite-only interval **conditional on defined replicates**. For a difference, retain a replicate only when both component metrics are defined. If all are undefined, return no endpoints. Never replace undefined risk with zero.

## Observed findings

The [machine-readable report](../results/group_uncertainty_v1.json) records every method, nine decision metrics, paired differences, group mappings, source/code hashes, seed, and undefined counts. Differences are left minus right.

For the SQuAD abstention prompt, LoRA minus base coverage is -40.6 percentage points, with an exploratory interval from -56.2 to -25.0 points. The unsupported response rate among unanswerable questions falls by 38.5 points, with endpoints -66.7 and -12.5. However, selective risk rises from 60.7% to 80.0%; its paired difference has endpoints 0.0 and 39.6 points. Each policy's risk uses its own accepted answers, so this is not a comparison on identical accepted subsets. System accuracy changes by -9.4 points, with endpoints -31.2 and 12.5. These findings do not support a general reliability improvement.

All confidence/adaptive policies have zero coverage and undefined risk in all 5,000 resamples. Both models' abstention prompts also have zero coverage on the ambiguity scenario. Their zero-width coverage intervals describe these observed responses; they do not prove that future coverage is certainly zero. Some other conditional metrics have undefined draws: the SQuAD LoRA-minus-base abstention precision difference, for example, is undefined in 76 draws.

The calculation conditions on the fitted weights, prompts, thresholds, convenience sample and one training run. It excludes training variability, policy-selection variability and benchmark selection bias. No new semantic judgments, AmbigQA scores, or fresh holdout outputs were created.

## Reproduce and review with Vlad

From the project root, using the environment in the README:

```sh
python scripts/analyze_uncertainty.py --data-dir /path/to/data --output /tmp/new-uncertainty-audit.json
python -m unittest discover -s tests -v
python scripts/verify_project.py --data-dir /path/to/data
```

The output path must be new. Compare its JSON with the committed report. Run the notebook to inspect the Plotly figures.

Request `avv524` to review the focused pull request. No independent review is claimed until Vlad submits it. The concrete review tasks are:

- Check the exact-enumeration fixture, unequal group sizes, duplicate group draws, and identical-method zero differences.
- Check row pairing, source hashes, frozen thresholds and equality with saved point estimates.
- Inspect undefined risk and conditional precision intervals; confirm that the narrative keeps coverage and risk together.
- Review the existing AmbigQA protocol before any generation on its fresh reserve.

## References

[1] Loy, A., and Korobova, J. *Bootstrapping Clustered Data in R using lmeresampler*. The R Journal. https://journal.r-project.org/articles/RJ-2023-015/

[2] SciPy contributors. *scipy.stats.bootstrap*. Official documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
