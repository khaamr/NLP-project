# Proof-check record

This document records checks actually performed on November 8, 2026. It does not certify that a method is reliable for deployment.

## Notebook and numerical checks

- Executed every ordinary notebook code cell in a fresh Python 3.12 Jupyter kernel. The expensive research switches remain off in that execution; actual model runs are recorded separately.
- Validated the notebook against the nbformat schema.
- Executed the numerical test suite, including empty answers, repeated tokens, alternative references, tied scores, zero coverage, missing unanswerable classes, invalid outputs, calibration-bin boundaries, paired bootstrap fixtures, grouped splits, and the adaptive correctness estimator.
- Compared exact match and token F1 with the official SQuAD evaluator on 1,000 generated string pairs: 2,000 matching scores.
- Used a separate correctness target for a generated candidate; did not substitute the label that a question has an answer.
- Checked that zero-coverage risk is undefined and that invalid outputs cannot receive credit as deliberate abstentions.

## Real data

- Parsed all 130,319 SQuAD training questions and 11,873 development questions; checked all supplied answer offsets against their original context text.
- Confirmed no whitespace-normalized context overlap between the training and development files, and no context overlap among the four internal training partitions.
- Parsed all 250 BBH disambiguation examples using the transformation documented by AbstentionBench: remove the ambiguous answer option and map its target to abstention.
- Recorded file checksums and source URLs in `planning/data_provenance.json`.
- Recorded a frozen model revision and benchmark source revisions. Data and weights remain outside the delivered repository bundle.

## Real-model smoke test

- Ran the frozen Qwen2.5-0.5B-Instruct model locally on four SQuAD and four ambiguity examples under forced-answer and abstention prompts.
- Executed two LoRA optimizer updates on four training examples and ran subsequent inference.
- Confirmed that the inspected base weight stayed byte-for-byte unchanged, adapter weights received nonzero updates, and prompt tokens were masked in the training loss.
- Preserved raw predictions, ids, configurations, losses, and limitations in `results/engineering_pilot.json`.
- The balanced, length-filtered convenience samples and two updates support an engineering check only. They cannot establish a method ranking.

## Small end-to-end comparison

- Executed both the base and LoRA-adapted models on the same 32 SQuAD and 32 ambiguity evaluation questions after removing engineering-pilot contexts.
- Used distinct 32-question tuning, calibration, and policy-selection samples. The same fitted policy was transferred to ambiguity evaluation, without tuning it on ambiguity labels.
- Trained rank-8 LoRA on 64 training examples for one epoch, using eight optimizer updates. Hyperparameters were starting choices, not optimized values.
- Preserved raw predictions, sample ids, correctness labels, confidence vectors, calibration settings, thresholds, metrics, losses, and limitations in `results/small_comparison.json`.
- Recomputed the recorded confidence-policy decisions and risk-coverage summaries from the saved vectors. Checked paired evaluation ids and identical policy parameters across the two datasets.
- The strict 10% empirical policy-risk criterion yielded no qualifying threshold with at least five returned answers. Those policies had zero evaluation coverage and undefined selective risk. This does not establish useful reliability, and is explicitly discussed in the notebook.

## Literature review and PDF

- Verified nine real bibliographic sources against primary-source publication or arXiv pages.
- Checked that every review paragraph has numerical citations and every cited key has a bibliography entry.
- Compiled the complete LaTeX document, including its title page, table of contents, literature review only, and references.
- Rendered all six PDF pages and inspected their layout. The final build has no unresolved citation or overfull-box warnings.
- Left the author field unspecified because author names have not been supplied.

## Corrective audit on November 8

The follow-up review added five regression tests; all 26 tests now pass. Research outputs use new files, training selection accounts for prompt plus target plus end token, and inference selection checks both prompts. All 16 ordinary notebook cells were re-executed after those edits. The historical model results and report remain unchanged. See `planning/commit_audit.md` for the findings, `scripts/verify_project.py` to repeat the checks, and `ROADMAP.md` for the current work checklist.

## Remaining research

The assignment includes a complete small-scale comparison workflow, but broad benchmark evaluation, multiple seeds, hyperparameter comparisons, semantic human review, and context-level uncertainty intervals remain research tasks. The recorded small comparison is exploratory. Further requested work should improve these substantive limitations; automated scheduling was removed by the user. Do not generate empty commits or claim unexecuted checks.


## AmbigQA milestone, November 21

The separate pilot validates the authors' light release (10,036 training/2,002 development questions), excludes training overlap and normalized-question duplicates, and freezes 32 IDs before generation. All 35 project tests passed, including nine AmbigQA schema/selection tests. The unmodified pinned authors' answer scorer passed eight known-score fixtures; its source and dependencies are checksum-verified. The preparation command rechecked cached source bytes and license. The notebook now contains 39 cells; all 17 ordinary code cells executed in a fresh Jupyter kernel, with no errors and Plotly-only figures.

The local Qwen run contains 64 raw completions on paired question IDs. Only 11 single-answer outputs and zero interpretation-list outputs met their schemas; failures remain in the denominator at score zero. This supports an engineering format-failure finding, not a scientific ranking. No edit-F1, manual semantic judgment, new LoRA training or fixed SQuAD holdout generation was performed. Historical results and the literature-review PDF are unchanged.

## Training-only format contribution

The proposed format change uses two training demonstrations and 16 separate training diagnostics, with no shared normalized question. A fresh 64-question reserve excludes training questions and the 32-question previous pilot; it has not been run. The original parser and historical results are unchanged. All 42 project tests passed, including seven new format-manifest and prompt-construction checks. The notebook now has 41 cells, with all 18 ordinary code cells executed in Jupyter and Plotly-only figures.

The recorded counts, 6 to 15 valid single-answer lists and 0 to 11 valid interpretation lists out of 16, describe training formatting only. Raw responses, exact ids, code/manifest hashes, token counts and reproduction instructions are preserved. The review checklist asks avv524 to verify split separation and the unchanged parser before any fresh evaluation. No approval or semantic-quality improvement is claimed.

## Paired uncertainty audit, November 21

Added source-verified reconstruction and 5,000 paired whole-group resamples per historical dataset. Every point estimate matches the saved policies. Twelve new tests check whole unequal groups, repeated draws, exact enumeration of pooled scores, pairing, seed/order replay, undefined risks and differences, input rejection, source alignment, and report provenance. All 54 project tests passed. All 19 ordinary notebook code cells executed in a fresh Jupyter kernel, with Plotly-only figures. The full verifier also checked the original data hashes, answer offsets and context splits.

The 32 observed questions per dataset have 32 distinct groups; unequal groups were tested with synthetic fixtures. All strict confidence policies have undefined risk in every resample, and some precision comparisons are conditional on defined draws. The audit performs no model generation or fitting and adds no semantic labels. The reserved SQuAD and AmbigQA holdouts, historical prediction files, and literature-review PDF are preserved. Independent review is requested from avv524; no approval is claimed.

## Development policy audit, November 26

Verified the SQuAD training source hash, original context-separated role membership, and prediction IDs. Reconstructed raw-confidence frontiers and six risk-budget diagnostics without model generation or evaluation scoring. Ten new tests cover ties, invalid candidates, minimal counts, infeasible limits, maximal coverage, score transformation, input order, malformed inputs, saved result replay and provenance. All 64 tests pass. All four cells in the new standalone notebook executed in Jupyter; both graphs use plotly_white. The primary assignment and literature-review PDF remain unchanged.

## Notebook release checks

The verifier now rejects an empty notebook collection and saved execution-error outputs in either notebook. Three regression tests cover missing files, a traceback in the second notebook, and preservation of successful output. All 67 project tests pass; both notebook schemas and all artifact hashes were checked. This check detects recorded failures; it does not itself re-execute notebooks or certify their research conclusions.

## Adaptive development audit, December 2

Reconstructed each adaptive correctness estimator from the original tuning predictions and source contexts. Calibration-role temperatures and policy-role 10% thresholds reproduce the historical settings. The complete raw-confidence comparator also reproduces its saved JSON. Both adaptive rankings have a lowest attainable risk of 2/7 with at least five answers, still above 10%. No new model outputs, held-out scoring or policy selection occurred.

All 79 tests pass, including 12 new reconstruction and separation checks. All three code cells in the new standalone adaptive notebook executed in a fresh Jupyter kernel with a Plotly white-theme figure. The full verifier checked three notebook schemas, syntax, comment style, artifact checksums and the original data hashes, answer spans and context splits. Historical experiments, earlier notebooks, frozen holdouts and the literature-review PDF are preserved. See [the procedure and limitations](planning/adaptive_policy_diagnostics_v1.md).

The full check also exposed an existing uppercase opening comment in `scripts/run_research.py` that violated the verifier's comment-style contract and differed from the prior checksum. Restored its original module docstring; no runner behavior changed.
