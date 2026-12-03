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

## Fixed comparison engineering checks, December 2

- Verified the four downloaded source files byte-for-byte against their SHA-256 manifest. Rebuilt the fixed holdout and historical prediction audit; both matched the committed records. Checked normalized context groups, all source answer spans, and 2,000 SQuAD exact-match and token-F1 comparisons against the official implementation.
- Ran the project tests on Windows after restoring checkout LF line endings. Nine new tests exercise fixed IDs and role membership, prompt contracts, token-log-probability replay, overlength denominator handling, and the eligibility mask at fixed thresholds.
- Verified the pinned Qwen weight and tokenizer files and ran the real BBH development prompt comparison on the RTX 3080. The holdout configuration and source hashes were recorded before evaluation. A separate synthetic GPU fixture verified the PEFT save/load and token-confidence paths.
- Completed all 32 supervised LoRA updates and reloaded the saved adapter for inference. Recomputed evaluation labels, outcome flags and scores from the source data for 384 development and 1,024 holdout predictions. Verified eight model–dataset–prompt conditions, 5,000 paired bootstrap draws per dataset, and the decisions at all four recorded empirical-risk budgets.
- Executed 21 assignment code cells and four policy-diagnostics cells in fresh project kernels with model execution disabled; the two new sections read actual run artifacts and display white-theme plots. Rendered all eight defense slides.

## BBH checkpoint follow-up

- Verified the 1.5B weights, tokenizer and generation configuration against the pinned sources. Ran both checkpoints on the RTX 3080 and replayed scoring for all 766 predictions. Reproduced all 256 original-order 0.5B outputs from the earlier evaluation.
- Verified all 127 option swaps round-trip the original question and label, and bootstrap summaries replay exactly across 80 paired sentence-template groups. Three additional tests check label inversion, grouping of pronoun variants, and disjoint counts for invalid, answer, and abstention outcomes.
- Executed 22 assignment code cells and four policy-diagnostics cells in fresh project kernels. Verified both follow-up tables and rendered all nine defense slides.

## Confidence and adaptive policy diagnostics

- Replayed all registered operating points, score vectors and metrics from the verified inputs. Ran 5,000 paired draws using the 128 SQuAD passage groups or 80 BBH sentence-template groups. The supplementary diagnostics replayed exactly apart from their creation time.
- Added checks for finite output-only features, eligibility and score ties in AURC, and isolation of policy labels from estimator fitting and calibration. Executed 23 assignment cells and four policy-diagnostics cells in fresh kernels. Checked the four reliability panels and rendered the updated ten-slide defense deck.

## Clarification study checks

- Verified the pinned checkpoints and registered code, prompt and case hashes before evaluation. Ran both checkpoints on the RTX 3080. Replayed all 624 first turns and 108 follow-ups across both checkpoints; checked chronology, token confidence, dialogue IDs, and that the 58 informative simulator replies contained scope selectors without reference answers.
- Verified the paired metrics and all 50 question-review annotations by matching them to the registered records. The qualitative review is a separate, post-run analysis and does not alter scoring.
- Added six tests for disjoint groups, fixed denominators, absence of the selected fact in unavailable cases, scoped replies, strict parsing, and chance guesses. Executed 24 assignment cells and four policy-diagnostics cells in fresh project kernels, and rendered eleven defense slides.

## Public clarification and BBH sensitivity checks

- Rebuilt the BBH sensitivity analysis by sentence template from the source and original predictions. Recomputed scores and all 5,000 paired template resamples for both subsets.
- Verified two time-stamped registrations for the public-question study. Both registrations use the same selection, prompts, pinned model, runtime, budgets, and decoding. Verified replay of 192 greedy generations, 288 sampled answers, and all equal-budget rankings. Checked that no supplied AmbigQA rewrite contains a normalized reference answer alias.
- Matched the 46 shuffled qualitative ratings to their valid CLAMBER questions. Added tests for consensus alignment, complete-link grouping, and equal inquiry budgets. Executed 25 assignment cells and four policy-diagnostics cells, and rendered twelve defense slides.

## Direct answerability experiment

- Registered the protocol and code before inference at 16:55:27 UTC on December 2. The code manifest SHA-256 is `42ecd4718a7f5a3098ccc5c59e535f61d3cf4d0026872e87d320d7c9bbe30e7a`. Verified 128 SQuAD passages with one question per class and 19 BBH questions from 11 previously unused sentence templates. The selected prompts fit in 724 tokens for SQuAD and 229 for BBH.
- Checked AUROC with tied scores against scikit-learn, matched coverage with an ineligible candidate, and both orientations of the two-logit projection against the full model head on synthetic examples before registration.
- The initial process saved the complete 0.5B export. Both 1.5B attempts were interrupted while running near the GPU memory limit and saved no 1.5B predictions. A second registration reduces the classifier batch from eight to two and releases allocator cache between stages. The [execution revision](planning/answerability_probe_execution_v2.md) links the preserved first registration and runner.
- Verified that the second registration preserved sources, ordered IDs, prompts, snapshots, decoding, and bootstrap settings. The two 0.5B exports contain identical candidate records for all 275 inputs. The largest absolute change in an oriented margin was 0.000081.
- Replayed all 550 candidate exports and 1,100 oriented margins in the completed run and independently matched all four dataset/checkpoint AUROC pairs with scikit-learn. Verified the primary result with an exploratory article-level bootstrap. Added three focused tests and executed all 25 assignment code cells in a fresh kernel.

## Supplementary evaluation metrics, December 3

- Used a fresh checkout of `89bcdcd` and the pinned Python 3.12 dependencies. Preserved all original registered outputs, primary scorers, prompts, adapters, literature-review PDF and defense slides.
- Verified the input artifact hashes and registrations for the fixed, BBH checkpoint-size and public clarification runs. Replayed all 1,024 fixed holdout flags against their saved point metrics. Replayed the 256 BBH checkpoint abstention records against the pinned source before applying the same narrow bare-option rule to both checkpoints. Ten 1.5B `B` outputs were recovered and all ten matched the source's `(B)` target; the 0.5B `D` failure remained invalid.
- Calculated action confusion tables, balanced action accuracy, action macro F1 and explicit trivial baselines. Added 5,000 paired passage/template resamples for the base/LoRA action comparisons and strict/relaxed BBH scoring, with undefined metrics retained explicitly.
- Reused the 48 saved AmbigQA query scores at every original ask budget. Reproduced every selected ID and exact-match value before adding token F1. The supplementary semantic-minus-token interval uses 5,000 paired query resamples within ambiguity strata; it includes zero. Alias-level scoring was not independently rerun.
- Added 18 focused tests for invalid action handling, content-versus-action correctness, missing classes, narrow format recovery, source alignment, undefined risks, stable ties, budget preservation, saved-score replay, blank blinded exports, nominal kappa and review/source/output validation. The complete suite contains 112 passing tests.
- Ran all 28 assignment code cells and all four policy-diagnostics cells in separate fresh Python 3.12 kernels, with downloads, model inference and training disabled. Validated both notebook schemas. The three new figures use the white Plotly template.
- Prepared two blank, separately shuffled sheets for all 46 valid public CLAMBER questions using the pinned source. Verified that sheets omit prior ratings, benchmark ambiguity labels and condition metadata. No independent human rating or agreement result is claimed. The completed-sheet comparison was exercised with explicitly synthetic fixtures only.
- Reproduced the supplementary result with `scripts/analyze_evaluation_metrics.py --verify results/runs/evaluation-metrics-v1/summary.json`. The project verifier checks numerical tests, notebook schemas, syntax, comment style and the updated artifact hashes. The current run does not repeat the historical full-SQuAD answer-span audit, model inference, PDF rendering or defense-slide rendering.

See the [supplementary report](reports/evaluation_metrics_results.md), [post-hoc analysis plan](planning/evaluation_metrics_v1.md) and [pending human-review protocol](planning/independent_clarification_review.md).

## Submission material finalization, December 3

- The team supplied Amira, Victoria and Vlad in response to the Participant 0/1/2 name mapping. Added those names to the README, notebook, contribution record, literature-review title page/PDF metadata and defense cover. Preserved the existing contribution descriptions and joint-extension attribution. No surnames, course identifiers or additional authors were inferred.
- Added `SUBMISSION.md` with a deliverable-to-evidence map and a course hand-in checklist. The actual rubric, required identifiers, deadline and submission destination remain unavailable. Rubric compliance and course submission are explicitly pending.
- Marked the already-published research commits complete in the roadmap and updated its status. Independent human question-quality review remains pending.
- Added a speaking guide organized around the LoRA abstention-coverage trade-off, answerability versus answer confidence, and automatic clarification limitations. Updated the existing 12-slide deck's cover, answerability evidence and conclusion, with native editable content and corresponding speaker notes. The other nine slides' text and all embedded media retain their source content.
- Recompiled the six-page literature review with `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` using a temporary output directory. The final TeX log has no unresolved citations or overfull boxes. Rendered and inspected all six pages. Normalized text extraction confirms that the contents, review body and references are unchanged; the title-page identity/date and PDF metadata changed.
- Rendered and inspected all 12 slides. The final PPTX passed structural, layout, font and first-party import checks with seven native tables. The numerical claims on the revised answerability slide were checked against the saved 1.5B SQuAD summary. No native PowerPoint application check is claimed.
- Notebook changes in this follow-up are Markdown only; code cells and saved executed outputs retain the preceding verified run. The project verifier checks all 112 tests, both notebook schemas, code/comment contracts and the refreshed artifact hashes. No model run, new annotation or new scientific result was produced.

## Five-model comparison, December 3

- Froze the five-local-model suite after the team selected Llama3.2-3B for this Mac. The final registration records evaluation-source hashes, all 256 ordered IDs, prompts, short-answer budgets, code and checkpoint identities. Each model registration adds snapshot hashes, rendered-input hashes and lengths, device, precision and package versions before that model's final collection. The questions were already examined in the earlier experiments; this is explicitly an exploratory extension.
- Ran Qwen3.5-0.8B, Gemma4-E2B-it, Phi-4-mini-instruct, SmolLM3-3B and Llama3.2-3B-Instruct on native macOS MPS in bfloat16, one model at a time, without quantization, fine-tuning or paid APIs. Saved all 2,560 final predictions, including invalid outputs and token-limit failures. The historical CUDA/float32 Qwen2.5 baseline remains a separate recorded run.
- Verified the public Llama mirror's two weight-shard hashes against Meta's official revision. Preserved the mirror's distinct configuration/tokenizer hashes and froze its date-dependent template to December 3, 2026. Gemma uses the instruction-tuned `-it` checkpoint. Recovered interrupted downloads through exact HTTP byte ranges and verified full official weight SHA-256 values before use; no partial or unverified weight file entered evaluation.
- Replayed every final journal row against its completed export, model registration, ordered source ID, strict score and token-derived confidence. Recomputed all primary and action metrics, the narrow BBH formatting diagnostic and 5,000 paired passage/template resamples. `scripts/run_multimodel.py summarize --run-dir results/runs/multimodel-v1 --require-all --verify` reports five completed models and no pending model. The replay runs in the ordinary project environment without PyTorch or a GPU.
- Retained the known four-option input `bbh-disambiguation-48` and its original denominator. The new report explains the inherited adapter exception and distinguishes invalid output formatting from answer correctness. The bare-A/B diagnostic recovers no output in the new comparison.
- Added ten tests for frozen identities, public-mirror hashes, fixed template dates, generation limits, input-limit denominators, EOS/confidence handling, corrupted exports and journal resumption. All 122 project tests pass. Executed all 30 assignment code cells and all four policy-diagnostics cells in fresh project Python 3.12 kernels with model execution/download switches disabled. The new table and white-theme Plotly figure read the actual five-model summary.
- Rechecked both evaluation-source hashes and all selected IDs. The full training-data audit was not repeated in this checkout. Updated the report index, README, roadmap, submission map and artifact hashes. The literature-review PDF, defense deck, prior annotations and original experiment outputs are outside this extension.

See the [new results report](reports/multimodel_results.md), [fixed protocol](planning/multimodel_v1.md), [model manifest](planning/multimodel_v1.json), and [complete run](results/runs/multimodel-v1/summary.json).


## Math, clarification and instruction diagnostics, December 3

- Collected all three evaluations for all five pinned local checkpoints on native MPS in bfloat16, sequentially and without quantization, new training or paid inference APIs. The 64 matched math pairs produce 1,280 forced/abstention responses; the 48-query AmbigQA study produces 2,160 distinct greedy/sampled responses; the 64-prompt IFEval slice produces 320 responses. The IFEval slice covers 25 instruction types and 99 individual constraints, not all 541 official prompts.
- Preserved the numeric-only math failures and registered a separate follow-up on the first 16 complete problems in the existing hash order. All five models completed it, producing 80 additional responses. Prompt, cap and final-number extraction change together; this is a post-pilot sensitivity check on reused problems and does not retest missing-context recognition under the longer prompt. Correct matches rise from 0–1 to 10–15 on the same sixteen problems. No failed output was replaced by a quality-based retry.
- Replayed all primary and control journals, source selections, raw-output scores, available token confidence and registration links. Recomputed the 5,000-draw whole-problem, stratified-query and prompt-bootstrap intervals. Every semantic-minus-token EM/F1 interval at the 12-query budget includes zero. Official IFEval strict prompt scores range from 56.25% to 79.69%; the checker is unchanged, and cap hits remain separately visible.
- Verified all 21 external data/checker/resource files and tested the preparer in an initially empty temporary directory. Recovered AmbigQA development bytes exactly from the author's pinned mirror; recorded the reconstructed training JSON's separate hash and reproduced the original 48 IDs and intent counts. The input-only math audit excludes two potentially answerable suffixes and records the remaining missing information; it is an assistant review, not independent human validation. All 48 upstream IFEval instruction/utility tests pass.
- Independently decoded 3,960 stored predictions, including 120 neutral-turn aliases that were not additional generations. Re-rendered 2,480 registered static inputs (including 80 fixture inputs) and 4,948 judge inputs (including the same 80 fixtures), so 4,868 judge inputs concern sampled-answer comparisons. Every rendered hash and token count matches its registration/evidence. The experiment contains 3,840 actual text generations including the math control.
- Inspected SmolLM3's actual template: its custom instructions and `/no_think` flag are present. Preserved the native system delimiter and made no causal claim about its effect. Found that `date_string` alone does not override its provider clock; added a literal clock-only replay wrapper. All five tokenizers produce identical recorded-day native/fixed-clock text and IDs. Preserved control preflight records and froze the clock execution addendum before control collection; the original registered runners and primary outputs remain unchanged.
- Executed all 33 assignment code cells and all four policy-diagnostics cells in fresh Python 3.12 kernels, with downloads and model execution disabled. Both notebooks contain no saved errors; all 18 saved Plotly figures use white backgrounds. Rechecked the original development SQuAD and BBH source hashes. The full legacy training cache is absent, so training-data/span validation remains historical and train-dependent notebook cells were skipped.
- The release verifier covers all 139 project tests, both notebook schemas, syntax, comment contracts and the refreshed artifact checksums. The new report and submission map distinguish diagnostic samples, output-contract effects, as-supplied templates and pending independent human clarification ratings. The literature-review PDF, defense deck and earlier model outputs remain unchanged.

[Results and replay](reports/benchmark_extensions_results.md) · [Verification record](results/runs/benchmark-extensions-v1/verification.json) · [Token and prompt audit](results/runs/benchmark-extensions-v1/evidence-audit.json) · [Math control](results/runs/math-format-control-v1/summary.json)
