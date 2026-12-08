# Human evaluation of clarification quality

Three reviewers (Amira, Vlad and Victoria) independently completed and submitted separate sheets covering all 46 valid clarification questions from the frozen Qwen2.5-1.5B CLAMBER run. This follow-up reuses the saved outputs; it does not train a model or generate new questions. See the [original experiment](public_clarification_results.md) and [review rubric](../planning/independent_clarification_review.md). The sample contains 32 unique requests and 48 condition-level runs. The optional prompt allows answering, abstaining or asking; the instructed prompt explicitly identifies the request as ambiguous and asks for a clarification. One optional ambiguous output was a direct answer and one was invalid; neither received a human clarification-quality label. The original rubric distinguishes resolving, narrowing and unhelpful questions. We retain all individual labels and reasons; the majority label is used for descriptive condition-level summaries, without adjudication.

## Agreement before adjudication

![Inter-annotator agreement](../assets/clamber/annotator_agreement.svg)

All 138 labels and reasons are present. All three reviewers agreed on 41/46 items (89.13%); the remaining five have a 2:1 majority. Average pairwise observed agreement was 128/138 (92.75%). Nominal Fleiss' kappa was 0.805689 and ordinal Krippendorff's alpha was 0.903667. Pairwise nominal Cohen's kappas were 0.875507 (Amira/Vlad), 0.778846 (Amira/Victoria) and 0.770287 (Vlad/Victoria).

## Majority ratings

![Clarification quality](../assets/clamber/clarification_quality.svg)

| Condition | Runs | Valid asks | Resolving | Narrowing | Unhelpful | Helpful |
|---|---:|---:|---:|---:|---:|---:|
| Optional / ambiguous | 16 | 14 | 0 (0.0%) | 1 (7.1%) | 13 (92.9%) | 1 (7.1%) |
| Optional / clear | 16 | 16 | 0 (0.0%) | 0 (0.0%) | 16 (100.0%) | 0 (0.0%) |
| Instructed / ambiguous | 16 | 16 | 6 (37.5%) | 3 (18.8%) | 7 (43.8%) | 9 (56.3%) |
| Overall | 48 | 46 | 6 (13.0%) | 4 (8.7%) | 36 (78.3%) | 10 (21.7%) |

The table above uses valid asks as denominators. The following table accounts for every run. Direct answers and invalid outputs have no human quality label.

| Condition | Runs | Resolving | Narrowing | Unhelpful | Direct answer | Invalid | Helpful / all runs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Optional / ambiguous | 16 | 0 | 1 | 13 | 1 | 1 | 1/16 (6.25%) |
| Instructed / ambiguous | 16 | 6 | 3 | 7 | 0 | 0 | 9/16 (56.25%) |
| Optional / clear | 16 | 0 | 0 | 16 | 0 | 0 | 0/16 (0%) |
| Overall | 48 | 6 | 4 | 36 | 1 | 1 | 10/48 (20.83%) |

Helpful combines resolving and narrowing. Counting all runs, including the direct answer and invalid output as not producing a helpful clarification (not as incorrect answers), gives 1/16 (6.25%) versus 9/16 (56.25%), a descriptive difference of 50 percentage points. Among 14 ambiguous requests with valid questions under both conditions, the instructed condition had a higher ordinal majority label for seven, the same label for seven, and a lower label for none. This is descriptive, not an independently replicated effect.

Across all 16 paired ambiguous requests, 8 changed from no helpful clarification to a helpful clarification, 1 remained helpful, and 7 remained not helpful; none changed from helpful to not helpful. The two non-ask outcomes both became resolving questions. These are paired descriptive outcomes, not a population-level estimate.

![Paired helpful-clarification outcomes](../assets/clamber/paired_helpfulness.svg)

The previous assistant ratings agreed with human majority labels on 41/46 questions (89.13%). The five mismatches all occur under instructed clarification. The previous assistant rated four questions resolving and two narrowing in that condition, compared with six and three under human majority labels. The earlier assistant saw the CLAMBER reference question (see the [original annotation metadata](../results/runs/public-clarification-v2/question_annotations.json)); the human sheets did not. Thus 41/46 is descriptive agreement between different review procedures, not an estimate of automatic evaluator accuracy or a human ground truth.

## Interpretation and limitations

Explicitly identifying the requests as ambiguous and instructing the model to clarify produced more useful questions in this sample, but seven of sixteen instructed questions still received an unhelpful majority label. All 16 optional clarifications on benchmark-labeled clear requests had an unhelpful majority label. No optional clarification on an ambiguous request was rated resolving by any reviewer. The two prompt conditions differ in both the supplied ambiguity information and the instruction; the contrast does not isolate either factor and does not establish improved autonomous ambiguity detection. The evaluation concerns clarification quality, not downstream answers or successful dialogue resolution. The small, single-checkpoint sample reuses requests across conditions; we do not treat 138 votes as independent examples or infer population-level effects. Victoria confirmed that all three reviewers completed the ratings independently. This is participant-reported independence, not something established by file integrity checks. Metadata blinding does not guarantee that the text itself conceals the condition. Two reviewers used the same B order; the third used A order. No disagreements were adjudicated.

## Provenance

All three completed Excel sheets match the original blank A/B CSVs in identifiers, context and question text. Condition metadata was reconstructed from the frozen summary using the original deterministic review-ID hash and checked against the saved audit. Summary, prediction and registration hashes were checked against one another. The original coordinator key was not supplied, and the raw CLAMBER dataset was not independently downloaded/replayed here. See [agreement.json](../results/runs/clamber-human-evaluation-v1/agreement.json) for hashes and [ratings.csv](../results/runs/clamber-human-evaluation-v1/ratings.csv) for all original labels and reasons. The submitted workbooks and prepared A/B packages were checked again against the joined CSV using the latest supplied repository snapshot (10). The original workbooks remain with their owners; their SHA-256 hashes are recorded. Independent completion was confirmed by Victoria on 8 December 2026; the original coordinator key should be cross-checked when available. Before public distribution, confirm permission to share the annotation text and the upstream dataset redistribution terms; see [CLAMBER](https://github.com/zt991211/CLAMBER).

## Reproduction

From the repository root, run `python scripts/verify_clamber_human_evaluation.py` to verify artifact hashes, frozen-source mappings, 48 outputs, 16 pairs, condition tables and agreement metrics. Add `--reviewer-dir PATH` (requires `openpyxl`) to verify the original completed workbooks and original reviewer ZIPs if available. The smaller `python results/runs/clamber-human-evaluation-v1/replay_human_evaluation.py` also prints the agreement and majority summaries. Run `python scripts/plot_clamber_human_evaluation.py --output /path/to/figures --png` to regenerate the graphics. An [optional animated paired SVG](../assets/clamber/paired_helpfulness_animated.svg) reveals the matched outcomes, with reduced-motion support. The quality figure shows every run and separates direct answer from invalid output. See [all outputs](../results/runs/clamber-human-evaluation-v1/all_outputs.csv) and [paired outcomes](../results/runs/clamber-human-evaluation-v1/paired_outcomes.csv). The static figures are the primary report figures. The joined ratings CSV, summary workbook, and all individual labels and reasons are unchanged. Static figures and tables are sufficient to interpret the results without color or motion. The palette uses the original teal and blue, Aqua Splash (`#85CED1`), and Cool Raspberry (`#B65370`); labels and symbols distinguish every outcome. Text contrast was checked for the three rating colors (at least 4.5:1). Design guidance: [W3C use of color](https://www.w3.org/WAI/WCAG20/Understanding/use-of-color.html) and [Datawrapper on chart text](https://www.datawrapper.de/blog/text-in-data-visualizations). The optional animation is not needed to interpret the data and is disabled by default for reduced-motion preferences.
