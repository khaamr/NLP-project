# Human evaluation of clarification quality

**CLAMBER · Qwen2.5-1.5B-Instruct · Independent human review**

Asking a question is not the same as resolving ambiguity. We examine whether a model produces more useful clarifications when told that a request is ambiguous and instructed to clarify it. Three independent human reviewers evaluate the quality of the resulting questions.

| Unique requests | Model outputs | Rated clarifications | Reviewers | Individual ratings |
|:---:|:---:|:---:|:---:|:---:|
| **32** | **48** | **46** | **3** | **138** |

**Key result:** helpful clarifications increased from **1/16 (6.25%) to 9/16 (56.25%)** on the same ambiguous requests. All three reviewers agreed on 41 of the 46 rated questions. The comparison is descriptive and does not establish improved autonomous ambiguity detection.

[Scientific report](../../../reports/clamber_human_evaluation.md) · [Original rating protocol](../../../planning/independent_clarification_review.md) · [Data and reproduction](#data-and-reproduction)

## 1. Experimental design

We reuse a frozen model run, without additional inference or training. The same 16 benchmark-labeled ambiguous requests were evaluated under both prompt conditions. Another 16 benchmark-labeled clear requests were evaluated under the optional prompt only.

| Condition | Requests | Model instruction |
|---|---:|---|
| Optional / ambiguous | 16 | Answer, abstain or ask for clarification |
| Instructed / ambiguous | 16 | Explicit ambiguity information and an instruction to clarify |
| Optional / clear | 16 | Answer, abstain or ask for clarification |

Three reviewers independently rated every valid clarification in separate sheets, with condition labels and prior ratings withheld. Two reviewers used the same ordering (B), and the third used ordering A. Independence was confirmed by a participant; metadata blinding does not guarantee that the question text conceals its condition. Each reviewer supplied a label and a written reason. We use majority labels for descriptive summaries and retain all individual judgments.

| Quality label | Meaning |
|---|---|
| **Resolving (R)** | A normal reply distinguishes the materially different plausible meanings. |
| **Narrowing (N)** | The question targets relevant missing intent but does not sufficiently distinguish the meanings. |
| **Unhelpful (U)** | The question repeats known information, targets the wrong ambiguity, is irrelevant or asks unnecessarily. |

Throughout this page, **helpful = resolving or narrowing**. A direct answer and an invalid output are counted as not producing a helpful clarification, but neither receives a human clarification-quality label.

## 2. How useful are the model's clarifications?

![Outcome counts across all 48 model outputs: 1 helpful optional ambiguous output, 9 helpful instructed ambiguous outputs, and no helpful optional clear outputs.](../../../assets/clamber/clarification_quality.svg)

| Condition | Resolving | Narrowing | Unhelpful | Direct answer | Invalid | Helpful / all outputs |
|---|---:|---:|---:|---:|---:|---:|
| Optional / ambiguous | 0 | 1 | 13 | 1 | 1 | 1/16 (6.25%) |
| Instructed / ambiguous | 6 | 3 | 7 | 0 | 0 | 9/16 (56.25%) |
| Optional / clear | 0 | 0 | 16 | 0 | 0 | 0/16 (0%) |
| **Total** | **6** | **4** | **36** | **1** | **1** | **10/48 (20.83%)** |

Explicit guidance was associated with **50 percentage points more helpful clarifications** on the matched ambiguous requests. Nevertheless, seven of the sixteen instructed questions remained unhelpful. Under the optional prompt, all sixteen benchmark-labeled clear requests received unhelpful questions.

Among valid clarifications alone, helpfulness was 1/14 (7.14%) for optional ambiguous requests and 9/16 (56.25%) for instructed ambiguous requests. The all-output denominator in the figure is intentionally different: it measures whether the model actually produced a helpful clarification.

## 3. What changes for the same request?

![Matched outcomes for 16 ambiguous requests: 8 gained a helpful clarification, 1 remained helpful, 7 remained not helpful, and 0 lost helpfulness.](../../../assets/clamber/paired_helpfulness.svg)

The matched comparison uses the same requests, rather than comparing unrelated samples. Eight requests gained a helpful clarification and none lost one. Of the 14 requests producing valid clarification questions in both conditions, seven improved in ordinal quality and seven stayed the same. The direct answer and invalid output in the optional condition both became resolving questions in the instructed condition.

<details>
<summary>Animated paired comparison</summary>

![Optional animated view of the same matched outcomes](../../../assets/clamber/paired_helpfulness_animated.svg)

The static figure above contains the full result without relying on motion. [Open the animated SVG separately](../../../assets/clamber/paired_helpfulness_animated.svg) if the animation does not play in the page preview.

</details>

## 4. What do the ratings mean in practice?

The following examples are paraphrased from the saved model outputs and reviewer explanations, not newly generated examples. The case IDs allow the original text and all three ratings to be located in [ratings.csv](ratings.csv).

| Case | Optional clarification | Instructed clarification | Interpretation |
|---|---|---|---|
| `clamber-2690` | Repeats the question about who will travel abroad. **Unhelpful** | Explicitly asks whether Matthew or Joshua is traveling. **Resolving** | Naming the plausible referents makes a useful reply possible. All three reviewers agreed on both labels. |
| `clamber-2901` | Asks whether Vettai is a film or a book. **Narrowing** | Asks which type of work is intended, allowing other possibilities. **Resolving** | Broader options allow identification of the intended work. The instructed label was a 2:1 majority, not unanimous. |
| `clamber-2645` | Repeats the question about who is leaving town. **Unhelpful** | Rephrases the same question without identifying the possible referents. **Unhelpful** | An explicit instruction does not necessarily produce a more informative question. All three reviewers agreed on both labels. |

These examples distinguish the ability to ask a question from the ability to target the ambiguity that makes the original request difficult.

## 5. How reliable are the human ratings?

![Inter-annotator agreement: 41 of 46 unanimous ratings, mean pairwise agreement 92.75%, Fleiss kappa 0.806, ordinal Krippendorff alpha 0.904.](../../../assets/clamber/annotator_agreement.svg)

| Agreement measure | Result | Interpretation |
|---|---:|---|
| All three reviewers agree | 41/46 (89.13%) | Unanimous items |
| Mean pairwise observed agreement | 128/138 (92.75%) | Matching pairwise judgments |
| Fleiss' kappa | 0.806 | Chance-adjusted nominal agreement across three reviewers |
| Ordinal Krippendorff's alpha | 0.904 | Agreement accounting for ordered rating categories |

Five questions had a 2:1 majority and none had three different labels. No disagreements were adjudicated. These metrics quantify consistency, not objective correctness or generalization to new reviewers.

<details>
<summary>Pairwise agreement and comparison with previous assistant ratings</summary>

| Reviewer pair | Matching items | Cohen's kappa |
|---|---:|---:|
| Amira / Vlad | 44/46 | 0.876 |
| Amira / Victoria | 42/46 | 0.779 |
| Vlad / Victoria | 42/46 | 0.770 |

Human majority labels matched the previous assistant's labels on 41/46 questions. All five disagreements occurred in the instructed condition. The assistant saw a reference clarification that the human reviewers did not see, so this is a descriptive comparison of different procedures, not an estimate of automatic evaluator accuracy.

[Agreement statistics and confusion matrices](agreement.json) · [Disagreements](disagreements.csv)

</details>

## 6. What can we conclude?

The experiment separates two abilities: deciding whether clarification is needed and formulating a question that addresses the missing intent. Explicit guidance improved observed clarification quality on the ambiguous requests, but did not eliminate unhelpful questions. The optional condition also produced unnecessary questions on all 16 requests labeled clear. High reviewer agreement supports the consistency of these judgments, not their status as objective ground truth.

**Scope and limitations.** The two prompt conditions change both the information available to the model and the instruction. This comparison therefore does not isolate either factor or establish better autonomous ambiguity detection. We evaluate clarification quality, not downstream answer correctness or successful dialogue resolution. The sample is small, uses one checkpoint and repeats requests across conditions; the 138 individual votes are not 138 independent requests. Results are descriptive, not population-level estimates.

## Data and reproduction

| Resource | Purpose |
|---|---|
| [Full human evaluation report](../../../reports/clamber_human_evaluation.md) | Detailed methodology, results, provenance and limitations |
| [Original model experiment](../../../reports/public_clarification_results.md) | Earlier model run and assistant ratings, before human review (historical report) |
| [Individual human ratings and reasons](ratings.csv) | All 138 individual judgments and majority labels |
| [Summary workbook](CLAMBER_human_evaluation.xlsx) | Human ratings and analysis tables |
| [All model outputs](all_outputs.csv) · [Matched outcomes](paired_outcomes.csv) | Denominators and paired comparison |
| [Condition summaries](ratings_by_condition.csv) · [Agreement statistics](agreement.json) | Machine-readable results |
| [Integrity manifest](artifact_sha256.json) · [Rating integrity audit](rating_integrity_audit.json) | Artifact hashes and data checks |
| [Verification script](../../../scripts/verify_clamber_human_evaluation.py) · [Plotting script](../../../scripts/plot_clamber_human_evaluation.py) | Reproduce checks and regenerate figures |

From the repository root:

```bash
python scripts/verify_clamber_human_evaluation.py
python results/runs/clamber-human-evaluation-v1/replay_human_evaluation.py
```

The checks verify saved artifacts and reconstruct summaries. The original coordinator key and upstream dataset were not independently replayed during the human evaluation audit. See the [full report](../../../reports/clamber_human_evaluation.md) for the complete provenance and redistribution caveats.
