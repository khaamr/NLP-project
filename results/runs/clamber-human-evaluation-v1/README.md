# Human evaluation of clarification quality

**CLAMBER · Qwen2.5-1.5B-Instruct**

Can a language model ask a useful clarification when a request is ambiguous? Three reviewers independently rated 46 clarification questions from a previously completed model run. No new inference or training was performed.

| Unique requests | Model outputs | Human-rated clarifications | Reviewers | Ratings |
|:---:|:---:|:---:|:---:|:---:|
| 32 | 48 | 46 | 3 | 138 |

## Clarification outcomes

![Clarification outcomes across all 48 model outputs](../../../assets/clamber/clarification_quality.svg)

When explicitly told that a request was ambiguous and instructed to clarify, the model produced a helpful clarification for **9/16 requests (56.25%)**, compared with **1/16 (6.25%)** under the optional prompt. Seven instructed clarifications were still unhelpful. All 16 optional clarifications on clear requests were rated unhelpful by majority vote.

Helpful means resolving or narrowing the ambiguity. The denominator includes all outputs; the direct answer and invalid output have no human clarification-quality label.

## Matched ambiguous requests

![Paired helpfulness outcomes for the same 16 ambiguous requests](../../../assets/clamber/paired_helpfulness.svg)

Across the same 16 ambiguous requests, eight gained a helpful clarification, one remained helpful, seven remained not helpful, and none lost a helpful clarification.

<details>
<summary>Animated comparison (optional)</summary>

![Animated version of the paired comparison](../../../assets/clamber/paired_helpfulness_animated.svg)

</details>

## Inter-annotator agreement

![Agreement among the three human reviewers](../../../assets/clamber/annotator_agreement.svg)

The reviewers agreed unanimously on **41/46 questions (89.13%)**. Fleiss' kappa was **0.806** and ordinal Krippendorff's alpha was **0.904**. Majority voting was used for the five remaining questions; all original ratings and reasons were retained.

## Takeaway

Explicit guidance produced more useful clarifications in this small, single-checkpoint sample. The instructed prompt also supplied the ambiguity information, so the comparison does not establish improved autonomous ambiguity detection or downstream answer correctness.

[Full scientific report](../../../reports/clamber_human_evaluation.md) · [Original experiment](../../../reports/public_clarification_results.md) · [Individual ratings](ratings.csv) · [Reproduction and verification](../../../scripts/verify_clamber_human_evaluation.py)
