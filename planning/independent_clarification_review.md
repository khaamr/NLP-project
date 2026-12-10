# Independent clarification review

The human review is complete. Amira, Vlad and Victoria each submitted ratings and reasons for all 46 valid CLAMBER questions, yielding 138 individual judgments. See the [human evaluation](../reports/clamber_human_evaluation.md) and [saved ratings](../results/runs/clamber-human-evaluation-v1/ratings.csv). Independent completion was confirmed by Victoria on 8 December 2026; the file-integrity checks do not establish independence.

The original preparation workflow below specifies two reviewers; the completed study used three. It is retained as the historical rubric and preparation procedure. Blank prepared sheets are not completed evaluation.

Each reviewer sees the original request, context and generated question in a separately shuffled sheet. The coordinator keeps the key, previous assistant ratings, final answers and condition labels private until both sheets are frozen. Text can still reveal aspects of the condition, so metadata blinding does not guarantee complete anonymity.

| Rating | Criterion |
|---|---|
| `resolving` | A normal reply distinguishes the materially different plausible meanings. |
| `narrowing` | The question asks about relevant missing intent but does not sufficiently distinguish the meanings. |
| `unhelpful` | It repeats known information, assumes the wrong ambiguity, asks irrelevant questions or asks unnecessarily on a clear request. |

Give every row one lowercase rating and a short reason. Preserve IDs and displayed text. Record uncertainty in the reason; do not inspect the other person's ratings or discuss cases before submission. Existing assistant ratings are not human ground truth.

Prepare from the checksum-verified CLAMBER source:

```sh
.venv/bin/python scripts/review_public_clarifications.py prepare --output-dir data/independent-review-v1
```

Give each person only their own CSV and the generated instructions. After both finish, use the comparison command in the full workflow below with their actual names. It rejects blanks, changed text/hashes, duplicate IDs and reused outputs; it reports raw agreement, a confusion matrix and nominal Cohen's kappa before adjudication. Kappa is undefined when expected agreement is one. Preserve both original sheets after resolving disagreements. The review validates question quality only, not final-answer correctness.

The design follows [Gao et al.](https://aclanthology.org/2025.cl-2.9/) and draws on the independent-annotation example in [Bhushan et al.](https://arxiv.org/abs/2506.17196v1), whose task and labels differ from ours.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/independent_clarification_review.md)
