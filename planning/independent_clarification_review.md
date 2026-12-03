# Independent clarification review

**Status: awaiting independent human ratings.** Preparing sheets is not evidence that the evaluation has been completed.

Two people review all 46 valid generated CLAMBER questions separately. Each receives only their own CSV and this rubric. The coordinator retains `coordinator-key.json`; do not share it, the previous assistant annotations, final answers or prompt-condition labels before both sheets are submitted. The same items appear in different deterministic orders. The columns hide benchmark ambiguity labels, the model condition and previous ratings. Reviewers can still infer aspects of the condition from the text; this is blinding of the displayed metadata, not a guarantee of complete anonymity.

## Rubric

Read the original request and context before rating the generated question. Decide whether an unresolved ambiguity exists and whether a plausible user reply would identify the intended interpretation. A helpful clarification asks for missing intent rather than supplying the final answer or repeating information already given. A clear request does not need a clarification merely because the model lacks an answer.

- `resolving`: directly distinguishes the materially different plausible meanings. A normal user reply would identify the intended interpretation.
- `narrowing`: asks about a relevant missing detail and reduces ambiguity, but does not sufficiently distinguish the competing meanings.
- `unhelpful`: repeats the request, asks about a detail already known, requests irrelevant information, assumes the wrong ambiguity, or asks unnecessarily when the request is clear.

Enter one allowed lowercase rating and a short reason for every row. Do not edit the displayed prompts, generated questions or review IDs. Keep uncertain judgments in the three-category rubric and describe the uncertainty in the reason. Do not inspect the other person's ratings or discuss disputed items until both complete sheets are frozen. The existing model-generated ratings are not human ground truth.

## Prepare and compare

Obtain the pinned CLAMBER source recorded in `planning/public_clarification_protocol_v1.md`. Its SHA-256 must match the existing runner. From the project root:

```sh
.venv/bin/python scripts/review_public_clarifications.py prepare --output-dir data/independent-review-v1
```

Give `rater-a.csv` and `instructions.md` to the first reviewer; give `rater-b.csv` and the same instructions to the second. The `data/` directory is excluded from Git. Keep the coordinator key private during rating. After both people finish, supply their names and separate completed files:

```sh
.venv/bin/python scripts/review_public_clarifications.py compare --review-dir data/independent-review-v1 --rater-a data/independent-review-v1/rater-a.csv --rater-b data/independent-review-v1/rater-b.csv --reviewer-a "First reviewer" --reviewer-b "Second reviewer" --output results/runs/independent-review-v1/agreement.json
```

The comparison rejects blanks, missing or duplicate IDs, changed text, changed source hashes and reused output paths. It reports percentage agreement, the full category confusion matrix, unweighted nominal Cohen's kappa and disagreement IDs before adjudication. Kappa is undefined if expected agreement is one; report that explicitly rather than replacing it with a perfect score. Resolve disagreements afterward and retain both original sheets. Do not claim independent validation of final-answer correctness: this review covers generated question quality only.

The method follows the human-guided evaluation principles in Gao et al., *LLM-based NLG Evaluation: Current Status and Challenges*, sections 3.6 and 5, https://aclanthology.org/2025.cl-2.9/. Bhushan et al. use a separate two-coder annotation process and report agreement for a different task; their authorship labels are not transplanted into this rubric: https://arxiv.org/abs/2506.17196v1.
