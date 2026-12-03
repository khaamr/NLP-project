# Historical development operating points

This November 26 audit uses the saved 32-question SQuAD policy role, not a new holdout. It verifies source hashes, context separation and prediction IDs, then reconstructs raw-confidence frontiers at 0%, 10%, 20%, 30%, 50% and 100% risk budgets with at least five answers.

Base and LoRA each had 31 eligible candidates. The base model's lowest feasible risk was 37.5%, so 30% was infeasible; the 50% budget kept 50% of questions. LoRA's minimum was 30%, keeping 31.25% at that budget and 50% at the 50% budget. No adaptive scores were reconstructed.

The [audit](../results/policy_diagnostics_v1.json) and standalone notebook retain the frontiers and provenance. Results remain descriptive of development data; no evaluation score or new inference was produced. Coauthor review on PR #7 was requested and remained pending in this record.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/policy_diagnostics_v1.md)
