# Public clarification execution revision

The first run stopped on December 2 at 16:00 UTC before producing a comparison. V2 reduced judge memory use by projecting the last unpadded hidden state onto only the Yes/No vocabulary rows rather than materializing all token logits.

Selection, prompts, checkpoint, budgets, policy and scoring remained unchanged. Floating-point differences are possible. Both registrations remain saved; use the [completed v2 results](../reports/public_clarification_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/public_clarification_execution_v2.md)
