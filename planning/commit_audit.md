# Corrective audit

The November 8 review found that repeated research runs could overwrite evidence and that token-budget checks missed parts of the training input. We corrected both before later experiments.

Runs now default to new UTC-stamped paths and reject existing outputs. Training eligibility counts prompt, target and end token; inference eligibility checks both prompt variants. The notebook uses the same protected output helper. Regression tests cover overwrites and budget edge cases.

We also added a repeatable project verifier for tests, notebook schemas, Python syntax/comments and artifact hashes, plus optional source-data checks. The [roadmap](../ROADMAP.md) distinguishes completed work from the old stage schedule. Historical model outputs were retained; this audit introduced no new scientific finding. The full record below preserves the issue-by-issue proof and verification details.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/commit_audit.md)
