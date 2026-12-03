# Confidence and adaptive policy

Use the fixed run's forced-answer candidates. Correctness is the calibration target; `should_abstain` is a separate benchmark label. Only valid accepted candidates can pass a threshold.

The adaptive estimator uses confidence logit, log context length and substring features, fitted on tuning data. Choose temperature from 0.5, 1, 2 or 4 on the calibration role. Select thresholds on the policy role at empirical risk budgets of 10%, 20%, 30% and 50%, requiring at least five returned answers. Transfer each frozen rule to both holdouts without retuning.

Keep score ties together. Report raw AUROC, Brier score, ten-bin ECE, risk–coverage curves and a calibration-set constant. If no threshold qualifies, report zero coverage and undefined risk. Development risk is not a guarantee of holdout risk. [Results](../reports/confidence_adaptive_results.md).

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/planning/fixed_policy_v1.md)
