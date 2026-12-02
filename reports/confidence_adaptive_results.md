# Confidence, calibration, and adaptive abstention

**Main finding.** Token confidence had some ability to rank correct answers, but was a weak signal for whether the question itself required abstention. Temperature scaling improved the token score's Brier loss without changing its observed ranking. The adaptive estimator did not improve the full risk–coverage trade-off consistently, and its risk threshold did not transfer reliably to BBH.

## Setup and verification

Each unadapted or LoRA-adapted model supplies the same forced candidates to its token-confidence and adaptive policies. A candidate's exact-match correctness and the question's abstention label are separate targets. The checkpoints use the same three disjoint SQuAD development roles, 64 questions per role: `tune` fits the estimator, `calibrate` chooses its temperature, and `policy` selects the highest-coverage threshold meeting the risk budget with at least five valid answers. The unchanged rules are applied to 128 SQuAD and 128 BBH Disambiguation questions per model. This is transfer from SQuAD when applied to BBH.

The supplementary script replayed the saved thresholds and metrics exactly and rechecked token confidence from the saved log-probabilities. Eligible definitive answers enter the coverage numerator and risk denominator. Invalid or missing outputs can't enter that numerator or receive credit for abstaining. Equal scores move together. See the [original policy protocol](../planning/fixed_policy_v1.md), [registered results](../results/runs/prompting-lora-v1/policy-summary.json), [supplementary protocol](../planning/fixed_policy_diagnostics_v1.md), and [diagnostics](../results/runs/policy-diagnostics-fixed-v1/diagnostics.json).

## Correctness, answerability, and calibration

| Task | Model | AUROC: confidence ranks correctness | AUROC: low confidence ranks abstention label | Token Brier, raw → calibrated | Constant Brier |
|---|---|---:|---:|---:|---:|
| SQuAD | Base | 0.700 | 0.575 | 0.478 → 0.304 | 0.172 |
| SQuAD | LoRA | 0.641 | 0.540 | 0.446 → 0.294 | 0.202 |
| BBH | Base | 0.655 | 0.573 | 0.461 → 0.289 | 0.219 |
| BBH | LoRA | 0.670 | 0.563 | 0.478 → 0.294 | 0.210 |

Chance AUROC is 0.5. Here `should_abstain` means no supported answer span on SQuAD and the ambiguity label on BBH. The constant predicts the correctness rate observed on that model's calibration partition (0.250 for base and 0.328 for LoRA). Calibrated token confidence still had higher Brier loss than that constant in all four settings. The raw-minus-calibrated Brier gain was 0.152–0.184, with all four paired 95% intervals above zero. The gain is relative to the raw score. The observed risk–coverage rankings were unchanged by temperature, and the notebook shows before/after reliability diagrams with bin counts; bin-based ECE is descriptive on these samples.

## Risk budgets and paired comparisons

For the registered methods, **none** of the 10%, 20%, or 30% budgets had a qualifying threshold on SQuAD development. Their holdout coverage is zero and selective risk is undefined. At the 50% development budget:

| Model / ranking | Answers on development (of 64) | SQuAD answers (of 128); risk | BBH answers (of 128); risk |
|---|---:|---:|---:|
| Base / token confidence | 12 | 25; 64.0% | 1; 0/1 errors |
| Base / adaptive | 16 | 27; 70.4% | 1; 0/1 errors |
| LoRA / token confidence | 20 | 33; 54.5% | 9; 22.2% |
| LoRA / adaptive | 30 | 56; 64.3% | 127; 70.9% |

- **SQuAD:** for LoRA, adaptive minus token confidence changed coverage by **+18.0 pp** (paired 95% interval **+11.7 to +25.0 pp**) and selective risk by **+9.7 pp** (−0.6 to +20.7 pp). At equal coverage of 32/128, token confidence had lower risk for both models. Across their full attainable ranges the AURC differences include zero (see below).
- **BBH:** the LoRA adaptive policy accepted 127 questions compared with nine for token confidence, giving **+92.2 pp** coverage (+87.1 to +96.3) and **+48.6 pp** selective risk (+18.5 to +74.4). All 39 ambiguous items received a definitive answer under this adaptive policy. Both BBH adaptive rankings were numerically identical to token confidence across the attainable frontier: with no context, the adaptive score is effectively a monotone transform of confidence. Transferred cutoffs can still differ sharply. For the base policy the zero recorded errors refer to just one returned answer; in **1,803/5,000** resamples no answer was returned and risk is undefined.

These are empirical development constraints. Differences in selective risk at a transferred cutoff compare the errors in each policy's returned set. The 95% intervals are exploratory, using 5,000 paired resamples over 128 SQuAD passages or 80 conservatively grouped BBH sentence templates. The resampling conditions on the fitted models and rules and does not account for training-seed variability.

## Exploratory replacement of context features

We replaced the context features with generated answer length and lowest token log-probability, retaining the confidence logit. The pipeline fit those weights and thresholds on the same three development roles. The table shows mean risk over the attainable coverage range (eligible-normalized AURC, lower is better). Within each row, all methods have the same candidate pool; the uniform-selection baseline is the expected error fraction from that pool.

| Task / model | Uniform selection | Token | Adaptive | Output-only |
|---|---:|---:|---:|---:|
| SQuAD / base | 0.776 | 0.677 | 0.685 | 0.686 |
| SQuAD / LoRA | 0.727 | 0.631 | 0.650 | 0.642 |
| BBH / base | 0.688 | 0.5375 | 0.5375 | 0.5376 |
| BBH / LoRA | 0.703 | 0.5525 | 0.5525 | 0.5510 |

On SQuAD, adaptive minus token AURC was +0.008 (−0.019 to +0.038) for base and +0.019 (−0.012 to +0.045) for LoRA. The output-only replacement gave no consistent ranking improvement. For example, on BBH after LoRA it reduced AURC by just 0.0015 compared with the adaptive score; the paired interval reached zero. On SQuAD before LoRA, this variant found thresholds that retained six and seven questions on development at the 20% and 30% budgets. The observed risks on the SQuAD holdout were **62.5% (10/16 errors)** and **64.7% (11/17)** respectively. This illustrates how a feasible cutoff on a small development sample can fail to generalize. The feature experiment reuses the previously evaluated reserve and does not replace the registered comparison.
