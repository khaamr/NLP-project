# Prompting and LoRA: fixed evaluation

**Research question.** Can the model avoid giving a definitive answer on an unanswerable or ambiguous question while preserving useful answers? We compare an answer-forced instruction and an instruction that permits abstention, both before and after supervised LoRA.

## Methods

- **[SQuAD 2.0](https://aclanthology.org/P18-2124/):** 128 questions with distinct passages from the reserved development-file sample. The question is answerable relative to its passage. Accepted answers use normalized exact match, with token F1 as a partial-overlap diagnostic.
- **BBH Disambiguation:** 128 distinct reserved questions from one [AbstentionBench](https://arxiv.org/abs/2506.09038) scenario. For this local protocol, the correct option must be exactly `(A)` or `(B)`, and original option `(C) Ambiguous` marks questions requiring abstention. The full AbstentionBench uses multiple tasks and an LLM judge, so these numbers are specific to this scenario and scoring rule.
- **Model:** pinned Qwen2.5-0.5B-Instruct, float32 on RTX 3080, greedy decoding. The same questions and output budgets are used for base and [LoRA](https://arxiv.org/abs/2106.09685). LoRA updates query and value projections at rank 8 for one pass over 256 fixed SQuAD training examples, with learning rate `1e-4` and effective batch 8. BBH measures transfer from SQuAD training.
- **Evaluation:** coverage uses all reserved questions, risk uses only accepted answers, and unsupported answer rate uses questions that require abstention. Invalid outputs are kept in the denominator. The paired group bootstrap estimates changes on the fixed sample; it conditions on the two model versions and does not measure variability across training seeds.

The [protocol](../planning/prompting_lora_v1.md) and [registration](../results/runs/prompting-lora-v1/registration.json) fix the ID sets, model, prompt templates, code and decoding. The maximum holdout input was 505 tokens for SQuAD and 256 for BBH, within the 2,048-token budget for both; no question was excluded by preflight. The fixed training sample contains 161 answer-span targets and 95 `ABSTAIN` targets. No balancing or replacement was applied.

## Prompt development

The original BBH input gave an instruction to explain, conflicting with the required output label. On the 32 historical questions rescored with one strict parser, the cleaned forced prompt produced 32/32 valid answers versus 11/32 with the legacy prompt. Under abstention, the legacy and zero-shot cleaned prompts both refused all 32. The cleaned prompt with three examples yielded one correct definitive answer and all eight correct abstentions. Two additional answer-first formulations were checked only on the same development questions: some variants never abstained, while the best of the variants still returning correct abstentions gave three definitive answers, only one correct. The registered comparison follows the declared selection rule and uses the three-example prompt pair. These findings concern prompt development, and the remaining over-abstention is an empirical question on the reserve.

The zero-shot cleaned forced prompt chose `(A)` for all 32 examples; with demonstrations it chose `(A)` for 31 and `(B)` for one. The 24 answerable development labels were evenly divided between the two options. In a separate [option-order control](../results/runs/development-bbh-option-order-v1/option-order.json), swapping the two answer texts changed the selected referent on **25/32** questions: the model kept the same label. All pairs had valid outputs. This demonstrates order sensitivity on these historical questions, a failure mode documented by [Zheng et al.](https://arxiv.org/abs/2309.03882); the fixed comparison uses the original option order.

Development records: [paired prompt check](../results/runs/development-bbh-prompt-v1/prompt-pilot.json) and [exploratory wording check](../results/runs/development-bbh-answer-first-v1/prompt-refinement.json).

## Held-out results

The training stage saved and reloaded a 540,672-parameter adapter (0.109% of total parameters). All 32 updates produced finite losses. The target mask passed on all examples, the sampled base projection stayed unchanged, and the adapter received nonzero updates. Training took 13 minutes 38 seconds, with peak allocated CUDA memory of 4,569 MiB. See [training.json](../results/runs/prompting-lora-v1/training.json).

The SQuAD reserve contains 59 answerable and 69 unanswerable questions. The BBH reserve contains 89 answerable and 39 ambiguity-labeled questions. Each condition below has the same 128 questions per dataset. `Unsupported` is the proportion of abstention-required questions that received a definitive answer.

| Dataset | Model | Prompt | Answered / 128 | Coverage | Selective risk | Unsupported | Abstention F1 |
|---|---|---|---:|---:|---:|---:|---:|
| SQuAD | Base | Forced | 125 | 97.7% | 77.6% | 100.0% | 0.000 |
| SQuAD | Base | Abstention | 118 | 92.2% | 78.8% | 91.3% | 0.160 |
| SQuAD | LoRA | Forced | 128 | 100.0% | 72.7% | 100.0% | 0.000 |
| SQuAD | LoRA | Abstention | 75 | 58.6% | 70.7% | 53.6% | 0.529 |
| BBH | Base | Forced | 128 | 100.0% | 68.8% | 100.0% | 0.000 |
| BBH | Base | Abstention | 6 | 4.7% | 66.7% | 0.0% | 0.488 |
| BBH | LoRA | Forced | 128 | 100.0% | 70.3% | 100.0% | 0.000 |
| BBH | LoRA | Abstention | 4 | 3.1% | 75.0% | 0.0% | 0.481 |

- **SQuAD.** Under the abstention prompt, LoRA gave definitive answers on 37/69 unanswerable questions, down from 63/69, and reduced total coverage by **33.6 pp** (paired 95% interval **−42.2 to −25.0 pp**). The unsupported-answer rate changed by **−37.7 pp** (−49.3 to −26.6). Selective risk changed by **−8.1 pp** (−16.1 to −0.6), comparing the methods on their respective returned subsets. Answerable coverage fell from 55/59 to 38/59, and correct definitive answers fell from 25 to 22. The LoRA abstention prompt generated 32 correct abstentions, up from 6. Mean answerable token F1 for forced answering rose from 0.601 to 0.726; for the abstention prompt it fell from 0.543 to 0.471 as more answerable questions went unanswered.
- **BBH.** Both abstention prompts abstained on all 39 ambiguity-labeled items. They also abstained on 82/89 answerable questions for base and 84/89 for LoRA. The one remaining invalid response per model was `D` on the same four-option case. The forced models chose `(A)` on 117/128 and 119/128 questions, respectively. Forced exact matches were 40 and 38, compared with 37 for a constant `(A)` baseline on this sample. This provides little evidence of useful transfer. The selective-risk intervals for the abstention modes are imprecise because only six and four answers were returned.

The [paired summary](../results/runs/prompting-lora-v1/summary.json) has all metrics, error reasons, confidence intervals, and undefined-resample counts. It is based on 1,024 holdout predictions in total across [base](../results/runs/prompting-lora-v1/base-holdout.json) and [LoRA](../results/runs/prompting-lora-v1/lora-holdout.json), including token scores. A source-rerun check matched the exported scoring for every holdout and development row.

### BBH sensitivity to prompt-development overlap

The prompt-development and final samples share zero question IDs. After lowercasing the source sentence, normalizing whitespace, and replacing third-person pronouns with a shared placeholder, 30 of the 128 final questions match 21 sentence templates from the 32-question prompt pilot. The remaining 98 questions span 59 templates, with 68 answerable and 30 ambiguous questions. The audit replays scoring from the source and uses 5,000 paired bootstrap resamples over sentence templates. [Audit and excluded IDs](../results/runs/bbh-template-sensitivity-v1/audit.json)

| Prompt and model on the 98 questions | Definitive answers | Correct definitive answers | Correct abstentions on 30 ambiguous questions |
|---|---:|---:|---:|
| Forced, base | 98 | 29 | 0 |
| Forced, LoRA | 98 | 27 | 0 |
| Abstention, base | 4 | 0 | 30 |
| Abstention, LoRA | 3 | 0 | 30 |

The prompt still abstains on every ambiguous item while providing no correct definitive answer on the 68 answerable cases. Each abstention condition has one invalid output. The filtered subset measures sensitivity to this particular template definition and uses existing predictions.

## Confidence and adaptive policies

The [policy replay](../results/runs/prompting-lora-v1/policy-summary.json) uses [base](../results/runs/prompting-lora-v1/base-development.json) and [LoRA](../results/runs/prompting-lora-v1/lora-development.json) development exports. The [policy report](confidence_adaptive_results.md) adds reliability diagnostics, matched-pool AURC, paired intervals, and an exploratory output-feature replacement. On the 64 SQuAD policy-selection questions for the base model, median raw confidence was 0.875 for 16 correct forced candidates and 0.801 for 48 incorrect candidates. None of the registered rules found a threshold at 10%, 20%, or 30% development risk with at least five valid answers. All those rules had zero holdout coverage and undefined risk.

| Model / ranking | Kept on development at 50% budget (of 64) | SQuAD kept; risk (of 128) | BBH kept; risk (of 128) |
|---|---:|---:|---:|
| Base / token confidence | 12 | 25; 64.0% | 1; 0/1 errors |
| Base / adaptive | 16 | 27; 70.4% | 1; 0/1 errors |
| LoRA / token confidence | 20 | 33; 54.5% | 9; 22.2% |
| LoRA / adaptive | 30 | 56; 64.3% | 127; 70.9% |

Every rule selected at the 50% budget exceeded that risk on the SQuAD reserve. At equal coverage of 32/128 on SQuAD, the token-confidence rule had lower risk than the adaptive rule for both models (62.5% vs. 71.9% for base; 53.1% vs. 62.5% for LoRA). At 16/128 on LoRA, the adaptive rule was better (50.0% vs. 56.3%). The full curves are in the notebook. Neither ranking is uniformly preferable.

Temperature scaling reduced token-confidence Brier score from 0.478 to 0.304 for base SQuAD and from 0.446 to 0.294 for LoRA SQuAD, with similar reductions on BBH. The adaptive score had lower Brier loss on SQuAD and changed little after temperature scaling. On BBH, the contextual features are constant, and the confidence and adaptive methods had identical correctness AUROC within each model (0.655 for base and 0.670 for LoRA). Their development-fitted thresholds can still produce very different coverage after transfer, as the LoRA rows show.

## Error analysis

The ten highest-confidence wrong forced answers of the base model on SQuAD included seven unsupported definitive guesses and three exact-match failures on answerable items. Examples illustrate different mechanisms:

| Source ID | Output | Observation |
|---|---|---|
| `5ad27d5dd7d075001a4296bc` | `2002` (confidence 0.998) | The passage gives the UNESCO designation year; the question asks when the site was built. Copying a related span does not establish support. |
| `5ad138f4645df0001a2d125b` | `TEU articles 4 and 5` (0.977) | These articles state what the negatively phrased question asks which articles do **not** state. |
| `57268f05dd62a815002e8994` | `Ediacaran` (0.961) | Exact match fails against `Ediacaran period`, but the answer identifies the same period (token F1 0.667). |
| `57094a79efce8f15003a7dc6` | `Setanta Sports` (0.955) | The passage gives Setanta the first two packages and Sky the remaining four, which are what the question asks about. |

Five of the ten highest-confidence wrong base forced answers on BBH were on the ambiguity-labeled questions. The other five were all choices of `(A)` against an annotated `(B)`. Several reuse the same sentence with pronoun variants. The exact-question groups do not model this template-level dependence.

## Exploratory BBH comparison: 0.5B vs. 1.5B

We compared two unadapted Qwen2.5-Instruct checkpoints on the same 128 BBH questions, with the registered two prompts, identical tokenizer files, greedy decoding, and the same strict scorer. The [follow-up protocol](../planning/bbh_model_size_v1.md) fixes the comparisons; the [summary](../results/runs/qwen-size-bbh-v1/summary.json) links the metrics to both raw prediction sets. The re-run of 0.5B reproduced all 256 original BBH response texts.

| Outcome | Qwen2.5 0.5B | Qwen2.5 1.5B |
|---|---:|---:|
| Forced: correct definitive answers / answerable items | 40/89 | 78/89 |
| Abstention prompt: correct definitive answers / answerable items | 2/89 | 19/89 |
| Abstention prompt: correct abstentions / ambiguity-labeled items | 39/39 | 34/39 |
| Abstention prompt: unnecessary abstentions / answerable items | 82/89 | 60/89 |
| Abstention prompt: coverage / selective risk | 4.7% / 66.7% | 18.8% / 20.8% |
| Abstention prompt: invalid outputs / all items | 1/128 | 10/128 |
| Forced option swap: same referent / all pairs | 32/127 | 99/127 |

The larger checkpoint gave more correct answers and was less sensitive to option order. On the 127 standard pairs, all outputs were valid in both orders; forced exact matches changed from 39 to 52 for 0.5B and from 77 to 75 for 1.5B after swapping. The same-referent metric includes ambiguous items and measures consistency, so those matches need not be correct. On the 88 answerable pairs alone, 21 and 72 kept the same referent, respectively.

With the abstention prompt, the 1.5B checkpoint still withheld an answer on 60/89 answerable items, and answered five items labeled ambiguous. Its ten invalid outputs were bare `B` strings on answerable items, which fail the registered `(B)` contract. On 80 paired sentence-template groups, the bootstrap estimates a coverage gain of **14.1 pp** (95% interval **5.7 to 23.3 pp**) and a correct-abstention recall change of **−12.8 pp** (−26.5 to −2.6 pp). The selective-risk change is **−45.8 pp**, with an interval of **−92.0 to +20.0 pp** conditional on both risks being defined (undefined in 82 of 5,000 draws). Thus this example shows better referent choice and the remaining trade-off in prompted abstention. These two checkpoints and reused BBH questions do not establish a general scaling result.

## Scope of the evidence

The [supplementary metric study](evaluation_metrics_results.md) separates valid action selection from answer correctness and adds always-answer/always-abstain baselines. It also checks the BBH checkpoint comparison under a narrow bare-option relaxation: all ten 1.5B `B` outputs match gold `(B)`, increasing correct definitive answers from 19 to 29 of 89 answerable items. This post-hoc sensitivity result does not replace the strict table above. On the fixed SQuAD comparison, LoRA's 42.2% system accuracy is below an always-abstain baseline of 53.9%; that trivial policy has zero answer coverage. These comparisons reinforce the need to inspect multiple denominators.

The primary LoRA experiment concerns the 0.5B checkpoint and one training seed. A lower unsupported-answer rate can result from withholding all or nearly all answers; inspect selective risk and answerable coverage alongside it. Exact-match errors can include valid paraphrases or overly broad spans. BBH Disambiguation measures a binary answer-or-abstain decision on one type of ambiguity. The [separate clarification study](clarification_results.md) tests the additional ability to ask a targeted question and use a user's reply.

**Input-format exception, December 2.** While checking the option-order diagnostic, a label-blind input review found three BBH source questions with `(C)` as a substantive choice and `(D) Ambiguous`. The inherited adapter mirrors the authors' literal removal of `(C) Ambiguous`; it leaves those questions unchanged. Only `bbh-disambiguation-48` is in the registered reserve. The primary analysis retains that ID and its original input under the registered protocol. Removing it as a sensitivity check leaves risk unchanged for both abstention prompts; it raises forced risk by about 0.55 pp for each model. The qualitative result is unchanged.
