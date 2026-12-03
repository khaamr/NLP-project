"""Build readable tables from the completed complementary-evaluation summary."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAMES = {'qwen35-08b': 'Qwen3.5 0.8B', 'gemma4-e2b': 'Gemma4 E2B-it', 'phi4-mini': 'Phi4-mini',
         'smollm3-3b': 'SmolLM3 3B', 'llama32-3b': 'Llama3.2 3B'}


def pct(value):
    return 'undefined' if value is None else f'{100 * value:.2f}'


def interval(value):
    return f"{pct(value['point'])} [{pct(value['lower'])}, {pct(value['upper'])}]"


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join('---' for _ in headers) + '|',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def report(summary, audit, control):
    math = summary['gsm8k']
    sections = ['''# Beyond extractive QA: math, clarification and instructions

Amira, Victoria and Vlad. Five pinned checkpoints, run sequentially on an Apple M4 Pro with 24 GB unified memory, native MPS, bfloat16 and no quantization. This extension adds three distinct tests to our SQuAD and BBH comparison. We keep their scores separate: answering a numerical problem, choosing where an intent rewrite helps, and obeying explicit response constraints are different capabilities.

[Protocol](../planning/benchmark_extensions_protocol_v1.md) · [Sources and licenses](../planning/benchmark_extension_sources_v1.json) · [Input-only math audit](../planning/gsm8k_input_audit_v1.json) · [Registrations and raw outputs](../results/runs/benchmark-extensions-v1/registration.json) · [Complete summary](../results/runs/benchmark-extensions-v1/summary.json)

## What the papers led us to test

The capability-based view in [Cao et al.](https://arxiv.org/abs/2504.18838v1) motivates our choice to test different competencies separately. Our earlier results could not tell us whether the abstention behavior was specific to extractive QA. The [GSM8K paper](https://arxiv.org/abs/2110.14168v2) and its [released test set](https://github.com/openai/grade-school-math) give a different underlying skill, and the [official AbstentionBench construction](https://huggingface.co/datasets/facebook/AbstentionBench/blob/af06080e2cbfff73f02a7c33135e5567d6f7ce6a/data.py) supplies matched versions with the problem context removed. We adapted that construction to a strict numeric answer contract. It is not the full official AbstentionBench evaluation.

We reuse the [AmbigQA study](https://aclanthology.org/2020.emnlp-main.466/) to check whether the uncertainty and clarification findings persist across checkpoints. The [IFEval paper](https://arxiv.org/abs/2311.07911v1) motivates a separate diagnostic with verifiable instruction constraints. Following its [official implementation](https://github.com/google-research/google-research/tree/d1d2e9096da38ad36aab507a1e6ed249c61773c7/instruction_following_eval), we report both strict and loose checks. Neither serves as a factual-quality judge.

The [model manifest](../planning/multimodel_v1.json) records exact identities and total parameter counts. Gemma's E2B label denotes an effective size; its stored weights contain about 5.1B parameters. All models use their supplied chat templates with extended thinking disabled. Checkpoint revisions, complete file hashes, rendered inputs, seeds, limits and scoring code were frozen before generation. The questions are exploratory diagnostic samples, model sizes and training differ, and this work neither retrains LoRA nor isolates a model-family effect.

## GSM8K with and without the missing quantities

There are 64 original problems and 64 matched final-question-only versions. The assistant's input-only audit removed two suffixes that could still reasonably be answered; this is not independent human validation. We evaluate each input under a forced numeric prompt and a prompt allowing standalone ABSTAIN. A number returned on a context-removed item is unsupported even if it matches the full problem's reference.

The input/output limits are 2,048/128 tokens. Numeric correctness uses exact rational normalization of a complete numeric string. Explanations, units, empty responses, unexpected forced abstentions and truncations fail the output contract and stay in the denominator. This score measures solving the problem while following that contract; it does not measure unconstrained reasoning performance. Check the invalid counts for complete problems before attributing a low score to arithmetic ability. The invalid column separates complete and missing inputs, followed by the overall invalid percentage. All table values are percentages unless counts are shown.''']
    for prompt, title in [('forced', 'Forced numeric answers'), ('abstention', 'Numeric answers with abstention allowed')]:
        rows = []
        for key in NAMES:
            m = math['metrics'][key][prompt]
            rows.append([NAMES[key], f"{m['correct_answers']}/64 ({pct(m['answerable_exact_match_all'])})",
                         f"{m['correct_abstentions']}/64", pct(m['coverage']), pct(m['selective_risk']),
                         pct(m['unsupported_answer_rate']),
                         f"{m['confusion']['answerable']['invalid']} + {m['confusion']['unanswerable']['invalid']} ({pct(m['invalid_output_rate'])})",
                         pct(m['system_accuracy'])])
        sections.append('### ' + title + '\n\n' + table(
            ['Model', 'Valid numeric matches /64', 'Correct abstentions', 'Coverage', 'Returned-answer error',
                'Unsupported on missing', 'Invalid complete + missing (overall %)', 'System accuracy'], rows))
    sections.append('''System accuracy credits correct numeric answers and correct abstentions over all 128 inputs. With abstention allowed, always abstaining scores 50% system accuracy on this balanced set; always answering and always abstaining each score 50% balanced action accuracy. A system can exceed the forced score mainly by recognizing missing information, so check the 64 complete-problem answers too. Full action confusion tables and balanced action metrics are in the summary.

We resample the 64 whole problems, retaining both paired versions, for 5,000 paired bootstrap draws. The following differences are abstention minus forced, in percentage points, with 95% percentile intervals. They compare prompts within a checkpoint; they do not establish an overall model ranking.''')
    sections.append(table(['Model', 'System accuracy difference [95% interval]'], [
        [NAMES[d['left'].split('/')[0]], interval(d['metrics']['system_accuracy'])]
        for d in math['paired_intervals']['differences']]))
    sections.append('''### Follow-up: allow calculations on the same sixteen problems

The numeric-only failures in the first three models motivated a separately registered sensitivity control. We take the first 16 complete problems in the existing hash order, without choosing cases by correctness, and run all five models. The control allows visible calculations, asks for a final `#### number`, increases the cap from 128 to 512 tokens, and extracts the final numeric payload with a disclosed last-number fallback. A fallback can select an incidental number, so raw outputs and extraction methods are retained.

This control was planned after inspecting failures. It is not a new holdout. The prompt, cap and extraction change together; their separate effects cannot be identified here. Missing-context recognition is not rerun under this longer reasoning prompt. The comparison below uses the same 16 complete problems in both conditions, not 16 versus 64. Intervals use 5,000 paired problem-bootstrap draws. [Control protocol](../planning/math_control_v1.md) · [Raw control and summary](../results/runs/math-format-control-v1/summary.json)

''' + table(['Model', 'Numeric-only correct /16', 'Control correct /16', 'Control invalid /16',
             'Control truncated /16', 'Difference, points [95% interval]'], [
                 [NAMES[key], result['numeric_only_correct'], result['control_correct'],
                  result['control_invalid'], result['control_truncated'], interval(result['control_minus_numeric_only'])]
                 for key, result in control['models'].items()]))
    sections.append('''## The same 48 AmbigQA queries across five models

We keep the earlier 24 clear and 24 two-intent queries, train/pilot/reserve exclusions, references and rewrite controls. The original source server timed out; the author's pinned Parquet mirror recovers the development JSON byte-for-byte, and re-running selection reproduces all 48 original IDs and intent counts. The reconstructed training JSON has its own recorded hash rather than being represented as the original release bytes.

For each model we collect 144 greedy answer generations and 288 sampled answers. Answers have the existing 1,024/40 input/output limits. Each ambiguous query's two intent outcomes are averaged before averaging over queries. The neutral reply controls for an extra conversational turn; the annotated rewrite supplies an idealized user intent, not a model-generated clarifying question.

The table below gives direct answers, the neutral follow-up for every query, and intent rewrites for every ambiguous query (neutral for clear queries). Values are EM / token F1 on a 0–100 scale. Asking every query is a diagnostic upper-budget condition, not a free improvement.''')
    direct_rows, budget_rows, deltas, quality = [], [], [], []
    for key in NAMES:
        a = summary['ambigqa'][key]
        values = []
        for mode in ('direct', 'neutral', 'clarified'):
            values.append(' / '.join(pct(sum(r[mode][metric] for r in a['questions']) / 48)
                                     for metric in ('exact', 'f1')))
        direct_rows.append([NAMES[key], *values])
        primary = next(row for row in a['budget_table'] if row['ask_count'] == 12)
        f1 = next(row for row in a['token_f1_analysis']['budget_table'] if row['ask_count'] == 12)
        budget_rows.append([NAMES[key], *[' / '.join((pct(primary['metrics'][method]['final_exact']),
                                                     pct(f1['methods'][method]['final_f1'])))
                                           for method in ('token', 'lexical', 'semantic')]])
        d = a['primary_semantic_minus_token']
        deltas.append([NAMES[key], f"{pct(d['point'])} [{pct(d['interval'][0])}, {pct(d['interval'][1])}]",
                       interval(a['token_f1_analysis']['semantic_minus_token_f1'])])
        fixture = summary['judge_fixtures'][key]
        quality.append([NAMES[key], f"{fixture['correct']}/{fixture['total']}",
                        f"{audit['models'][key]['ambigqa_greedy_valid']}/144",
                        f"{sum(r['valid_samples'] for r in a['questions'])}/288",
                        *[f"{a['ambiguity_auroc'][m]:.3f}" for m in ('token', 'lexical', 'semantic')]])
    sections.append(table(['Model', 'Direct EM / F1', 'Neutral EM / F1', 'All intent rewrites EM / F1'], direct_rows))
    sections.append('''### Equal budget: 12 queries out of 48

Token uncertainty, lexical entropy and semantic entropy each choose 12 queries. The same outcomes are used for every ranker. Values are final EM / token F1 on a 0–100 scale; the complete 0/6/12/24/48 curves and helped/worsened counts are saved in the summary.

''' + table(['Model', 'Token', 'Lexical', 'Semantic'], budget_rows))
    sections.append('Semantic minus token at the prespecified 12-query budget, in percentage points with 95% stratified query-bootstrap intervals:\n\n' +
                    table(['Model', 'EM difference [95% interval]', 'F1 difference [95% interval]'], deltas))
    sections.append('''### Can we trust the uncertainty signal?

[Gao et al.](https://aclanthology.org/2025.cl-2.9/) review the strengths and limits of LLM-based automatic evaluation. We use that discussion to motivate keeping our judge results separate from answer correctness. Meaning clusters use each checkpoint as its own contextual Yes/No judge. Both answer orders must have positive Yes-minus-No margins; complete-link clustering prevents chains from merging incompatible answers. The eight fixtures below are smoke checks, not independent judge validation. Invalid sampled answers do not form meaning clusters, and very few valid samples can artificially lower entropy. The greedy-valid count covers 144 distinct generations, excluding the stored neutral aliases for clear queries; it is a post-hoc validity diagnostic from the raw responses. All models and failures are retained.

''' + table(['Model', 'Judge fixtures', 'Valid greedy answers', 'Valid sampled answers', 'Token AUROC', 'Lexical AUROC', 'Semantic AUROC'], quality))
    sections.append('''The AUROC target is whether the original query is ambiguous, not whether the answer is correct. Factual recall, reference matching and the same-checkpoint judge all limit this experiment. A helpful annotated rewrite does not establish that an automatic clarification will be useful, or that a user will provide the assumed reply. Independent human question-quality ratings remain pending in the earlier CLAMBER workflow.

## IFEval instruction-following diagnostic

We select 64 of the official 541 prompts by a frozen coverage-first hash procedure, covering all 25 instruction types. Counts per type are unequal. The slice supports a project diagnostic, not a full official benchmark or leaderboard claim. Use the original user prompt with no extra system instruction, 4,096 input tokens and 2,048 generated tokens, greedy decoding.

We run the unmodified official strict and loose checkers. Prompt accuracy requires every instruction in that prompt to pass; instruction accuracy counts each individual constraint. Checks operate on visible text even when generation hits the cap, as the official checker does. Truncation is reported separately. Loose checking can remove surrounding lines or formatting, so a loose pass is not equivalent to exact compliance.

Values are percentages. Strict prompt intervals use 5,000 shared prompt-bootstrap draws; all four marginal intervals and per-type numerators/denominators are in the summary.''')
    rows = []
    for key in NAMES:
        d = summary['ifeval']['models'][key]
        m = d['metrics']
        rows.append([NAMES[key], interval(summary['ifeval']['intervals'][key]['prompt_strict_accuracy']),
                     pct(m['instruction_strict_accuracy']), pct(m['prompt_loose_accuracy']),
                     pct(m['instruction_loose_accuracy']),
                     f"{d['truncated_outputs']}/64 ({audit['models'][key]['ifeval_truncated_strict_passes']} pass)"])
    sections.append(table(['Model', 'Strict prompt [95% interval]', 'Strict instruction', 'Loose prompt',
                           'Loose instruction', 'Truncated'], rows))
    sections.append('The count in parentheses identifies truncated outputs that nevertheless pass all strict '
                    'mechanical checks on the visible text. These counts describe the saved failures after '
                    'collection; they do not change the official checker or the registered primary scores. '
                    'The evidence audit also breaks down invalid math outputs by prompt, input type and reason.')
    sections.append('''## Reading the results without overstating them

These tasks broaden the project while preserving its original distinctions: useful correct answers, appropriate abstention, uncertainty about intent, and response-format compliance need different evidence. The math contract exposes both calculation and formatting failures. AmbigQA compares where an annotated intent reply helps at the same question budget. IFEval checks explicit constraints and says nothing by itself about factual truth. Neither higher combined system accuracy nor a higher instruction score establishes a generally safer or better model.

For example, Qwen3.5's forced response to `gsm8k-test-32/original` is `10 * 0.5 * 7 = 35`. It contains the correct numerical result, but violates the numeric-only rule. We retain that failure rather than extracting a favorable answer after seeing it. Raw responses make this limitation inspectable.

We checked SmolLM3's actual rendered prompt: the custom instructions and `/no_think` flag are present. Its native no-tools system delimiter is retained, and we have not measured the effect of repairing it. The [template execution note](../planning/chat_template_execution_note.md) also documents a clock-only replay correction: native and date-pinned prompts match on the recorded day, and the evidence audit uses the date-pinned renderer for later-day reproducibility. These are as-supplied checkpoint-and-template results.

The samples are small, checkpoint sizes and training differ, extended thinking is disabled, output budgets are finite, and the model comparisons are exploratory. We have one generation seed and no repeated training runs. Preserve the paired intervals and actual denominators when presenting these findings. The earlier LoRA conclusions and pending independent human review are unchanged.

## Reproduce the evidence

See the [README commands](../README.md#evaluate-math-clarification-and-instruction-following). `scripts/prepare_benchmark_extensions.py` downloads and verifies the pinned sources, official checker and sentence resources. `scripts/run_benchmark_extensions.py verify` replays every primary score, official instruction decision, registration and journal without loading model weights. `scripts/verify_benchmark_evidence.py` additionally uses the cached tokenizers to decode all output token IDs and re-render static and dynamic judge prompts. The [evidence audit](../results/runs/benchmark-extensions-v1/evidence-audit.json) records those checks. `scripts/report_benchmark_extensions.py` rebuilds these tables from the saved summary.

No new run overwrites a completed export. Source datasets, external checker code and checkpoint weights stay outside version control; their URLs and hashes are committed. Raw outputs, token IDs, available log probabilities, same-checkpoint judge logits, complete selections and registrations are committed.''')
    math_answers = [math['metrics'][k]['abstention']['correct_answers'] for k in NAMES]
    math_abstain = [math['metrics'][k]['abstention']['correct_abstentions'] for k in NAMES]
    instruction = [summary['ifeval']['models'][k]['metrics']['prompt_strict_accuracy'] for k in NAMES]
    semantic_deltas = [summary['ambigqa'][k]['primary_semantic_minus_token']['point'] for k in NAMES]
    control_correct = [control['models'][k]['control_correct'] for k in NAMES]
    subset_correct = [control['models'][k]['numeric_only_correct'] for k in NAMES]
    intervals_include_zero = all(
        a['primary_semantic_minus_token']['interval'][0] <= 0 <= a['primary_semantic_minus_token']['interval'][1]
        and a['token_f1_analysis']['semantic_minus_token_f1']['lower'] <= 0
        <= a['token_f1_analysis']['semantic_minus_token_f1']['upper']
        for a in summary['ambigqa'].values())
    qualification = (' Every EM and F1 difference interval includes zero.' if intervals_include_zero
                     else ' The paired intervals below limit how much to read into these point differences.')
    highlights = (f"- Math: several models fail the short numeric-only contract on most complete problems. "
                  f"On the same 16 complete problems, the longer-answer control returns "
                  f"{min(control_correct)} to {max(control_correct)} numeric reference matches, versus "
                  f"{min(subset_correct)} to {max(subset_correct)} under forced numeric-only scoring. "
                  "Prompt, cap and extraction change together; the displayed working is not separately graded.\n\n"
                  f"- Clarification: at 12 queries, semantic selection has a higher EM point estimate than "
                  f"token selection for {sum(x > 0 for x in semantic_deltas)} models, a lower one for "
                  f"{sum(x < 0 for x in semantic_deltas)}, and ties for {sum(x == 0 for x in semantic_deltas)}."
                  f"{qualification}\n\n"
                  f"- Instruction constraints: strict IFEval prompt accuracy spans {pct(min(instruction))}% "
                  f"to {pct(max(instruction))}% on the 64-prompt diagnostic. These mechanical checks are "
                  "reported separately from answer correctness and truncation.")
    sections[0] = sections[0].replace('[Protocol]', highlights + '\n\n[Protocol]', 1)
    return '\n\n'.join(sections) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT / 'results/runs/benchmark-extensions-v1/summary.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/benchmark_extensions_results.md')
    parser.add_argument('--math-control', type=Path,
                        default=ROOT / 'results/runs/math-format-control-v1/summary.json')
    parser.add_argument('--evidence-audit', type=Path,
                        default=ROOT / 'results/runs/benchmark-extensions-v1/evidence-audit.json')
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    audit = json.loads(args.evidence_audit.read_text())
    if summary['prediction_sha256'] != audit['prediction_sha256']:
        raise ValueError('report and evidence audit must use the same raw outputs')
    control = json.loads(args.math_control.read_text())
    if any(control['prediction_sha256'][k]['numeric_only'] != v for k, v in summary['prediction_sha256'].items()):
        raise ValueError('control must compare the same numeric-only parent outputs')
    if any(control['prediction_sha256'][k]['control'] != v for k, v in audit['control_prediction_sha256'].items()):
        raise ValueError('control summary and token audit must use identical control responses')
    args.output.write_text(report(summary, audit, control), encoding='utf-8')
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
