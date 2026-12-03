"""Audit saved output tokens and judge prompts against cached official tokenizers."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_benchmark_extensions import LIMITS
from abstention_fixed import digest, read_json, write_json
from abstention_multimodel import canonical_digest
from scripts.run_multimodel import tokenizer_from
from scripts.run_benchmark_extensions import datasets, static_jobs
from abstention_chat_clock import render
from scripts.run_public_clarification import JUDGE_FIXTURES, judge_chat
from scripts.run_math_control import messages as control_messages, rows as control_rows
from abstention_math_control import score_control
from abstention_public_clarification import answer_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/benchmark-extensions-v1')
    parser.add_argument('--cache-dir', type=Path, default=Path('/Users/am/research/nlp-model-cache'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--control-run-dir', type=Path, default=ROOT / 'results/runs/math-format-control-v1')
    args = parser.parse_args()
    args.data_dir = ROOT / 'data/benchmark-extensions'
    args.ambigqa = ROOT / 'data/ambigqa'
    rows = datasets(args)
    setup = read_json(args.run_dir / 'registration.json')
    results = {}
    specs = [s for s in setup['models'] if args.model is None or s['key'] == args.model]
    if not specs:
        raise ValueError('unknown model key')
    for spec in specs:
        key = spec['key']
        snapshot = args.cache_dir / ('models--' + spec['id'].replace('/', '--')) / 'snapshots' / spec['revision']
        tokenizer = tokenizer_from(snapshot)
        reg = read_json(args.run_dir / f'{key}-registration.json')
        expected = []
        for task, ident, messages in static_jobs(rows):
            text, ids = render(tokenizer, messages)
            expected.append({'task': task, 'key': ident, 'sha256': canonical_digest(text), 'tokens': len(ids)})
        if expected != reg['inputs']:
            raise ValueError('registered input differs from fresh chat-template rendering')
        export = read_json(args.run_dir / f'{key}-predictions.json')
        count, judge_prompts = 0, 0
        def decoded(pred):
            nonlocal count
            if pred['raw'] is not None and tokenizer.decode(pred['token_ids'], skip_special_tokens=True) != pred['raw']:
                raise ValueError('decoded output tokens differ from saved raw response')
            if pred['generated_tokens'] - len(pred['token_ids']) not in (0, 1):
                raise ValueError('unexpected stop-token accounting')
            count += 1
        def judge_evidence(evidence, question, a, b):
            nonlocal judge_prompts
            if len(evidence) != 2:
                raise ValueError('both orientations are required')
            for e, (first, second) in zip(evidence, ((a, b), (b, a)), strict=True):
                text, ids = render(tokenizer, judge_chat(question, first, second))
                if (e['input_sha256'], e['input_tokens']) != (canonical_digest(text), len(ids)):
                    raise ValueError('semantic evidence differs from sampled-answer judge input')
                if not all(math.isfinite(e[n]) for n in ('margin', 'yes_logit', 'no_logit')):
                    raise ValueError('nonfinite judge logits')
                if not math.isclose(e['yes_logit'] - e['no_logit'], e['margin'], abs_tol=1e-8):
                    raise ValueError('semantic margin differs from saved logits')
                judge_prompts += 1
        for item in export['records']['gsm8k']:
            decoded(item['record'])
        for row, item in zip(rows['ambigqa'], export['records']['ambigqa'], strict=True):
            for pred in (item['direct'], item['neutral'], *item['selected'], *item['sampled_answers']):
                decoded(pred)
            if not row['ambiguous'] and item['selected'] != [item['neutral']]:
                raise ValueError('clear-query selected outcome differs from its neutral turn')
            for (a, b, _), pair in zip(item['judgments'], item['judgment_evidence'], strict=True):
                judge_evidence(pair, row['question'], item['sampled_answers'][a]['raw'].strip(),
                               item['sampled_answers'][b]['raw'].strip())
        for item in export['records']['ifeval']:
            decoded(item['prediction'])
        fixtures = read_json(args.run_dir / f'{key}-judge-fixtures.json')
        for fixture, (q, a, b, expected_label) in zip(fixtures['checks'], JUDGE_FIXTURES, strict=True):
            judge_evidence(fixture['evidence'], q, a, b)
            if (fixture['expected'] != expected_label
                    or fixture['equivalent'] != all(e['margin'] > 0 for e in fixture['evidence'])):
                raise ValueError('judge fixture decision differs from evidence')
        control_path = args.control_run_dir / f'{key}-registration.json'
        control_reg = read_json(control_path)
        control_export = read_json(args.control_run_dir / f'{key}-predictions.json')
        if (control_export['model_registration_sha256'] != digest(control_path)
                or control_export['registration_sha256'] != digest(args.control_run_dir / 'registration.json')):
            raise ValueError('control export differs from its registration')
        for row, item, inp in zip(control_rows(), control_export['records'], control_reg['inputs'], strict=True):
            text, ids = render(tokenizer, control_messages(row))
            if inp != {'id': row['id'], 'tokens': len(ids), 'sha256': canonical_digest(text)}:
                raise ValueError('control input differs from fresh chat rendering')
            if item['score'] != score_control(row, item['prediction']):
                raise ValueError('control extraction differs from raw text')
            decoded(item['prediction'])
        results[key] = {'registered_inputs_rerendered': len(expected), 'stored_predictions_decoded': count,
                        'control_inputs_rerendered': len(control_reg['inputs']),
                        'ambigqa_greedy_valid': sum(
                            answer_text(p['raw'] or '', p['hit_token_limit']) is not None
                            for row, item in zip(rows['ambigqa'], export['records']['ambigqa'], strict=True)
                            for p in (item['direct'], item['neutral'],
                                      *(item['selected'] if row['ambiguous'] else []))),
                        'judge_prompts_rerendered': judge_prompts,
                        'ifeval_truncated_strict_passes': sum(item['prediction']['hit_token_limit']
                                                              and item['score']['strict']['prompt']
                                                              for item in export['records']['ifeval']),
                        'math_invalid_reasons': {prompt: {label: dict(Counter(
                            item['record']['invalid_reason'] for item in export['records']['gsm8k']
                            if item['prompt'] == prompt and item['record']['should_abstain'] == target
                            and not item['record']['valid'])) for label, target in [('complete', False), ('missing', True)]}
                            for prompt in ('forced', 'abstention')},
                        'note': 'Prediction count includes 24 stored neutral-turn aliases; no duplicate generation.'}
        print(key, results[key], flush=True)
    write_json(args.output, {'registration_sha256': digest(args.run_dir / 'registration.json'),
                             'prediction_sha256': {s['key']: digest(args.run_dir / f"{s['key']}-predictions.json")
                                                   for s in specs},
                             'control_prediction_sha256': {s['key']: digest(args.control_run_dir / f"{s['key']}-predictions.json")
                                                           for s in specs},
                             'models': results, 'checks': 'token decode, stop accounting, static and dynamic prompt replay'})


if __name__ == '__main__':
    main()
