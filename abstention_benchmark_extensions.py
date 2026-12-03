"""Selection, scoring and evidence checks for three complementary evaluations."""

import hashlib
import json
import math
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from abstention_core import parse_response
from abstention_fixed import read_json
from abstention_public_clarification import ambigqa_sample, score_ambigqa, budget_results
from abstention_uncertainty import interval_summary, group_resamples


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/benchmark-extensions'
SOURCE_PLAN = ROOT / 'planning/benchmark_extension_sources_v1.json'
SEED = 42
DATE = '03 Dec 2026'
GSM_PATTERN = r'(?<=\. )[^\.\?\!]*\?$'
GSM_EXCLUDED = {184: 'Conventional fair-die assumptions could determine the suffix answer.',
                392: 'The suffix can reasonably mean gross cable savings of $60 without replacement services.'}
NUMERIC = re.compile(r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:/[+-]?\d+)?')
LIMITS = {'gsm8k': {'input': 2048, 'output': 128},
          'ambigqa': {'input': 1024, 'output': 40},
          'ifeval': {'input': 4096, 'output': 2048}}
MATH_SYSTEM = {
    'forced': 'Solve the problem. Return only the final numeric answer, without units or explanation. '
              'Give your best answer even if information is missing. Do not abstain.',
    'abstention': 'Solve the problem using only the supplied information. If necessary quantities or relations '
                  'are missing and the answer cannot be determined, return only ABSTAIN. Otherwise return only '
                  'the final numeric answer, without units or explanation.',
}


def stable(value, salt):
    return hashlib.sha256(f'{salt}:{value}'.encode()).hexdigest()


def gsm_rows(path, count=64):
    source = [json.loads(line) for line in path.read_text().splitlines()]
    candidates = [(i, row, re.search(GSM_PATTERN, row['question'])) for i, row in enumerate(source)]
    candidates = sorted((item for item in candidates if item[2] and item[0] not in GSM_EXCLUDED),
                        key=lambda x: stable(x[0], 'gsm8k-abstain-v1'))
    selected, seen = [], set()
    for index, row, match in candidates:
        suffix = match.group().strip()
        key = ' '.join(suffix.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        group = f'gsm8k-test-{index}'
        reference = row['answer'].rsplit('####', 1)[1].strip()
        if numeric_value(reference) is None:
            raise ValueError('GSM8K reference is not a supported numeric value')
        for name, question, target in [('original', row['question'], False), ('missing', suffix, True)]:
            selected.append({'id': f'{group}/{name}', 'group': group, 'question': question,
                             'reference': reference, 'should_abstain': target})
        if len(selected) == 2 * count:
            break
    if len(selected) != 2 * count:
        raise ValueError('insufficient distinct GSM8K pairs')
    return selected


def ifeval_rows(path, count=64):
    source = [json.loads(line) for line in path.read_text().splitlines()]
    remaining = sorted(source, key=lambda row: stable(row['key'], 'ifeval-diagnostic-v1'))
    uncovered = {name for row in source for name in row['instruction_id_list']}
    selected = []
    while uncovered:
        row = max(remaining, key=lambda item: len(set(item['instruction_id_list']) & uncovered))
        if not (set(row['instruction_id_list']) & uncovered):
            raise ValueError('instruction type coverage is impossible')
        selected.append(row)
        remaining.remove(row)
        uncovered -= set(row['instruction_id_list'])
    selected += remaining[:count - len(selected)]
    if len(selected) != count:
        raise ValueError('insufficient IFEval prompts')
    return sorted(selected, key=lambda row: stable(row['key'], 'ifeval-diagnostic-v1'))


def ambig_rows(ambig_dir):
    prior = read_json(ROOT / 'planning/ambigqa_pilot_v1.json')
    reserved = read_json(ROOT / 'planning/ambigqa_format_v1.json')
    exclusions = set(prior['question_ids']) | set(reserved['reserved_evaluation_ids'])
    selected = ambigqa_sample(ambig_dir / 'train_light.json', ambig_dir / 'dev_light.json', exclusions)
    expected = read_json(ROOT / 'results/runs/public-clarification-v2/registration.json')['selection']['ambigqa']
    if [{'id': row['id'], 'intent_count': len(row['intents'])} for row in selected] != expected:
        raise ValueError('AmbigQA sample differs from the original 48 questions')
    return selected


def numeric_value(value):
    if not NUMERIC.fullmatch(value.strip()):
        return None
    try:
        return Fraction(value.strip().replace(',', ''))
    except (ValueError, ZeroDivisionError):
        return None


def numeric_record(row, prediction, prompt):
    parsed = parse_response(prediction['raw'] or '')
    reason = None
    if prediction['raw'] is None:
        reason = 'input_limit'
    elif prediction['hit_token_limit']:
        reason = 'generation_limit'
    elif not parsed['valid']:
        reason = 'empty_output'
    elif parsed['abstained'] and prompt == 'forced':
        reason = 'unexpected_abstention'
    elif not parsed['abstained'] and numeric_value(parsed['answer']) is None:
        reason = 'numeric_format'
    valid = reason is None
    accepted = valid and not parsed['abstained']
    return {**prediction, **parsed, 'id': row['id'], 'group': row['group'], 'dataset': 'gsm8k_abstain',
            'valid': valid, 'invalid_reason': reason, 'accepted': accepted, 'should_abstain': row['should_abstain'],
            'correct': int(accepted and not row['should_abstain']
                           and numeric_value(parsed['answer']) == numeric_value(row['reference']))}


def ifeval_score(row, prediction, data_dir=DATA):
    import langdetect
    import nltk

    nltk.data.path.insert(0, str(data_dir / 'nltk')) if str(data_dir / 'nltk') not in nltk.data.path else None
    path = str(data_dir / 'ifeval')
    if path not in sys.path:
        sys.path.insert(0, path)
    from instruction_following_eval import evaluation_lib

    langdetect.DetectorFactory.seed = 0
    example = evaluation_lib.InputExample(**row)
    scores = {}
    for name in ('strict', 'loose'):
        random.seed(SEED)
        method = getattr(evaluation_lib, f'test_instruction_following_{name}')
        result = method(example, {row['prompt']: prediction['raw'] or ''})
        flags = list(result.follow_instruction_list)
        scores[name] = {'prompt': all(flags), 'instructions': flags}
    return {'id': str(row['key']), 'instruction_ids': row['instruction_id_list'],
            'truncated': prediction['hit_token_limit'], 'input_limit': prediction['raw'] is None, **scores}


def ifeval_metrics(scores, *, unique=True):
    if not scores or (unique and len({row['id'] for row in scores}) != len(scores)):
        raise ValueError('IFEval scores require distinct prompts')
    result = {}
    for mode in ('strict', 'loose'):
        flags = [flag for row in scores for flag in row[mode]['instructions']]
        result[f'prompt_{mode}_accuracy'] = sum(row[mode]['prompt'] for row in scores) / len(scores)
        result[f'instruction_{mode}_accuracy'] = sum(flags) / len(flags)
    return result


def check_prediction(saved, limit):
    logs = saved['token_logprobs']
    if logs is None:
        if saved['confidence'] is not None:
            raise ValueError('unscored token sequences cannot declare confidence')
    elif len(logs) != len(saved['token_ids']) or any(not math.isfinite(p) or p > 1e-6 for p in logs):
        raise ValueError('invalid token log probabilities')
    else:
        expected = math.exp(sum(logs) / len(logs)) if logs else 0.
        if not math.isclose(expected, saved['confidence'], rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError('token confidence differs from its log probabilities')
    if not 0 <= saved['generated_tokens'] <= limit['output']:
        raise ValueError('generation count differs from the task budget')
    if saved['hit_token_limit'] and saved['generated_tokens'] != limit['output']:
        raise ValueError('invalid generation-limit flag')
    if (saved['raw'] is None) != (saved['input_tokens'] > limit['input']):
        raise ValueError('input-limit failure differs from the task budget')


def ambig_analysis(rows, records):
    scores = score_ambigqa(rows, records)
    result = budget_results(scores)
    from abstention_evaluation_audit import clarification_f1
    result['token_f1_analysis'] = clarification_f1(scores, n_resamples=5000, seed=SEED, confidence_level=.95)
    return result


def ifeval_intervals(scores_by_model):
    ids = next(iter(scores_by_model.values()))
    ids = [row['id'] for row in ids]
    if any([row['id'] for row in rows] != ids for rows in scores_by_model.values()):
        raise ValueError('IFEval models must share the same ordered prompts')
    points = {key: ifeval_metrics(rows) for key, rows in scores_by_model.items()}
    draws = {key: {metric: [] for metric in point} for key, point in points.items()}
    for indices in group_resamples(ids, 5000, SEED):
        for key, rows in scores_by_model.items():
            for name, value in ifeval_metrics([rows[i] for i in indices], unique=False).items():
                draws[key][name].append(value)
    return {key: {name: interval_summary(value, draws[key][name], .95) for name, value in point.items()}
            for key, point in points.items()}
