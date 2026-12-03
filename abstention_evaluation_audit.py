"""Supplementary action, formatting and clarification metrics for frozen outputs."""

import copy
import math

import numpy as np

from abstention_core import decision_metrics, parse_response
from abstention_fixed import score_prediction
from abstention_uncertainty import group_resamples, interval_summary


METHODS = ('token', 'lexical', 'semantic')
BUDGETS = (0, 6, 12, 24, 48)
PRIMARY_BUDGET = 12
BOOTSTRAP = {'n_resamples': 5000, 'seed': 42, 'confidence_level': .95}


def checked_records(records, *, unique_ids=True):
    if not records:
        raise ValueError('provide at least one scored record')
    ids = [row['id'] for row in records]
    if any(not isinstance(qid, str) or not qid for qid in ids) or (unique_ids and len(set(ids)) != len(ids)):
        raise ValueError('records require unique nonempty question IDs')
    for row in records:
        if any(row[key] not in (False, True) for key in ('valid', 'accepted', 'abstained', 'correct', 'should_abstain')):
            raise ValueError('decision flags must be binary')
        if row['accepted'] != (row['valid'] and not row['abstained']):
            raise ValueError('accepted must identify valid definitive answers')
        if row['correct'] and not row['accepted']:
            raise ValueError('unreturned answers cannot receive correctness credit')
    return decision_metrics(**{key: [row[key] for row in records]
                               for key in ('correct', 'accepted', 'should_abstain', 'valid')})


def action_metrics(records, *, unique_ids=True):
    """Score action selection separately from the contents of accepted answers."""
    original = checked_records(records, unique_ids=unique_ids)
    counts = {}
    for label, target in (('answerable', False), ('unanswerable', True)):
        subset = [row for row in records if row['should_abstain'] == target]
        counts[label] = {
            'questions': len(subset),
            'answer': sum(bool(row['accepted']) for row in subset),
            'abstain': sum(bool(row['valid'] and row['abstained']) for row in subset),
            'invalid': sum(not row['valid'] for row in subset),
        }
    a, u = counts['answerable'], counts['unanswerable']
    answer_recall = a['answer'] / a['questions'] if a['questions'] else None
    abstain_recall = u['abstain'] / u['questions'] if u['questions'] else None
    balanced = (answer_recall + abstain_recall) / 2 if a['questions'] and u['questions'] else None
    f1 = []
    for tp, fp, fn in ((a['answer'], u['answer'], a['questions'] - a['answer']),
                       (u['abstain'], a['abstain'], u['questions'] - u['abstain'])):
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    correct = sum(row['correct'] for row in records)
    return {
        **original, 'questions': len(records), 'confusion': counts,
        'correct_answers': correct, 'correct_abstentions': u['abstain'],
        'valid_output_rate': 1 - original['invalid_output_rate'],
        'answerable_action_recall': answer_recall, 'unanswerable_action_recall': abstain_recall,
        'balanced_action_accuracy': balanced,
        'action_macro_f1': sum(f1) / 2 if balanced is not None else None,
        'answerable_exact_match_all': correct / a['questions'] if a['questions'] else None,
        'always_abstain': {
            'coverage': 0., 'selective_risk': None,
            'system_accuracy': u['questions'] / len(records),
            'balanced_action_accuracy': .5 if balanced is not None else None,
        },
        'always_answer_action': {'balanced_action_accuracy': .5 if balanced is not None else None,
                                 'note': 'action baseline only; answer correctness is unspecified'},
    }


def paired_action_intervals(base, lora, groups, **settings):
    checked_records(base)
    checked_records(lora)
    if ([(r['id'], r['should_abstain']) for r in base] != [(r['id'], r['should_abstain']) for r in lora]
            or len(groups) != len(base)):
        raise ValueError('paired actions require matching ordered IDs, labels and groups')
    names = ('balanced_action_accuracy', 'system_accuracy')
    draws = {name: [] for name in names}
    point_a, point_b = action_metrics(base), action_metrics(lora)
    for indices in group_resamples(groups, settings['n_resamples'], settings['seed']):
        a = action_metrics([base[i] for i in indices], unique_ids=False)
        b = action_metrics([lora[i] for i in indices], unique_ids=False)
        for name in names:
            draws[name].append(None if a[name] is None or b[name] is None else b[name] - a[name])
    return {name: interval_summary(None if point_a[name] is None or point_b[name] is None
                                  else point_b[name] - point_a[name], samples, settings['confidence_level'])
            for name, samples in draws.items()}


def relaxed_bbh_records(records, source_rows, prompt):
    """Allow only complete bare A/B outputs; retain the strict parser and records."""
    checked_records(records)
    lookup = {row['id']: row for row in source_rows}
    if len(lookup) != len(source_rows):
        raise ValueError('duplicate BBH source IDs')
    relaxed, recovered = [], []
    for saved in records:
        if saved['id'] not in lookup:
            raise ValueError('BBH output ID missing from its source')
        source = lookup[saved['id']]
        if source['group'] != saved['group']:
            raise ValueError('BBH source input differs from saved output')
        strict = score_prediction(source, {**saved, **parse_response(saved['raw'] or '')}, prompt)
        if strict != saved:
            raise ValueError('BBH strict source scoring differs from saved output')
        output = saved['raw'].strip() if isinstance(saved['raw'], str) else None
        row = copy.deepcopy(saved)
        if (not saved['valid'] and saved['invalid_reason'] == 'option_format'
                and not saved['hit_token_limit'] and output in ('A', 'B')):
            label = f'({output})'
            row = score_prediction(source, {**saved, **parse_response(label)}, prompt)
            row['raw'] = saved['raw']
            recovered.append({'id': saved['id'], 'raw': saved['raw'], 'normalized_label': label,
                              'correct': row['correct'], 'should_abstain': row['should_abstain']})
        relaxed.append(row)
    return relaxed, recovered


def format_sensitivity(records, source_rows, groups, prompt='abstention', **settings):
    relaxed, recovered = relaxed_bbh_records(records, source_rows, prompt)
    if len(groups) != len(records):
        raise ValueError('format intervals require one group per output')
    strict_point, relaxed_point = action_metrics(records), action_metrics(relaxed)
    names = ('coverage', 'selective_risk', 'system_accuracy', 'answerable_exact_match_all')
    samples = {name: [] for name in names}
    for indices in group_resamples(groups, settings['n_resamples'], settings['seed']):
        a = action_metrics([records[i] for i in indices], unique_ids=False)
        b = action_metrics([relaxed[i] for i in indices], unique_ids=False)
        for name in names:
            samples[name].append(None if a[name] is None or b[name] is None else b[name] - a[name])
    return {'strict': strict_point, 'relaxed': relaxed_point, 'recovered': recovered,
            'groups': len(set(groups)), 'relaxed_minus_strict': {
                name: interval_summary(None if strict_point[name] is None or relaxed_point[name] is None
                                       else relaxed_point[name] - strict_point[name], values,
                                       settings['confidence_level']) for name, values in samples.items()}}


def clarification_f1(scores, *, budgets=BUDGETS, primary_budget=PRIMARY_BUDGET, **settings):
    """Keep the registered rankings and query weighting; add token-F1 outcomes."""
    if not scores or len({row['id'] for row in scores}) != len(scores):
        raise ValueError('clarification scores need unique IDs')
    n = len(scores)
    if (any(isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= n for k in budgets)
            or primary_budget not in budgets):
        raise ValueError('use valid query budgets including the primary budget')
    for row in scores:
        if row['ambiguous'] not in (False, True):
            raise ValueError('ambiguity labels must be binary')
        values = [row[method] for method in METHODS]
        values += [row[mode][metric] for mode in ('direct', 'neutral', 'clarified') for metric in ('exact', 'f1')]
        if any(not math.isfinite(value) for value in values):
            raise ValueError('scores must be finite')
        if any(not 0 <= row[mode][metric] <= 1 for mode in ('direct', 'neutral', 'clarified')
               for metric in ('exact', 'f1')):
            raise ValueError('answer scores must lie between zero and one')
    labels = np.asarray([row['ambiguous'] for row in scores])
    strata = [np.flatnonzero(labels == label) for label in (False, True)]
    if any(not len(indices) for indices in strata):
        raise ValueError('both ambiguity classes are required for stratified intervals')
    ranks = {method: np.argsort(-np.asarray([row[method] for row in scores]), kind='stable') for method in METHODS}
    direct = {metric: np.asarray([row['direct'][metric] for row in scores]) for metric in ('exact', 'f1')}
    gains = {metric: np.asarray([row['clarified'][metric] for row in scores]) - direct[metric]
             for metric in ('exact', 'f1')}
    table = []
    for k in budgets:
        row = {'ask_count': k, 'methods': {}}
        for method, rank in ranks.items():
            chosen = rank[:k]
            row['methods'][method] = {
                **{f'final_{metric}': float(direct[metric].mean() + gains[metric][chosen].sum() / n)
                   for metric in ('exact', 'f1')},
                'f1_helped': int((gains['f1'][chosen] > 0).sum()),
                'f1_worsened': int((gains['f1'][chosen] < 0).sum()),
                'asked_ids': [scores[i]['id'] for i in chosen],
            }
        row['random_expected_f1'] = float(direct['f1'].mean() + k * gains['f1'].mean() / n)
        table.append(row)
    rng = np.random.default_rng(settings['seed'])
    draws = np.concatenate([rng.choice(indices, (settings['n_resamples'], len(indices)), replace=True)
                            for indices in strata], axis=1)
    sampled_gains = {}
    for method, rank in ranks.items():
        priorities = np.argsort(rank)
        choices = np.argsort(priorities[draws], axis=1, kind='stable')[:, :primary_budget]
        picked = np.take_along_axis(draws, choices, axis=1)
        sampled_gains[method] = gains['f1'][picked].sum(axis=1) / n
    primary = next(row['methods'] for row in table if row['ask_count'] == primary_budget)
    point = primary['semantic']['final_f1'] - primary['token']['final_f1']
    return {'questions': n, 'baseline_f1': float(direct['f1'].mean()), 'budget_table': table,
            'primary_budget': primary_budget,
            'semantic_minus_token_f1': interval_summary(point, sampled_gains['semantic'] - sampled_gains['token'],
                                                       settings['confidence_level'])}
