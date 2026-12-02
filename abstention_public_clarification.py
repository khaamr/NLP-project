"""Dataset selection and scoring for clarification on public queries."""

import hashlib
import json
import math
from collections import Counter
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

from abstention_clarification import parse_action
from abstention_core import exact_match, normalize_answer, token_f1
from ambigqa_pilot import load_ambignq, question_key


CLAMBER_GROUPS = ('co-reference', 'polysemy')
CLAMBER_COUNT_PER_STRATUM = 8
AMBIGQA_COUNT_PER_CLASS = 24
BUDGETS = (0, 6, 12, 24, 48)
PRIMARY_BUDGET = 12
SAMPLE_COUNT = 6
SEED = 42


def stable_order(value, salt):
    return hashlib.sha256(f'{salt}:{value}'.encode()).hexdigest(), value


def clamber_sample(path):
    pools = {(subclass, label): [] for subclass in CLAMBER_GROUPS for label in (0, 1)}
    for index, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        row = json.loads(row) if isinstance(row, str) else row
        stratum = (row['subclass'], row['require_clarification'])
        if row['category'] == 'LA' and stratum in pools:
            reference = row['clarifying_question'].strip()
            if stratum[1] and not reference:
                continue
            pools[stratum].append({'id': f'clamber-{index}', 'subclass': stratum[0], 'ambiguous': bool(stratum[1]),
                                   'question': row['question'].strip(), 'context': row['context'].strip(),
                                   'reference_question': reference})
    selected, seen = [], set()
    for pool in pools.values():
        available = []
        for row in sorted(pool, key=lambda item: stable_order(item['id'], 'clamber-v1')):
            key = (question_key(row['context']), question_key(row['question']))
            if key in seen:
                continue
            seen.add(key)
            available.append(row)
            if len(available) == CLAMBER_COUNT_PER_STRATUM:
                break
        if len(available) != CLAMBER_COUNT_PER_STRATUM:
            raise ValueError('insufficient distinct CLAMBER questions in a stratum')
        selected.extend(available)
    return selected


def aliases_without_empty(answers):
    return {normalize_answer(alias) for alias in answers if normalize_answer(alias)}


def consensus_intents(annotations, original):
    if all(annotation['type'] == 'singleAnswer' for annotation in annotations):
        groups = [aliases_without_empty(annotation['answer']) for annotation in annotations]
        if set.intersection(*groups):
            return [{'rewrite': None, 'aliases': sorted(set.union(*groups))}]
        return None
    if any(annotation['type'] != 'multipleQAs' or len(annotation['qaPairs']) != 2 for annotation in annotations):
        return None
    first = annotations[0]['qaPairs']
    seed_aliases = [aliases_without_empty(pair['answer']) for pair in first]
    if not all(seed_aliases) or seed_aliases[0] & seed_aliases[1]:
        return None
    aliases = [group.copy() for group in seed_aliases]
    for annotation in annotations[1:]:
        choices = [aliases_without_empty(pair['answer']) for pair in annotation['qaPairs']]
        matches = [[i for i, choice in enumerate(choices) if choice & known] for known in seed_aliases]
        if any(len(match) != 1 for match in matches) or matches[0] == matches[1]:
            return None
        for group, match in zip(aliases, matches, strict=True):
            group.update(choices[match[0]])
    rewrites = [pair['question'].split('|')[0].strip() for pair in first]
    rewrite_keys = {question_key(text) for text in rewrites}
    if len(rewrite_keys) != 2 or '' in rewrite_keys or question_key(original) in rewrite_keys or aliases[0] & aliases[1]:
        return None
    all_aliases = aliases[0] | aliases[1]
    for rewrite in rewrites:
        normalized = f' {normalize_answer(rewrite)} '
        if any(f' {answer} ' in normalized for answer in all_aliases):
            return None
    return [{'rewrite': rewrite, 'aliases': sorted(group)} for rewrite, group in zip(rewrites, aliases, strict=True)]


def ambigqa_sample(train_path, dev_path, prior_ids):
    train = load_ambignq(train_path)
    dev = load_ambignq(dev_path)
    excluded_ids = set(prior_ids) | {row['id'] for row in train}
    excluded_questions = {question_key(row['question']) for row in train}
    excluded_questions.update(question_key(row['question']) for row in dev if row['id'] in excluded_ids)
    seen = set(excluded_questions)
    selected = {'ambiguous': [], 'clear': []}
    for row in sorted(dev, key=lambda item: stable_order(item['id'], 'public-ambigqa-v1')):
        qid = row['id']
        key = question_key(row['question'])
        if qid in excluded_ids or key in seen:
            continue
        intents = consensus_intents(row['annotations'], row['question'])
        if not intents:
            continue
        label = 'ambiguous' if len(intents) == 2 else 'clear'
        if len(selected[label]) < AMBIGQA_COUNT_PER_CLASS:
            selected[label].append({'id': qid, 'question': row['question'], 'ambiguous': label == 'ambiguous',
                                    'intents': intents})
            seen.add(key)
    if any(len(rows) != AMBIGQA_COUNT_PER_CLASS for rows in selected.values()):
        raise ValueError('insufficient AmbigQA consensus cases')
    return sorted([row for subset in selected.values() for row in subset],
                  key=lambda row: stable_order(row['id'], 'public-ambigqa-tie-v1'))


def answer_text(raw, hit_limit=False):
    text = raw.strip()
    if hit_limit or not text or len(text.splitlines()) != 1 or '?' in text or text.casefold() == 'abstain':
        return None
    return text if normalize_answer(text) else None


def clusters_for_answers(answers, equivalence):
    """Complete linkage prevents a single ambiguous answer from joining incompatible clusters."""
    clusters = []
    for index, answer in enumerate(answers):
        if answer is None:
            continue
        for cluster in clusters:
            if all(equivalence[previous, index] for previous in cluster):
                cluster.append(index)
                break
        else:
            clusters.append([index])
    return clusters


def answer_entropies(answers, judgments):
    if len(answers) != SAMPLE_COUNT:
        raise ValueError('unexpected number of sampled answers')
    lexical, semantic = {}, {}
    comparisons = {(first, second) for first, second in combinations(range(len(answers)), 2)
                   if answers[first] is not None and answers[second] is not None
                   and normalize_answer(answers[first]) != normalize_answer(answers[second])}
    if set(judgments) != comparisons or any(len(scores) != 2 or not all(map(math.isfinite, scores))
                                           for scores in judgments.values()):
        raise ValueError('unexpected semantic judgment pairs')
    for first, second in combinations(range(len(answers)), 2):
        if answers[first] is None or answers[second] is None:
            continue
        identical = normalize_answer(answers[first]) == normalize_answer(answers[second])
        lexical[first, second] = identical
        semantic[first, second] = identical or all(score > 0 for score in judgments[first, second])

    def entropy(groups):
        valid = sum(map(len, groups))
        if valid < 2:
            return 0.0
        return -sum((len(group) / valid) * math.log(len(group) / valid) for group in groups)

    lexical_clusters = clusters_for_answers(answers, lexical)
    semantic_clusters = clusters_for_answers(answers, semantic)
    return {'lexical': entropy(lexical_clusters), 'semantic': entropy(semantic_clusters),
            'lexical_clusters': lexical_clusters, 'semantic_clusters': semantic_clusters,
            'valid_samples': sum(map(len, lexical_clusters))}


def clamber_metrics(rows, predictions):
    outcomes = []
    for row, prediction in zip(rows, predictions, strict=True):
        if row['id'] != prediction['id']:
            raise ValueError('CLAMBER predictions are not aligned')
        route = parse_action(prediction['route']['raw'], prediction['route']['hit_token_limit'],
                             allowed=('ask', 'answer', 'abstain'))
        probe = prediction.get('probe')
        if (probe is not None) != row['ambiguous']:
            raise ValueError('the CLAMBER prompt probe requires the fixed positive stratum')
        outcomes.append({'id': row['id'], 'subclass': row['subclass'], 'ambiguous': row['ambiguous'],
                         'route': route, 'probe': parse_action(probe['raw'], probe['hit_token_limit'], allowed=('ask',))
                         if probe is not None else None})
    return {'rows': outcomes, 'actions_by_label': {
        name: dict(Counter(outcome['route']['action'] for outcome in outcomes if outcome['ambiguous'] == label))
        for name, label in [('ambiguous', True), ('clear', False)]},
        'probe_actions': dict(Counter(outcome['probe']['action'] for outcome in outcomes if outcome['probe'] is not None))}


def score_ambigqa(rows, predictions):
    scores = []
    for row, record in zip(rows, predictions, strict=True):
        if row['id'] != record['id'] or len(record['selected']) != len(row['intents']):
            raise ValueError('AmbigQA predictions are not aligned')
        direct = answer_text(record['direct']['raw'], record['direct']['hit_token_limit'])
        neutral = answer_text(record['neutral']['raw'], record['neutral']['hit_token_limit'])
        selected = [answer_text(sample['raw'], sample['hit_token_limit']) for sample in record['selected']]
        if not row['ambiguous'] and selected != [neutral]:
            raise ValueError('clarifying a clear input must use the neutral reply')
        references = [intent['aliases'] for intent in row['intents']]
        samples = [answer_text(sample['raw'], sample['hit_token_limit']) for sample in record['sampled_answers']]
        judgments = {(first, second): margins for first, second, margins in record['judgments']}
        entropies = answer_entropies(samples, judgments)

        def metrics(answers):
            paired = list(zip(answers, references, strict=True))
            return {'exact': float(np.mean([exact_match(a, refs) if a is not None else 0.0 for a, refs in paired])),
                    'f1': float(np.mean([token_f1(a, refs) if a is not None else 0.0 for a, refs in paired]))}

        scores.append({'id': row['id'], 'ambiguous': row['ambiguous'], 'token': 1 - record['direct']['confidence'],
                       **entropies, 'direct': metrics([direct] * len(references)),
                       'neutral': metrics([neutral] * len(references)), 'clarified': metrics(selected)})
    return scores


def budget_results(scores):
    n_rows = len(scores)
    labels = np.asarray([row['ambiguous'] for row in scores])
    direct = np.asarray([row['direct']['exact'] for row in scores])
    clarify = np.asarray([row['clarified']['exact'] for row in scores])
    gain = clarify - direct
    methods = ('token', 'lexical', 'semantic')
    #the caller supplies one common hash order for deterministic ties
    ranks = {method: np.argsort(-np.asarray([row[method] for row in scores]), kind='stable') for method in methods}
    table = []
    for k in BUDGETS:
        metrics = {}
        for method, rank in ranks.items():
            chosen = rank[:k]
            metrics[method] = {'final_exact': float(direct.mean() + gain[chosen].sum() / n_rows),
                               'asked_ambiguous': int(labels[chosen].sum()), 'helped': int((gain[chosen] > 0).sum()),
                               'worsened': int((gain[chosen] < 0).sum()),
                               'asked_ids': [scores[i]['id'] for i in chosen]}
        metrics['random_expected'] = {'final_exact': float(direct.mean() + k * gain.mean() / n_rows),
                                      'asked_ambiguous': float(k * labels.mean()),
                                      'helped': float(k * (gain > 0).mean()),
                                      'worsened': float(k * (gain < 0).mean())}
        table.append({'ask_count': k, 'metrics': metrics})

    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(labels == label) for label in (False, True)]
    draws = np.concatenate([rng.choice(indices, (5000, len(indices)), replace=True) for indices in strata], axis=1)

    def selected_gain(method):
        priorities = np.argsort(ranks[method])
        choices = np.argsort(priorities[draws], axis=1, kind='stable')[:, :PRIMARY_BUDGET]
        picked = np.take_along_axis(draws, choices, axis=1)
        return gain[picked].sum(axis=1) / n_rows

    delta = np.quantile(selected_gain('semantic') - selected_gain('token'), [.025, .975]).tolist()
    primary = next(row['metrics'] for row in table if row['ask_count'] == PRIMARY_BUDGET)
    return {'questions': scores, 'budget_table': table,
            'ambiguity_auroc': {method: float(roc_auc_score(labels, [row[method] for row in scores])) for method in methods},
            'positive_oracle_gain_count': int((gain > 0).sum()),
            'primary_semantic_minus_token': {'point': primary['semantic']['final_exact'] - primary['token']['final_exact'],
                                             'interval': delta, 'ask_count': PRIMARY_BUDGET,
                                             'unit': 'query', 'repetitions': len(draws)},
            'by_class': {name: {mode: {metric: float(np.mean([row[mode][metric] for row in scores if row['ambiguous'] == label]))
                                      for metric in ('exact', 'f1')}
                                for mode in ('direct', 'neutral', 'clarified')}
                         for name, label in [('ambiguous', True), ('clear', False)]}}
