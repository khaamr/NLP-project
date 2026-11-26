"""
    Research-prototype paired uncertainty estimates for frozen predictions.
"""

import numpy as np

from abstention_core import candidate_correct, checked_vectors, decision_metrics


def group_resamples(groups, n_resamples, seed):
    """
        Draw whole groups with replacement and retain repeated group members.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError('resample count must be a positive integer')
    if not groups or any(not isinstance(group, str) or not group for group in groups):
        raise ValueError('provide nonempty string group ids')
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError('at least two observed groups are required')
    members = [np.flatnonzero(np.asarray(groups) == group) for group in unique]
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        draws = rng.integers(len(unique), size=len(unique))
        yield np.concatenate([members[index] for index in draws])


def interval_summary(point, replicates, confidence_level):
    """
        Count undefined replicates before taking finite percentile endpoints.
    """
    finite = [value for value in replicates if value is not None]
    if any(not np.isfinite(value) for value in finite):
        raise ValueError('undefined metrics must use none, never nan or infinity')
    tail = (1 - confidence_level) / 2
    bounds = np.quantile(finite, [tail, 1 - tail], method='linear').tolist() if finite else [None, None]
    return {'point': point, 'lower': bounds[0], 'upper': bounds[1],
            'defined_resamples': len(finite), 'undefined_resamples': len(replicates) - len(finite),
            'interval_scope': 'undefined' if not finite else (
                'conditional_on_defined_replicates' if len(finite) < len(replicates) else 'all_replicates')}


def paired_group_bootstrap(groups, methods, comparisons, n_resamples=5000, confidence_level=0.95, seed=42):
    """
        Reuse each context draw across methods without refitting any policy.
    """
    if not 0 < confidence_level < 1 or not methods:
        raise ValueError('provide methods and a confidence level strictly between zero and one')
    reference = next(iter(methods.values()))
    ids = reference['ids']
    if (not ids or any(not isinstance(qid, str) or not qid for qid in ids)
            or len(set(ids)) != len(ids) or len(groups) != len(ids)):
        raise ValueError('unique question ids must align with the group vector')
    order = np.argsort(ids)
    groups = [groups[index] for index in order]
    prepared = {}
    for name, method in methods.items():
        if method['ids'] != ids or method['should_abstain'] != reference['should_abstain']:
            raise ValueError('all methods must use the same ordered ids and targets')
        decision_metrics(method['correct'], method['accepted'], method['should_abstain'], method['valid'])
        prepared[name] = {key: np.asarray(method[key])[order]
                          for key in ('correct', 'accepted', 'should_abstain', 'valid')}
    if any(left not in methods or right not in methods for left, right in comparisons):
        raise ValueError('comparison names must refer to supplied methods')
    points = {name: decision_metrics(**vectors) for name, vectors in prepared.items()}
    samples = {name: {metric: [] for metric in point} for name, point in points.items()}
    for indices in group_resamples(groups, n_resamples, seed):
        for name, vectors in prepared.items():
            metrics = decision_metrics(**{key: values[indices] for key, values in vectors.items()})
            for metric, value in metrics.items():
                samples[name][metric].append(value)
    intervals = {name: {metric: interval_summary(point[metric], values, confidence_level)
                        for metric, values in samples[name].items()} for name, point in points.items()}
    differences = []
    for left, right in comparisons:
        metrics = {}
        for metric in points[left]:
            a, b = points[left][metric], points[right][metric]
            deltas = [None if x is None or y is None else x - y
                      for x, y in zip(samples[left][metric], samples[right][metric], strict=True)]
            metrics[metric] = interval_summary(None if a is None or b is None else a - b,
                                              deltas, confidence_level)
        differences.append({'left': left, 'right': right, 'direction': 'left minus right', 'metrics': metrics})
    return {'questions': len(ids), 'groups': len(set(groups)), 'n_resamples': n_resamples,
            'confidence_level': confidence_level, 'seed': seed, 'method': 'paired whole-group percentile bootstrap',
            'methods': intervals, 'differences': differences}


def historical_methods(record, rows):
    """
        Reconstruct fixed decisions and reject mismatched saved predictions.
    """
    ids = [row['id'] for row in rows]
    targets = [row['should_abstain'] for row in rows]
    if record['evaluation_ids'] != ids or record['evaluation_should_abstain'] != targets:
        raise ValueError('source questions and saved evaluation ids or targets differ')
    methods = {}
    for name, predictions in [('forced_prompt', record['predictions']['evaluation']),
                              ('abstention_prompt', record['prompt_predictions'])]:
        if [prediction['id'] for prediction in predictions] != ids:
            raise ValueError('prediction ids must match their source rows')
        methods[name] = {'ids': ids, 'should_abstain': targets,
            'correct': [candidate_correct(row, pred['answer'], pred['valid'])
                        for row, pred in zip(rows, predictions, strict=True)],
            'accepted': [pred['valid'] and not pred['abstained'] for pred in predictions],
            'valid': [pred['valid'] for pred in predictions]}
    forced = methods['forced_prompt']
    if forced['correct'] != record['evaluation_correct']:
        raise ValueError('saved correctness labels differ from source scoring')
    for name, scores in record['evaluation_confidence'].items():
        _, probabilities = checked_vectors(forced['correct'], scores)
        threshold = record['calibration'][name]['threshold']
        if threshold is not None and (not np.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError('invalid frozen threshold')
        accepted = (probabilities >= (float('inf') if threshold is None else threshold)) & forced['accepted']
        methods[name] = {**forced, 'accepted': accepted.tolist()}
    for name, method in methods.items():
        metrics = decision_metrics(**{key: value for key, value in method.items() if key != 'ids'})
        if metrics != record['policies'][name]:
            raise ValueError('reconstructed decisions differ from saved policy metrics')
    return methods
