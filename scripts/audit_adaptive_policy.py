"""
    Reconstruct adaptive development scores without accessing evaluation predictions.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sklearn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_core import (
    candidate_correct, choose_threshold, confidence_features, fit_adaptive_correctness,
    fit_temperature, load_squad, split_context_groups, temperature_scale,
)
from abstention_policy_audit import policy_frontier, risk_budget_sweep
from scripts.audit_policy import build_report as build_raw_report, digest


ROLES = ('tune', 'calibrate', 'policy')


def align_development(record, partitions, family):
    """
        Require unique, ordered prediction IDs within disjoint source roles.
    """
    rows, predictions = {}, {}
    for role in ROLES:
        ids = record['manifests'][role]['selected_ids']
        lookup = {row['id']: row for row in partitions[role]}
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= lookup.keys():
            raise ValueError(f'{role} IDs must be unique and belong to their source partition')
        rows[role] = [lookup[qid] for qid in ids]
        predictions[role] = record[f'{family}_squad']['predictions'][role]
        if [pred['id'] for pred in predictions[role]] != ids:
            raise ValueError(f'{role} prediction IDs differ from the saved manifest')
    return rows, predictions


def reconstruct_adaptive(rows, predictions, historical):
    """
        Fit on tuning data, calibrate on calibration data, diagnose policy data.
    """
    if set(rows) != set(ROLES) or set(predictions) != set(ROLES):
        raise ValueError('supply only tune, calibrate and policy roles')
    groups = set()
    for role in ROLES:
        if not rows[role] or [row['id'] for row in rows[role]] != [p['id'] for p in predictions[role]]:
            raise ValueError('development rows and predictions must align')
        current = {row['group'] for row in rows[role]}
        if groups & current:
            raise ValueError('context leakage across development roles')
        groups.update(current)
    estimator = fit_adaptive_correctness(rows['tune'], predictions['tune'])
    scores = {role: estimator.predict_proba(confidence_features(rows[role], predictions[role]))[:, 1]
              for role in ('calibrate', 'policy')}
    correct = {role: [candidate_correct(row, pred['answer'], pred['valid'])
                      for row, pred in zip(rows[role], predictions[role], strict=True)]
               for role in ('calibrate', 'policy')}
    temperature = fit_temperature(correct['calibrate'], scores['calibrate'])
    calibrated = temperature_scale(scores['policy'], temperature)
    threshold = choose_threshold(correct['policy'], calibrated, target_risk=0.1, minimum_answered=5)
    finite_threshold = float(threshold) if np.isfinite(threshold) else None
    if temperature != historical['temperature'] or finite_threshold != historical['threshold']:
        raise ValueError('reconstructed calibration differs from the historical rule')
    eligible = [pred['valid'] and not pred['abstained'] for pred in predictions['policy']]
    points = policy_frontier(correct['policy'], calibrated, eligible)
    scaler, classifier = estimator.steps[0][1], estimator.steps[1][1]
    return {
        'correct': correct['policy'], 'eligible': eligible,
        'uncalibrated_scores': scores['policy'].tolist(), 'scores': calibrated.tolist(),
        'temperature': temperature, 'historical_threshold': finite_threshold,
        'historical_rule_reproduced': True,
        'feature_names': ['confidence_logit', 'log_context_word_count', 'answer_in_context'],
        'policy_features': confidence_features(rows['policy'], predictions['policy']).tolist(),
        'estimator': {'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
                      'coefficients': classifier.coef_[0].tolist(),
                      'intercept': float(classifier.intercept_[0]), 'classes': classifier.classes_.tolist()},
        'frontier': points,
        'minimum_attainable_risk_with_five_answers': min(
            (p['risk'] for p in points if p['answered'] >= 5), default=None),
    }


def build_report(data_dir):
    raw = build_raw_report(data_dir)
    saved_raw = json.loads((ROOT / 'results/policy_diagnostics_v1.json').read_text())
    if raw != saved_raw:
        raise ValueError('raw diagnostic differs from its historical artifact')
    record = json.loads((ROOT / 'results/small_comparison.json').read_text())
    partitions = split_context_groups(load_squad(data_dir / 'train-v2.0.json'))
    report = {
        'purpose': 'retrospective adaptive development-policy diagnosis',
        'run_sha256': raw['run_sha256'], 'training_sha256': raw['training_sha256'],
        'raw_diagnostic_sha256': digest(ROOT / 'results/policy_diagnostics_v1.json'),
        'code_sha256': {name: digest(ROOT / name) for name in (
            'abstention_core.py', 'abstention_policy_audit.py', 'scripts/audit_policy.py',
            'scripts/audit_adaptive_policy.py')},
        'software': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scikit-learn': sklearn.__version__},
        'role_ids': {role: record['manifests'][role]['selected_ids'] for role in ROLES},
        'risk_budgets': raw['risk_budgets'], 'minimum_answered': raw['minimum_answered'],
        'limitations': [
            '32 historical questions per development role, one model size and training seed',
            'adaptive estimator reconstructed from saved tuning predictions; no new generation',
            'retrospective development findings, not fresh evaluation or a population-risk guarantee',
            'historical calibration settings checked; no evaluation predictions accessed',
            'risk-budget sweep is diagnostic; no new policy selected',
        ], 'models': {},
    }
    for family in ('base', 'lora'):
        rows, predictions = align_development(record, partitions, family)
        adaptive = reconstruct_adaptive(rows, predictions, record[f'{family}_squad']['calibration']['adaptive'])
        adaptive['sweep'] = risk_budget_sweep(adaptive['frontier'], report['risk_budgets'],
                                             report['minimum_answered'])
        raw_model = raw['models'][family]
        if adaptive['correct'] != raw_model['correct'] or adaptive['eligible'] != raw_model['eligible']:
            raise ValueError('adaptive and raw diagnostics must share correctness and eligibility')
        report['models'][family] = {'adaptive': adaptive, 'raw': raw_model}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('provide a new output path')
    report = build_report(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print('verified development-only adaptive reconstruction and historical calibration')


if __name__ == '__main__':
    main()
