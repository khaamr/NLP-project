"""Fit the existing confidence and adaptive policies on frozen development exports."""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import (
    brier_score, confidence_features, decision_metrics, fit_adaptive_correctness, fit_temperature,
    load_squad, reliability_bins, temperature_scale,
)
from abstention_fixed import (
    check_sources, decision_vectors, digest, fixed_development, fixed_holdouts, holdout_pools,
    read_json, write_json,
)
from abstention_policy_audit import policy_frontier, risk_budget_sweep
from scripts.run_fixed_evaluation import PROMPTS, registered_run, utc_now
from scripts.summarize_fixed_evaluation import MODELS, checked_records


ROLES = ('tune', 'calibrate', 'policy')
BUDGETS = (.10, .20, .30, .50)
MINIMUM_ANSWERED = 5
METHODS = ('confidence', 'adaptive')
POLICY_FILES = ('planning/fixed_policy_v1.md', 'scripts/analyze_fixed_policies.py',
                'abstention_policy_audit.py')


def calibration_metrics(correct, scores):
    bins, ece = reliability_bins(correct, scores)
    return {'brier': brier_score(correct, scores), 'ece': ece, 'bins': bins}


def fit_family(rows, predictions):
    raw = {role: np.asarray([record['confidence'] for record in predictions[role]]) for role in ROLES}
    vectors = {role: decision_vectors(predictions[role]) for role in ROLES}
    estimator = fit_adaptive_correctness(rows['tune'], predictions['tune'])
    adaptive = {role: estimator.predict_proba(confidence_features(rows[role], predictions[role]))[:, 1]
                for role in ('calibrate', 'policy')}
    fitted = {}
    for name, scores in [('confidence', raw), ('adaptive', adaptive)]:
        temperature = fit_temperature(vectors['calibrate']['correct'], scores['calibrate'])
        policy_scores = temperature_scale(scores['policy'], temperature)
        policy = vectors['policy']
        frontier = policy_frontier(policy['correct'], policy_scores, policy['accepted'])
        fitted[name] = {
            'temperature': temperature,
            'development_policy': {'ids': [record['id'] for record in predictions['policy']],
                                   'scores': policy_scores.tolist(), 'frontier': frontier,
                                   'budget_sweep': risk_budget_sweep(frontier, BUDGETS, MINIMUM_ANSWERED)},
        }
    scaler, classifier = estimator.steps[0][1], estimator.steps[1][1]
    fitted['adaptive']['estimator'] = {
        'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
        'coefficients': classifier.coef_[0].tolist(), 'intercept': float(classifier.intercept_[0]),
        'classes': classifier.classes_.tolist(),
    }
    return fitted, estimator


def evaluate_policy(records, raw_scores, fitted):
    vectors = decision_vectors(records)
    correct, eligible = vectors['correct'], np.asarray(vectors['accepted'], dtype=bool)
    calibrated = temperature_scale(raw_scores, fitted['temperature'])
    decisions = []
    for budget in fitted['development_policy']['budget_sweep']:
        point = budget['selected']
        threshold = point['threshold'] if point is not None else None
        accepted = eligible & (calibrated >= (threshold if threshold is not None else np.inf))
        decisions.append({'risk_budget': budget['risk_budget'], 'threshold': threshold,
                          'development_feasible': budget['feasible'], 'accepted_count': int(accepted.sum()),
                          'metrics': decision_metrics(**{**vectors, 'accepted': accepted})})
    return {'raw_scores': raw_scores.tolist(), 'calibrated_scores': calibrated.tolist(),
            'auroc_correctness_raw': float(roc_auc_score(correct, raw_scores)) if len(set(correct)) == 2 else None,
            'raw_calibration': calibration_metrics(correct, raw_scores),
            'calibrated': calibration_metrics(correct, calibrated),
            'frontier': policy_frontier(correct, calibrated, eligible), 'budget_results': decisions}


def fit_and_evaluate(run_dir, data_dir):
    registration, fingerprint = registered_run(run_dir)
    policy_hashes = {name: digest(ROOT / name) for name in POLICY_FILES}
    manifest, preflight = check_sources(data_dir)
    train = load_squad(data_dir / 'train-v2.0.json')
    development_rows = fixed_development(train, preflight)
    holdout_rows = fixed_holdouts(holdout_pools(data_dir, references=True), manifest, train)
    training = read_json(run_dir / 'training.json')
    if training['registration_sha256'] != fingerprint:
        raise ValueError('training record is outside the registered comparison')
    development_ids = {role: registration['development_ids'][role] for role in ROLES}
    source_hashes = {'registration.json': fingerprint, 'training.json': digest(run_dir / 'training.json')}
    fitted, estimators = {}, {}
    for family in MODELS:
        path = run_dir / f'{family}-development.json'
        adapter = training['adapter_sha256'] if family == 'lora' else None
        exported = checked_records(read_json(path), family, 'development', development_ids,
                                   ('forced',), fingerprint, adapter)
        source_hashes[path.name] = digest(path)
        predictions = {role: exported[role]['forced'] for role in ROLES}
        fitted[family], estimators[family] = fit_family(development_rows, predictions)
    fit_completed_at_utc = utc_now()

    evaluation = {}
    for family in MODELS:
        path = run_dir / f'{family}-holdout.json'
        adapter = training['adapter_sha256'] if family == 'lora' else None
        exported = checked_records(read_json(path), family, 'holdout', registration['holdout_ids'],
                                   PROMPTS, fingerprint, adapter)
        source_hashes[path.name] = digest(path)
        evaluation[family] = {}
        for dataset, by_prompt in exported.items():
            records = by_prompt['forced']
            features = confidence_features(holdout_rows[dataset], records)
            scores = {'confidence': np.asarray([record['confidence'] for record in records]),
                      'adaptive': estimators[family].predict_proba(features)[:, 1]}
            evaluation[family][dataset] = {
                'ids': [record['id'] for record in records],
                'eligible': [record['accepted'] for record in records],
                'correct': [record['correct'] for record in records],
                'methods': {name: evaluate_policy(records, scores[name], fitted[family][name]) for name in METHODS},
            }
    return {'policy_code_sha256': policy_hashes, 'source_sha256': source_hashes,
            'fit_completed_at_utc': fit_completed_at_utc, 'risk_budgets': BUDGETS,
            'minimum_answered': MINIMUM_ANSWERED, 'fitted': fitted, 'evaluation': evaluation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    output = args.run_dir / 'policy-summary.json'
    if output.exists():
        parser.error('policy summary already exists')
    write_json(output, fit_and_evaluate(args.run_dir, args.data_dir))
    print('saved:', output)


if __name__ == '__main__':
    main()
