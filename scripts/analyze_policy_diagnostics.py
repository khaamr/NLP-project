"""Replay the fixed policies and analyze scores, paired uncertainty and feature transfer."""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import brier_score, fit_temperature, load_bbh_disambiguation, risk_coverage, temperature_scale
from abstention_fixed import SOURCES, decision_vectors, digest, read_json, write_json
from abstention_policy_audit import policy_frontier, risk_budget_sweep
from abstention_uncertainty import group_resamples, interval_summary, paired_group_bootstrap
from scripts.analyze_fixed_policies import BUDGETS, METHODS, MINIMUM_ANSWERED, ROLES, evaluate_policy, fit_and_evaluate
from scripts.compare_bbh_model_sizes import sentence_group
from scripts.run_fixed_evaluation import utc_now
from scripts.summarize_fixed_evaluation import MODELS


PROTOCOL = 'planning/fixed_policy_diagnostics_v1.md'
OUTPUT_FEATURES = ('confidence_logit', 'log_non_eos_token_count_plus_one', 'minimum_token_logprob')
RESAMPLES = {'n_resamples': 5000, 'seed': 42, 'confidence_level': .95}
RANK_CONTRASTS = (('adaptive', 'confidence'), ('output_only', 'adaptive'))


def output_features(records):
    confidence = np.clip([row['confidence'] for row in records], 1e-7, 1 - 1e-7)
    token_scores = [row['token_logprobs'] for row in records]
    return np.column_stack((np.log(confidence) - np.log1p(-confidence),
                            np.log1p([len(scores) for scores in token_scores]),
                            [min(scores, default=np.log(1e-7)) for scores in token_scores]))


def fit_output_policy(records):
    features = {role: output_features(records[role]) for role in ROLES}
    labels = {role: [row['correct'] for row in records[role]] for role in ROLES}
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver='liblinear',
                                                                    max_iter=1000, random_state=42))
    estimator.fit(features['tune'], labels['tune'])
    calibrate = estimator.predict_proba(features['calibrate'])[:, 1]
    temperature = fit_temperature(labels['calibrate'], calibrate)
    scores = temperature_scale(estimator.predict_proba(features['policy'])[:, 1], temperature)
    eligible = [row['accepted'] for row in records['policy']]
    frontier = policy_frontier(labels['policy'], scores, eligible)
    scaler, classifier = estimator.steps[0][1], estimator.steps[1][1]
    fitted = {'temperature': temperature, 'feature_names': list(OUTPUT_FEATURES),
              'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
              'coefficients': classifier.coef_[0].tolist(), 'intercept': float(classifier.intercept_[0]),
              'development_policy': {'ids': [row['id'] for row in records['policy']],
                                     'budget_sweep': risk_budget_sweep(frontier, BUDGETS, MINIMUM_ANSWERED)}}
    return estimator, fitted


def eligible_aurc(correct, scores, eligible):
    if not eligible.any():
        return None
    return risk_coverage(correct[eligible], scores[eligible])['aurc']


def contrast(left, right):
    return None if left is None or right is None else left - right


def score_diagnostics(records, methods, constant, groups):
    vectors = decision_vectors(records)
    correct = np.asarray(vectors['correct'])
    eligible = np.asarray(vectors['accepted'], dtype=bool)
    targets = vectors['should_abstain']
    raw = {name: np.asarray(row['raw_scores']) for name, row in methods.items()}
    calibrated = {name: np.asarray(row['calibrated_scores']) for name, row in methods.items()}
    delta_brier = {name: (raw[name] - correct)**2 - (scores - correct)**2
                   for name, scores in calibrated.items()}
    aurcs = {name: eligible_aurc(correct, scores, eligible) for name, scores in calibrated.items()}
    brier_draws = {name: [] for name in methods}
    aurc_draws = {f'{left}-{right}': [] for left, right in RANK_CONTRASTS}
    for indices in group_resamples(groups, RESAMPLES['n_resamples'], RESAMPLES['seed']):
        areas = {name: eligible_aurc(correct[indices], scores[indices], eligible[indices])
                 for name, scores in calibrated.items()}
        for left, right in RANK_CONTRASTS:
            aurc_draws[f'{left}-{right}'].append(contrast(areas[left], areas[right]))
        for name, errors in delta_brier.items():
            brier_draws[name].append(float(errors[indices].mean()))
    level = RESAMPLES['confidence_level']
    return {
        'correctness_auroc': {name: row['auroc_correctness_raw'] for name, row in methods.items()},
        'should_abstain_auroc_from_negative_confidence': float(roc_auc_score(targets, -raw['confidence']))
        if len(set(targets)) == 2 else None,
        'mean_correctness_probability_on_calibrate': constant,
        'constant_brier': brier_score(correct, np.full(len(correct), constant)),
        'eligible_count': int(eligible.sum()),
        'uniform_random_selection_risk': float(1 - correct[eligible].mean()) if eligible.any() else None,
        'eligible_aurc': aurcs,
        'eligible_aurc_after_minus_before_calibration': {
            name: contrast(aurcs[name], eligible_aurc(correct, scores, eligible)) for name, scores in raw.items()},
        'calibration': {name: {key: row[key] for key in ('raw_calibration', 'calibrated')}
                        for name, row in methods.items()},
        'paired_brier_raw_minus_calibrated': {
            name: interval_summary(float(delta_brier[name].mean()), values, level)
            for name, values in brier_draws.items()},
        'paired_eligible_aurc_differences': {
            f'{left}-{right}': interval_summary(contrast(aurcs[left], aurcs[right]),
                                               aurc_draws[f'{left}-{right}'], level)
            for left, right in RANK_CONTRASTS},
    }


def fixed_budget_vectors(records, analysis):
    vectors = decision_vectors(records)
    eligible = np.asarray(vectors['accepted'], dtype=bool)
    probabilities = np.asarray(analysis['calibrated_scores'])
    budget = next(row for row in analysis['budget_results'] if row['risk_budget'] == .5)
    threshold = budget['threshold']
    accepted = eligible & (probabilities >= (threshold if threshold is not None else np.inf))
    if int(accepted.sum()) != budget['accepted_count']:
        raise ValueError('50% policy decisions differ from the saved record')
    return {'ids': [row['id'] for row in records], **vectors, 'accepted': accepted.tolist()}


def analyze(run_dir, data_dir):
    policy_path = run_dir / 'policy-summary.json'
    recorded = read_json(policy_path)
    replay = fit_and_evaluate(run_dir, data_dir)
    replay['risk_budgets'] = list(replay['risk_budgets'])
    if any(replay[key] != recorded[key] for key in replay if key != 'fit_completed_at_utc'):
        raise ValueError('fixed confidence/adaptive analysis does not match its saved report')

    development, holdout, output_models = {}, {}, {}
    for family in MODELS:
        development[family] = {role: section['forced'] for role, section in
                               read_json(run_dir / f'{family}-development.json')['records'].items()}
        holdout[family] = {name: section['forced'] for name, section in
                           read_json(run_dir / f'{family}-holdout.json')['records'].items()}
        output_models[family] = fit_output_policy(development[family])
    bbh_groups = {row['id']: sentence_group(row) for row in load_bbh_disambiguation(data_dir / SOURCES['ambiguity'])}
    comparisons = [(f'{family}/adaptive', f'{family}/confidence') for family in MODELS]
    comparisons.extend((f'lora/{method}', f'base/{method}') for method in METHODS)
    datasets = {}
    for dataset, base_rows in holdout['base'].items():
        groups = [bbh_groups[row['id']] if dataset == 'ambiguity' else row['group'] for row in base_rows]
        diagnostics, budget_vectors = {}, {}
        for family in MODELS:
            records = holdout[family][dataset]
            if [(row['id'], row['group']) for row in records] != [(row['id'], row['group']) for row in base_rows]:
                raise ValueError(f'unpaired records for {family} {dataset}')
            constant = float(np.mean([row['correct'] for row in development[family]['calibrate']]))
            registered_methods = recorded['evaluation'][family][dataset]['methods']
            estimator, settings = output_models[family]
            output = evaluate_policy(records, estimator.predict_proba(output_features(records))[:, 1], settings)
            diagnostics[family] = score_diagnostics(records, {**registered_methods, 'output_only': output},
                                                    constant, groups)
            diagnostics[family]['exploratory_output_only'] = output
            for name, result in registered_methods.items():
                budget_vectors[f'{family}/{name}'] = fixed_budget_vectors(records, result)
        datasets[dataset] = {'groups': len(set(groups)), 'checkpoints': diagnostics,
                             'paired_registered_50pct': paired_group_bootstrap(
                                 groups, budget_vectors, comparisons, **RESAMPLES)}
    return {
        'created_at_utc': utc_now(), 'scope': 'exploratory diagnostics on the previously evaluated fixed holdouts',
        'protocol': PROTOCOL,
        'code_sha256': {name: digest(ROOT / name) for name in (
            PROTOCOL, 'scripts/analyze_policy_diagnostics.py', 'abstention_uncertainty.py',
            'scripts/compare_bbh_model_sizes.py')},
        'policy_summary_sha256': digest(policy_path), 'source_sha256': recorded['source_sha256'],
        'bootstrap': RESAMPLES, 'output_only_fit': {family: model[1] for family, model in output_models.items()},
        'datasets': datasets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/prompting-lora-v1')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('diagnostics already exist; use a new output path')
    result = analyze(args.run_dir, args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print('saved:', args.output, flush=True)


if __name__ == '__main__':
    main()
