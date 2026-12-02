"""
    Check adaptive reconstruction, development separation and evidence replay.
"""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from abstention_core import candidate_correct, fit_adaptive_correctness, confidence_features, temperature_scale
from abstention_policy_audit import policy_frontier, risk_budget_sweep
from scripts.audit_adaptive_policy import ROOT, align_development, build_report, main, reconstruct_adaptive


def fixture():
    rows, predictions = {}, {}
    for role in ('tune', 'calibrate', 'policy'):
        rows[role], predictions[role] = [], []
        for i in range(8):
            identifier = f'{role}-{i}'
            rows[role].append({'id': identifier, 'group': identifier, 'context': 'alpha beta',
                               'dataset': 'squad2', 'answers': ['alpha'], 'should_abstain': False})
            predictions[role].append({'id': identifier, 'answer': 'alpha' if i % 2 else 'gamma',
                                      'confidence': 0.1 + i / 10, 'valid': True, 'abstained': False})
    return rows, predictions


class AdaptivePolicyAuditTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((ROOT / 'results/adaptive_policy_diagnostics_v1.json').read_text())

    def test_recorded_estimator_replays_scores_independently(self):
        for model in self.report['models'].values():
            adaptive = model['adaptive']
            parameters = adaptive['estimator']
            self.assertEqual(parameters['classes'], [0, 1])
            features = np.asarray(adaptive['policy_features'])
            standardized = (features - parameters['scaler_mean']) / parameters['scaler_scale']
            logits = standardized @ parameters['coefficients'] + parameters['intercept']
            raw_scores = 1 / (1 + np.exp(-logits))
            np.testing.assert_allclose(raw_scores, adaptive['uncalibrated_scores'], rtol=1e-12)
            np.testing.assert_allclose(temperature_scale(raw_scores, adaptive['temperature']),
                                       adaptive['scores'], rtol=1e-12)

    def test_recorded_frontiers_and_budget_sweeps_replay(self):
        for model in self.report['models'].values():
            for name, method in model.items():
                scores = method['scores'] if name == 'adaptive' else method['confidence']
                points = policy_frontier(method['correct'], scores, method['eligible'])
                self.assertEqual(points, method['frontier'])
                self.assertEqual(risk_budget_sweep(points, self.report['risk_budgets']), method['sweep'])

    def test_raw_comparator_is_unchanged_and_paired(self):
        historical = json.loads((ROOT / 'results/policy_diagnostics_v1.json').read_text())
        self.assertEqual(self.report['role_ids']['policy'], historical['policy_ids'])
        for family, model in self.report['models'].items():
            self.assertEqual(model['raw'], historical['models'][family])
            for name in ('correct', 'eligible'):
                self.assertEqual(model['adaptive'][name], model['raw'][name])
            strict = next(s for s in model['adaptive']['sweep'] if s['risk_budget'] == 0.1)
            self.assertFalse(strict['feasible'])
            self.assertIsNone(model['adaptive']['historical_threshold'])

    def test_artifact_provenance_matches_sources(self):
        for path, expected in self.report['code_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected)
        for path, key in [('results/small_comparison.json', 'run_sha256'),
                          ('results/policy_diagnostics_v1.json', 'raw_diagnostic_sha256')]:
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), self.report[key])

    def test_manifest_alignment_rejects_reordering_duplicates_and_wrong_role(self):
        rows, predictions = fixture()
        record = {'manifests': {role: {'selected_ids': [r['id'] for r in data]}
                                 for role, data in rows.items()},
                  'base_squad': {'predictions': predictions}}
        self.assertEqual(align_development(record, rows, 'base'), (rows, predictions))
        for mutation in ('reorder', 'duplicate', 'wrong_role'):
            bad = copy.deepcopy(record)
            if mutation == 'reorder':
                bad['base_squad']['predictions']['tune'].reverse()
            elif mutation == 'duplicate':
                bad['manifests']['tune']['selected_ids'][0] = bad['manifests']['tune']['selected_ids'][1]
            else:
                bad['manifests']['tune']['selected_ids'][0] = 'policy-0'
            with self.assertRaises(ValueError):
                align_development(bad, rows, 'base')

    def test_evaluation_roles_and_predictions_are_rejected(self):
        rows, predictions = fixture()
        rows['evaluation'], predictions['evaluation'] = rows['policy'], predictions['policy']
        with self.assertRaisesRegex(ValueError, 'only tune'):
            reconstruct_adaptive(rows, predictions, {})

    def test_context_leakage_and_prediction_misalignment_are_rejected(self):
        for mutation in ('context', 'prediction'):
            rows, predictions = fixture()
            if mutation == 'context':
                rows['policy'][0]['group'] = rows['tune'][0]['group']
            else:
                predictions['calibrate'].reverse()
            with self.assertRaisesRegex(ValueError, 'leakage|align'):
                reconstruct_adaptive(rows, predictions, {})

    def test_single_class_tuning_data_is_rejected(self):
        rows, predictions = fixture()
        for p in predictions['tune']:
            p['answer'] = 'gamma'
        with self.assertRaisesRegex(ValueError, 'correct and incorrect'):
            reconstruct_adaptive(rows, predictions, {})

    def test_historical_calibration_mismatch_is_rejected(self):
        rows, predictions = fixture()
        with self.assertRaisesRegex(ValueError, 'historical rule'):
            reconstruct_adaptive(rows, predictions, {'temperature': 123, 'threshold': None})

    def test_changing_policy_labels_cannot_change_estimator(self):
        rows, predictions = fixture()
        from abstention_core import choose_threshold, fit_temperature
        def historical_for(source_rows):
            estimator = fit_adaptive_correctness(source_rows['tune'], predictions['tune'])
            scores = {role: estimator.predict_proba(confidence_features(source_rows[role], predictions[role]))[:, 1]
                      for role in ('calibrate', 'policy')}
            correct = {role: [candidate_correct(r, p['answer'], p['valid'])
                              for r, p in zip(source_rows[role], predictions[role])]
                       for role in ('calibrate', 'policy')}
            temperature = fit_temperature(correct['calibrate'], scores['calibrate'])
            threshold = choose_threshold(correct['policy'], temperature_scale(scores['policy'], temperature), 0.1, 5)
            return {'temperature': temperature, 'threshold': threshold if np.isfinite(threshold) else None}
        before = reconstruct_adaptive(rows, predictions, historical_for(rows))
        changed = copy.deepcopy(rows)
        for row in changed['policy']:
            row['answers'] = ['gamma']
        after = reconstruct_adaptive(changed, predictions, historical_for(changed))
        self.assertEqual(before['estimator'], after['estimator'])
        self.assertEqual(before['scores'], after['scores'])
        self.assertNotEqual(before['correct'], after['correct'])

    def test_existing_output_is_rejected_before_data_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evidence.json'
            path.write_text('original evidence')
            with patch('sys.argv', ['audit_adaptive_policy', '--data-dir', directory, '--output', str(path)]), \
                    patch('scripts.audit_adaptive_policy.build_report') as build, \
                    patch('sys.stderr'):
                with self.assertRaises(SystemExit):
                    main()
                build.assert_not_called()
            self.assertEqual(path.read_text(), 'original evidence')

    def test_modified_training_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'train-v2.0.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'source bytes differ'):
                build_report(Path(directory))


if __name__ == '__main__':
    unittest.main()
