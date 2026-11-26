"""
    Research-prototype checks for paired context resampling and undefined risk.
"""

import json
import hashlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_uncertainty import group_resamples, historical_methods, interval_summary, paired_group_bootstrap


def method(correct=(1, 1, 0), accepted=(1, 1, 1)):
    return {'ids': ['a1', 'a2', 'b1'], 'correct': list(correct),
            'accepted': list(accepted), 'should_abstain': [False] * 3, 'valid': [True] * 3}


class GroupBootstrapTests(unittest.TestCase):
    def test_whole_unequal_groups_and_multiplicity(self):
        sizes = set()
        for indices in group_resamples(['a', 'a', 'b'], 50, 42):
            counts = np.bincount(indices, minlength=3)
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[0] + counts[2], 2)
            sizes.add(len(indices))
        self.assertEqual(sizes, {2, 3, 4})

    def test_exact_enumeration_uses_pooled_questions(self):
        draws = [np.array(x) for x in ([0, 1, 0, 1], [0, 1, 2], [2, 0, 1], [2, 2])]
        with patch('abstention_uncertainty.group_resamples', return_value=iter(draws)):
            result = paired_group_bootstrap(['a', 'a', 'b'], {'m': method()}, [], n_resamples=4)
        accuracy = result['methods']['m']['system_accuracy']
        self.assertAlmostEqual(accuracy['point'], 2 / 3)
        self.assertAlmostEqual(accuracy['lower'], 0.05)
        self.assertAlmostEqual(accuracy['upper'], 0.975)

    def test_identical_methods_have_zero_paired_difference(self):
        result = paired_group_bootstrap(['a', 'a', 'b'], {'x': method(), 'y': method()}, [('x', 'y')], 100)
        difference = result['differences'][0]['metrics']['selective_risk']
        self.assertEqual((difference['point'], difference['lower'], difference['upper']), (0, 0, 0))

    def test_zero_coverage_risk_stays_undefined(self):
        result = paired_group_bootstrap(['a', 'a', 'b'], {'x': method(accepted=(0, 0, 0))}, [], 50)
        risk = result['methods']['x']['selective_risk']
        self.assertEqual(risk['undefined_resamples'], 50)
        self.assertIsNone(risk['point'])
        self.assertIsNone(risk['lower'])
        self.assertIsNone(risk['upper'])

    def test_missing_denominators_are_counted_in_differences(self):
        methods = {'sparse': method(accepted=(0, 0, 1)), 'full': method()}
        result = paired_group_bootstrap(['a', 'a', 'b'], methods, [('sparse', 'full')], 100)
        risk = result['differences'][0]['metrics']['selective_risk']
        self.assertGreater(risk['undefined_resamples'], 0)
        self.assertEqual(risk['defined_resamples'] + risk['undefined_resamples'], 100)
        self.assertEqual(risk['interval_scope'], 'conditional_on_defined_replicates')

    def test_pairing_and_validity_are_checked(self):
        for field, value in [('ids', ['b1', 'a2', 'a1']), ('should_abstain', [True, False, False]),
                             ('valid', [False, True, True])]:
            changed = method()
            changed[field] = value
            with self.assertRaises(ValueError):
                paired_group_bootstrap(['a', 'a', 'b'], {'x': method(), 'y': changed}, [], 10)

    def test_input_order_and_seed_replay(self):
        original = method()
        shuffled = {key: [values[index] for index in [2, 0, 1]] for key, values in original.items()}
        first = paired_group_bootstrap(['a', 'a', 'b'], {'m': original}, [], 100)
        second = paired_group_bootstrap(['b', 'a', 'a'], {'m': shuffled}, [], 100)
        self.assertEqual(first, second)

    def test_invalid_bootstrap_settings(self):
        for count in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                list(group_resamples(['a', 'b'], count, 42))
        for groups in (['a'], ['a', 'a'], ['a', ''], ['a', None]):
            with self.assertRaises(ValueError):
                list(group_resamples(groups, 10, 42))
        for level in (0, 1, float('nan')):
            with self.assertRaises(ValueError):
                paired_group_bootstrap(['a', 'a', 'b'], {'m': method()}, [], confidence_level=level)

    def test_nonfinite_metrics_are_rejected(self):
        with self.assertRaises(ValueError):
            interval_summary(0, [float('nan')], 0.95)

    def test_recorded_report_preserves_points_and_undefined_risk(self):
        report = json.loads((ROOT / 'results/group_uncertainty_v1.json').read_text())
        original = json.loads((ROOT / 'results/small_comparison.json').read_text())
        for dataset, result in report['datasets'].items():
            for name, metrics in result['methods'].items():
                family, policy = name.split('/')
                expected = original[f'{family}_{dataset}']['policies'][policy]
                self.assertEqual({metric: interval['point'] for metric, interval in metrics.items()}, expected)
                if policy in ('confidence', 'adaptive'):
                    self.assertEqual(metrics['selective_risk']['undefined_resamples'], 5000)

    def test_report_records_current_code_and_historical_run(self):
        report = json.loads((ROOT / 'results/group_uncertainty_v1.json').read_text())
        for name, expected in report['code_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)
        actual = hashlib.sha256((ROOT / 'results/small_comparison.json').read_bytes()).hexdigest()
        self.assertEqual(actual, report['run_sha256'])

    def test_source_id_mismatch_is_rejected(self):
        record = {'evaluation_ids': ['other'], 'evaluation_should_abstain': [False]}
        with self.assertRaises(ValueError):
            historical_methods(record, [{'id': 'source', 'should_abstain': False}])


if __name__ == '__main__':
    unittest.main()
