"""
    Research-prototype checks for valid-answer policy frontiers.
"""

import json
import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_core import temperature_scale
from abstention_policy_audit import policy_frontier, risk_budget_sweep


class PolicyAuditTests(unittest.TestCase):
    def test_ties_are_never_split(self):
        points = policy_frontier([1, 0, 1], [0.9, 0.9, 0.5], [1, 1, 1])
        self.assertEqual([point['answered'] for point in points], [2, 3])
        self.assertEqual(points[0]['risk'], 0.5)

    def test_invalid_high_scores_do_not_inflate_answer_counts(self):
        points = policy_frontier([0, 1, 1], [0.99, 0.8, 0.7], [0, 1, 1])
        self.assertEqual(points[0]['answered'], 0)
        self.assertIsNone(points[0]['risk'])
        self.assertEqual(points[-1]['coverage'], 2 / 3)
        self.assertFalse(risk_budget_sweep(points, [1.0], 3)[0]['feasible'])

    def test_infeasible_budget_has_no_selected_threshold(self):
        points = policy_frontier([0, 0], [0.9, 0.8], [1, 1])
        result = risk_budget_sweep(points, [0.1], 1)[0]
        self.assertFalse(result['feasible'])
        self.assertIsNone(result['selected'])

    def test_maximal_feasible_coverage_and_inclusive_boundary(self):
        points = policy_frontier([1, 0, 1], [0.9, 0.8, 0.7], [1, 1, 1])
        result = risk_budget_sweep(points, [0.0, 1 / 3], 1)
        self.assertEqual([row['selected']['answered'] for row in result], [1, 3])

    def test_budget_coverage_is_monotone(self):
        points = policy_frontier([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6], [1] * 4)
        counts = [row['selected']['answered'] if row['feasible'] else 0
                  for row in risk_budget_sweep(points, [0, 0.1, 0.5, 1], 1)]
        self.assertEqual(counts, sorted(counts))

    def test_positive_temperature_preserves_attainable_points(self):
        raw = [0.95, 0.8, 0.8, 0.2]
        before = policy_frontier([1, 0, 1, 0], raw, [1] * 4)
        after = policy_frontier([1, 0, 1, 0], temperature_scale(raw, 4), [1] * 4)
        self.assertEqual([(p['answered'], p['errors']) for p in before],
                         [(p['answered'], p['errors']) for p in after])

    def test_reordering_questions_preserves_frontier(self):
        self.assertEqual(policy_frontier([1, 0], [0.9, 0.5], [1, 1]),
                         policy_frontier([0, 1], [0.5, 0.9], [1, 1]))

    def test_malformed_inputs_are_rejected(self):
        for scores in ([np.nan], [1.1], []):
            with self.assertRaises(ValueError):
                policy_frontier([0], scores, [1])
        with self.assertRaises(ValueError):
            policy_frontier([1], [0.5], [0])
        for count in (0, True, 1.5):
            with self.assertRaises(ValueError):
                risk_budget_sweep([], [0.1], count)
        for budgets in ([], [-0.1], [np.nan], [1.1]):
            with self.assertRaises(ValueError):
                risk_budget_sweep([], budgets)

    def test_recorded_frontiers_and_sweeps_replay(self):
        report = json.loads((ROOT / 'results/policy_diagnostics_v1.json').read_text())
        for model in report['models'].values():
            points = policy_frontier(model['correct'], model['confidence'], model['eligible'])
            self.assertEqual(points, model['frontier'])
            self.assertEqual(risk_budget_sweep(points, report['risk_budgets']), model['sweep'])

    def test_report_provenance_matches_code_and_saved_run(self):
        report = json.loads((ROOT / 'results/policy_diagnostics_v1.json').read_text())
        for name, expected in report['code_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)
        actual = hashlib.sha256((ROOT / 'results/small_comparison.json').read_bytes()).hexdigest()
        self.assertEqual(actual, report['run_sha256'])


if __name__ == '__main__':
    unittest.main()
