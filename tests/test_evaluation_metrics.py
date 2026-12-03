"""Check invalid actions, narrow parser relaxation and fixed-budget F1 replay."""

import copy
import json
import math
import unittest
from pathlib import Path

from abstention_core import parse_response
from abstention_evaluation_audit import (
    action_metrics, clarification_f1, format_sensitivity, paired_action_intervals, relaxed_bbh_records,
)
from abstention_fixed import BBH_DATASET, score_prediction
from scripts.analyze_evaluation_metrics import verify_public_table


ROOT = Path(__file__).resolve().parents[1]
SMALL_BOOTSTRAP = {'n_resamples': 50, 'seed': 42, 'confidence_level': .95}


def source(qid, target='(A)'):
    return {'id': qid, 'group': qid, 'dataset': BBH_DATASET, 'context': '',
            'question': 'test question', 'answers': [] if target is None else [target],
            'should_abstain': target is None}


def prediction(row, raw, *, truncated=False):
    return score_prediction(row, {**parse_response(raw), 'id': row['id'], 'raw': raw,
                                 'hit_token_limit': truncated}, 'abstention')


def scores():
    return [{'id': str(i), 'ambiguous': i < 24, 'token': i, 'lexical': 0., 'semantic': 48 - i,
             'direct': {'exact': 0., 'f1': 0.}, 'neutral': {'exact': 0., 'f1': 0.},
             'clarified': {'exact': 0., 'f1': .5 if i < 24 else 0.}} for i in range(48)]


class EvaluationMetricTests(unittest.TestCase):
    def test_invalid_is_an_action_failure_on_either_ground_truth_class(self):
        rows = [source('a'), source('u', None)]
        metrics = action_metrics([prediction(row, 'explanation') for row in rows])
        self.assertEqual(metrics['balanced_action_accuracy'], 0.)
        self.assertEqual(metrics['action_macro_f1'], 0.)
        self.assertEqual(metrics['confusion']['answerable']['invalid'], 1)
        self.assertEqual(metrics['confusion']['unanswerable']['invalid'], 1)
        self.assertIsNone(metrics['selective_risk'])

    def test_action_success_does_not_imply_answer_correctness(self):
        rows = [source('a'), source('u', None)]
        records = [prediction(rows[0], '(B)'), prediction(rows[1], 'ABSTAIN')]
        metrics = action_metrics(records)
        self.assertEqual(metrics['balanced_action_accuracy'], 1.)
        self.assertEqual(metrics['action_macro_f1'], 1.)
        self.assertEqual(metrics['answerable_exact_match_all'], 0.)
        self.assertEqual(metrics['selective_risk'], 1.)

    def test_baselines_and_class_denominators(self):
        rows = [source('a'), source('u', None), source('v', None)]
        metrics = action_metrics([prediction(row, 'ABSTAIN') for row in rows])
        self.assertEqual(metrics['balanced_action_accuracy'], .5)
        self.assertEqual(metrics['always_abstain']['system_accuracy'], 2 / 3)
        self.assertEqual(metrics['always_abstain']['coverage'], 0.)
        self.assertIsNone(metrics['always_abstain']['selective_risk'])
        missing_class = action_metrics([prediction(rows[0], '(A)')])
        self.assertIsNone(missing_class['balanced_action_accuracy'])
        self.assertIsNone(missing_class['action_macro_f1'])

    def test_malformed_flags_and_duplicate_ids_are_rejected(self):
        row = prediction(source('a'), '(A)')
        for records in ([row, row], [{**row, 'accepted': False}], [{**row, 'correct': 2}]):
            with self.assertRaises(ValueError):
                action_metrics(records)

    def test_bare_options_are_repaired_without_using_correctness_or_mutating_inputs(self):
        sources = [source('right'), source('wrong'), source('ambiguous', None)]
        records = [prediction(row, 'A' if row['id'] == 'right' else 'B') for row in sources]
        original = copy.deepcopy(records)
        relaxed, recovered = relaxed_bbh_records(records, sources, 'abstention')
        self.assertEqual(records, original)
        self.assertEqual([r['raw'] for r in relaxed], ['A', 'B', 'B'])
        self.assertEqual([r['correct'] for r in relaxed], [1, 0, 0])
        self.assertEqual(len(recovered), 3)
        self.assertTrue(all(r['accepted'] for r in relaxed))

    def test_relaxation_never_recovers_truncations_explanations_other_labels_or_refusals(self):
        sources = [source(str(i)) for i in range(6)]
        outputs = ['A', 'D', '(A) because', 'A or B', 'I abstain', '']
        records = [prediction(row, output, truncated=i == 0)
                   for i, (row, output) in enumerate(zip(sources, outputs, strict=True))]
        relaxed, recovered = relaxed_bbh_records(records, sources, 'abstention')
        self.assertEqual(relaxed, records)
        self.assertEqual(recovered, [])

    def test_format_replay_checks_source_inputs_and_saved_labels(self):
        row = source('a')
        record = prediction(row, 'A')
        for sources in ([{**row, 'group': 'changed'}], [source('a', None)], []):
            with self.assertRaises(ValueError):
                relaxed_bbh_records([record], sources, 'abstention')

    def test_format_intervals_keep_undefined_risks_visible(self):
        sources = [source('a'), source('u', None)]
        records = [prediction(sources[0], 'A'), prediction(sources[1], 'ABSTAIN')]
        result = format_sensitivity(records, sources, ['a', 'u'], **SMALL_BOOTSTRAP)
        interval = result['relaxed_minus_strict']['selective_risk']
        self.assertIsNone(result['strict']['selective_risk'])
        self.assertIsNone(interval['point'])
        self.assertEqual(interval['undefined_resamples'], 50)

    def test_paired_action_intervals_require_alignment_and_replay_seed(self):
        sources = [source('a'), source('u', None)]
        records = [prediction(sources[0], '(A)'), prediction(sources[1], 'ABSTAIN')]
        first = paired_action_intervals(records, records, ['a', 'u'], **SMALL_BOOTSTRAP)
        self.assertEqual(first, paired_action_intervals(records, records, ['a', 'u'], **SMALL_BOOTSTRAP))
        self.assertEqual(first['system_accuracy']['lower'], 0.)
        self.assertGreater(first['balanced_action_accuracy']['undefined_resamples'], 0)
        with self.assertRaises(ValueError):
            paired_action_intervals(records, list(reversed(records)), ['a', 'u'], **SMALL_BOOTSTRAP)

    def test_f1_can_change_while_exact_match_remains_tied_at_equal_budgets(self):
        result = clarification_f1(scores(), **SMALL_BOOTSTRAP)
        primary = next(row['methods'] for row in result['budget_table'] if row['ask_count'] == 12)
        self.assertEqual(primary['token']['final_exact'], primary['semantic']['final_exact'])
        self.assertEqual(primary['token']['final_f1'], 0.)
        self.assertEqual(primary['semantic']['final_f1'], .125)
        self.assertEqual(result['semantic_minus_token_f1']['lower'], .125)
        for row in result['budget_table']:
            self.assertTrue(all(len(item['asked_ids']) == row['ask_count'] for item in row['methods'].values()))

    def test_f1_ties_keep_source_order_and_zero_full_budgets_have_common_scores(self):
        rows = scores()
        result = clarification_f1(rows, **SMALL_BOOTSTRAP)
        self.assertEqual(result['budget_table'][1]['methods']['lexical']['asked_ids'], [str(i) for i in range(6)])
        for row in (result['budget_table'][0], result['budget_table'][-1]):
            values = [method['final_f1'] for method in row['methods'].values()]
            self.assertTrue(all(math.isclose(values[0], value) for value in values))

    def test_f1_rejects_bad_scores_duplicate_ids_missing_strata_and_invalid_budgets(self):
        rows = scores()
        bad = copy.deepcopy(rows)
        bad[0]['direct']['f1'] = float('nan')
        for sample in (bad, [rows[0], rows[0]], [{**row, 'ambiguous': True} for row in rows]):
            with self.assertRaises(ValueError):
                clarification_f1(sample, **SMALL_BOOTSTRAP)
        with self.assertRaises(ValueError):
            clarification_f1(rows, budgets=(0, 49), **SMALL_BOOTSTRAP)

    def test_saved_public_selections_and_exact_matches_remain_identical(self):
        original = json.loads((ROOT / 'results/runs/public-clarification-v2/summary.json').read_text())['ambigqa']
        result = clarification_f1(original['questions'], **SMALL_BOOTSTRAP)
        verify_public_table(result, original)
        primary = next(row['methods'] for row in result['budget_table'] if row['ask_count'] == 12)
        self.assertAlmostEqual(primary['semantic']['final_f1'], .09860405457831928)
        result['budget_table'][1]['methods']['token']['asked_ids'].reverse()
        with self.assertRaises(ValueError):
            verify_public_table(result, original)


if __name__ == '__main__':
    unittest.main()
