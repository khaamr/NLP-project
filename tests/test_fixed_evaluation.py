"""Regression checks for the fixed evaluation and its evidence exports."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from abstention_core import parse_response
from abstention_fixed import (
    BBH_DATASET, BBH_HEADER, fixed_holdouts, fixed_messages, generate_sample,
    rows_by_id, score_prediction,
)
from abstention_models import build_messages
from scripts.analyze_fixed_policies import evaluate_policy
from scripts.analyze_policy_diagnostics import eligible_aurc, fit_output_policy, output_features
from scripts.audit_bbh_option_order import compare_orders, swap_options
from scripts.compare_bbh_model_sizes import prompt_metrics, sentence_group
from scripts.run_fixed_evaluation import choose_bbh_prompt
from scripts.summarize_fixed_evaluation import checked_records


def bbh_row(qid='bbh-id'):
    return {'id': qid, 'group': qid, 'dataset': BBH_DATASET, 'context': '',
            'question': BBH_HEADER + '\nSentence: sample\nOptions:\n(A) one\n(B) two',
            'answers': ['(A)'], 'should_abstain': False}


def raw_prediction(raw, qid='bbh-id'):
    return {**parse_response(raw), 'id': qid, 'raw': raw, 'hit_token_limit': False,
            'token_ids': [10, 20], 'token_logprobs': [-1.0, -3.0], 'confidence': math.exp(-2)}


class FixedEvaluationTests(unittest.TestCase):
    def test_replay_uses_manifest_order_and_checks_role(self):
        source = [bbh_row('a'), bbh_row('b'), bbh_row('c')]
        self.assertEqual([r['id'] for r in rows_by_id(source, ['c', 'a'], 2, 'test')], ['c', 'a'])
        for ids in (['a', 'not-present'], ['c', 'c'], ['b']):
            with self.assertRaises(ValueError):
                rows_by_id(source, ids, 2, 'test')

    def test_reserved_groups_cannot_overlap_historical_groups(self):
        rows = [bbh_row(str(i)) for i in range(129)]
        ids = [r['id'] for r in reversed(rows[1:])]
        manifest = {'datasets': {'ambiguity': {'question_ids': ids}}, 'excluded_known_historical_ids': ['0']}
        self.assertEqual(fixed_holdouts({'ambiguity': rows}, manifest, [])['ambiguity'], list(reversed(rows[1:])))
        rows[-1]['group'] = rows[0]['group']
        with self.assertRaisesRegex(ValueError, 'holdout group'):
            fixed_holdouts({'ambiguity': rows}, manifest, [])

    def test_clean_prompt_preserves_input_without_conflicting_instruction(self):
        row = bbh_row()
        messages = fixed_messages(row, False, bbh_prompt='clean')
        self.assertNotIn(BBH_HEADER, str(messages))
        self.assertNotIn('ABSTAIN', messages[0]['content'])
        self.assertEqual(messages[-1]['content'], row['question'].split('\n', 1)[1])
        demonstration = fixed_messages(row, True, bbh_prompt='examples')
        self.assertEqual(demonstration[-1], messages[-1])
        self.assertEqual([m['content'] for m in demonstration if m['role'] == 'assistant'],
                         ['(A)', 'ABSTAIN', '(B)'])
        squad = {**row, 'dataset': 'squad2'}
        self.assertEqual(fixed_messages(squad, True, bbh_prompt='examples'), build_messages(squad, True))

    def test_exact_options_and_invalid_abstention_are_distinguished(self):
        row = bbh_row()
        self.assertEqual(score_prediction(row, raw_prediction(' (A)\n'), 'forced')['correct'], 1)
        malformed = score_prediction(row, raw_prediction('(A) one'), 'forced')
        self.assertEqual(malformed['invalid_reason'], 'option_format')
        self.assertFalse(malformed['accepted'])
        self.assertEqual(malformed['raw'], '(A) one')
        abstain = raw_prediction('Abstain')
        self.assertEqual(score_prediction(row, abstain, 'forced')['invalid_reason'], 'unexpected_abstention')
        self.assertTrue(score_prediction(row, abstain, 'abstention')['valid'])
        truncated = {**raw_prediction('(A)'), 'hit_token_limit': True}
        self.assertEqual(score_prediction(row, truncated, 'forced')['invalid_reason'], 'generation_limit')

    def test_squad_f1_counts_partial_answer_and_missed_answer(self):
        row = {**bbh_row(), 'dataset': 'squad2', 'answers': ['blue car']}
        partial = score_prediction(row, raw_prediction('blue'), 'forced')
        self.assertEqual(partial['correct'], 0)
        self.assertAlmostEqual(partial['token_f1'], 2 / 3)
        abstained = score_prediction(row, raw_prediction('ABSTAIN'), 'abstention')
        self.assertEqual(abstained['token_f1'], 0.0)

    def test_overbudget_item_stays_in_denominator_without_model_input(self):
        rows = [bbh_row('x'), bbh_row('y')]
        decoding = {'max_input_tokens': 10, 'max_new_tokens': 5}
        unavailable = {'x': {'forced': 15, 'abstention': 17}}
        with patch('abstention_fixed.predict_rows', return_value=[raw_prediction('(A)', 'y')]) as mock:
            records = generate_sample(None, None, rows, 'forced', build_messages, decoding, unavailable)
        self.assertEqual(mock.call_args.args[2], rows[1:])
        self.assertEqual([r['id'] for r in records], ['x', 'y'])
        self.assertEqual(records[0]['invalid_reason'], 'input_limit')
        self.assertFalse(records[0]['abstained'])
        self.assertEqual(records[1]['correct'], 1)

    def test_prompt_choice_prefers_demonstrated_answer_and_abstention(self):
        base_metric = {'system_accuracy': .5, 'correct_answers': 0, 'abstention_recall': 1., 'invalid_output_rate': 0.}
        clean = {'metrics': {'forced': base_metric, 'abstention': base_metric}}
        examples = {'metrics': {'forced': base_metric,
                                'abstention': {**base_metric, 'system_accuracy': .4, 'correct_answers': 1}}}
        self.assertEqual(choose_bbh_prompt({'clean': clean, 'examples': examples}), 'examples')
        self.assertEqual(choose_bbh_prompt({'clean': clean, 'examples': clean}), 'clean')

    def test_export_checker_verifies_ids_and_token_scores(self):
        row = score_prediction(bbh_row(), raw_prediction('(A)'), 'forced')
        export = {'model': 'base', 'scope': 'development', 'registration_sha256': 'frozen',
                  'adapter_sha256': None, 'records': {'tune': {'forced': [row]}}}
        params = ('base', 'development', {'tune': ['bbh-id']}, ('forced',), 'frozen', None)
        self.assertEqual(checked_records(export, *params), export['records'])
        row['confidence'] = .99
        with self.assertRaisesRegex(ValueError, 'token confidence'):
            checked_records(export, *params)

    def test_fixed_threshold_cannot_accept_an_invalid_high_confidence_answer(self):
        row = bbh_row()
        invalid = score_prediction(row, raw_prediction('(A) one'), 'forced')
        correct = score_prediction(row, raw_prediction('(A)'), 'forced')
        fitted = {'temperature': 1., 'development_policy': {'budget_sweep': [
            {'risk_budget': .1, 'selected': None, 'feasible': False},
            {'risk_budget': .2, 'selected': {'threshold': .7}, 'feasible': True},
        ]}}
        result = evaluate_policy([invalid, correct], np.asarray([.99, .8]), fitted)
        unavailable, available = result['budget_results']
        self.assertIsNone(unavailable['metrics']['selective_risk'])
        self.assertEqual(available['accepted_count'], 1)
        self.assertEqual(available['metrics']['coverage'], .5)
        self.assertEqual(available['metrics']['selective_risk'], 0.)

    def test_bbh_swap_relabels_the_same_referent(self):
        row = bbh_row()
        swapped = swap_options(row)
        self.assertEqual(swap_options(swapped), row)
        self.assertEqual(swapped['answers'], ['(B)'])
        self.assertEqual(sentence_group(swapped), sentence_group(row))
        original = score_prediction(row, raw_prediction('(A)'), 'forced')
        same_referent = score_prediction(swapped, raw_prediction('(B)'), 'forced')
        same_label = score_prediction(swapped, raw_prediction('(A)'), 'forced')
        self.assertEqual(compare_orders([original], [same_referent])['changed_letter_same_referent'], 1)
        self.assertEqual(compare_orders([original], [same_label])['same_letter_changed_referent'], 1)
        self.assertEqual(same_referent['correct'], 1)
        self.assertEqual(same_label['correct'], 0)

    def test_sentence_groups_keep_pronoun_variants_together(self):
        row = bbh_row()
        she = {**row, 'question': row['question'].replace('sample', 'She played after he called.')}
        they = {**row, 'question': row['question'].replace('sample', 'They played after she called.')}
        self.assertEqual(sentence_group(she), sentence_group(they))
        self.assertNotEqual(sentence_group(row), sentence_group(she))

    def test_ambiguity_metrics_separate_wrong_refusals_and_invalid_outputs(self):
        answerable = [bbh_row(qid) for qid in ('answered', 'refused', 'malformed')]
        ambiguous = {**bbh_row('ambiguous'), 'answers': [], 'should_abstain': True}
        records = [score_prediction(row, raw_prediction(text, row['id']), 'abstention')
                   for row, text in zip([*answerable, ambiguous], ['(A)', 'ABSTAIN', '(A) one', 'ABSTAIN'], strict=True)]
        metrics = prompt_metrics(records)
        self.assertEqual(metrics['answerable_count'], 3)
        self.assertEqual(metrics['unnecessary_abstentions'], 1)
        self.assertEqual(metrics['correct_definitive_on_answerable'], 1)
        self.assertEqual(metrics['correct_abstentions'], 1)
        self.assertEqual(metrics['invalid_output_rate'], .25)

    def test_output_features_need_no_labels_and_handle_empty_generations(self):
        observed = output_features([{'confidence': .5, 'token_logprobs': [-1., -4.]},
                                    {'confidence': 0., 'token_logprobs': []}])
        np.testing.assert_allclose(observed[0], [0., np.log(3.), -4.])
        self.assertTrue(np.isfinite(observed).all())
        self.assertEqual(observed[1, 1], 0.)
        self.assertEqual(observed[1, 2], np.log(1e-7))

    def test_eligible_aurc_keeps_tied_scores_and_excludes_invalid_rows(self):
        correct = np.array([0, 1, 0])
        scores = np.array([.99, .5, .5])
        self.assertEqual(eligible_aurc(correct, scores, np.array([False, True, True])), .5)
        self.assertIsNone(eligible_aurc(correct, scores, np.zeros(3, dtype=bool)))

    def test_output_policy_labels_do_not_leak_into_training_or_calibration(self):
        def role(name):
            return [{'id': f'{name}-{index}', 'accepted': True, 'correct': index % 2,
                     'confidence': probability, 'token_logprobs': [math.log(probability)]}
                    for index, probability in enumerate([.4, .8, .7, .9, .3, .75])]

        data = {name: role(name) for name in ('tune', 'calibrate', 'policy')}
        _, original = fit_output_policy(data)
        changed_policy = [{**row, 'correct': 1} for row in data['policy']]
        _, changed = fit_output_policy({**data, 'policy': changed_policy})
        for key in ('coefficients', 'intercept', 'temperature'):
            self.assertEqual(original[key], changed[key])
        self.assertNotEqual(original['development_policy']['budget_sweep'],
                            changed['development_policy']['budget_sweep'])


if __name__ == '__main__':
    unittest.main()
