"""Check paired inputs, generation limits and resumable model evidence."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from abstention_fixed import score_prediction
from abstention_multimodel import (
    DECODING, canonical_digest, checked_suite, check_upstream_weights, empty_prediction, expected_sequence,
    generation_prediction, read_journal, rendered_input, replay_record, split_records,
)
from tests.test_fixed_evaluation import bbh_row


def small_rows():
    row = bbh_row('b')
    return {'squad': [{**row, 'id': 's', 'dataset': 'squad2', 'context': 'The box is blue.',
                       'question': 'What color is the box?', 'answers': ['blue']}],
            'ambiguity': [row]}


def toy_items(rows):
    result = []
    for dataset, prompt, row in expected_sequence(rows):
        raw = 'blue' if dataset == 'squad' else '(A)'
        pred = generation_prediction(row, raw, [10, 99], [-.5, -.1], 20, {99})
        result.append({'dataset': dataset, 'prompt': prompt, 'record': score_prediction(row, pred, prompt)})
    return result


class ModelSuiteTests(unittest.TestCase):
    def test_public_mirror_must_preserve_official_weight_hashes(self):
        spec = {'upstream_weight_sha256': {'shard.safetensors': 'official'}}
        check_upstream_weights({'shard.safetensors': 'official'}, spec)
        for files in ({}, {'shard.safetensors': 'different'}):
            with self.assertRaisesRegex(ValueError, 'official checkpoint'):
                check_upstream_weights(files, spec)

    def test_revision_and_model_identity_cannot_float(self):
        suite = copy.deepcopy(checked_suite())
        suite['models'][0]['revision'] = 'main'
        with patch('abstention_multimodel.read_json', return_value=suite):
            with self.assertRaisesRegex(ValueError, 'commit revision'):
                checked_suite()
        suite['models'][0] = suite['models'][1]
        with patch('abstention_multimodel.read_json', return_value=suite):
            with self.assertRaisesRegex(ValueError, 'distinct'):
                checked_suite()

    def test_official_chat_template_receives_non_thinking_flag_and_unchanged_messages(self):
        class Tokenizer:
            def apply_chat_template(inner, messages, **kwargs):
                self.assertFalse(kwargs['enable_thinking'])
                self.assertEqual(kwargs['date_string'], '03 Dec 2026')
                self.assertTrue(kwargs['add_generation_prompt'])
                self.assertEqual(messages[-1]['content'], 'Sentence: sample\nOptions:\n(A) one\n(B) two')
                return 'official template rendering'

            def __call__(inner, text, **kwargs):
                self.assertFalse(kwargs['add_special_tokens'])
                return {'input_ids': [1, 2, 3]}

        self.assertEqual(rendered_input(Tokenizer(), bbh_row(), 'abstention'),
                         ('official template rendering', [1, 2, 3]))

    def test_eos_is_excluded_from_confidence_but_counted_in_generation(self):
        row = bbh_row()
        pred = generation_prediction(row, '(A)', [10, 20, 99], [-1., -3., -10.], 25, {99})
        self.assertEqual(pred['token_ids'], [10, 20])
        self.assertEqual(pred['generated_tokens'], 3)
        self.assertAlmostEqual(pred['confidence'], math.exp(-2))
        self.assertFalse(pred['hit_token_limit'])

    def test_limit_with_correct_text_is_invalid_but_eos_at_limit_is_valid(self):
        row = bbh_row()
        cap = DECODING['max_new_tokens']
        pred = generation_prediction(row, '(A)', [10] * cap, [-1.] * cap, 25, {99})
        scored = score_prediction(row, pred, 'forced')
        self.assertEqual(scored['invalid_reason'], 'generation_limit')
        self.assertEqual(scored['correct'], 0)
        pred = generation_prediction(row, '(A)', [10] * (cap - 1) + [99], [-1.] * cap, 25, {99})
        self.assertTrue(score_prediction(row, pred, 'forced')['correct'])

    def test_input_limit_is_not_counted_as_an_abstention(self):
        row = {**bbh_row(), 'answers': [], 'should_abstain': True}
        saved = score_prediction(row, empty_prediction(row, 3000), 'abstention')
        self.assertEqual(saved['invalid_reason'], 'input_limit')
        self.assertFalse(saved['abstained'])
        self.assertFalse(saved['accepted'])
        self.assertEqual(replay_record(saved, row, 'abstention'), saved)

    def test_replay_rejects_relabelled_answers_and_forged_confidence(self):
        row = bbh_row()
        saved = score_prediction(row, generation_prediction(row, '(A)', [10, 99], [-1., -.1], 25, {99}), 'forced')
        for field, value in [('correct', 0), ('confidence', .99), ('id', 'other'), ('token_logprobs', [float('nan')])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay_record({**saved, field: value}, row, 'forced')

    def test_journal_only_resumes_the_same_registered_order(self):
        rows = small_rows()
        header = {'model': 'toy', 'model_registration_sha256': 'frozen'}
        items = toy_items(rows)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'journal.jsonl'
            self.assertEqual(read_journal(path, header, rows), [])
            path.write_text('\n'.join(json.dumps(item) for item in [header, *items[:2]]) + '\n')
            self.assertEqual(read_journal(path, header, rows), items[:2])
            with self.assertRaisesRegex(ValueError, 'different model'):
                read_journal(path, {**header, 'model': 'other'}, rows)
            path.write_text('\n'.join(json.dumps(item) for item in [header, items[1]]) + '\n')
            with self.assertRaisesRegex(ValueError, 'out of order'):
                read_journal(path, header, rows)

    def test_missing_extra_or_corrupt_journal_rows_are_not_silently_accepted(self):
        rows = small_rows()
        items = toy_items(rows)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            split_records(items[:-1], rows)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            split_records([*items, items[-1]], rows)
        self.assertEqual(len(split_records(items, rows)['squad']['forced']), 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'broken.jsonl'
            path.write_text('{}\n{"unfinished":')
            with self.assertRaises(json.JSONDecodeError):
                read_journal(path, {}, rows)

    def test_hash_is_independent_of_mapping_order_and_rejects_nonfinite_values(self):
        self.assertEqual(canonical_digest({'a': 1, 'b': 2}), canonical_digest({'b': 2, 'a': 1}))
        with self.assertRaises(ValueError):
            canonical_digest({'value': float('nan')})


if __name__ == '__main__':
    unittest.main()
