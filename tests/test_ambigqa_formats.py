"""
    Research-prototype checks for separated formatting examples and evaluation.
"""

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ambigqa_formats import build_format_manifest, format_messages
from ambigqa_pilot import messages, parse_output


def training_rows():
    return [{'id': str(index), 'question': f'question {index}?', 'annotations': [
        {'type': 'multipleQAs', 'qaPairs': [
            {'question': f'first interpretation {index}?', 'answer': [f'first {index}']},
            {'question': f'second interpretation {index}?', 'answer': [f'second {index}']}]}]}
        for index in range(6)]


class FormatExampleTests(unittest.TestCase):
    def setUp(self):
        self.train = training_rows()
        self.dev = [{'id': f'dev-{index}', 'question': f'fresh question {index}?'} for index in range(5)]
        self.previous = {'question_ids': ['dev-0']}

    def test_diagnostic_and_demonstration_ids_do_not_overlap(self):
        manifest = build_format_manifest(self.train, self.dev, self.previous, 2, 2)
        examples = {row['id'] for row in manifest['demonstrations']}
        self.assertEqual(len(examples), 2)
        self.assertFalse(examples & set(manifest['training_diagnostic_ids']))
        self.assertFalse(set(manifest['reserved_evaluation_ids']) & set(self.previous['question_ids']))

    def test_selection_is_input_order_independent(self):
        expected = build_format_manifest(self.train, self.dev, self.previous, 2, 2)
        actual = build_format_manifest(list(reversed(self.train)), list(reversed(self.dev)), self.previous, 2, 2)
        self.assertEqual(actual, expected)

    def test_training_duplicate_questions_are_excluded(self):
        self.dev.append({'id': 'overlap', 'question': 'QUESTION 1!'})
        self.dev.append({'id': 'old-copy', 'question': 'FRESH QUESTION 0!'})
        manifest = build_format_manifest(self.train, self.dev, self.previous, 2, 4)
        self.assertNotIn('overlap', manifest['reserved_evaluation_ids'])
        self.assertNotIn('old-copy', manifest['reserved_evaluation_ids'])

    def test_original_prompt_stays_unchanged(self):
        self.assertEqual(format_messages('target?', 'single', 'original', []), messages('target?', 'single'))

    def test_demonstrations_follow_the_original_schema(self):
        examples = [(self.train[0], 0), (self.train[1], 0)]
        for variant in ['single', 'interpretations']:
            conversation = format_messages('target?', variant, 'two_examples', examples)
            self.assertEqual(conversation[-1], {'role': 'user', 'content': 'target?'})
            outputs = [message['content'] for message in conversation if message['role'] == 'assistant']
            self.assertEqual(len(outputs), 2)
            self.assertTrue(all(parse_output(output, variant)['valid'] for output in outputs))

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            format_messages('target?', 'single', 'unknown', [])

    def test_short_pool_is_rejected(self):
        with self.assertRaises(ValueError):
            build_format_manifest(self.train[:2], self.dev, self.previous, 2, 2)


if __name__ == '__main__':
    unittest.main()
