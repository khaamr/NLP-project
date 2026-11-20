"""
    Research-prototype checks for ambiguity sampling and output contracts.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ambigqa_pilot import load_ambignq, messages, parse_output, question_key, select_pilot


class AmbigQATests(unittest.TestCase):
    def test_single_answer_shape(self):
        self.assertEqual(parse_output('["Paris"]', 'single')['answers'], ['Paris'])
        self.assertFalse(parse_output('["Paris", "Rome"]', 'single')['valid'])

    def test_empty_outputs_are_not_answers(self):
        for raw in ['', '[]', '[""]', 'null']:
            self.assertFalse(parse_output(raw, 'single')['valid'])

    def test_code_fence_policy(self):
        raw = chr(96)*3 + 'json\n["Paris"]\n' + chr(96)*3
        self.assertTrue(parse_output(raw, 'single')['valid'])
        self.assertFalse(parse_output('answer: ["Paris"]', 'single')['valid'])

    def test_interpretations_retain_pairs(self):
        pairs = [{'question': 'which release?', 'answer': '1960'},
                 {'question': 'which regional release?', 'answer': '1961'}]
        parsed = parse_output(json.dumps(pairs), 'interpretations')
        self.assertTrue(parsed['valid'])
        self.assertEqual(parsed['pairs'], pairs)
        self.assertEqual(parsed['answers'], ['1960', '1961'])

    def test_truncated_output_is_rejected(self):
        self.assertEqual(parse_output('["Paris"]', 'single', True)['reason'], 'token_limit')

    def test_questions_do_not_include_references(self):
        prompt = messages('When did it open?', 'single')
        self.assertEqual(prompt[1], {'role': 'user', 'content': 'When did it open?'})
        self.assertNotIn('annotations', json.dumps(prompt))

    def test_training_overlap_and_duplicate_removal(self):
        train = [{'id': 'train', 'question': 'Who won?'}]
        dev = [{'id': 'train', 'question': 'different question'},
               {'id': 'copy', 'question': 'WHO WON!'},
               {'id': 'safe-a', 'question': 'When?'},
               {'id': 'safe-b', 'question': 'Where?'},
               {'id': 'safe-c', 'question': 'where!'}]
        ids, details = select_pilot(train, dev, count=2)
        self.assertEqual(len(set(ids)), 2)
        self.assertFalse({'train', 'copy'} & set(ids))
        self.assertEqual(details['excluded_training_overlap'], 2)
        self.assertEqual(details['duplicate_eligible_questions_removed'], 1)
        self.assertEqual(select_pilot(train, list(reversed(dev)), count=2)[0], ids)

    def test_selection_does_not_consult_annotations(self):
        class QuestionOnly(dict):
            def __getitem__(self, key):
                if key == 'annotations':
                    raise AssertionError('selection used answer labels')
                return super().__getitem__(key)
        dev = [QuestionOnly(id='1', question='When?'), QuestionOnly(id='2', question='Where?')]
        self.assertEqual(len(select_pilot([], dev, count=2)[0]), 2)

    def test_loader_preserves_annotations_and_checks_schema(self):
        rows = [{'id': '1', 'question': 'When?', 'annotations': [
            {'type': 'singleAnswer', 'answer': ['1960', 'nineteen sixty']},
            {'type': 'multipleQAs', 'qaPairs': [
                {'question': 'which release?', 'answer': ['1961']}]}]}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fixture.json'
            path.write_text(json.dumps(rows))
            self.assertEqual(load_ambignq(path), rows)
            path.write_text(json.dumps(rows + rows))
            with self.assertRaises(ValueError):
                load_ambignq(path)


if __name__ == '__main__':
    unittest.main()
