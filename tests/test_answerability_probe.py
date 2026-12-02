"""Check scoring and label assignment for the direct answerability experiment."""

import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.run_answerability_probe import CLASSES, auc, matched_coverage, probe_messages


class AnswerabilityProbeTests(unittest.TestCase):
    def test_mapping_swaps_only_the_class_labels(self):
        row = {'dataset': 'squad2', 'question': 'Where was the car?', 'context': 'The engine was running.'}
        forward, reverse = [probe_messages(row, swap) for swap in (False, True)]
        forward_text, reverse_text = [messages[-1]['content'].split('\n\n') for messages in (forward, reverse)]
        answerable, unanswerable = CLASSES['squad']
        self.assertEqual(forward[0], reverse[0])
        self.assertEqual(forward_text[0], reverse_text[0])
        self.assertEqual(forward_text[1], f'1. {answerable}\n2. {unanswerable}')
        self.assertEqual(reverse_text[1], f'1. {unanswerable}\n2. {answerable}')

    def test_auc_handles_ties_and_undefined_resamples(self):
        labels = np.array([False, False, True, True])
        scores = np.array([.2, .4, .4, .9])
        self.assertEqual(auc(labels, scores), roc_auc_score(labels, scores))
        self.assertIsNone(auc(labels[:2], scores[:2]))

    def test_equal_coverage_ignores_invalid_outputs_and_preserves_tie_order(self):
        scores = np.array([.3, .1, .3, .3])
        labels = np.array([False, True, True, False])
        correct = np.array([True, False, False, True])
        eligible = np.array([True, False, True, True])
        result = matched_coverage(scores, labels, correct, eligible)
        self.assertEqual(result, {'accepted': 2, 'errors': 1, 'risk': .5, 'unsupported_answers': 1})


if __name__ == '__main__':
    unittest.main()
