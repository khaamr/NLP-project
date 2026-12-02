"""Check consensus intents, complete-link clustering, and a fixed ask budget."""

import math
import unittest

from abstention_public_clarification import answer_entropies, budget_results, consensus_intents


class PublicClarificationTests(unittest.TestCase):
    def test_consensus_aligns_reversed_annotations_and_rejects_answer_leaks(self):
        two = [{'question': 'Who sang the earliest version?', 'answer': ['Lee Z', 'L. Z.']},
               {'question': 'Who sang the later version?', 'answer': ['Kelly B']}]
        other = [{'question': 'Who sang the cover?', 'answer': ['Kelly B', 'K. B.']},
                 {'question': 'Who sang the original?', 'answer': ['Lee Z']}]
        groups = [{'type': 'multipleQAs', 'qaPairs': items} for items in (two, other)]
        intents = consensus_intents(groups, 'Who sang it?')
        self.assertEqual(intents[0]['aliases'], ['l z', 'lee z'])
        self.assertEqual(intents[1]['aliases'], ['k b', 'kelly b'])
        two[0]['question'] = 'Did Lee Z sing the original?'
        self.assertIsNone(consensus_intents(groups, 'Who sang it?'))

    def test_linking_requires_agreement_in_both_directions_and_throughout_cluster(self):
        answers = ['New York', 'NYC', 'York', None, None, None]
        judgments = {(0, 1): [1., 1.], (0, 2): [1., -1.], (1, 2): [1., 1.]}
        scores = answer_entropies(answers, judgments)
        self.assertAlmostEqual(scores['lexical'], math.log(3))
        self.assertEqual(scores['semantic_clusters'], [[0, 1], [2]])
        self.assertLess(scores['semantic'], scores['lexical'])
        self.assertEqual(scores['valid_samples'], 3)

    def test_each_ranker_uses_exactly_the_same_ask_budget(self):
        def metrics(value):
            return {'exact': value, 'f1': value}

        scores = [{'id': str(i), 'ambiguous': i < 24, 'token': i, 'lexical': 0., 'semantic': 48 - i,
                   'direct': metrics(0.), 'neutral': metrics(0.), 'clarified': metrics(float(i < 24))}
                  for i in range(48)]
        results = budget_results(scores)
        for row in results['budget_table']:
            for name in ('token', 'lexical', 'semantic'):
                self.assertEqual(len(row['metrics'][name]['asked_ids']), row['ask_count'])
        primary = results['primary_semantic_minus_token']
        self.assertEqual(primary['ask_count'], 12)
        self.assertEqual(primary['point'], .25)
        self.assertEqual(primary['interval'], [.25, .25])


if __name__ == '__main__':
    unittest.main()
