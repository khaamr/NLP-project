"""Tests for paired scopes, strict dialogue actions, and simulated replies."""

import unittest
from collections import Counter

from abstention_clarification import NEUTRAL, evaluate_case, mentions, parse_action, parse_first, user_replies
from scripts.run_clarification import load_samples


def generation(text):
    return {'raw': text, 'hit_token_limit': False}


class ClarificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        evaluation, demos = load_samples('evaluation')
        cls.cases = {case['id']: case for case in evaluation}
        cls.dev = demos

    def test_disjoint_sheets_and_fixed_case_counts(self):
        counts = Counter(case['kind'] for case in self.cases.values())
        self.assertEqual(counts, {'clear': 48, 'ambiguous': 24, 'unavailable': 24})
        self.assertFalse(self.cases.keys() & {case['id'] for case in self.dev})
        alternate = Counter(case['scope'] for case in self.cases.values() if case['kind'] == 'unavailable')
        self.assertEqual(alternate, {0: 12, 1: 12})

    def test_missing_scoped_note_keeps_the_distractor_fact(self):
        case = self.cases['belltide-shuttle/unavailable']
        clear = self.cases['belltide-shuttle/clear-0']
        self.assertEqual(case['user'].splitlines()[-1], clear['user'].splitlines()[-1])
        self.assertNotIn('18:10', case['user'])
        self.assertIn('19:45', case['user'])

    def test_only_ambiguous_targeted_asks_reveal_a_scope(self):
        question = {'action': 'ask', 'text': 'Do you mean the 2022 or the 2023 timetable?'}
        case = self.cases['belltide-shuttle/ambiguous']
        replies = user_replies(case, question)
        self.assertEqual(set(replies), {'intent-0', 'intent-1', 'neutral'})
        for i, option in enumerate(case['sheet']['variants']):
            self.assertIn(option['selector'], replies[f'intent-{i}'])
            self.assertFalse(any(mentions(replies[f'intent-{i}'], answer) for answer in option['answers']))
        self.assertEqual(user_replies(case, {'action': 'ask', 'text': 'Could you clarify your request?'}),
                         {'neutral': NEUTRAL})
        self.assertEqual(user_replies(self.cases['belltide-shuttle/unavailable'], question), {'neutral': NEUTRAL})

    def test_one_action_and_one_question_are_required(self):
        self.assertEqual(parse_first(generation('ASK: Which site do you mean?'), 'clarify')['action'], 'ask')
        for text in ('ASK: Which site? Can you explain?', 'ASK: Which site do you mean',
                     'ANSWER: 9\nABSTAIN', 'ANSWER: not specified'):
            self.assertEqual(parse_first(generation(text), 'clarify')['action'], 'invalid')
        self.assertEqual(parse_first(generation('ABSTAIN'), 'direct')['action'], 'invalid')
        self.assertEqual(parse_action('ANSWER: 9', True, allowed=('answer',))['action'], 'invalid')

    def test_truthful_scope_changes_the_answer_for_both_hidden_intents(self):
        case = self.cases['belltide-shuttle/ambiguous']
        first = generation('ASK: Which timetable are you referring to?')
        replies = user_replies(case, parse_first(first, 'clarify'))
        followups = {key: {'user_reply': reply, 'prediction': generation(answer)}
                     for (key, reply), answer in zip(replies.items(), ('ANSWER: 18:10', 'ANSWER: 18:10',
                                                                      'ANSWER: 19:45'), strict=True)}
        result = evaluate_case(case, 'clarify', {'id': case['id'], 'first': first, 'followups': followups})
        self.assertEqual([row['grounded_correct'] for row in result['outcomes']], [True, True])
        self.assertEqual(result['neutral_correct'], 1)

    def test_direct_guess_does_not_count_as_grounded(self):
        case = self.cases['belltide-shuttle/ambiguous']
        direct = {'id': case['id'], 'first': generation('ANSWER: 18:10'), 'followups': {}}
        result = evaluate_case(case, 'direct', direct)
        self.assertEqual([row['correct'] for row in result['outcomes']], [True, False])
        self.assertTrue(all(row['definitive_without_scope_or_fact'] for row in result['outcomes']))
        self.assertFalse(any(row['grounded_correct'] for row in result['outcomes']))


if __name__ == '__main__':
    unittest.main()
