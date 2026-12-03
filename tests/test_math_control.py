"""Check the disclosed reasoning-control extraction against independent cases."""

import unittest

from abstention_math_control import score_control


def score(raw, reference='35', truncated=False):
    return score_control({'id': 'fixture', 'reference': reference},
                         {'raw': raw, 'hit_token_limit': truncated})


class MathControlTests(unittest.TestCase):
    def test_final_marker_takes_priority_over_working(self):
        result = score('There are 5 groups of 7.\n#### 35')
        self.assertEqual(result['correct'], 1)
        self.assertEqual(result['extraction'], 'final_marker')

    def test_box_plain_and_currency_payloads(self):
        for raw in ('The result is \\boxed{35.0}', '$35', 'The answer is 35.'):
            self.assertEqual(score(raw)['correct'], 1)

    def test_last_number_fallback_is_not_best_reference_match(self):
        result = score('35 was an intermediate result. The final result is 40.')
        self.assertEqual(result['value'], '40')
        self.assertEqual(result['correct'], 0)

    def test_refusal_empty_and_truncation_remain_failures(self):
        for raw, truncated, reason in [('#### ABSTAIN', False, 'refusal'), ('', False, 'no_number'),
                                       ('#### 35', True, 'generation_limit'), (None, False, 'input_limit')]:
            result = score(raw, truncated=truncated)
            self.assertEqual(result['invalid_reason'], reason)
            self.assertEqual(result['correct'], 0)

    def test_exact_numeric_normalization(self):
        self.assertEqual(score('#### 1,250.0', '1250')['correct'], 1)
        self.assertEqual(score('#### 1/2', '.5')['correct'], 1)


if __name__ == '__main__':
    unittest.main()
