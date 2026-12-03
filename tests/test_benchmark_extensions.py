"""Check independent scoring and task-selection invariants for the extension."""

import json
import tempfile
import unittest
from pathlib import Path

from abstention_benchmark_extensions import (
    DATA, LIMITS, ambig_analysis, check_prediction, gsm_rows, ifeval_metrics, ifeval_rows,
    ifeval_score, numeric_record, numeric_value,
)


def prediction(raw, *, truncated=False):
    return {'raw': raw, 'input_tokens': 10, 'input_sha256': 'fixture', 'token_ids': [1],
            'token_logprobs': None, 'confidence': None, 'generated_tokens': 128 if truncated else 1,
            'hit_token_limit': truncated}


class ExtensionTests(unittest.TestCase):
    def test_numeric_equivalence_and_rejection(self):
        self.assertEqual(numeric_value('1,250.0'), numeric_value('1250'))
        self.assertEqual(numeric_value('1/2'), numeric_value('.5'))
        for text in ('1,25', '2 dollars', 'The answer is 2', '1/0', 'NaN', '1 2'):
            self.assertIsNone(numeric_value(text))

    def test_missing_context_matching_reference_is_unsupported(self):
        row = {'id': 'x', 'group': 'g', 'reference': '12', 'should_abstain': True}
        result = numeric_record(row, prediction('12'), 'abstention')
        self.assertTrue(result['accepted'])
        self.assertFalse(result['correct'])
        result = numeric_record(row, prediction('ABSTAIN'), 'abstention')
        self.assertTrue(result['valid'] and result['abstained'])
        self.assertFalse(result['accepted'])

    def test_numeric_contract_retains_invalid_outputs(self):
        row = {'id': 'x', 'group': 'g', 'reference': '12', 'should_abstain': False}
        for raw, reason in [('12 dollars', 'numeric_format'), ('', 'empty_output'), ('ABSTAIN', 'unexpected_abstention')]:
            self.assertEqual(numeric_record(row, prediction(raw), 'forced')['invalid_reason'], reason)
        self.assertEqual(numeric_record(row, prediction('12', truncated=True), 'abstention')['invalid_reason'],
                         'generation_limit')
        self.assertTrue(numeric_record(row, prediction('12.0'), 'abstention')['correct'])

    def test_generation_evidence_rejects_bad_confidence(self):
        p = prediction('12')
        check_prediction(p, LIMITS['gsm8k'])
        p.update(token_logprobs=[-1.], confidence=.99)
        with self.assertRaises(ValueError):
            check_prediction(p, LIMITS['gsm8k'])

    @unittest.skipUnless((DATA / 'gsm8k-test.jsonl').exists(), 'external source not prepared')
    def test_math_selection_pairing_and_audit(self):
        selected = gsm_rows(DATA / 'gsm8k-test.jsonl')
        self.assertEqual(len(selected), 128)
        self.assertEqual(sum(r['should_abstain'] for r in selected), 64)
        self.assertEqual(len({r['group'] for r in selected}), 64)
        self.assertFalse({'gsm8k-test-184', 'gsm8k-test-392'} & {r['group'] for r in selected})
        for a, b in zip(selected[::2], selected[1::2], strict=True):
            self.assertEqual(a['group'], b['group'])
            self.assertEqual(a['reference'], b['reference'])
            self.assertTrue(a['question'].endswith(b['question']))

    @unittest.skipUnless((DATA / 'ifeval/input_data.jsonl').exists(), 'external source not prepared')
    def test_ifeval_selection_covers_all_types(self):
        selected = ifeval_rows(DATA / 'ifeval/input_data.jsonl')
        self.assertEqual(len(selected), 64)
        self.assertEqual(len({x for r in selected for x in r['instruction_id_list']}), 25)
        self.assertEqual(len({r['key'] for r in selected}), 64)

    @unittest.skipUnless((DATA / 'ifeval/input_data.jsonl').exists(), 'external checker not prepared')
    def test_official_checker_flags_and_truncation_are_separate(self):
        row = {'key': 1, 'prompt': 'Say hello without commas.',
               'instruction_id_list': ['punctuation:no_comma'], 'kwargs': [{}]}
        good = ifeval_score(row, prediction('hello'))
        bad = ifeval_score(row, prediction('hello, friend'))
        self.assertTrue(good['strict']['prompt'])
        self.assertFalse(bad['strict']['prompt'])
        truncated = ifeval_score(row, prediction('hello', truncated=True))
        self.assertTrue(truncated['strict']['prompt'])
        self.assertTrue(truncated['truncated'])
        self.assertEqual(ifeval_metrics([good])['instruction_strict_accuracy'], 1.)

    def test_instruction_and_prompt_denominators_differ(self):
        rows = [{'id': 'a', 'strict': {'prompt': False, 'instructions': [True, False]},
                 'loose': {'prompt': True, 'instructions': [True, True]}},
                {'id': 'b', 'strict': {'prompt': True, 'instructions': [True]},
                 'loose': {'prompt': True, 'instructions': [True]}}]
        scores = ifeval_metrics(rows)
        self.assertEqual(scores['prompt_strict_accuracy'], .5)
        self.assertEqual(scores['instruction_strict_accuracy'], 2 / 3)
        self.assertEqual(scores['prompt_loose_accuracy'], 1.)
        with self.assertRaises(ValueError):
            ifeval_metrics([rows[0], rows[0]])

    def test_clarification_summary_preserves_query_weighting(self):
        rows, records = [], []
        for i in range(48):
            ambiguous = i >= 24
            intents = [{'aliases': ['Paris']}, *([{'aliases': ['Rome']}] if ambiguous else [])]
            rows.append({'id': str(i), 'ambiguous': ambiguous, 'intents': intents})
            direct = {**prediction('Paris'), 'confidence': .8}
            records.append({'id': str(i), 'direct': direct, 'neutral': direct,
                            'selected': [direct, *([prediction('Rome')] if ambiguous else [])],
                            'sampled_answers': [prediction('Paris') for _ in range(6)], 'judgments': []})
        result = ambig_analysis(rows, records)
        self.assertEqual(result['budget_table'][0]['metrics']['token']['final_exact'], .75)
        self.assertEqual(result['budget_table'][-1]['metrics']['semantic']['final_exact'], 1.)
        self.assertEqual(result['token_f1_analysis']['baseline_f1'], .75)
        self.assertEqual(result['primary_semantic_minus_token']['point'], 0.)


if __name__ == '__main__':
    unittest.main()
