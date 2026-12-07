"""CPU checks for preference labels, completion scoring and paired evaluation."""

import importlib.util
import math
import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.run_preference_extension import (common_curves, completion_logprob, curve, dpo_loss,
                                             metrics, optimize, outcomes, paired_intervals, preference_pair,
                                             matched_coverage, collect_chunks, mining_diagnostics, bbh_sensitivity_ids,
                                             write_json)


def row(qid='q', abstain=False):
    return {'id': qid, 'should_abstain': abstain, 'answers': [] if abstain else ['Paris']}


def pred(qid='q', abstain=False, raw='Paris', valid=True, correct=False, confidence=0.8):
    return {'id': qid, 'should_abstain': abstain, 'raw': raw, 'valid': valid,
            'abstained': raw == 'ABSTAIN', 'accepted': valid and raw != 'ABSTAIN',
            'correct': int(correct), 'confidence': confidence}


class PreferenceTests(unittest.TestCase):
    def test_only_abstention_errors_make_pairs(self):
        p = preference_pair(row(), pred(raw='ABSTAIN'))
        self.assertEqual(p, {'id': 'q', 'chosen': 'Paris', 'rejected': 'ABSTAIN', 'kind': 'unnecessary_abstention'})
        p = preference_pair(row(abstain=True), pred(abstain=True, raw='Paris'))
        self.assertEqual(p, {'id': 'q', 'chosen': 'ABSTAIN', 'rejected': 'Paris', 'kind': 'unsupported_answer'})
        self.assertIsNone(preference_pair(row(), pred(raw='Lyon')))
        self.assertIsNone(preference_pair(row(abstain=True), pred(abstain=True, raw='ABSTAIN')))
        self.assertIsNone(preference_pair(row(), pred(raw='ABSTAIN', valid=False)))
        with self.assertRaises(ValueError):
            preference_pair(row(), pred(qid='different'))

    def test_invalid_is_failure_and_zero_coverage_is_undefined(self):
        records = [pred(qid='a', raw='ABSTAIN'), pred(qid='b', abstain=True, raw='ABSTAIN', valid=False)]
        self.assertEqual(outcomes(records).tolist(), [0, 0])
        self.assertEqual(metrics(records)['balanced_score'], 0.0)
        self.assertIsNone(metrics(records)['selective_risk'])
        self.assertIsNone(curve(records)['aurc_conditional'])

    def test_risk_curve_tracks_eligibility(self):
        records = [pred(qid='a', correct=True, confidence=0.9),
                   pred(qid='b', abstain=True, confidence=0.8), pred(qid='c', raw='ABSTAIN')]
        result = curve(records)
        self.assertEqual(result['eligible'], 2)
        self.assertAlmostEqual(result['coverage'][-1], 2/3)
        self.assertAlmostEqual(result['aurc_conditional'], 0.25)
        other = [pred(qid='a', correct=True), pred(qid='b', abstain=True, raw='ABSTAIN'), pred(qid='c')]
        common = common_curves({'first': records, 'second': other})
        self.assertEqual(common['common_eligible'], 1)
        self.assertEqual(common['curves']['first']['aurc_conditional'], 0.0)

    def test_matched_coverage_respects_ties_and_denominator(self):
        a = curve([pred(qid='a', correct=True, confidence=.9), pred(qid='b', confidence=.8),
                   pred(qid='c', confidence=.8)])
        b = curve([pred(qid='a', confidence=.9), pred(qid='b', correct=True, confidence=.8),
                   pred(qid='c', confidence=.7)])
        result = matched_coverage({'dpo': a, 'sft': b})['sft']
        self.assertEqual([r['answered'] for r in result], [1, 3])
        self.assertEqual(result[0]['risk_difference'], -1.)
        self.assertAlmostEqual(result[-1]['risk_difference'], 0.)

    def test_mining_diagnostics_counts_each_class(self):
        records = [pred(qid='a', correct=True), pred(qid='b', raw='ABSTAIN'),
                   pred(qid='c', abstain=True), pred(qid='d', abstain=True, valid=False)]
        self.assertEqual(mining_diagnostics(records), {'answerable': {'correct_answer': 1, 'abstain': 1},
                         'unanswerable': {'wrong_or_unsupported_answer': 1, 'invalid': 1}})

    def test_chunk_resume_and_registration_guard(self):
        rows = [row(str(i)) for i in range(33)]
        def generate(model, tokenizer, subset, prompt, builder, decoding):
            return [pred(qid=r['id']) for r in subset]
        with TemporaryDirectory() as temp, patch('scripts.run_preference_extension.generate_sample', side_effect=generate) as gen, patch('scripts.run_preference_extension.replay_row_with_prompt'):
            folder = Path(temp)
            result = collect_chunks(None, None, rows, 'forced', folder, {'method': 'base'})
            self.assertEqual(gen.call_count, 2)
            self.assertEqual(result, collect_chunks(None, None, rows, 'forced', folder, {'method': 'base'}))
            self.assertEqual(gen.call_count, 2)
            with self.assertRaises(ValueError):
                collect_chunks(None, None, rows, 'forced', folder, {'method': 'different'})
            with self.assertRaises(FileExistsError):
                write_json(folder/'00000.json', {})

    def test_bbh_sensitivity_respects_registered_audit(self):
        from scripts.run_preference_extension import BBH_AUDIT, ROOT, read_json
        audit = read_json(ROOT/BBH_AUDIT)
        rows = [{'id': qid} for section in audit['sections'].values() for qid in section['ids']]
        with patch('scripts.run_preference_extension.sentence_group', side_effect=lambda r: audit['templates'][r['id']]):
            self.assertEqual(set(bbh_sensitivity_ids(rows)), set(audit['sections']['new_templates']['ids']))

    def test_paired_balanced_score_averages_seeds_before_resampling(self):
        rows = [{**row(qid='a'), 'group':'g1'}, {**row(qid='b', abstain=True), 'group':'g1'},
                {**row(qid='c'), 'group':'g2'}, {**row(qid='d', abstain=True), 'group':'g2'}]
        perfect = [pred(qid='a', correct=True), pred(qid='b', abstain=True, raw='ABSTAIN'),
                   pred(qid='c', correct=True), pred(qid='d', abstain=True, raw='ABSTAIN')]
        refusal = [pred(qid='a', raw='ABSTAIN'), pred(qid='b', abstain=True, raw='ABSTAIN'),
                   pred(qid='c', raw='ABSTAIN'), pred(qid='d', abstain=True, raw='ABSTAIN')]
        intervals = paired_intervals(rows, {'dpo':[perfect, refusal]}, [('dpo','always_abstain')], group_field='group')
        interval = intervals['dpo_minus_always_abstain']
        self.assertEqual([interval[k] for k in ('point','lower','upper')], [0.25, 0.25, 0.25])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch checks')
class DPOTests(unittest.TestCase):
    def test_reference_equality_and_gradient_sign(self):
        import torch

        chosen = torch.tensor(-3.0, requires_grad=True)
        rejected = torch.tensor(-5.0, requires_grad=True)
        loss = dpo_loss(chosen, rejected, -3.0, -5.0)
        self.assertAlmostEqual(float(loss.detach()), math.log(2), places=6)
        loss.backward()
        self.assertAlmostEqual(float(chosen.grad), -0.05, places=6)
        self.assertAlmostEqual(float(rejected.grad), 0.05, places=6)
        self.assertLess(float(dpo_loss(torch.tensor(-2.0), torch.tensor(-5.0), -3.0, -5.0)), math.log(2))

    def test_completion_logits_exclude_prompt_and_include_eos(self):
        import torch
        import torch.nn.functional as F

        class FakeModel:
            device = 'cpu'

            def __call__(self, input_ids, use_cache, logits_to_keep):
                self.inputs = input_ids.tolist()
                self.keep = logits_to_keep
                logits = torch.tensor([[[9., 0., 0., 0.], [0., 9., 0., 0.],
                                        [0., 0., 9., 0.], [0., 0., 0., 9.]]])
                return SimpleNamespace(logits=logits[:, -logits_to_keep:])

        model = FakeModel()
        actual = completion_logprob(model, ([0, 1, 0], [2, 3]))
        expected = -F.cross_entropy(torch.tensor([[0.,0.,9.,0.],[0.,0.,0.,9.]]), torch.tensor([2,3]), reduction='sum')
        self.assertEqual(model.inputs, [[0, 1, 0, 2]])
        self.assertEqual(model.keep, 2)
        self.assertTrue(torch.equal(actual, expected))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch', 'transformers', 'peft')),
                     'optional Transformers/PEFT integration smoke test')
class TinyModelTests(unittest.TestCase):
    def test_qwen_lora_completion_and_dpo_step(self):
        import torch
        import torch.nn.functional as F
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from peft import get_peft_model, LoraConfig, TaskType

        torch.manual_seed(42)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=64, attention_dropout=0.0,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0)
        model = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(task_type=TaskType.CAUSAL_LM,
                               r=4, lora_alpha=8, target_modules=['q_proj','v_proj'], lora_dropout=0.05))
        model.eval()
        chosen, rejected = ([1, 4, 5], [6, 2]), ([1, 4, 5], [7, 2])
        with torch.no_grad():
            all_logits = model(input_ids=torch.tensor([[1,4,5,6,2]]), use_cache=False).logits[0]
            expected = -F.cross_entropy(all_logits[2:4], torch.tensor([6,2]), reduction='sum')
            ref_chosen = completion_logprob(model, chosen)
            ref_rejected = completion_logprob(model, rejected)
            self.assertTrue(torch.allclose(expected, ref_chosen, atol=1e-5, rtol=1e-5))
        before = {name: p.detach().clone() for name,p in model.named_parameters()}
        training = optimize(model, [{'chosen':chosen, 'rejected':rejected,
                                     'ref_chosen':float(ref_chosen), 'ref_rejected':float(ref_rejected)}],
                            seed=42, mode='dpo', lr=1e-3)
        self.assertEqual(training['optimizer_steps'], 1)
        self.assertAlmostEqual(training['losses'][0], math.log(2), places=4)
        changed = [name for name,p in model.named_parameters() if not torch.equal(before[name],p)]
        self.assertTrue(changed)
        self.assertTrue(all('lora_' in name for name in changed))


if __name__ == '__main__':
    unittest.main()
