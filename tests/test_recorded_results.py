import json
import sys
import unittest
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from abstention_core import decision_metrics,risk_coverage


class RecordedResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record=json.loads((root/'results/small_comparison.json').read_text())

    def test_no_selected_question_overlap(self):
        manifests=self.record['manifests']
        names=['train','tune','calibrate','policy','squad','ambiguity']
        for i,a in enumerate(names):
            for b in names[i+1:]:
                self.assertFalse(set(manifests[a]['selected_ids'])&set(manifests[b]['selected_ids']))

    def test_recompute_retained_metrics(self):
        for key in ['base_squad','lora_squad','base_ambiguity','lora_ambiguity']:
            result=self.record[key]
            y=result['evaluation_correct']
            z=result['evaluation_should_abstain']
            predictions=result['predictions']['evaluation']
            valid=[p['valid'] for p in predictions]
            forced=np.array([p['valid'] and not p['abstained'] for p in predictions])
            self.assertEqual(decision_metrics(y,forced,z,valid),result['policies']['forced_prompt'])
            for name,p in result['evaluation_confidence'].items():
                t=result['calibration'][name]['threshold']
                accepted=(np.asarray(p)>=(float('inf') if t is None else t))&forced
                self.assertEqual(decision_metrics(y,accepted,z,valid),result['policies'][name])
                self.assertAlmostEqual(risk_coverage(y,p)['aurc'],result['calibration'][name]['aurc'])

    def test_transfer_uses_same_fitted_thresholds(self):
        for family in ['base','lora']:
            for policy in ['confidence','adaptive']:
                squad=self.record[family+'_squad']['calibration'][policy]
                ambiguity=self.record[family+'_ambiguity']['calibration'][policy]
                self.assertEqual(squad['temperature'],ambiguity['temperature'])
                self.assertEqual(squad['threshold'],ambiguity['threshold'])

    def test_same_evaluation_ids_across_models(self):
        for dataset in ['squad','ambiguity']:
            self.assertEqual(self.record['base_'+dataset]['evaluation_ids'],
                             self.record['lora_'+dataset]['evaluation_ids'])

    def test_training_record_matches_actual_sample(self):
        self.assertEqual(len(self.record['manifests']['train']['selected_ids']),64)
        self.assertEqual(self.record['training']['optimizer_steps'],8)
        self.assertEqual(len(self.record['training']['losses']),8)
        self.assertTrue(np.isfinite(self.record['training']['losses']).all())


if __name__=='__main__':
    unittest.main()
