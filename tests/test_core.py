import math
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from abstention_core import *


class CorrectnessTests(unittest.TestCase):
    def test_official_style_scoring(self):
        self.assertEqual(exact_match('The blue car!', ['blue car']),1)
        self.assertEqual(token_f1('blue blue car', ['blue car']),.8)
        self.assertEqual(token_f1('', []),1)
        self.assertEqual(token_f1('wrong', []),0)
        self.assertEqual(exact_match('Rome',['Paris','Rome']),1)

    def test_explicit_abstention_only(self):
        self.assertTrue(parse_response(' ABSTAIN\n')['abstained'])
        self.assertFalse(parse_response('I cannot answer')['abstained'])
        self.assertFalse(parse_response('')['valid'])

    def test_invalid_output_is_not_successful_abstention(self):
        result=decision_metrics([0],[0],[1],valid=[0])
        self.assertEqual(result['system_accuracy'],0)
        self.assertEqual(result['invalid_output_rate'],1)
        self.assertEqual(result['abstention_f1'],0)

    def test_metrics_denominators(self):
        result = decision_metrics([1,0,0,1],[1,1,0,0],[0,1,1,0])
        self.assertEqual(result['coverage'],.5)
        self.assertEqual(result['selective_risk'],.5)
        self.assertEqual(result['unsupported_answer_rate'],.5)
        self.assertEqual(result['abstention_f1'],.5)
        self.assertEqual(result['system_accuracy'],.5)

    def test_zero_coverage_is_undefined_risk(self):
        result = decision_metrics([1,0],[0,0],[0,1])
        self.assertIsNone(result['selective_risk'])
        self.assertEqual(result['unsupported_answer_rate'],0)

    def test_absent_unanswerables_is_undefined_proxy(self):
        self.assertIsNone(decision_metrics([1],[1],[0])['unsupported_answer_rate'])

    def test_invalid_vectors(self):
        for y,p in [([],[]),([0],[float('nan')]),([2],[.1]),([1],[1.1]),([1],[.2,.3])]:
            with self.assertRaises(ValueError): checked_vectors(y,p)

    def test_ties_cannot_be_split(self):
        curve = risk_coverage([1,0,1],[.9,.9,.2])
        np.testing.assert_allclose(curve['coverage'],[2/3,1])
        np.testing.assert_allclose(curve['risk'],[.5,1/3])
        self.assertAlmostEqual(curve['aurc'],4/9)
        self.assertTrue(math.isinf(choose_threshold([1,0],[.9,.9],target_risk=0)))

    def test_maximum_feasible_coverage(self):
        threshold=choose_threshold([1,1,0,0],[.9,.8,.7,.6],target_risk=.1)
        self.assertEqual(threshold,.8)

    def test_brier_and_bins_boundaries(self):
        self.assertEqual(brier_score([0,1],[0,1]),0)
        bins,ece=reliability_bins([0,1],[0,1],n_bins=10)
        self.assertEqual(sum(r['count'] for r in bins),2)
        self.assertEqual(ece,0)

    def test_temperature_preserves_order(self):
        probabilities=np.array([.01,.2,.5,.8,.99])
        self.assertTrue(np.all(np.diff(temperature_scale(probabilities,2))>0))
        np.testing.assert_allclose(temperature_scale(probabilities,1),probabilities)
        self.assertIn(fit_temperature([0,0,1,1],[.2,.4,.6,.8]),[.5,1,2,4])

    def test_paired_bootstrap(self):
        result=paired_bootstrap_difference([1,0,1],[1,0,1],repeats=100)
        self.assertEqual((result['difference'],result['lower'],result['upper']),(0,0,0))

    def test_group_splits(self):
        rows=[{'id':str(i),'group':str(i//2)} for i in range(40)]
        splits=split_context_groups(rows)
        self.assertEqual(sum(map(len,splits.values())),40)
        memberships={r['group']:name for name,part in splits.items() for r in part}
        self.assertEqual(len(memberships),20)
        for name,part in splits.items():
            self.assertTrue(all(memberships[r['group']]==name for r in part))
        self.assertEqual(splits,split_context_groups(rows))

    def test_adaptive_confidence(self):
        rows=[{'context':'blue car','answers':['blue'],'should_abstain':False,'dataset':'squad2'} for _ in range(8)]
        predictions=[{'answer':a,'valid':True,'confidence':p} for a,p in
                     [('blue',.9),('red',.1),('blue',.8),('red',.2)]*2]
        estimator=fit_adaptive_correctness(rows,predictions)
        p=estimator.predict_proba(confidence_features(rows,predictions))[:,1]
        self.assertTrue(p[0]>p[1])

    def test_perfect_and_all_wrong_curves(self):
        self.assertEqual(risk_coverage([1,1],[.8,.2])['aurc'],0)
        self.assertEqual(risk_coverage([0,0],[.8,.2])['aurc'],1)

    def test_permutation_invariant_ties(self):
        curve_a=risk_coverage([1,0,1,0],[.9,.9,.5,.5])
        curve_b=risk_coverage([0,1,0,1],[.9,.9,.5,.5])
        np.testing.assert_allclose(curve_a['risk'],curve_b['risk'])


if __name__=='__main__':
    unittest.main()
