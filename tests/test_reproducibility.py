import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from abstention_experiments import eligible_sample

spec=importlib.util.spec_from_file_location('run_research',root/'scripts/run_research.py')
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class TeachingTokenizer:
    eos_token_id=0

    def apply_chat_template(self,messages,**kwargs):
        forced='do not abstain' in messages[0]['content']
        long_prompt='long prompt' in messages[1]['content']
        return 'p'*(12 if forced and long_prompt else 4)

    def __call__(self,text,**kwargs):
        return {'input_ids':list(range(len(text)))}


def row(identifier,answer='x',question='short question'):
    return {'id':identifier,'dataset':'squad2','context':'context',
            'question':question,'answers':[answer],'should_abstain':False}


class ReproducibilityTests(unittest.TestCase):
    def test_training_selection_reserves_target_space(self):
        rows=[row('long-target',answer='x'*20),row('fits')]
        selected,manifest=eligible_sample(rows,TeachingTokenizer(),limit=2,max_input_tokens=8,training=True)
        self.assertEqual([r['id'] for r in selected],['fits'])
        self.assertEqual(manifest['overlength_before_sample_complete'],1)
        self.assertEqual(manifest['length_scope'],'prompt plus target and end token')

    def test_inference_selection_checks_both_prompts(self):
        selected,_=eligible_sample([row('too-long',question='long prompt'),row('fits')],
                                    TeachingTokenizer(),limit=2,max_input_tokens=8)
        self.assertEqual([r['id'] for r in selected],['fits'])

    def test_invalid_sample_limit(self):
        with self.assertRaises(ValueError):
            eligible_sample([row('x')],TeachingTokenizer(),limit=0)

    def test_new_runs_do_not_overwrite_prior_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'run.json'
            runner.save_result({'original':True},path)
            with self.assertRaises(FileExistsError):
                runner.save_result({'original':False},path)
            self.assertEqual(json.loads(path.read_text()),{'original':True})

    def test_default_output_keeps_committed_fixture_separate(self):
        path=runner.default_output_path()
        self.assertEqual(path.parent,root/'results/runs')
        self.assertNotEqual(path,root/'results/small_comparison.json')


if __name__=='__main__':
    unittest.main()
