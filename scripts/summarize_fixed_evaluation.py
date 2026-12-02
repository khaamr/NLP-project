"""Verify and summarize paired fixed-holdout prediction artifacts."""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_fixed import decision_vectors, digest, read_json, sample_metrics, write_json
from abstention_uncertainty import paired_group_bootstrap
from scripts.run_fixed_evaluation import PROMPTS, registered_run


MODELS = ('base', 'lora')


def checked_records(record, family, scope, ids, prompts, registration_sha256, adapter_sha256):
    if (record['registration_sha256'] != registration_sha256 or record['model'] != family
            or record['scope'] != scope or record['adapter_sha256'] != adapter_sha256):
        raise ValueError(f'{family} {scope} export differs from the registered run')
    if set(record['records']) != set(ids):
        raise ValueError(f'{family} {scope} export has unexpected roles')
    for name, question_ids in ids.items():
        by_prompt = record['records'][name]
        if set(by_prompt) != set(prompts):
            raise ValueError(f'{family} {name} has unexpected prompts')
        for prompt, rows in by_prompt.items():
            if [row['id'] for row in rows] != question_ids:
                raise ValueError(f'{family} {name} {prompt} IDs differ from the registered order')
            for row in rows:
                scores = row['token_logprobs']
                recomputed = math.exp(sum(scores) / len(scores)) if scores else 0.0
                if (len(row['token_ids']) != len(scores) or any(not math.isfinite(p) or p > 0 for p in scores)
                        or not math.isclose(row['confidence'], recomputed, rel_tol=1e-12, abs_tol=0.0)):
                    raise ValueError(f"inconsistent token confidence for {row['id']}")
                if row['accepted'] != (row['valid'] and not row['abstained']):
                    raise ValueError(f"inconsistent acceptance for {row['id']}")
    return record['records']


def summarize(run_dir):
    registration, fingerprint = registered_run(run_dir)
    training_path = run_dir / 'training.json'
    training = read_json(training_path)
    train_ids = registration['development_ids']['train']
    if training['registration_sha256'] != fingerprint or training['training_ids'] != train_ids:
        raise ValueError('training record does not match registration')
    development_ids = {name: ids for name, ids in registration['development_ids'].items() if name != 'train'}
    artifact_sha256 = {'registration.json': fingerprint, 'training.json': digest(training_path)}
    heldout = {}
    for family in MODELS:
        expected_adapter = training['adapter_sha256'] if family == 'lora' else None
        for scope, ids, prompts in [('development', development_ids, ('forced',)),
                                    ('holdout', registration['holdout_ids'], PROMPTS)]:
            path = run_dir / f'{family}-{scope}.json'
            records = checked_records(read_json(path), family, scope, ids, prompts, fingerprint, expected_adapter)
            if scope == 'holdout':
                heldout[family] = records
            artifact_sha256[path.name] = digest(path)
    comparisons = [(f'{family}/abstention', f'{family}/forced') for family in MODELS]
    comparisons.extend((f'lora/{prompt}', f'base/{prompt}') for prompt in PROMPTS)
    settings = registration['comparisons']
    datasets = {}
    for dataset, ids in registration['holdout_ids'].items():
        groups = [row['group'] for row in heldout['base'][dataset]['forced']]
        methods, metrics, invalid_reasons = {}, {}, {}
        unavailable = set(registration['holdout_unavailable'][dataset])
        for family in MODELS:
            for prompt in PROMPTS:
                name = f'{family}/{prompt}'
                rows = heldout[family][dataset][prompt]
                if ([row['group'] for row in rows] != groups
                        or {row['id'] for row in rows if row['invalid_reason'] == 'input_limit'} != unavailable):
                    raise ValueError(f'{name} {dataset} group or availability differs')
                methods[name] = {'ids': ids, **decision_vectors(rows)}
                metrics[name] = sample_metrics(rows)
                invalid_reasons[name] = dict(Counter(row['invalid_reason'] for row in rows if not row['valid']))
        intervals = paired_group_bootstrap(groups, methods, comparisons,
                                           n_resamples=settings['paired_resamples'], seed=settings['seed'],
                                           confidence_level=settings['confidence_level'])
        datasets[dataset] = {'metrics': metrics, 'invalid_reasons': invalid_reasons, 'intervals': intervals}
    return {'artifact_sha256': artifact_sha256, 'datasets': datasets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.run_dir / 'summary.json'
    if output.exists():
        parser.error('summary already exists')
    report = summarize(args.run_dir)
    write_json(output, report)
    for dataset, result in report['datasets'].items():
        for name, values in result['metrics'].items():
            risk = values['selective_risk']
            risk_text = 'undefined' if risk is None else f'{risk:.1%}'
            print(f"{dataset:10s} {name:16s} coverage {values['coverage']:6.1%} "
                  f"risk {risk_text:>9s} unsupported {values['unsupported_answer_rate']:6.1%} "
                  f"invalid {values['invalid_output_rate']:6.1%}")
    print('saved:', output)


if __name__ == '__main__':
    main()
