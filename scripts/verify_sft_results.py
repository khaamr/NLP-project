"""Replay saved SFT scores, split checks and paired intervals without inference."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from abstention_core import load_squad, load_bbh_disambiguation, split_context_groups, parse_response, risk_coverage
from abstention_fixed import sample_metrics, score_prediction
from sklearn.metrics import roc_auc_score

run = root / 'results/runs/sft-robustness-v1'
scaling = run / 'training_scaling_v1'
final = scaling / 'independent_evaluation'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    if actual is None or expected is None:
        assert actual is expected, (actual, expected)
    else:
        assert math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10), (actual, expected)


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify(data_dir=None):
    config = read(run / 'experiment_config.json')
    protocol = read(scaling / 'protocol.json')
    final_protocol = read(final / 'protocol.json')
    selection = read(scaling / 'selected_config.json')
    assert digest(root / 'results/runs/prompting-lora-v1/registration.json') == config['original_registration_sha256']
    assert digest(scaling / 'protocol.json') == selection['protocol_sha256'] == final_protocol['parent_protocol_sha256']
    assert digest(scaling / 'selected_config.json') == final_protocol['selection_sha256']
    assert protocol['fresh_test_ids'] == final_protocol['test_ids']
    sets = {int(n): set(ids) for n, ids in protocol['training_ids'].items()}
    assert all(len(sets[n]) == n for n in (256, 512, 1024))
    assert sets[256] < sets[512] < sets[1024]
    assert protocol['training_ids']['256'] == config['development_ids']['train']
    assert sets[1024].isdisjoint(set(final_protocol['test_ids']))
    for role in ('tune', 'calibrate', 'policy'):
        assert sets[1024].isdisjoint(config['development_ids'][role])
    records_total, evaluations = 0, 0
    all_records, group_scores = {}, {}
    refs = None
    if data_dir:
        provenance = read(root / 'planning/data_provenance.json')
        for item in provenance:
            if item['file'] != 'official_squad_evaluate.py':
                assert digest(data_dir / item['file']) == item['sha256']
        train = load_squad(data_dir / 'train-v2.0.json')
        dev = load_squad(data_dir / 'dev-v2.0.json')
        bbh = load_bbh_disambiguation(data_dir / 'disambiguation_qa.json')
        assert (len(train), len(dev), len(bbh)) == (130319, 11873, 250)
        refs = {r['id']: r for r in train + dev + bbh}
        partitions = split_context_groups(train, seed=42)
        train_ids = {r['id'] for r in partitions['train']}
        assert sets[1024] <= train_ids
        for role in ('tune', 'calibrate', 'policy'):
            assert set(config['development_ids'][role]) <= {r['id'] for r in partitions[role]}
        fresh_groups = {refs[q]['group'] for q in final_protocol['test_ids']}
        assert fresh_groups == set(protocol['fresh_test_groups'])
        assert fresh_groups.isdisjoint({r['group'] for r in train})
        assert fresh_groups.isdisjoint({refs[q]['group'] for q in config['holdout_ids']['squad']})
        for n in (256, 512, 1024):
            assert Counter(refs[q]['should_abstain'] for q in sets[n]) == {False: 161*n//256, True: 95*n//256}
    jobs = []
    for name in ['base', 'seed_42', 'seed_43', 'seed_44']:
        for dataset in ('squad', 'ambiguity'):
            for prompt in ('forced', 'abstention'):
                jobs.append((run / name / f'{dataset}_{prompt}.json', config['holdout_ids'][dataset], prompt, None))
    for name in ['base'] + [r['name'] for r in protocol['configs']]:
        for prompt in ('forced', 'abstention'):
            jobs.append((scaling / name / f'development_{prompt}.json', protocol['selection_ids'], prompt, digest(scaling/'protocol.json')))
    for item in final_protocol['runs']:
        jobs.append((final / item['name'] / 'test_abstention.json', final_protocol['test_ids'], 'abstention', digest(final/'protocol.json')))
    for path, ids, prompt, expected_hash in jobs:
        saved = read(path)
        if expected_hash is not None:
            assert saved['protocol_sha256'] == expected_hash
        rows = saved['records']
        assert [r['id'] for r in rows] == ids and len(ids) == len(set(ids))
        for row in rows:
            scores = row['token_logprobs']
            close(math.exp(sum(scores)/len(scores)) if scores else 0., row['confidence'])
            if refs is not None:
                parsed = parse_response(row['raw']) if row['raw'] is not None else {'answer':'', 'abstained':False, 'valid':False}
                candidate = {**row, **parsed}
                if row['hit_token_limit']:
                    candidate['valid'] = False
                rescored = score_prediction(refs[row['id']], candidate, prompt)
                for field in ('answer','abstained','valid','accepted','correct','should_abstain','invalid_reason','group','dataset','token_f1'):
                    assert rescored.get(field) == row.get(field), (path, row['id'], field)
        metrics = sample_metrics(rows)
        answerable = [r for r in rows if not r['should_abstain']]
        metrics['answerable_accuracy'] = sum(r['correct'] for r in answerable) / len(answerable)
        metrics['balanced_score'] = (metrics['answerable_accuracy'] + metrics['abstention_recall']) / 2
        for field, value in metrics.items():
            if field in saved['metrics']:
                close(value, saved['metrics'][field])
        all_records[path] = rows
        if path.parent.parent == final:
            grouped = {}
            for row in rows:
                grouped.setdefault(row['group'], []).append(row)
            groups = sorted(grouped)
            assert groups == sorted(protocol['fresh_test_groups']) and len(groups) == 256
            vectors = {field: [] for field in ('balanced_score','answerable_accuracy','unsupported_answer_rate','coverage')}
            for group in groups:
                a, z = sorted(grouped[group], key=lambda r:r['should_abstain'])
                assert not a['should_abstain'] and z['should_abstain'] and len(grouped[group]) == 2
                correct = int(a['valid'] and a['accepted'] and a['correct'])
                abstain = int(z['valid'] and not z['accepted'])
                vectors['balanced_score'].append((correct+abstain)/2)
                vectors['answerable_accuracy'].append(correct)
                vectors['unsupported_answer_rate'].append(int(z['accepted']))
                vectors['coverage'].append((int(a['accepted'])+int(z['accepted']))/2)
            group_scores[path.parent.name] = {k:np.asarray(v) for k,v in vectors.items()}
        records_total += len(rows)
        evaluations += 1
    assert (evaluations, records_total) == (35, 6400)
    development = csv_rows(scaling/'development_metrics.csv')
    chosen = sorted([r for r in development if r['prompt']=='abstention' and r['configuration']!='base'], key=lambda r:(-float(r['balanced_score']), int(r['optimizer_updates']),r['configuration']))[0]
    assert chosen['configuration'] == selection['selected_configuration']
    close(chosen['balanced_score'], selection['development_balanced_score'])
    def averaged(n, field):
        return np.mean([group_scores[f'n{n}_seed{s}'][field] for s in (42,43,44)], axis=0)
    indices = np.random.default_rng(42).integers(0,256,size=(5000,256))
    for r in csv_rows(final/'paired_context_bootstrap.csv'):
        field = r['metric']
        other = averaged(256,field) if r['comparison']=='512 vs 256' else group_scores['base'][field]
        diff = averaged(512,field) - other
        lo, hi = np.quantile(diff[indices].mean(axis=1), [.025,.975])
        close(diff.mean(),r['difference']); close(lo,r['ci_lower']); close(hi,r['ci_upper'])
    for r in csv_rows(final/'always_abstain_comparison.csv'):
        diff = averaged(int(r['training_examples']),'balanced_score')-.5
        lo, hi = np.quantile(diff[indices].mean(axis=1), [.025,.975])
        close(diff.mean(),r['difference']); close(lo,r['ci_lower']); close(hi,r['ci_upper'])
    for r in csv_rows(run/'confidence_robustness_metrics.csv'):
        eligible = [v for v in all_records[run/r['run']/f"{r['dataset']}_forced.json"] if v['accepted'] and v['valid']]
        y = np.array([v['correct'] for v in eligible]); p = np.array([v['confidence'] for v in eligible]); z = np.array([v['should_abstain'] for v in eligible])
        close(roc_auc_score(y,p),r['correctness_auroc']); close(roc_auc_score(z,-p),r['abstention_auroc']); close(risk_coverage(y,p)['aurc'],r['conditional_aurc'])
    training = sorted(run.rglob('training.json'))
    assert len(training)==9
    for path in training:
        t=read(path)
        assert t['trainable_parameters']==540672 and len(t['losses'])==t['optimizer_steps'] and np.isfinite(t['losses']).all()
        assert digest(path.parent/'adapter/adapter_config.json')==t['adapter_sha256']['adapter_config.json']
    return {'evaluations':evaluations,'predictions':records_total,'training_records':len(training),'reference_rescoring':data_dir is not None,'bootstrap_and_confidence':'matched'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.data_dir),indent=2))
