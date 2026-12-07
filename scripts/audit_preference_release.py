"""CPU replay of the exported preference study without base weights or raw datasets.

Correctness labels are saved evidence, not newly rescored answers. For source-level
replay, use run_preference_extension.py verify with the registered datasets.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abstention_core import parse_response
from abstention_fixed import digest, read_json
from abstention_uncertainty import group_resamples, interval_summary
from scripts.run_preference_extension import (METHODS, SEEDS, checked_adapter, curve,
    matched_coverage, common_curves, metrics, mining_diagnostics, outcomes, paired_intervals)


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
    return a == b


def check_predictions(records, ids, prompt, reference=None):
    assert [r['id'] for r in records] == ids
    assert len(set(ids)) == len(ids)
    for i, r in enumerate(records):
        scores = r['token_logprobs']
        assert len(scores) == len(r['token_ids']) and all(math.isfinite(s) and s <= 0 for s in scores)
        assert math.isclose(math.exp(sum(scores)/len(scores)) if scores else 0., r['confidence'], rel_tol=1e-12)
        p = parse_response(r['raw'])
        assert r['answer'] == p['answer'] and r['abstained'] == p['abstained']
        reason = ('input_limit' if r['raw'] is None else 'generation_limit' if r['hit_token_limit'] else
                  'empty_output' if not p['valid'] else 'unexpected_abstention' if p['abstained'] and prompt == 'forced' else
                  'option_format' if r['dataset'] == 'abstentionbench/big_bench_disambiguate' and not p['abstained'] and p['answer'] not in ('(A)', '(B)') else None)
        assert r['invalid_reason'] == reason and r['valid'] == (reason is None)
        assert r['accepted'] == (r['valid'] and not r['abstained'])
        assert r['correct'] in (0, 1) and (not r['correct'] or (r['accepted'] and not r['should_abstain']))
        if reference is not None:
            assert all(r[k] == reference[i][k] for k in ('id', 'group', 'dataset', 'should_abstain'))


def check_chunks(folder, identity, prompt, records):
    expected = [f'{i:05d}.json' for i in range(0, len(records), 32)]
    assert sorted(p.name for p in folder.glob('*.json')) == expected
    for i, name in enumerate(expected):
        obj = read_json(folder/name)
        assert obj['identity'] == identity and obj['prompt'] == prompt
        assert obj['predictions'] == records[i*32:(i+1)*32]
    return len(expected)


def error_type(r):
    if not r['valid']:
        return 'invalid'
    if r['should_abstain']:
        return 'unsupported_answer' if r['accepted'] else 'justified_abstention'
    if r['abstained']:
        return 'unnecessary_abstention'
    return 'correct_answer' if r['correct'] else 'wrong_answer'


def run_audit(root, out):
    root, out = Path(root), Path(out)
    reg = read_json(root/'registration.json')
    fingerprint = digest(root/'registration.json')
    assert all(digest(ROOT/name) == h for name, h in reg['code_sha256'].items())
    assert reg['data_sha256'] == {x['file']: x['sha256'] for x in read_json(ROOT/'planning/data_provenance.json') if x['file'] != 'official_squad_evaluate.py'}
    assert len(set(reg['sft_ids'])) == len(set(reg['mining_ids'])) == 512
    sets = [set(reg['sft_ids']), set(reg['mining_ids']), *map(set, reg['evaluation'].values())]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    assert len(reg['bbh_sensitivity_ids']) == 98
    sensitivity = set(reg['bbh_sensitivity_ids'])
    template = read_json(ROOT/'results/runs/bbh-template-sensitivity-v1/audit.json')['templates']
    historical = read_json(ROOT/'results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation/base/test_abstention.json')['records']
    models, summaries, pair_rows, transitions, aurc_rows, effects = {}, {}, [], [], [], []
    checks = Counter()
    references = {}
    for size in ('0.5b', '1.5b'):
        folder = root/size
        summary = read_json(folder/'summary.json')
        summaries[size] = summary
        assert summary['seeds'] == list(SEEDS) and summary['registration_sha256'] == fingerprint
        for name, h in summary['source_sha256'].items():
            assert digest(root/name) == h
            checks['summary_source_hashes'] += 1
        pf = read_json(folder/'preflight.json')
        assert pf['registration_sha256'] == fingerprint
        assert math.isclose(pf['dpo']['losses'][0], math.log(2), abs_tol=1e-6)
        assert max(pf['prompt_max_tokens'].values()) <= 2048 and pf['train_max_tokens'] <= 2048
        saved = {'base': [], **{m: [] for m in METHODS[1:]}}
        for seed in (None, *SEEDS):
            sf = folder if seed is None else folder/f'seed-{seed}'
            if seed is not None:
                parent = checked_adapter(sf/'sft', fingerprint, 'sft', seed, 512)
                mine = read_json(sf/'mining.json')
                assert mine['registration_sha256'] == fingerprint and mine['parent_adapter_sha256'] == parent
                preds = mine['predictions']
                check_predictions(preds, reg['mining_ids'], 'abstention', references.get('mining'))
                references.setdefault('mining', preds)
                checks['mining_predictions'] += len(preds)
                checks['generation_chunks'] += check_chunks(sf/'mining_chunks', {'registration': fingerprint, 'adapter': parent}, 'abstention', preds)
                assert mine['diagnostics'] == mining_diagnostics(preds)
                assert mine['pair_counts'] == dict(Counter(p['kind'] for p in mine['pairs']))
                candidates = [r for r in preds if r['valid'] and ((r['should_abstain'] and r['accepted']) or (not r['should_abstain'] and r['abstained']))]
                assert [p['id'] for p in mine['pairs']] == [r['id'] for r in candidates]
                for p, r in zip(mine['pairs'], candidates):
                    assert p['rejected'] == r['raw'].strip() and p['chosen'].strip()
                    assert p['kind'] == ('unsupported_answer' if r['should_abstain'] else 'unnecessary_abstention')
                    assert (p['chosen'] == 'ABSTAIN') == r['should_abstain']
                    assert all(math.isfinite(p[k]) and p[k] <= 0 for k in ('ref_chosen','ref_rejected'))
                checks['preference_pairs'] += len(candidates)
                pair_rows.append({'model': size, 'seed': seed, **mine['pair_counts'], 'pairs': len(candidates), 'optimizer_steps': math.ceil(len(candidates)/8)})
                hashes = {'sft': parent}
                for mode in ('continued_sft', 'dpo'):
                    hashes[mode] = checked_adapter(sf/mode, fingerprint, mode, seed, len(candidates), parent, digest(sf/'mining.json'))
                assert math.isclose(read_json(sf/'dpo/training.json')['losses'][0], math.log(2), abs_tol=1e-6)
                checks['adapters'] += 3
                checks['adapter_hashes'] += 6
                assert summary['training_runs'][str(seed)] == {'pair_counts': mine['pair_counts'], 'pairs': len(candidates), 'diagnostics': mine['diagnostics'], 'training': {m: read_json(sf/m/'training.json') for m in METHODS[1:]}}
            else:
                hashes = {'base': None}
            for method, h in hashes.items():
                rec = read_json(sf/f'{method}.json')
                assert rec['method'] == method and rec['registration_sha256'] == fingerprint and rec['adapter_sha256'] == h
                for ds, ids in reg['evaluation'].items():
                    for prompt in ('abstention','forced') if ds == 'squad' else ('abstention',):
                        records = rec['records'][ds][prompt]
                        check_predictions(records, ids, prompt, historical if ds == 'squad' else references.get(ds))
                        references.setdefault(ds, records)
                        checks['evaluation_predictions'] += len(records)
                        checks['generation_chunks'] += check_chunks(sf/method/ds/prompt, {'registration':fingerprint, 'adapter':h, 'method':method}, prompt, records)
                rec['records']['ambiguity_template_disjoint'] = {'abstention': [r for r in rec['records']['ambiguity']['abstention'] if r['id'] in sensitivity]}
                saved[method].append(rec['records'])
                for ds, records in rec['records'].items():
                    actual = metrics(records['abstention'])
                    expected = next(r for r in summary['metrics'] if r['dataset']==ds and r['method']==method and r['seed']==seed)
                    assert same(actual, {k:expected[k] for k in actual}), (size,ds,method,seed)
                    checks['per_run_metric_rows'] += 1
        models[size] = saved
        for a in summary['aggregate']:
            rows = [r for r in summary['metrics'] if r['method']==a['method'] and r['dataset']==a['dataset']]
            assert len(rows)==a['runs']
            for k in [x[:-5] for x in a if x.endswith('_mean')]:
                vals = [r[k] for r in rows if r[k] is not None]
                assert same(a[k+'_mean'], float(np.mean(vals)) if vals else None)
                assert same(a[k+'_sd'], float(np.std(vals,ddof=1)) if len(vals)>1 else None)
                assert a[k+'_defined'] == len(vals)
            checks['aggregate_rows'] += 1
        assert same(curve(saved['base'][0]['squad']['forced']), summary['risk_coverage']['base'])
        for i, seed in enumerate(SEEDS):
            forced = {m: saved[m][0 if m=='base' else i]['squad']['forced'] for m in METHODS}
            individual = {m:curve(v) for m,v in forced.items()}
            common = common_curves(forced)
            assert same({'individual':individual,'matched_coverage':matched_coverage(individual),'common':common}, summary['risk_coverage'][str(seed)])
            checks['risk_coverage_seed_blocks'] += 1
            for scope, curves in [('individual',individual),('common',common['curves'])]:
                for method, rc in curves.items():
                    aurc_rows.append({'model':size,'seed':seed,'scope':scope,'method':method,'eligible':rc['eligible'],'total':rc['total'],'conditional_aurc':rc['aurc_conditional']})
            c = Counter((error_type(a),error_type(b)) for a,b in zip(saved['sft'][i]['squad']['abstention'],saved['dpo'][i]['squad']['abstention']))
            transitions.extend({'model':size,'seed':seed,'from':a,'to':b,'count':v} for (a,b),v in sorted(c.items()))
        for ds in ('squad','ambiguity','ambiguity_template_disjoint'):
            methods = {m:[r[ds]['abstention'] for r in rr] for m,rr in saved.items()}
            rows = methods['base'][0]
            group_rows = rows if ds=='squad' else [{**r,'template':template[r['id']]} for r in rows]
            comp = [('dpo','always_abstain'),('dpo','sft'),('dpo','continued_sft'),('sft','base'),('dpo','base')]
            got = paired_intervals(group_rows,methods,comp,group_field='group' if ds=='squad' else 'template')
            assert same(got, summary['balanced_score_intervals'][ds]['balanced_score'])
            checks['primary_bootstrap_contrasts'] += len(got)
            if ds=='squad':
                extra = paired_intervals(group_rows,methods,[('sft','always_abstain'),('continued_sft','always_abstain')],group_field='group')
                effects.extend({'model':size,'contrast':k,**v} for k,v in extra.items())
    rows = models['0.5b']['base'][0]['squad']['abstention']
    labels = np.asarray([r['should_abstain'] for r in rows],bool)
    assert Counter(r['group'] for r in rows) == Counter({g:2 for g in {r['group'] for r in rows}})
    assert len(set(r['group'] for r in rows)) == 256 and labels.sum() == 256
    v = {(s,m):np.mean([outcomes(r['squad']['abstention']) for r in models[s][m]],axis=0) for s in models for m in METHODS}
    contrasts = {f'1.5b_minus_0.5b_{m}':v['1.5b',m]-v['0.5b',m] for m in METHODS}
    for m in ('sft','continued_sft'):
        contrasts[f'size_difference_in_dpo_gain_vs_{m}'] = (v['1.5b','dpo']-v['1.5b',m])-(v['0.5b','dpo']-v['0.5b',m])
    def balanced(x, idx):
        z=labels[idx]
        return float((x[idx][z].mean()+x[idx][~z].mean())/2) if z.any() and not z.all() else None
    boot={k:[] for k in contrasts}
    for idx in group_resamples([r['group'] for r in rows],5000,42):
        for k,x in contrasts.items():
            boot[k].append(balanced(x,idx))
    comparison=ROOT/'results/runs/model-size-comparison-v1'
    meta=read_json(comparison/'metadata.json')
    assert meta['registration_sha256']==fingerprint and meta['summary_sha256']=={s:digest(root/s/'summary.json') for s in models}
    actual=[]
    for k,x in contrasts.items():
        record=interval_summary(balanced(x,np.arange(len(rows))),boot[k],.95)
        actual.append({'grouping':'group','contrast':k,**record})
    with (comparison/'paired_size_contrasts.csv').open() as f:
        prior=list(csv.DictReader(f))
    for rec in actual:
        for grouping in ('group','article'):
            old=next(r for r in prior if r['grouping']==grouping and r['contrast']==rec['contrast'])
            keys=('point','lower','upper') if grouping=='group' else ('point',)
            assert all(same(rec[k],float(old[k])) for k in keys)
    checks['cross_size_context_bootstrap_contrasts']=len(actual)
    for key, name, records in [('pairs','pair_counts.csv',pair_rows),('transitions','error_transitions.csv',transitions),('aurc','risk_coverage_metrics.csv',aurc_rows),('effects','additional_baseline_contrasts.csv',effects)]:
        out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(records).to_csv(out/name,index=False)
    record={'checks':dict(checks),'registration_sha256':fingerprint,'frozen_code_hashes':len(reg['code_sha256']),
            'scope':'saved-record replay; raw source texts and base weights unavailable; no independent exact-match rescoring, reference logprob recomputation, article-group bootstrap or GPU inference in this environment',
            'article_intervals':'original Colab results retained; cross-size point estimates checked, article grouping not independently reconstructed',
            'pair_validation':'pair provenance, type, rejection, counts and stored log probabilities checked; gold answer spans not independently checked',
            'registered_environment':read_json(root/'environment.json')}
    (out/'audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'results/runs/preference-extension-v1')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run_audit(args.run_dir,args.output)
