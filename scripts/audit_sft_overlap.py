"""Compare the two SFT test samples and replay an article-level sensitivity analysis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
run = root / 'results/runs/sft-robustness-v1'
final = run / 'training_scaling_v1/independent_evaluation'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(data_dir):
    source = data_dir / 'dev-v2.0.json'
    expected = next(x['sha256'] for x in read(root/'planning/data_provenance.json') if x['file']=='dev-v2.0.json')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    article = {q['id']: a['title'] for a in read(source)['data'] for p in a['paragraphs'] for q in p['qas']}
    protocol = read(final/'protocol.json')
    scale = read(final.parent/'protocol.json')
    team = read(root/'results/runs/sft-replication-v1/registration.json')
    ids = protocol['test_ids']
    other = team['evaluation']['squad']
    overlap_ids = set(ids) & {r[0] for r in other}
    overlap_groups = set(scale['fresh_test_groups']) & {r[1] for r in other}
    articles = sorted({article[i] for i in ids})
    assert all(article[q] == title for q, _, title in other)
    assert scale['training_ids']['256'] == team['train_ids']
    assert len(articles) == 35
    groups = {a: np.array([article[q] == a for q in ids]) for a in articles}
    successes = {}
    for r in protocol['runs']:
        name = r['name']
        rows = read(final/name/'test_abstention.json')['records']
        assert [x['id'] for x in rows] == ids
        successes[name] = np.array([int(x['valid'] and ((x['accepted'] and x['correct']) or (not x['accepted'] and x['should_abstain']))) for x in rows], dtype=float)
    mean256 = np.mean([successes[f'n256_seed{s}'] for s in (42,43,44)],axis=0)
    mean512 = np.mean([successes[f'n512_seed{s}'] for s in (42,43,44)],axis=0)
    draws = np.random.default_rng(42).integers(0,len(articles),size=(5000,len(articles)))
    sizes = np.array([g.sum() for g in groups.values()])
    comparisons = {'512_vs_256':mean512-mean256,'512_vs_base':mean512-successes['base'],'512_vs_always_abstain':mean512-0.5}
    effects = {}
    for label, diff in comparisons.items():
        sums = np.array([diff[g].sum() for g in groups.values()])
        boot = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        lo, hi = np.quantile(boot,[.025,.975])
        effects[label] = {'difference':float(diff.mean()),'ci_lower':float(lo),'ci_upper':float(hi)}
    return {'integration_base_commit':'aaf4861cab776068699638fe8e20f1682f6c2df5','same_ordered_256_training_ids':True,'shared_test_question_ids':len(overlap_ids),'shared_test_context_groups':len(overlap_groups),'colab_test_articles':len(articles),'team_test_articles':len({r[2] for r in other}),'shared_articles':len(set(articles)&{r[2] for r in other}),'bootstrap_unit':'source article; sample articles with replacement and weight by question count','bootstrap_seed':42,'bootstrap_resamples':5000,'status':'post-hoc sensitivity analysis, fixed trained models, not a new independent test','balanced_score_effects':effects}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    args = parser.parse_args()
    result = audit(args.data_dir)
    print(json.dumps(result,indent=2))
