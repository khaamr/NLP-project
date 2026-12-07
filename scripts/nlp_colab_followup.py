"""CPU-only follow-up for the audited preference extension.
Run in the existing Colab kernel with ROOT, DATA and RUN already defined.
The original training outputs and registered source files are read-only.
"""
import sys, json, hashlib, urllib.request, shutil
from pathlib import Path

def joint_policy(root, data, output):
    ROOT, DATA, RUN = map(Path, (root, data, output))
    assert (ROOT / 'scripts/run_preference_extension.py').is_file()
    assert not RUN.exists(), f'Output already exists: {RUN}; choose a new output directory'

    import numpy as np
    import pandas as pd
    import math
    from scipy.special import expit
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(ROOT))
    from abstention_core import load_squad, parse_response, risk_coverage
    from abstention_fixed import score_prediction

    DATA = ROOT / 'data'
    DATA.mkdir(exist_ok=True)
    entry = next(i for i in json.loads((ROOT/'planning/data_provenance.json').read_text()) if i['file']=='dev-v2.0.json')
    source = DATA / entry['file']
    if not source.exists():
        with urllib.request.urlopen(entry['url'], timeout=120) as response, source.with_suffix('.part').open('wb') as out:
            shutil.copyfileobj(response, out)
        source.with_suffix('.part').replace(source)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == entry['sha256']
    probe_dir = ROOT/'results/runs/answerability-probe-v2'
    reg_path = probe_dir/'registration.json'
    reg = json.loads(reg_path.read_text())
    raw_path = probe_dir/'1.5b-predictions.json'
    raw = json.loads(raw_path.read_text())
    original = json.loads((probe_dir/'summary.json').read_text())['models']['1.5b']
    assert raw['registration_sha256'] == hashlib.sha256(reg_path.read_bytes()).hexdigest()
    assert original['prediction_sha256'] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert reg['data_sha256']['dev-v2.0.json'] == entry['sha256']
    lookup = {r['id']: r for r in load_squad(source)}
    article = {q['id']: a['title'] for a in json.loads(source.read_text())['data'] for p in a['paragraphs'] for q in p['qas']}
    rows = []
    for (qid, group), record in zip(reg['selection']['squad'], raw['records']['squad'], strict=True):
        row = lookup[qid]
        candidate = record['candidate']
        scores = candidate['token_logprobs']
        margins = record['oriented_margins']
        assert row['group'] == group and candidate['id'] == qid
        assert len(margins)==2 and len(scores)==len(candidate['token_ids'])
        assert all(map(math.isfinite, [*margins,*scores])) and all(v<=0 for v in scores)
        confidence = math.exp(sum(scores)/len(scores)) if scores else 0.0
        assert math.isclose(confidence,candidate['confidence'],rel_tol=1e-12)
        scored = score_prediction(row, {**candidate, **parse_response(candidate['raw'])}, 'forced')
        rows.append({'id':qid,'group':group,'article':article[qid],'answerable':not row['should_abstain'],
                     'eligible':scored['accepted'],'correct':scored['correct'],'confidence':confidence,
                     'answerability_margin':-float(np.mean(margins))})
    frame = pd.DataFrame(rows)
    assert len(frame)==256 and frame['id'].is_unique
    assert frame['group'].nunique()==128 and frame['answerable'].sum()==128
    assert frame.groupby('group')['answerable'].agg(['size','sum']).eq([2,1]).all().all()
    old = original['datasets']['squad']
    assert frame['eligible'].sum()==old['eligible_candidates'] and frame['correct'].sum()==old['correct_candidates']
    print('Verified',len(frame),'questions;',frame['article'].nunique(),'articles;',frame['eligible'].sum(),'eligible candidates')

    def fit_joint(frame):
        X = frame[['confidence','answerability_margin']].to_numpy(dtype=float)
        a = frame['answerable'].to_numpy(dtype=bool)
        y = frame['correct'].to_numpy(dtype=bool)
        eligible = frame['eligible'].to_numpy(dtype=bool)
        groups = frame['article'].to_numpy()
        assert not (y & (~a | ~eligible)).any()
        assert len(set(groups)) >= 5
        joint = np.full(len(frame), np.nan)
        fold_id = np.full(len(frame), -1)
        for k,(tr,te) in enumerate(GroupKFold(n_splits=5).split(X,y,groups)):
            assert not set(groups[tr]) & set(groups[te])
            use = tr[eligible[tr]]
            ans = use[a[use]]
            assert len(np.unique(a[use]))==2 and len(np.unique(y[ans]))==2, 'Insufficient class variation in training fold'
            p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000))
            q = make_pipeline(StandardScaler(), LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000))
            p.fit(X[use], a[use])
            q.fit(X[ans], y[ans])
            test = te[eligible[te]]
            joint[test] = p.predict_proba(X[test])[:,1]*q.predict_proba(X[test])[:,1]
            fold_id[te] = k
        assert (fold_id>=0).all() and np.isfinite(joint[eligible]).all() and np.isnan(joint[~eligible]).all()
        return joint,fold_id

    frame['joint'], frame['fold'] = fit_joint(frame)
    frame['probe'] = expit(frame['answerability_margin'])
    print(frame.groupby('fold').agg(questions=('id','size'),articles=('article','nunique'),eligible=('eligible','sum'),correct=('correct','sum')))

    eligible = frame['eligible'].to_numpy(dtype=bool)
    correct = frame['correct'].to_numpy(dtype=bool)
    answerable = frame['answerable'].to_numpy(dtype=bool)
    methods = {'token_confidence':'confidence','direct_answerability':'probe','joint':'joint'}
    keep = min(len(frame)//2,int(eligible.sum()))
    summary = []
    curves = {}
    for method, column in methods.items():
        s = frame[column].to_numpy(dtype=float)
        ids = np.flatnonzero(eligible)
        selected = ids[np.argsort(-s[ids],kind='stable')[:keep]]
        errors = int((~correct[selected]).sum())
        unsupported = int((~answerable[selected]).sum())
        curve = risk_coverage(correct[eligible],s[eligible])
        curves[method] = curve
        summary.append({'method':method,'eligible':len(ids),'accepted':len(selected),'coverage':len(selected)/len(frame),
                        'errors':errors,'unsupported':unsupported,'wrong_answerable':errors-unsupported,
                        'risk':errors/len(selected),'correctness_auroc_eligible':roc_auc_score(correct[eligible],s[eligible]),
                        'conditional_aurc':curve['aurc']})
    #reproduce the original matched-coverage comparison before adding the new result.
    for row,key in zip(summary[:2],['token_confidence','probe'],strict=True):
        expected = old['matched_coverage'][key]
        assert row['accepted']==expected['accepted'] and row['errors']==expected['errors'] and row['unsupported']==expected['unsupported_answers']
    result = pd.DataFrame(summary)
    print(result.to_string(index=False))
    RUN.mkdir(parents=True,exist_ok=True)
    result.to_csv(RUN/'ranking_summary.csv',index=False)
    frame.to_csv(RUN/'cross_fitted_scores.csv',index=False)
    colors = {'token_confidence':'#536c99','direct_answerability':'#176b9a','joint':'#157f76'}
    fig,ax = plt.subplots(figsize=(7,4.2))
    for method,curve in curves.items():
        ax.step(curve['coverage']*eligible.mean(),curve['risk'],where='pre',label=method.replace('_',' '),color=colors[method])
    ax.set(xlabel='Coverage (all questions)',ylabel='Selective risk',xlim=(0,1),ylim=(0,1))
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RUN/'risk_coverage.svg',bbox_inches='tight')
    plt.show()
    metadata = {'scope':'exploratory grouped cross-validation on previously examined sample','folds':5,
                'group':'article','features':['confidence','answerability_margin'],'C':1.0,
                'source_registration_sha256':raw['registration_sha256'],'source_prediction_sha256':original['prediction_sha256'],
                'eligible_candidates':int(eligible.sum()),'model':'Qwen2.5-1.5B-Instruct','risk_guarantee':False}
    (RUN/'analysis_metadata.json').write_text(json.dumps(metadata,indent=2))
    print(shutil.make_archive(str(RUN),'zip',root_dir=RUN.parent,base_dir=RUN.name))


def compare_sizes(root, data, run, output):
    """Paired item-level contrasts across the two completed registered sizes."""
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ROOT, DATA, RUN, OUT = map(Path, (root, data, run, output))
    sys.path.insert(0, str(ROOT))
    from scripts.run_preference_extension import settings, outcomes, SEEDS, METHODS, read_eval, checked_run
    from abstention_uncertainty import group_resamples, interval_summary
    from abstention_fixed import digest
    assert not OUT.exists(), f'Output already exists: {OUT}'
    registration = json.loads((RUN/'registration.json').read_text())
    info, sft, mining, datasets = settings(DATA)
    assert all(registration.get(k)==v for k,v in info.items()), 'Registered data or code changed'
    fingerprint = digest(RUN/'registration.json')
    summaries, predictions = {}, {}
    for size in ('0.5b','1.5b'):
        summary = json.loads((RUN/size/'summary.json').read_text())
        assert summary['model']==size and summary['seeds']==list(SEEDS)
        assert summary['registration_sha256']==fingerprint
        for rel, expected in summary['source_sha256'].items():
            assert digest(RUN/rel)==expected, f'Changed artifact: {rel}'
        summaries[size] = summary
        predictions[size] = {'base': [read_eval(RUN/size/'base.json','base',datasets,fingerprint,None)]}
        for method in METHODS[1:]:
            predictions[size][method] = []
            for seed in SEEDS:
                folder=RUN/size/f'seed-{seed}'
                hashes=checked_run(folder,sft,mining,fingerprint,seed)
                predictions[size][method].append(read_eval(folder/f'{method}.json',method,datasets,fingerprint,hashes[method]))
    #primary cross-size endpoint: squad balanced score on the same passages.
    rows=datasets['squad']
    labels=np.array([r['should_abstain'] for r in rows],dtype=bool)
    scores={}
    for size, by_method in predictions.items():
        for method, records in by_method.items():
            scores[size,method]=np.mean([outcomes(r['squad']['abstention']) for r in records],axis=0)
    contrasts={f'1.5b_minus_0.5b_{method}':scores['1.5b',method]-scores['0.5b',method] for method in METHODS}
    contrasts['size_difference_in_dpo_gain_vs_sft']=(scores['1.5b','dpo']-scores['1.5b','sft'])-(scores['0.5b','dpo']-scores['0.5b','sft'])
    contrasts['size_difference_in_dpo_gain_vs_continued_sft']=(scores['1.5b','dpo']-scores['1.5b','continued_sft'])-(scores['0.5b','dpo']-scores['0.5b','continued_sft'])
    def balanced(v,idx):
        y=labels[idx]
        if y.all() or not y.any(): return None
        return float((v[idx][y].mean()+v[idx][~y].mean())/2)
    idx=np.arange(len(rows))
    records=[]
    for field in ('group','article'):
        draws={k:[] for k in contrasts}
        for sample in group_resamples([r[field] for r in rows],5000,42):
            for k,v in contrasts.items(): draws[k].append(balanced(v,sample))
        for k,v in contrasts.items():
            records.append({'grouping':field,'contrast':k,**interval_summary(balanced(v,idx),draws[k],.95)})
    table=pd.DataFrame(records)
    aggregate=pd.DataFrame([{'model':size,**row} for size,s in summaries.items() for row in s['aggregate']])
    per_seed=pd.DataFrame([{'model':size,**row} for size,s in summaries.items() for row in s['metrics']])
    OUT.mkdir(parents=True,exist_ok=False)
    table.to_csv(OUT/'paired_size_contrasts.csv',index=False)
    aggregate.to_csv(OUT/'aggregate.csv',index=False)
    per_seed.to_csv(OUT/'per_seed.csv',index=False)
    (OUT/'metadata.json').write_text(json.dumps({'scope':'exploratory reused holdout; intervals conditional on trained adapters; no pure parameter-count causal claim; mining pairs differ by model and seed','registration_sha256':fingerprint,'summary_sha256':{size:digest(RUN/size/'summary.json') for size in summaries},'resamples':5000,'seed':42},indent=2))
    colors={'0.5b':'#536c99','1.5b':'#157f76'}
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    x=np.arange(len(METHODS))
    for i,size in enumerate(('0.5b','1.5b')):
        data=aggregate[(aggregate.model==size)&(aggregate.dataset=='squad')].set_index('method').loc[list(METHODS)]
        ax.bar(x+(i-.5)*.32,data['balanced_score_mean'],.32,color=colors[size],label=size,
               yerr=data['balanced_score_sd'].fillna(0),capsize=3)
    ax.axhline(.5,linestyle='--',linewidth=1,color='#26384c',label='Always abstain')
    ax.set(xticks=x,xticklabels=['Base','SFT','Continued SFT','DPO'],ylim=(0,1),ylabel='Balanced score',title='SQuAD · matched checkpoint comparison')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT/'size_comparison.svg',bbox_inches='tight'); plt.show(); plt.close(fig)
    print(table.to_string(index=False))
    print(shutil.make_archive(str(OUT),'zip',root_dir=OUT.parent,base_dir=OUT.name))
