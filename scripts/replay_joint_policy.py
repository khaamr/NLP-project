"""Replay saved joint-policy scores and the paired article bootstrap on CPU."""
import json, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from abstention_core import parse_response
source = root/'results/runs/joint-policy-v1'
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
frame = pd.read_csv(source/'cross_fitted_scores.csv')
original = pd.read_csv(source/'ranking_summary.csv')
meta = json.loads((source/'analysis_metadata.json').read_text())
probe = root/'results/runs/answerability-probe-v2'
reg, raw = [(probe/n).read_bytes() for n in ['registration.json','1.5b-predictions.json']]
assert hashlib.sha256(reg).hexdigest()==meta['source_registration_sha256']
assert hashlib.sha256(raw).hexdigest()==meta['source_prediction_sha256']
r, raw = json.loads(reg),json.loads(raw)
assert list(map(tuple,r['selection']['squad']))==list(zip(frame.id,frame.group))
assert [v['candidate']['id'] for v in raw['records']['squad']]==frame.id.tolist()
assert np.allclose([v['candidate']['confidence'] for v in raw['records']['squad']],frame.confidence,rtol=0,atol=1e-14)
assert np.allclose([-np.mean(v['oriented_margins']) for v in raw['records']['squad']],frame.answerability_margin,rtol=0,atol=1e-14)
assert np.allclose(expit(frame.answerability_margin),frame.probe,rtol=0,atol=1e-14)
assert frame.id.is_unique and len(frame)==256 and frame.article.nunique()==30 and frame.group.nunique()==128
assert frame.groupby('group').answerable.agg(['size','sum']).eq([2,1]).all().all()
assert frame.groupby('article').fold.nunique().eq(1).all()
X=frame[['confidence','answerability_margin']].to_numpy(); a=frame.answerable.to_numpy(bool); y=frame.correct.to_numpy(bool); e=frame.eligible.to_numpy(bool); g=frame.article.to_numpy()
assert not (y & (~a | ~e)).any()
candidates = [v['candidate'] for v in raw['records']['squad']]
parsed = [parse_response(c['raw']) for c in candidates]
assert np.array_equal(e, [c['raw'] is not None and not c['hit_token_limit'] and p['valid'] and not p['abstained'] for c, p in zip(candidates, parsed)])
prior = json.loads((probe/'summary.json').read_text())['models']['1.5b']
assert prior['prediction_sha256'] == hashlib.sha256((probe/'1.5b-predictions.json').read_bytes()).hexdigest()
old = prior['datasets']['squad']
assert (len(frame), int(a.sum()), int(e.sum()), int(y.sum())) == (old['questions'], old['positive'], old['eligible_candidates'], old['correct_candidates'])
expected_fold = np.full(len(frame), -1)
for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):
    expected_fold[te] = k
assert np.array_equal(expected_fold, frame.fold.to_numpy())

replay=np.full(len(frame),np.nan)
for k in sorted(frame.fold.unique()):
    tr=np.flatnonzero((frame.fold!=k)&e); te=np.flatnonzero((frame.fold==k)&e); ans=tr[a[tr]]
    def fit(ix, target):
        return make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=1000)).fit(X[ix],target[ix])
    replay[te]=fit(tr,a).predict_proba(X[te])[:,1]*fit(ans,y).predict_proba(X[te])[:,1]
err=np.max(np.abs(replay[e]-frame.joint.to_numpy()[e])); assert err<1e-4, err
scores=frame[['confidence','probe','joint']].to_numpy().T
methods=['token_confidence','direct_answerability','joint']
def metrics(idx):
    ix=idx[e[idx]]; yy=y[ix]; aa=a[ix]; n=len(ix); k=len(idx)//2
    if n<k or yy.sum()==0 or yy.all(): return None
    out=[]
    for score in scores:
        s=score[ix]; order=np.argsort(-s,kind='stable'); sy=yy[order]; sa=aa[order]; sp=s[order]
        ends=np.r_[np.flatnonzero(sp[:-1]!=sp[1:]),n-1]; counts=ends+1
        aurc=np.sum(np.diff(np.r_[0,counts])/n*np.cumsum(~sy)[ends]/counts)
        npos=yy.sum(); auc=(rankdata(s)[yy].sum()-npos*(npos+1)/2)/(npos*(n-npos))
        out.append([(~sy[:k]).mean(),auc,aurc,int((~sa[:k]).sum()),int((~sy[:k]).sum()),k])
    return np.array(out)
point=metrics(np.arange(len(frame)))
for j,col in enumerate(['risk','correctness_auroc_eligible','conditional_aurc','unsupported','errors','accepted']):
    assert np.allclose(point[:,j],original[col],rtol=0,atol=1e-12),(col,point[:,j],original[col])
rng=np.random.default_rng(42); groups=[np.flatnonzero(g==v) for v in sorted(set(g))]; vals=[]
for _ in range(5000):
    idx=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]); v=metrics(idx)
    if v is not None: vals.append(v)
vals=np.array(vals); records=[]
for i in [0,1]:
    for j,key in enumerate(['risk_at_50pct','correctness_auroc','conditional_aurc']):
        diff=vals[:,2,j]-vals[:,i,j]; lo,hi=np.quantile(diff,[.025,.975]); records.append(dict(contrast='joint_minus_'+methods[i],metric=key,point=point[2,j]-point[i,j],lower=lo,upper=hi,defined_resamples=len(vals)))
result=pd.DataFrame(records); result.to_csv(out/'paired_article_bootstrap.csv',index=False)
saved = pd.read_csv(source/'paired_article_bootstrap.csv')
assert result[['contrast','metric']].equals(saved[['contrast','metric']])
assert np.allclose(result[['point','lower','upper','defined_resamples']],saved[['point','lower','upper','defined_resamples']],atol=1e-12,rtol=0)
print(result.to_string(index=False)); print('max replay discrepancy',err)
(out/'audit_metadata.json').write_text(json.dumps({'scope':'paired article bootstrap of fixed out-of-fold predictions, no refitting; exploratory, unadjusted intervals, top floor(n/2) eligible candidates within each resample (n counts all questions), stable tie-breaking, not risk control','seed':42,'resamples':5000,'max_crossfit_replay_error':float(err),'questions':len(frame),'articles':len(groups),'eligible':int(e.sum()),'source_hashes_verified':True,'raw_dataset_not_available':'labels and exact match not independently rescored against original SQuAD dataset','saved_scores_sha256':hashlib.sha256((source/'cross_fitted_scores.csv').read_bytes()).hexdigest()},indent=2))
