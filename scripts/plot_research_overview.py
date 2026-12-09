"""Render supplementary research figures from saved decisions and metrics, CPU only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.ticker import PercentFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
TEAL, AQUA, RASP = '#157F76', '#85CED1', '#B65370'
INK, BLUE, GREY, PALE = '#26384C', '#536C99', '#8496AA', '#DFE6EF'
SFT = Path('results/runs/sft-robustness-v1/training_scaling_v1/independent_evaluation')
PREF = Path('results/runs/preference-extension-v1')
SIZE = Path('results/runs/model-size-comparison-v1')
JOINT = Path('results/runs/joint-policy-v1')
LABELS = ['Correct answer','Incorrect answer','Unsupported answer','Unnecessary abstention','Justified abstention','Invalid output']
METHODS = ['base','sft','continued_sft','dpo']
COLORS = [GREY, TEAL, BLUE, RASP]
NAMES = ['Base','SFT','Continued SFT','DPO']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':GREY,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'path','svg.hashsalt':'research-overview-v1','savefig.facecolor':'white'})

def load(root):
    # Rebuild paired counts from all six saved SFT prediction files, not selected examples.
    def outcome(r):
        if not r['valid']: return 'Invalid output'
        if r['abstained']: return 'Justified abstention' if r['should_abstain'] else 'Unnecessary abstention'
        if r['should_abstain']: return 'Unsupported answer'
        return 'Correct answer' if r['correct'] else 'Incorrect answer'
    mat = np.zeros((6,6),int)
    for seed in (42,43,44):
        a,b = [json.loads((root/SFT/f'n{size}_seed{seed}/test_abstention.json').read_text())['records'] for size in (256,512)]
        assert len(a)==len(b)==512 and len({r['id'] for r in a})==512
        assert [(r['id'],r['group'],r['should_abstain']) for r in a]==[(r['id'],r['group'],r['should_abstain']) for r in b]
        for x,y in zip(a,b): mat[LABELS.index(outcome(x)),LABELS.index(outcome(y))]+=1
    saved = pd.read_csv(root/SFT/'transition_counts.csv',index_col=0).loc[LABELS,LABELS].to_numpy()
    np.testing.assert_array_equal(mat,saved)
    assert mat.sum()==1536
    # Cross-check plotted means against per-seed metrics and both original model summaries.
    agg = pd.read_csv(root/SIZE/'aggregate.csv'); per = pd.read_csv(root/SIZE/'per_seed.csv')
    trade=[]; contrasts=[]
    for size in ('0.5b','1.5b'):
        sub = agg[(agg.model==size)&(agg.dataset=='squad')].set_index('method').loc[METHODS]
        original = pd.read_csv(root/PREF/size/'summary_aggregate.csv').query("dataset == 'squad'").set_index('method').loc[METHODS]
        raw = per[(per.model==size)&(per.dataset=='squad')]
        for m in METHODS:
            r=raw[raw.method==m]; assert len(r)==(1 if m=='base' else 3)
            for k in ('answerable_accuracy','unsupported_answer_rate','balanced_score'):
                np.testing.assert_allclose([sub.loc[m,k+'_mean'],original.loc[m,k+'_mean']],[r[k].mean()]*2,atol=1e-12,rtol=0)
            trade.append(dict(model=size,method=m,unsupported_pct=100*sub.loc[m,'unsupported_answer_rate_mean'],accuracy_pct=100*sub.loc[m,'answerable_accuracy_mean']))
        c=json.loads((root/PREF/size/'summary.json').read_text())['balanced_score_intervals']['squad']['balanced_score']
        for ref in ('sft','continued_sft'):
            v=c['dpo_minus_'+ref]; assert v['defined_resamples']==5000
            np.testing.assert_allclose(v['point'],sub.loc['dpo','balanced_score_mean']-sub.loc[ref,'balanced_score_mean'],atol=1e-12,rtol=0)
            contrasts.append(dict(model=size,reference=ref,**{k:100*v[k] for k in ('point','lower','upper')}))
    # Recompute the fixed-coverage ranking using the original stable tie rule.
    frame=pd.read_csv(root/JOINT/'cross_fitted_scores.csv'); eligible=frame[frame.eligible]; assert len(frame)==256 and len(eligible)==254 and frame.id.is_unique
    summary=pd.read_csv(root/JOINT/'ranking_summary.csv').set_index('method')
    errors=[]
    for key,col in [('token_confidence','confidence'),('direct_answerability','probe'),('joint','joint')]:
        top=eligible.sort_values(col,ascending=False,kind='stable').iloc[:128]
        correct=int(top.correct.sum()); unsupported=int((~top.answerable).sum()); wrong=128-correct-unsupported
        r=summary.loc[key]; assert (correct,unsupported,wrong,128)==(int(r.accepted-r.errors),int(r.unsupported),int(r.wrong_answerable),int(r.accepted))
        errors.append(dict(method=key,correct=correct,wrong_answerable=wrong,unsupported=unsupported,risk=(128-correct)/128))
    return mat,trade,errors,contrasts

def save(fig,out,name):
    fig.savefig(out/(name+'.svg'),metadata={'Date':None}); fig.savefig(out/(name+'.png'),dpi=180,metadata={'Software':'Matplotlib'}); plt.close(fig)

def header(fig,title,subtitle):
    fig.text(.055,.955,title,fontsize=19,weight='bold',va='top')
    fig.text(.055,.89,subtitle,fontsize=10,color=BLUE,va='top')

def foot(fig,s): fig.text(.055,.035,s,fontsize=9,color=BLUE,va='bottom')

def transitions(mat,out):
    fig=plt.figure(figsize=(10.5,6.6)); header(fig,'More caution, fewer correct answers','SQuAD · Qwen2.5-0.5B · 1,536 matched question–seed pairs')
    ax=fig.add_axes([.055,.17,.89,.64]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    # Outcome order is shared on both sides; no dropped or inflated small flows.
    order=[0,1,3,2,4,5]; labels=['Correct answer','Incorrect answer','Unnecessary abst.','Unsupported answer','Justified abst.','Invalid output']; colors=[TEAL,RASP,AQUA,RASP,TEAL,GREY]
    m=mat[np.ix_(order,order)]; sums=[m.sum(1),m.sum(0)]; gap=.025; scale=(.91-gap*5)/m.sum()
    def starts(counts): return .96-np.r_[0,np.cumsum(counts[:-1]*scale+gap)]
    left,right=map(starts,sums); x0,x1=.27,.73; w=.012
    ax.text(x0,.995,'256 examples',ha='center',va='bottom',weight='bold'); ax.text(x1,.995,'512 examples',ha='center',va='bottom',weight='bold')
    focus={(0,2):RASP,(2,0):TEAL,(3,4):TEAL,(4,3):RASP}
    for i in range(6):
        for j in range(6):
            v=m[i,j]
            if not v: continue
            a=left[i]-m[i,:j].sum()*scale; b=right[j]-m[:i,j].sum()*scale; h=v*scale
            vertices=[(x0+w,a),(x0+.17,a),(x1-.17,b),(x1,b),(x1,b-h),(x1-.17,b-h),(x0+.17,a-h),(x0+w,a-h),(x0+w,a)]
            codes=[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.LINETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(vertices,codes),facecolor=focus.get((i,j),GREY),alpha=.70 if (i,j) in focus else .25,edgecolor='none',zorder=2 if (i,j) in focus else 1))
    for k,(pos,counts,x) in enumerate([(left,sums[0],x0),(right,sums[1],x1)]):
        for i,(y,n) in enumerate(zip(pos,counts)):
            h=n*scale; ax.add_patch(Rectangle((x,y-h),w,h,color=colors[i],linewidth=0,zorder=3))
            ax.text(x-.015 if k==0 else x+w+.015,y-h/2,f'{labels[i]}  {n:,}' if k==0 else f'{n:,}  {labels[i]}',ha='right' if k==0 else 'left',va='center',fontsize=9)
    fig.text(.055,.12,f'+{mat[:,4].sum()-mat[4,:].sum()} justified abstentions',color=TEAL,weight='bold',fontsize=13)
    fig.text(.52,.12,f'−{mat[0,:].sum()-mat[:,0].sum()} correct answers',color=RASP,weight='bold',fontsize=13)
    foot(fig,'Widths encode all matched pairs; colored flows highlight selected changes. Counts are descriptive, not independent samples.')
    save(fig,out,'sft_outcome_transitions')

def landscape(trade,out):
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.7),sharex=True,sharey=True); fig.subplots_adjust(left=.095,right=.96,bottom=.20,top=.75,wspace=.17)
    header(fig,'The reliability–utility trade-off','SQuAD · separate checkpoint panels · mean of three training seeds (base: one run)')
    offsets={'0.5b':[(-8,12),(-8,-16),(-8,15),(9,9)],'1.5b':[(-8,12),(-10,14),(-8,-17),(9,11)]}
    for ax,size in zip(axes,('0.5b','1.5b')):
        r=[p for p in trade if p['model']==size]; ax.set_title('Qwen2.5-'+size.upper(),loc='left',weight='bold',pad=10)
        ax.set(xlim=(0,100),ylim=(0,100),xlabel='Unsupported answer rate'); ax.xaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.grid(alpha=.18); ax.set_axisbelow(True)
        # Both continuation branches originate at SFT; neither is a sequential continuation of the other.
        for i,j in [(0,1),(1,2),(1,3)]:
            a,b=r[i],r[j]; ax.annotate('',xy=(b['unsupported_pct'],b['accuracy_pct']),xytext=(a['unsupported_pct'],a['accuracy_pct']),arrowprops={'arrowstyle':'->','color':GREY,'lw':1.2,'shrinkA':7,'shrinkB':7})
        for i,p in enumerate(r):
            ax.scatter(p['unsupported_pct'],p['accuracy_pct'],s=78,color=COLORS[i],edgecolor='white',linewidth=.8,zorder=4)
            dx,dy=offsets[size][i]; ax.annotate(NAMES[i],(p['unsupported_pct'],p['accuracy_pct']),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',fontsize=9,weight='medium')
        ax.annotate('Preferred direction',xy=(5,91),xytext=(28,77),arrowprops={'arrowstyle':'->','color':TEAL},color=TEAL,fontsize=9,ha='center')
    axes[0].set_ylabel('Answerable exact-match accuracy')
    foot(fig,'Both axes use different question subsets. Lower unsupported rate and higher answerable accuracy are desirable.\nArrows indicate training ancestry, not causal estimates. See the report for uncertainty and matched controls.')
    save(fig,out,'preference_reliability_utility')

def error_mix(errors,out):
    fig,ax=plt.subplots(figsize=(10.5,4.6)); fig.subplots_adjust(left=.22,right=.84,top=.73,bottom=.33); header(fig,'Knowing when to answer is not enough','Joint scoring · Qwen2.5-1.5B · SQuAD · 128 accepted candidates per method (50% coverage)')
    names=['Token confidence','Direct answerability','Joint policy']; keys=['correct','wrong_answerable','unsupported']; cols=[TEAL,AQUA,RASP]
    for y,r in enumerate(errors):
        left=0
        for k,c in zip(keys,cols):
            v=r[k]; ax.barh(y,v,left=left,color=c,height=.56,edgecolor='white',linewidth=1)
            ax.text(left+v/2,y,str(v),ha='center',va='center',color=INK if c==AQUA else 'white',weight='bold',fontsize=11); left+=v
        ax.text(130,y,f"{r['risk']:.2%} risk",va='center',fontsize=10,clip_on=False)
    ax.set(yticks=range(3),yticklabels=names,xlim=(0,128),xticks=[0,32,64,96,128],xlabel='Accepted candidates'); ax.invert_yaxis(); ax.spines[['left','bottom']].set_visible(False); ax.tick_params(length=0)
    handles=[Rectangle((0,0),1,1,color=c) for c in cols]; fig.legend(handles,['Correct','Wrong on answerable','Unsupported'],loc='lower center',bbox_to_anchor=(.52,.10),ncol=3,frameon=False)
    foot(fig,'Fixed out-of-fold scores on a reused sample. Both paired 95% article-bootstrap risk-difference intervals include zero.')
    save(fig,out,'joint_error_composition')

def forest(contrasts,out):
    fig,ax=plt.subplots(figsize=(10.5,5.1)); fig.subplots_adjust(left=.26,right=.70,top=.73,bottom=.20); header(fig,'Does DPO improve the balanced score?','SQuAD · paired context bootstrap · 5,000 resamples · fixed trained adapters')
    ax.axvline(0,color=GREY,ls='--',lw=1); ax.axvspan(-8,0,color=RASP,alpha=.045); ax.axvspan(0,5,color=TEAL,alpha=.045)
    names=[]
    for i,r in enumerate(contrasts):
        y=[0,1,2.4,3.4][i]; p,l,h=[r[k] for k in ('point','lower','upper')]; col=RASP if h<0 else BLUE
        ax.errorbar(p,y,xerr=[[p-l],[h-p]],fmt='o',color=col,capsize=4,lw=2,ms=7); ax.text(5.3,y,f'{p:+.3f}  [{l:+.3f}, {h:+.3f}]',va='center',fontsize=10,clip_on=False)
        names.append(f"{r['model'].upper()} · vs {'SFT' if r['reference']=='sft' else 'continued SFT'}")
    ax.set(yticks=[0,1,2.4,3.4],yticklabels=names,xlim=(-8,5),ylim=(3.9,-.5),xlabel='DPO minus control (percentage points)'); ax.grid(axis='x',alpha=.15); ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0); ax.text(5.3,-.48,'Estimate [95% CI]',weight='bold',fontsize=9,clip_on=False)
    foot(fig,'Intervals are unadjusted and conditional on fixed adapters. The 1.5B intervals include zero; superiority is not established.')
    save(fig,out,'dpo_control_contrasts')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--output',type=Path); p.add_argument('--check-only',action='store_true'); a=p.parse_args(); out=a.output.resolve() if a.output else None
    mat,trade,errors,contrasts=load(a.root.resolve()); print('Verified 1536 SFT pairs, 8 checkpoint/method means, 3 matched-coverage rows, 4 DPO contrasts.')
    if a.check_only: return
    if out is None: p.error('--output is required when rendering')
    if out.exists(): p.error('Choose a new output directory; existing figures are never overwritten.')
    out.mkdir(parents=True); transitions(mat,out); landscape(trade,out); error_mix(errors,out); forest(contrasts,out)
    (out/'figure_values.json').write_text(json.dumps({'transition_labels':LABELS,'transition_matrix':mat.tolist(),'tradeoff':trade,'joint_errors':errors,'dpo_contrasts_pp':contrasts},indent=2)+'\n',encoding='utf-8')
if __name__=='__main__': main()
