"""Render the integration figures from the saved numerical evidence."""
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'results/runs/preference-extension-v1'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
OUT = parser.parse_args().output.resolve()
if OUT.is_relative_to(ROOT):
    parser.error('Choose an output directory outside the repository to preserve tracked artifacts.')
OUT.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(ROOT))
from abstention_core import risk_coverage
plt.rcParams.update({'font.size':10,'text.color':'#26384c','axes.labelcolor':'#26384c',
                     'xtick.color':'#26384c','ytick.color':'#26384c','axes.spines.top':False,
                     'axes.spines.right':False,'svg.fonttype':'none','svg.hashsalt':'preference-v1'})
contrasts = pd.read_csv(ROOT/'results/runs/model-size-comparison-v1/paired_size_contrasts.csv')
fig, ax = plt.subplots(figsize=(7.8,3.8))
keys=['size_difference_in_dpo_gain_vs_sft','size_difference_in_dpo_gain_vs_continued_sft']
for j,(group,label,color) in enumerate([('group','Context bootstrap','#176b9a'),('article','Article bootstrap','#157f76')]):
    rows=contrasts[contrasts.grouping==group].set_index('contrast').loc[keys]
    y=np.arange(2)+(j-.5)*.24
    p=100*rows.point.to_numpy()
    ax.errorbar(p,y,xerr=[p-100*rows.lower.to_numpy(),100*rows.upper.to_numpy()-p],fmt='o',capsize=3,color=color,label=label)
ax.axvline(0,color='#8496aa',linestyle='--',linewidth=1)
ax.set(yticks=[0,1],yticklabels=['DPO vs. SFT','DPO vs. continued SFT'],xlabel='Difference in gain: 1.5B minus 0.5B (pp)',title='Checkpoint × preference objective',ylim=(-.5,1.5),xlim=(-.5,9))
ax.invert_yaxis(); ax.grid(axis='x',alpha=.18); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2)
fig.tight_layout(); fig.savefig(OUT/'interaction.svg',bbox_inches='tight',metadata={'Date':None}); plt.close(fig)

pairs=pd.read_csv(RUN/'integration-audit/pair_counts.csv')
per_seed=pd.read_csv(ROOT/'results/runs/model-size-comparison-v1/per_seed.csv')
squad=per_seed[per_seed.dataset=='squad']
fig,(a,b)=plt.subplots(1,2,figsize=(9,4),gridspec_kw={'width_ratios':[1.25,1]})
x=np.arange(len(pairs)); labels=[f'{r.model}\n{r.seed}' for r in pairs.itertuples()]
a.bar(x,pairs.unnecessary_abstention,label='Unnecessary refusal',color='#536c99')
a.bar(x,pairs.unsupported_answer,bottom=pairs.unnecessary_abstention,label='Unsupported answer',color='#157f76')
a.set(xticks=x,xticklabels=labels,ylabel='Preference pairs',title='Mining composition',ylim=(0,260))
a.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18)); a.grid(axis='y',alpha=.16)
for i,r in enumerate(pairs.itertuples()):
    row=squad[(squad.model==r.model)&(squad.seed==r.seed)].set_index('method')
    delta=100*(row.loc['dpo','answerable_accuracy']-row.loc['sft','answerable_accuracy'])
    b.bar(i,delta,color='#536c99' if r.model=='0.5b' else '#157f76')
b.axhline(0,color='#8496aa',linewidth=1); b.set(xticks=x,xticklabels=labels,ylabel='Change (pp)',title='Answerable accuracy: DPO − SFT',ylim=(-18,26)); b.grid(axis='y',alpha=.16)
fig.tight_layout(); fig.savefig(OUT/'pair_composition.svg',bbox_inches='tight',metadata={'Date':None}); plt.close(fig)

aggregate = pd.read_csv(ROOT/'results/runs/model-size-comparison-v1/aggregate.csv')
methods = ['base', 'sft', 'continued_sft', 'dpo']
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(methods))
for i, (size, color) in enumerate([('0.5b', '#536c99'), ('1.5b', '#157f76')]):
    rows = aggregate[(aggregate.model == size) & (aggregate.dataset == 'squad')].set_index('method').loc[methods]
    ax.bar(x+(i-.5)*.32, rows.balanced_score_mean, .32, color=color, label=size.upper(), yerr=rows.balanced_score_sd.fillna(0), capsize=3)
ax.axhline(.5, linestyle='--', linewidth=1, color='#26384c', label='Always abstain')
ax.set(xticks=x, xticklabels=['Base', 'SFT', 'Continued SFT', 'DPO'], ylim=(0, 1), ylabel='Balanced score', title='SQuAD · matched checkpoint comparison')
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT/'size_comparison.svg', bbox_inches='tight', metadata={'Date':None}); plt.close(fig)

frame = pd.read_csv(ROOT/'results/runs/joint-policy-v1/cross_fitted_scores.csv')
eligible = frame.eligible.to_numpy(bool)
fig, ax = plt.subplots(figsize=(7, 4.2))
for column, label, color in [('confidence', 'Token confidence', '#536c99'), ('probe', 'Direct answerability', '#176b9a'), ('joint', 'Joint', '#157f76')]:
    curve = risk_coverage(frame.correct.to_numpy()[eligible], frame[column].to_numpy()[eligible])
    ax.step(curve['coverage']*eligible.mean(), curve['risk'], where='pre', label=label, color=color)
ax.set(xlabel='Coverage (all questions)', ylabel='Selective risk', xlim=(0,1), ylim=(0,1))
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'joint_risk_coverage.svg', bbox_inches='tight', metadata={'Date':None}); plt.close(fig)
