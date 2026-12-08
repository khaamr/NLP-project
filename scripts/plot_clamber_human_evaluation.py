"""Render exact CLAMBER majority counts and agreement in the repository palette.

Usage: python scripts/plot_clamber_human_evaluation.py --output /path/to/figures
SVG generation uses only the standard library. PNG export is optional (CairoSVG).
"""
from pathlib import Path
import argparse, csv, json, html
from decimal import Decimal, ROUND_HALF_UP

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/runs/clamber-human-evaluation-v1'
P={'ink':'#26384c','muted':'#536c99','track':'#dfe6ef','rule':'#d4deea','paper':'#ffffff','resolving':'#157f76','narrowing':'#85CED1','unhelpful':'#B65370','darklabel':'#172a40'}
COLORS=['resolving','narrowing','unhelpful']

def t(x,y,s,size=13,cls='ink',weight=400,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" class="{cls}" fill="{P.get(cls,"#ffffff")}">{html.escape(str(s))}</text>'

def rect(x,y,w,h,fill,rx=0,extra=''):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" {extra}/>'

def svg(title,desc,height,body,animated=False):
    motion=''' @media(prefers-reduced-motion:no-preference){ .reveal { animation: reveal .6s ease-out both; } .r1 {animation-delay:.10s} .r2 {animation-delay:.32s} .r3 {animation-delay:.54s} .r4 {animation-delay:.82s} @keyframes reveal {from {opacity:0} to {opacity:1}} } @media(prefers-reduced-motion:reduce){.reveal{animation:none!important;opacity:1!important}} ''' if animated else ''
    css='''text{font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums} @media(prefers-color-scheme:dark){.ink{fill:#e2eaf5}.muted{fill:#a0b4da}.paper{fill:#0d1117}.rule{stroke:#344458}.track{fill:#26384c}}'''+motion
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="850" height="{height}" viewBox="0 0 850 {height}" role="img" aria-labelledby="title desc"><title id="title">{html.escape(title)}</title><desc id="desc">{html.escape(desc)}</desc><style>{css}</style>'+rect(0,0,850,height,P['paper'],0,'class="paper"')+body+'</svg>\n'

def line(x1,y,x2):
    return f'<path d="M{x1} {y}H{x2}" stroke="{P["rule"]}" class="rule" stroke-width="1"/>'

def pct(c,n):
    return str((Decimal(100)*Decimal(c)/Decimal(n)).quantize(Decimal("0.1"),rounding=ROUND_HALF_UP))+"%"

def read_csv(name):
    with (RUN/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def quality(rows,stats,animated=False):
    from collections import Counter
    data=read_csv('all_outputs.csv')
    cats=['resolving','narrowing','unhelpful','answer','invalid']
    fills=[P['resolving'],P['narrowing'],P['unhelpful'],P['track'],P['paper']]
    letters=['R','N','U','A','×']
    names=['Resolving','Narrowing','Unhelpful','Direct answer','Invalid']
    b=t(28,30,'CLAMBER / HUMAN EVALUATION',11,'muted',600)+t(28,62,'Clarification outcomes across 48 outputs',25,'ink',600)+t(28,86,'Qwen2.5-1.5B · 3 reviewers · 46 clarification questions rated by majority',13,'muted')+line(28,105,822)
    for i,cond in enumerate(['Optional / ambiguous','Instructed / ambiguous','Optional / clear']):
        c=Counter(r['outcome'] for r in data if r['condition']==cond); n=sum(c.values()); assert n==16
        y=133+i*82
        b+=t(28,y+15,cond.capitalize(),14,'ink',600)+t(28,y+35,f'{c["resolving"]+c["narrowing"]}/16 helpful',12,'muted')
        j=0
        for k,cat in enumerate(cats):
            for _ in range(c[cat]):
                x=248+j*35.8; extra='class="track"' if k==3 else 'class="paper" stroke="#8496aa" stroke-dasharray="3 2"' if k==4 else ''
                b+=rect(x,y,31,34,fills[k],3,extra)+t(x+15.5,y+22,letters[k],13,'white' if k in (0,2) else 'darklabel' if k==1 else 'ink',600,'middle');j+=1
        b+=t(248,y+51,'  ·  '.join(f'{c[k]} {k}' for k in cats if c[k]),11,'muted')
    b+=line(28,382,822)
    for i,name in enumerate(names):
        x=28+i*158; extra='class="paper" stroke="#8496aa" stroke-dasharray="3 2"' if i==4 else 'class="track"' if i==3 else ''
        b+=rect(x,400,19,19,fills[i],3,extra)+t(x+9.5,414,letters[i],10,'white' if i in (0,2) else 'darklabel' if i==1 else 'ink',600,'middle')+t(x+25,414,name,11,'ink')
    b+=line(28,435,822)+t(28,459,'HELPFUL CLARIFICATIONS ON AMBIGUOUS REQUESTS',11,'muted',600)+t(28,495,'1/16  (6.25%)',23,'ink',600)+t(260,495,'→',22,'muted')+t(310,495,'9/16  (56.25%)',23,'ink',600)+t(822,495,'+50 pp',23,'ink',600,'end')+t(28,516,'Optional',12,'muted')+t(310,516,'Instructed',12,'muted')+t(28,545,'Each tile = one model output; grouped by outcome, not paired order. A and × were not rated.',11,'muted')+t(28,562,'Helpful = resolving or narrowing. Direct-answer correctness was not assessed here.',11,'muted')
    return svg('Clarification outcomes across 48 outputs','Optional ambiguous: 1 narrowing, 13 unhelpful, 1 direct answer, 1 invalid. Instructed ambiguous: 6 resolving, 3 narrowing, 7 unhelpful. Optional clear: 16 unhelpful.',578,b,animated)

def paired(animated=False):
    from collections import Counter
    pairs=read_csv('paired_outcomes.csv'); c=Counter((r['optional_helpful'],r['instructed_helpful']) for r in pairs)
    assert len(pairs)==16
    b=t(28,30,'CLAMBER / PAIRED COMPARISON',11,'muted',600)+t(28,62,'Helpful clarification on the same 16 requests',25,'ink',600)+t(28,86,'Ambiguous requests · both prompt conditions · all 16 matched pairs',13,'muted')+line(28,105,822)
    for i,(a,z,label) in enumerate([('0','1','Became helpful'),('1','1','Remained helpful'),('0','0','Remained not helpful'),('1','0','Lost helpful clarification')]):
        y=128+i*64; n=c[a,z]; b+=f'<g class="reveal r{i+1}">'+t(28,y+21,label,14,'ink',600)+t(815,y+21,str(n),21,'ink',600,'end')
        for j in range(n):
            x=300+j*45
            b+=rect(x,y,17,28,P['resolving'] if a=='1' else P['track'],3,'' if a=='1' else 'class="track"')+t(x+8.5,y+19,'H' if a=='1' else '–',10,'white' if a=='1' else 'ink',600,'middle')+t(x+21,y+19,'›',11,'muted',400,'middle')+rect(x+26,y,17,28,P['resolving'] if z=='1' else P['track'],3,'' if z=='1' else 'class="track"')+t(x+34.5,y+19,'H' if z=='1' else '–',10,'white' if z=='1' else 'ink',600,'middle')
        b+='</g>'
    b+=line(28,386,822)+t(28,411,'Each tile pair: optional → instructed. H = helpful; – = no helpful clarification.',12,'muted')+t(28,432,'No helpful clarification includes unhelpful questions, a direct answer, or an invalid output.',11,'muted')+t(28,453,'Descriptive paired comparison; no population-level causal claim.',11,'muted')
    return svg('Paired helpful clarification outcomes',f'{c["0","1"]} became helpful, {c["1","1"]} remained helpful, {c["0","0"]} remained not helpful, {c["1","0"]} lost helpful clarification.',470,b,animated)

def agreement(a):
    names=a['raters']; pairs={(r['rater_1'],r['rater_2']):r for r in a['pairwise']}
    b=t(28,30,'CLAMBER / HUMAN EVALUATION',11,'muted',600)+t(28,62,'Inter-annotator agreement',25,'ink',600)+t(28,86,'Pairwise nominal Cohen’s κ · 46 shared items',13,'muted')+line(28,105,822)
    x0=148;y0=151;sz=82
    for i,n in enumerate(names):
        b+=t(x0+i*sz+sz/2,135,n,12,'ink',600,'middle')+t(x0-10,y0+i*sz+sz/2+5,n,12,'ink',600,'end')
        for j in range(len(names)):
            x=x0+j*sz;y=y0+i*sz
            if i==j:
                b+=rect(x+2,y+2,sz-4,sz-4,P['track'],4,'class="track"')+t(x+sz/2,y+sz/2+5,'—',18,'muted',400,'middle')
            else:
                row=pairs.get((n,names[j])) or pairs[(names[j],n)]
                k=row['cohen_kappa']; fill=P['muted']
                b+=rect(x+2,y+2,sz-4,sz-4,fill,4)+t(x+sz/2,y+sz/2-2,f'{k:.3f}',20,'white',600,'middle')+t(x+sz/2,y+sz/2+17,f'{row["matches"]}/{row["n"]} agree',10,'white',400,'middle')
    b+=f'<path d="M435 128V395" stroke="{P["rule"]}" class="rule"/>'
    for i,(val,label,sub) in enumerate([(f'{a["fleiss_kappa"]:.3f}','Fleiss’ κ','Nominal · all 3 reviewers'),(f'{a["ordinal_krippendorff_alpha"]:.3f}','Krippendorff’s α','Ordinal · all 3 reviewers'),(f'{a["unanimous"]}/{a["items"]}','Unanimous items','5 items with a 2:1 majority')]):
        y=151+i*87
        b+=t(470,y+12,label,13,'muted',600)+t(470,y+44,val,30,'ink',600)+t(470,y+62,sub,12,'muted')
    b+=line(28,416,822)+t(28,437,'Agreement before adjudication; no original labels changed. Diagonal omitted.',11,'muted')
    return svg('Inter-annotator agreement','Pairwise Cohen kappa: Amira–Vlad 0.876; Amira–Victoria 0.779; Vlad–Victoria 0.770. Fleiss kappa 0.806; ordinal Krippendorff alpha 0.904. 41 of 46 unanimous.',454,b)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--png',action='store_true');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    with (RUN/'ratings_by_condition.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    assert [r['condition'] for r in rows]==['Optional / ambiguous','Optional / clear','Instructed / ambiguous']
    a=json.loads((RUN/'agreement.json').read_text())
    for name,content in [('clarification_quality',quality(rows,a)),('paired_helpfulness',paired()),('paired_helpfulness_animated',paired(True)),('annotator_agreement',agreement(a))]:
        (out/(name+'.svg')).write_text(content,encoding='utf-8')
        if args.png and not name.endswith('_animated'):
            import cairosvg
            cairosvg.svg2png(bytestring=content.encode(),write_to=str(out/(name+'.png')),scale=2)
if __name__=='__main__':main()
