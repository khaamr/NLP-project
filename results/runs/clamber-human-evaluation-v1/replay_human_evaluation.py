"""Replay agreement and majority summaries from the submitted, joined ratings CSV."""
import csv, collections, itertools, json, pathlib
p=pathlib.Path(__file__).resolve().parent
with (p/'ratings.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
labels=['unhelpful','narrowing','resolving']
names=['Amira','Vlad','Victoria']
assert len(rows)==len({r['review_id'] for r in rows})==46
a=[[labels.index(r[n+'_rating']) for n in names] for r in rows]
n=len(a); k=len(names)
c=[[r.count(i) for i in range(3)] for r in a]
m=[sum(r[i] for r in c) for i in range(3)]
po=sum(sum(x*(x-1) for x in r)/(k*(k-1)) for r in c)/n
pe=sum((x/(n*k))**2 for x in m)
fleiss=(po-pe)/(1-pe)
o=[[sum((r[i]*r[j]-(r[i] if i==j else 0))/(k-1) for r in c) for j in range(3)] for i in range(3)]
def dist(i,j):
    i,j=sorted((i,j))
    return 0 if i==j else (sum(m[i:j+1])-(m[i]+m[j])/2)**2
do=sum(o[i][j]*dist(i,j) for i in range(3) for j in range(3))
de=sum((m[i]*m[j]-(m[i] if i==j else 0))/(n*k-1)*dist(i,j) for i in range(3) for j in range(3))
alpha=1-do/de
print('Fleiss kappa:',fleiss,'Ordinal alpha:',alpha)
print('Unanimous:',sum(max(r)==3 for r in c))
for i,j in itertools.combinations(range(k),2):
    ma=collections.Counter(r[i] for r in a); mb=collections.Counter(r[j] for r in a)
    obs=sum(r[i]==r[j] for r in a)/n
    exp=sum(ma[x]*mb[x] for x in range(3))/n**2
    print(names[i],names[j],obs,(obs-exp)/(1-exp))
groups=collections.defaultdict(collections.Counter)
for r,counts in zip(rows,c):
    majority=labels[counts.index(max(counts))] if max(counts)>=2 else 'unresolved'
    assert majority==r['majority_rating']
    groups[r['condition']][majority]+=1
print(json.dumps(groups,indent=2))
