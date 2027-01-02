"""E2-TTT NIAH check, numeric baseline vs relation needles, split by window (CPU; NEW file; coordinator 2027-01-02: aggregate in-window (needle inside the last 512 tokens = length 512) and out-of-window (2K / 8K / 16K) separately; implementation thread 01/02; descriptive).
numeric: official niah_single_1-form needle at the relation-needle layout (e72b), accuracy per length and pooled by window [95 % Wilson].
relation: KV ON / KV OFF top-1 between the 2 exposed places (chance 0.5) per format, orig + swap prompts, per length and pooled by window [95 % t interval over pairs].
  python3 e72c_niah_pool.py --res DIR --data DIR [--out FILE]"""
import sys,json,math,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
RES=g('--res');DATA=g('--data');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def wilson(k,n):
    if n==0:return '-'
    p=k/n;z=1.96;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return f'{p:.3f} [{c-h:.3f},{c+h:.3f}] n {n}'
def ci(v):
    v=np.asarray(v,float);n=len(v)
    if n<2:return f'{v.mean():.3f} (n {n})' if n else '-'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{v.mean():.3f} [{v.mean()-h:.3f},{v.mean()+h:.3f}] n {n}'
WIN={'in-window (512)':lambda l:l<=512,'out-of-window (2K/8K/16K)':lambda l:l>512}
try:
    C=json.load(open(f'{RES}/niah_c_results.json'));pr('== numeric needle baseline (official niah_single_1 form, same haystack / length / depth 50 % as the relation needles)')
    for l in sorted({v['length'] for v in C.values()}):
        s=[v['score'] for v in C.values() if v['length']==l];pr(f'  length {l}: accuracy {wilson(sum(s),len(s))}')
    for w,f in WIN.items():
        s=[v['score'] for v in C.values() if f(v['length'])];pr(f'  {w}: accuracy {wilson(sum(s),len(s))}')
except FileNotFoundError:pr('== numeric needle baseline: no results')
try:R=json.load(open(f'{RES}/niah_b_results.json'))
except FileNotFoundError:R=None;pr('== relation needles: no results')
if R:
    pr('\n== relation needles, top-1 between the 2 exposed places (chance 0.5); unit = prompt-pair mean (orig and swap each scored against their own gold)')
    Q={};T=collections.defaultdict(list)
    for v in R['prompts'].values():
        s,p=v['seed'],v['pair'];q=Q.setdefault((s,p),json.load(open(f'{DATA}/niah_b_q_s{s}_p{p}.json')));qs=q['queries'];A_=q['A']
        for fm in ('EX','PN','R1'):
            idx=[i for i,x in enumerate(qs) if x['fmt']==fm]
            for rd in ('KVON','KVOFF'):
                S=np.asarray(v[rd])[idx];G=[(0 if qs[i]['person']==A_ else 1) if v['variant']=='orig' else (1 if qs[i]['person']==A_ else 0) for i in idx]
                T[(fm,rd,v['length'],s,p)].append(float(np.mean([S[k,G[k]]>S[k,1-G[k]] for k in range(len(G))])))
    for fm in ('EX','PN','R1'):
        for rd in ('KVON','KVOFF'):
            row=[]
            for l in sorted({k[2] for k in T}):row.append(f'{l}: {ci([np.mean(x) for k,x in T.items() if k[:3]==(fm,rd,l)])}')
            for w,f in WIN.items():
                per=collections.defaultdict(list)
                for k,x in T.items():
                    if k[:2]==(fm,rd) and f(k[2]):per[k[3:]].extend(x)
                row.append(f'{w}: {ci([np.mean(x) for x in per.values()])}')
            pr(f'  {fm} {rd} | '+' | '.join(row))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
