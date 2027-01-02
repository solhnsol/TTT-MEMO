"""Figure 3 values for E2-TTT with a NEUTRAL context (job 1437 results, CPU read-only; NEW file; coordinator 2027-01-02 18:26 KST; implementation thread 01/02; descriptive).
Source experiments/exp13_native_ttt/neutral/neu_e2ttt_s*.json; definitions = e73_e2ttt_neutral_analyze.meas (copied): per fact the rows of the format are averaged, W0-corrected matched binding / familiarity, absolute binding, top-1 among the 12 exposed (chance 1/12) over rows.
NEU = BOS + ~487 neutral SQuAD tokens + row (<= 511 tokens, no TTT update); IMM0 = row alone; W0 read the same way in each condition (NEU W0 for NEU, IMM0 W0 for IMM0). Paired difference NEU - IMM0 per seed.
  .venv/bin/python e74b_fig3_neutral.py [--out FILE] [--json FILE]"""
import sys,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;OUT=g('--out');JS=g('--json');L=[];RES={}
D='experiments/exp13_native_ttt/neutral'
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:.3f} (n {n})'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] n {n}'
def bind(M,cf):return float(np.mean([M[p,0]-np.mean([M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
def meas(S,W,cf,idx):
    Sb=np.stack([S[ix].mean(0) for ix in idx]);Wb=np.stack([W[ix].mean(0) for ix in idx]);d=Sb-Wb;rows=[i for ix in idx for i in ix]
    return dict(bind=bind(d,cf),bind_abs=bind(Sb,cf),fam=float((d[:,1:12].mean(1)-d[:,12:].mean(1)).mean()),top1=float(np.mean([S[i,:12].argmax()==0 for i in rows])),answer=float(-np.mean([S[i,0] for i in rows])))
R={};[R.__setitem__(int(json.load(open(f))['seed']),json.load(open(f))) for f in sorted(glob.glob(f'{D}/neu_e2ttt_s*.json'))];SL=sorted(R)
FM={'R1 (3 frames)':lambda q:q['fmt']=='R1','R1own (stored item)':lambda q:q['fmt']=='R1' and q['own'],'EX':lambda q:q['fmt']=='EX','PN':lambda q:q['fmt']=='PN'}
ST=['W0']+[f'e{e}' for e in (1,2,4,8,16,32,64,128)]
pr(f'== E2-TTT neutral-context read (job 1437), seeds {SL}; NEU = ~487 neutral tokens + row in the SWA window vs IMM0 = row alone (= the earlier KV-removed read); W0 read the same way per condition; mean [95 % t-CI] over seeds, then per-seed values')
for fm,pred in FM.items():
    pr(f'\n######## {fm}')
    M={}
    for st in ST:
        for s in SL:
            J=R[s];Q=J['queries'];cf=J['cand_fact'];idx=[[i for i,q in enumerate(Q) if q['fact']==p and pred(q)] for p in range(16)]
            for rd in ('NEU','IMM0'):M[(st,s,rd)]=meas(np.asarray(J['scores'][f'{st}_{rd}']),np.asarray(J['scores'][f'W0_{rd}']),cf,idx)
    RES[fm]={st:{str(s):{rd:M[(st,s,rd)] for rd in ('NEU','IMM0')} for s in SL} for st in ST}
    for key in ('bind','fam','top1','bind_abs','answer'):
        pr(f'  {fm} {key}:')
        for st in ST:
            n=[M[(st,s,'NEU')][key] for s in SL];i=[M[(st,s,'IMM0')][key] for s in SL];d=[x-y for x,y in zip(n,i)]
            pr(f'    {st:<5s} NEU {ci(n)} | IMM0 {ci(i)} | NEU-IMM0 {ci(d)} | seeds NEU {" ".join(f"{x:.3f}" for x in n)} / IMM0 {" ".join(f"{x:.3f}" for x in i)}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
if JS:json.dump(RES,open(JS,'w'))
