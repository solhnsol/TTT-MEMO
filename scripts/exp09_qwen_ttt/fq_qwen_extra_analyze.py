"""FQA Qwen (job 1381) pieces that e59_qwen_grid_analyze.py cannot do because W0 was not read for them (CPU; NEW file; queue thread 12/07; descriptive): arm-only clean reread top-1, pair difference D (no W0), intro bg read against the plain W0 baseline is already in the analyzer; here the original-paper 4-way MCQ and the clean / pair raw numbers.
  python fq_qwen_extra_analyze.py --dir fq_qwen_pod/fq_qwen [--seeds 211,...,218]"""
import sys,json,os
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SEEDS=[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')]
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
L=lambda p:json.load(open(p)) if os.path.exists(p) else None
R={(arm,s):L(f'{D}/e59qg_{arm}_s{s}.json') for arm in ('NAT','V2F','V3F','ISO1') for s in SEEDS}
acc=lambda S:float(np.mean(np.asarray(S,float)[:16].argmax(1)==0))
print(f'FQA Qwen extra analysis: seeds {SEEDS}')
print('== clean reread (W0 not read): top-1 accuracy of arm scores')
for arm in ('V2F','V3F'):
    for v in ('R8c','R8b'):print(f'  {arm} {v}: {tci([acc(R[(arm,s)]["extra"]["clean"][v]) for s in SEEDS if R[(arm,s)]])}')
    print(f'  {arm} R8c - R8b: {tci([acc(R[(arm,s)]["extra"]["clean"]["R8c"])-acc(R[(arm,s)]["extra"]["clean"]["R8b"]) for s in SEEDS if R[(arm,s)]])}')
for v in ('R8c','R8b'):print(f'  V2F - V3F {v}: {tci([acc(R[("V2F",s)]["extra"]["clean"][v])-acc(R[("V3F",s)]["extra"]["clean"][v]) for s in SEEDS if R[("V2F",s)]])}')
print('== pair read (no W0): D = score(correct place) - score(partner place), mean over 176 pairs; share D>0')
def Dp(arm,v):
    out=[];sh=[]
    for s in SEEDS:
        r=R[(arm,s)]
        if not r:continue
        A=np.asarray(r['extra']['pair'][v],float);d=A[:,0]-A[:,1];out.append(d.mean());sh.append((d>0).mean())
    return np.array(out),np.array(sh)
for arm in ('NAT','V2F','V3F'):
    for v in ('P2','P2b'):
        d,sh=Dp(arm,v);print(f'  {arm} {v}: D {tci(d)} | share D>0 mean {sh.mean():.3f} (minus 0.5: {tci(sh-0.5)})')
for v in ('P2','P2b'):
    print(f'  {v}: V3F - V2F {tci(Dp("V3F",v)[0]-Dp("V2F",v)[0])} | V2F - NAT {tci(Dp("V2F",v)[0]-Dp("NAT",v)[0])} | V3F - NAT {tci(Dp("V3F",v)[0]-Dp("NAT",v)[0])}')
print('== original-paper 4-way MCQ (16 read facts): acc / acc_norm; plain and SQ8 framings')
M={s:L(f'{D}/mcq/fq_mcq_qwen_s{s}.json') for s in SEEDS}
for fr in ('plain','sq8'):
    print(f'  -- {fr}')
    arms=[x for x in ('W0','NAT','V2F','V3F','ISO1') if all(M[s] and x in M[s]['summary'] for s in SEEDS)]
    for arm in arms:print(f'  {arm}: acc {tci([M[s]["summary"][arm][fr]["acc"] for s in SEEDS])} | acc_norm {tci([M[s]["summary"][arm][fr]["acc_norm"] for s in SEEDS])} | acc_all {tci([M[s]["summary"][arm][fr]["acc_all"] for s in SEEDS])}')
    for x,y in (('ISO1','NAT'),('V2F','NAT'),('V3F','NAT'),('V3F','V2F'),('ISO1','W0'),('NAT','W0')):
        if x in arms and y in arms:print(f'  {x}-{y}: acc {tci([M[s]["summary"][x][fr]["acc"]-M[s]["summary"][y][fr]["acc"] for s in SEEDS])}')
