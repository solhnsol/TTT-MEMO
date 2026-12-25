"""Re-analysis of job 1293 (E57 band-width sweep, 11/14) from its STORED read files (Hans 12/26 KST request: "Job 1293 ... 기존 저장 결과만으로 Binding 재분석 가능 여부"; CPU only; NEW file; implementation thread 12/26; descriptive).
Stored: e57_band_dist2/w<W>/E55_bd<W>_NATMASK_s<seed>.read.json (W = 64, 512, 768, 1024, 2048, 4096) and e57_k0conf16/E55_k0c16_{NATS,NATMASK}_s<seed>.read.json (NATS and W = 256), seeds 71-78, world v3_16_1 (16 facts, each question's 16 candidates = the 16 world places, all exposed; gold position varies), read 'out' (fact-free neutral tail) at 16 / 32 / 64 / 128 exposures and 'in_g0' (the last 8 real chunks, no mask) at 128; per-candidate summed log-probabilities of the 16 fact questions (4 'ctrl' rows ignored). NOT stored: W0 candidate scores (so changes vs W0, familiarity exposed vs never-exposed and the W0-referenced matched binding cannot be computed), the weight states (deleted), never-exposed candidates in the fact questions.
Computed here per width and read: absolute Answer / Candidate-set / Within-set NLL over the 16 candidates (C = all exposed; within uniform ln16 = 2.773), top-1, gold rank; the NATS-referenced matched binding (change vs NATS of the gold minus the mean change of the same place under the other 15 questions) = the binding part of the band effect; seed mean [95 % t-CI] same-sign/8.
  python3 e61_1293_reanalysis.py [--out FILE]"""
import sys,os,json,itertools
import numpy as np
from scipy import stats
OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
B='experiments/exp07_write_ladder';SL=list(range(71,79));WS=[64,256,512,768,1024,2048,4096]
def path(arm,w,s):
    if arm=='NATS':return f'{B}/e57_k0conf16/E55_k0c16_NATS_s{s}.read.json'
    if w==256:return f'{B}/e57_k0conf16/E55_k0c16_NATMASK_s{s}.read.json'
    return f'{B}/e57_band_dist2/w{w}/E55_bd{w}_NATMASK_s{s}.read.json'
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x):m=x.max(1,keepdims=True);return (m+np.log(np.exp(x-m).sum(1,keepdims=True)))[:,0]
def load(arm,w,s,e,key):
    d=json.load(open(path(arm,w,s)));fact=np.array([k=='fact' for k in d['meta']['kind']]);S=np.array(d['read'][str(e)][key],float)[fact[:len(d['read'][str(e)][key])]];g=np.array(d['meta']['gold_idx'])[fact];cf=[d['meta']['cand_fact'][i] for i in np.flatnonzero(fact)];fid=[d['meta']['fact'][i] for i in np.flatnonzero(fact)]
    return S,g,cf,fid
def meas(S,g):
    a=-S[np.arange(len(g)),g];st_=-lse(S);return dict(answer=a.mean(),set=st_.mean(),within=(a-st_).mean(),top1=float((S.argmax(1)==g).mean()),rank=float(np.mean([1+(S[i]>S[i,g[i]]).sum() for i in range(len(g))])))
def mbind(S,R,g,cf,fid):
    d=S-R;col={}
    for q in range(len(g)):
        for j,f in enumerate(cf[q]):col.setdefault(f,[]).append((q,j))
    out=[]
    for p in range(len(g)):
        f=fid[p];oth=[d[q,j] for q,j in col[f] if q!=p];out.append(d[p,g[p]]-np.mean(oth))
    return float(np.mean(out))
pr('JOB 1293 re-analysis (stored reads only): seeds 71-78, world v3_16_1, C = the 16 exposed places (within-set uniform ln16 = 2.773). No W0 scores stored -> binding is NATS-referenced.')
for key,exps in (('out',(16,32,64,128)),('in_g0',(128,))):
    for e in exps:
        pr(f'\n== read {key} at exposure {e}: absolute Answer | Set | Within | top-1 | rank; NATS-referenced matched binding (arm - NATS)')
        for arm,w in [('NATS',None)]+[('NATMASK',x) for x in WS]:
            M=[];MB=[]
            for s in SL:
                S,g,cf,fid=load(arm,w,s,e,key);M.append(meas(S,g))
                if arm!='NATS':R,_,_,_=load('NATS',None,s,e,key);MB.append(mbind(S,R,g,cf,fid))
            lab='NATS(8192)' if arm=='NATS' else f'W{w}'
            pr(f'  {lab:10s} answer {st([m["answer"] for m in M])} | set {st([m["set"] for m in M])} | within {st([m["within"] for m in M])} | top1 {np.mean([m["top1"] for m in M]):.3f} | rank {np.mean([m["rank"] for m in M]):5.2f}'+('' if arm=='NATS' else f' | bind vs NATS {st(MB)}'))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
