"""Figure 3 values (exposure ladder: online NLL, familiarity, matched binding) extracted from STORED results (CPU, read-only; NEW file; coordinator 2027-01-02 18:23 KST for Hans "그림부터 좀 만들어봐"; implementation thread 01/02; descriptive).
Models / sources (main BindBench U12 stream, 16 read facts x 16 candidates = gold + 11 exposed + 4 never, exposures 1..128):
  TTT-Linear / TTT-MLP / E2-TTT (jobs 1411-1414): experiments/exp13_native_ttt/{m}_main/{m}_bind_s*.json, stream u12, reads IMM (no background context; E2-TTT: SWA KV removed) and DEL8192 (8192-token background before the read); the stored R1 item; definitions of e63_native_analyze.measures (copied).
  TTT-E2E NAT (job 1384): experiments/exp07_write_ladder/onlinenll/kvmulti_s*.json arm NAT + W0_R1 (R1 item; BOS + 8192 SQuAD, first 1024 hidden); definitions of e59_onlinenll_analyze.meas (copied); online NLL per token class from onlinenll_NAT_s*.npz + onlinenll_classes_s*.npz.
Online NLL at exposure e = NLL of chunk index e (weights after e exposures, before the update of chunk e); chunks 0..127, so e = 128 has no online NLL (chunk 127 is given).
  .venv/bin/python e74_fig3_extract.py [--out FILE] [--json FILE]"""
import sys,os,json,random
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;OUT=g('--out');JS=g('--json');L=[];RES={}
ROOT='experiments';EX=[1,2,4,8,16,32,64,128];NLLK=[0,1,2,4,8,16,32,64,127]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:.3f} (n {n})'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] n {n}'
def seeds_str(v):return ' '.join(f'{x:.3f}' for x in v)
def lse(x):m=x.max(1,keepdims=True);return (m+np.log(np.exp(x-m).sum(1,keepdims=True)))[:,0]
def measures(S,W,items):
    S=np.asarray(S,float);W=np.asarray(W,float);ex=np.asarray(items[0]['cand_exposed']);ne=int(ex.sum());C=S[:,:ne];d=S-W
    fam=d[:,1:ne].mean(1)-d[:,ne:].mean(1);cf=[it['cand_fact'] for it in items];facts=[it['fact'] for it in items];bind=[]
    for p,fp in enumerate(facts):
        oth=[d[q,cf[q].index(fp)] for q in range(len(items)) if q!=p and fp in cf[q][1:ne]];bind.append(d[p,0]-np.mean(oth))
    return dict(bind=float(np.mean(bind)),fam=float(fam.mean()),top1=float((C.argmax(1)==0).mean()))
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas_nat(dS,W0,seed):
    dS=np.asarray(dS,float);W0=np.asarray(W0,float);cf=cands(seed);mb=[]
    for f in range(16):
        oth=[dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]];mb.append(dS[f,0]-np.mean(oth))
    S=W0+dS;return dict(bind=float(np.mean(mb)),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))),top1=float(np.mean(S[:,:12].argmax(1)==0)))
def block(name,per):
    # per: {exposure: {seed: dict}}
    RES[name]={str(e):{str(s):v for s,v in d.items()} for e,d in per.items()}
    for key in ('bind','fam','top1'):
        pr(f'  {name} {key}:')
        for e in EX:
            if e not in per:pr(f'    e{e:<4d} not stored');continue
            d=per[e];sl=sorted(d);v=[d[s][key] for s in sl];pr(f'    e{e:<4d} {ci(v)} | seeds {sl}: {seeds_str(v)}')
pr('== Figure 3 extraction: R1 (the stored R1 item = 1 frame) per exposure; matched binding and familiarity W0-corrected (change vs the checkpoint / W0 scores); top-1 among the 12 exposed (chance 1/12); mean [95 % t-CI] over seeds')
for m,lab in (('tttlin','TTT-Linear'),('tttmlp','TTT-MLP'),('e2ttt','E2-TTT')):
    D=f'{ROOT}/exp13_native_ttt/{m}_main';SL=[s for s in (231,232,233,234) if os.path.exists(f'{D}/{m}_bind_s{s}.json')]
    R={s:json.load(open(f'{D}/{m}_bind_s{s}.json')) for s in SL};ME={s:json.load(open(f'{ROOT}/exp13_native_ttt/data/{m}_s{s}.json')) for s in SL}
    pr(f'\n######## {lab} ({m}), seeds {SL}, stream u12')
    for rd in ('IMM','DEL8192'):
        per={e:{s:measures(R[s]['streams']['u12'][str(e)][rd],R[s]['W0'],ME[s]['items']) for s in SL} for e in EX if all(rd in R[s]['streams']['u12'][str(e)] for s in SL)}
        block(f'{lab} R1 {rd}',per)
    pr(f'  {lab} online NLL (all tokens of the chunk; native forward over the whole stream; no per-class split stored):')
    RES[f'{lab} online NLL all']={}
    for k in NLLK:
        v=[R[s]['streams']['u12']['online_nll']['per_chunk'][k] for s in SL];RES[f'{lab} online NLL all'][str(k)]=dict(zip(map(str,SL),v));pr(f'    chunk {k:<4d} {ci(v)} | seeds {SL}: {seeds_str(v)}')
    pr(f'  {lab} online NLL of fact-sentence / answer tokens: not stored')
D=f'{ROOT}/exp07_write_ladder/onlinenll';SL=list(range(231,239))
pr(f'\n######## TTT-E2E NAT, seeds {SL}')
per={}
for s in SL:
    j=json.load(open(f'{D}/kvmulti_s{s}.json'));W0=np.asarray(j['W0_R1']);arm=j['arms']['NAT']
    for e in EX:per.setdefault(e,{})[s]=meas_nat(arm['reads'][str(e)]['dS1'],W0,s)
block('TTT-E2E NAT R1',per)
for c in ('all','fact','ans','fact_read','ans_read'):
    pr(f'  TTT-E2E NAT online NLL ({c} tokens, token-weighted per chunk):');RES[f'NAT online NLL {c}']={}
    for k in NLLK:
        v=[]
        for s in SL:
            z=np.load(f'{D}/onlinenll_NAT_s{s}.npz');M=np.load(f'{D}/onlinenll_classes_s{s}.npz');mk=(M[c]&z['valid'])[k];v.append(float(np.where(mk,z['nll'][k].astype(float),0).sum()/max(mk.sum(),1)))
        RES[f'NAT online NLL {c}'][str(k)]=dict(zip(map(str,SL),v));pr(f'    chunk {k:<4d} {ci(v)} | seeds {SL}: {seeds_str(v)}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
if JS:json.dump(RES,open(JS,'w'))
