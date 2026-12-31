"""Facts Only control, TTT-Linear / TTT-MLP (Hans 12/31 10:04 KST; GPU; NEW file; e63_* unchanged and imported; implementation thread 12/31).
Per (seed, pair, orig / swap) and read point e = 1, 2, 4, 8, 16, 32: state = the final scan carry of ONE masked forward over the Facts Only prefix of e67_lowrep_fo_prep.py (BOS + e exposures of the two fact sentences, no background) padded at its end to the 16-token mini-batch (official JAX TTT, fixed length 4096); from that ONE state every row is read frozen (lr 0, fresh rows): all 1424 query rows (EX early Exact, PN, R1) and the Recent Exact rows of read point e (lr_exr_*.json); W0 once. Output 1 (lr_<model>_s*_p*.json, the 1424 format: scores[v][e]['REC'] over all 1424 queries) and output 2 (lr_exr_<model>_s*_p*.json, the 1425c format: EX + EXr + Facts Only annotations), read by e67_lowrep_analyze.py / e67_lowrep_exr_analyze.py; state after exposure 32 saved.
  python3 e67_lowrep_fo_run.py --model tttlin|tttmlp --seed 231 --pair 0 --data D --out O [--check]"""
import sys,os,json,time,pathlib,hashlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'exp13_native_ttt'))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
MODEL=g('--model');SEED=int(g('--seed','231'));PAIR=int(g('--pair','0'));D=pathlib.Path(g('--data'));OUT=pathlib.Path(g('--out'));CHECK='--check' in a
EX=[1,2,4,8,16,32];OUT.mkdir(parents=True,exist_ok=True);(OUT/'states').mkdir(exist_ok=True)
def log(*x):print(*x,flush=True)
meta=json.load(open(D/f'lr_s{SEED}_p{PAIR}.json'));XR=json.load(open(D/f'lr_exr_s{SEED}_p{PAIR}.json'));FO=json.load(open(D/f'lr_fo_s{SEED}_p{PAIR}.json'));Z=np.load(D/f'lr_fo_tttlin_s{SEED}_p{PAIR}.npz')
NC=len(meta['cands']);Q=meta['queries'];NQ=len(Q);exi=[i for i,q in enumerate(Q) if q['fmt']=='EX'];SEP=FO['separator'][-1]
ROWS=[list(map(int,r)) for r in meta['rows']['tttlin']['rows']];SP=[tuple(s) for s in meta['rows']['tttlin']['spans']]
XRows=[list(map(int,r)) for r in XR['rows']['tttlin']['rows']];XSp=[tuple(s) for s in XR['rows']['tttlin']['spans']];XQ=XR['queries']
def rows_of(idx,RR,SS):return [RR[i*NC+c] for i in idx for c in range(NC)],[SS[i*NC+c] for i in idx for c in range(NC)]
def gold(q,v):own=0 if q['person']==meta['A'] else 1;return own if v=='orig' else 1-own
R1=dict(model=MODEL,condition='facts_only',seed=SEED,pair=PAIR,queries=Q,cands=meta['cands'],A=meta['A'],B=meta['B'],occ=meta['occ'],scores={'W0':None,'orig':{},'swap':{}},info={'orig':{},'swap':{}},gold={v:[gold(q,v) for q in Q] for v in ('orig','swap')},checks={},timing={})
R2=dict(model=MODEL,condition='facts_only',seed=SEED,pair=PAIR,A=meta['A'],B=meta['B'],cands=meta['cands'],ex_queries=[Q[i] for i in exi],exr_queries=XQ,annotations=FO['annotations'],scores={'orig':{},'swap':{}},W0={},checks={},timing={})
t0=time.monotonic()
if MODEL=='tttmlp':import e63_tttmlp_bind as M;T=M.T
else:import e63_tttjax_bind as T
T.NMAX=4096
import jax,jax.numpy as jnp
RN=T.Runner()
W0=RN.score(None,ROWS,SP).reshape(NQ,NC);R1['scores']['W0']=W0.tolist()
for e in EX:
    xi=[j for j,q in enumerate(XQ) if q['e']==e];xr,xs=rows_of(xi,XRows,XSp);R2['W0'][str(e)]=RN.score(None,xr,xs).reshape(len(xi),NC).tolist()
for v in ('orig','swap'):
    ids=Z[v].tolist();ends=FO['ends'][v]
    for e in EX:
        t=time.monotonic();n=ends[e-1];pad=(-n)%16;pre=ids[:n]+[SEP]*pad;assert len(pre)<=T.NMAX;st,P=RN.state(pre,len(pre));assert P==len(pre)
        fin=bool(all(bool(jnp.isfinite(x_).all()) for s_ in st for x_ in s_.values()));assert fin
        S=RN.score(st,ROWS,SP).reshape(NQ,NC);xi=[j for j,q in enumerate(XQ) if q['e']==e];xr,xs=rows_of(xi,XRows,XSp);XS=RN.score(st,xr,xs).reshape(len(xi),NC)
        R1['scores'][v][str(e)]={'REC':S.tolist()};R1['info'][v][str(e)]=dict(tokens=n,tokens_padded=len(pre),pad=pad,updates=P//16,update_unit='16-token mini-batch',finite=fin)
        R2['scores'][v][str(e)]={'REC':{'EX':S[exi].tolist(),'EXr':XS.tolist(),'exr_index':xi}}
        if e==32:
            p=OUT/'states'/f'{MODEL}_fo_s{SEED}_p{PAIR}_{v}_e32.npz';np.savez(p,**{f'L{i:02d}_{k}':np.asarray(x_) for i,s_ in enumerate(st) for k,x_ in s_.items()},last_tokens=np.asarray(ids[n-3:n]),position=np.asarray(n));R1['info'][v]['32']['state']=dict(file=str(p),bytes=p.stat().st_size)
        if CHECK and e==1 and v=='orig':
            # the padded prefix: carry after P must not depend on tokens after it (lr 0 beyond P): same state with extra tokens appended
            st2,P2=RN.state(pre+ids[n:n+64],len(pre));d=max(float(jnp.abs(x_[k]-y_[k]).max()) for x_,y_ in zip(st,st2) for k in x_);R1['checks']['state after P independent of later tokens (max abs)']=d;log(f'check: state after the padded prefix vs the same prefix + 64 later tokens (masked): max abs {d:.3g}');assert d<1e-4,d
        log(f'{MODEL} FO s{SEED} p{PAIR} {v} e{e}: tokens {n} (+{pad} pad), updates {P//16} | {time.monotonic()-t:.1f}s')
R1['timing']['total_s']=R2['timing']['total_s']=time.monotonic()-t0
json.dump(R1,open(OUT/f'lr_{MODEL}_s{SEED}_p{PAIR}.json','w'));json.dump(R2,open(OUT/f'lr_exr_{MODEL}_s{SEED}_p{PAIR}.json','w'));log(f'wrote {OUT} {MODEL} s{SEED} p{PAIR} {time.monotonic()-t0:.0f}s')
