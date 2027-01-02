"""Table 1 re-read, E2-TTT low-repetition 2-fact streams with a NEUTRAL context before the row (coordinator 2027-01-02 18:28 / 18:29 KST, after the 1437 result: the KV OFF read of Table 1 saw the row alone, without any context in the SWA window; GPU; NEW file; e67_lowrep_native.py / e67_lowrep_native_exr.py and their outputs unchanged; e63_e2ttt_bind_d imported unchanged; implementation thread 01/02).
Per (seed, pair, variant orig / swap) and read point e = 1, 8, 32: the state is RECOMPUTED as in e67_lowrep_native.py (ONE native forward over the first e x 1024 stream tokens, pending buffer 0; only e32 states were saved by 1424).
Reads with the fast weights patched in (and W0 = checkpoint fast weights, read identically):
  IMM0 = the stored KV OFF read (row alone at position 0, fixed padded length 64, code of e67_lowrep_native_exr.score_fixed, copied); --check: EX (early Exact, the 1424 rows) must reproduce the stored 1424 KVOFF scores (max |diff| <= --tol 0.05).
  NEU  = BOS + the first N tokens of the neutral SQuAD tail of the e63 E2-TTT data file (no low-rep name / place; asserted on the decoded text) + '\\n' + row without BOS, ONE fresh forward (e63 score_rows); N = 509 - longest row without BOS, every sequence <= 511 tokens: no TTT update inside the read, the 512-token window holds only neutral text and the question (the same construction as job 1437).
Formats: EXs (early Exact = 1424 EX rows), EXr (the 2 Recent Exact queries of read point e, e67_lowrep_exr_prep), PN, R1; candidates = the 16 of the pair (P_A, P_B, 14 never exposed).
  python e75_lowrep_e2ttt_neutral.py --seeds 231,232,233,234 --pairs 0,1,2,3 [--check] [--out O]"""
import sys,os,json,time,pathlib
import numpy as np,torch
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'exp13_native_ttt'))
import e63_e2ttt_bind_d as B
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];PAIRS=[int(x) for x in g('--pairs','0,1,2,3').split(',')];CHECK='--check' in a;TOL=float(g('--tol','0.05'))
D=pathlib.Path(g('--data','experiments/exp15_lowrep/data'));PREV=pathlib.Path(g('--prev','experiments/exp15_lowrep/native'));E63=pathlib.Path(g('--e63','experiments/exp13_native_ttt/data'));OUT=pathlib.Path(g('--out','experiments/exp15_lowrep/neutral'))
EX=[int(x) for x in g('--expo','1,8,32').split(',')];CH=1024;SEP=13;OUT.mkdir(parents=True,exist_ok=True)
def log(*x):print(*x,flush=True)
m,snap=B.load();L=len(B.ttt_layers(m))
from tokenizers import Tokenizer
tk=Tokenizer.from_file(str(pathlib.Path(snap)/'tokenizer.json'))
@torch.no_grad()
def score_fixed(rows,spans,T_=64,bs=64):
    res=[]
    for i in range(0,len(rows),bs):
        R=rows[i:i+bs];S=spans[i:i+bs];x=torch.full((bs,T_),2,dtype=torch.long,device='cuda')
        for j,r in enumerate(R):x[j,:len(r)]=torch.as_tensor(r)
        lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits.float(),-1)
        for j,(a_,b_) in enumerate(S):res.append(float(lp[j,a_-1:b_-1].gather(-1,x[j,a_:b_,None])[:,0].sum()))
    return np.asarray(res)
def neutral(rows,spans,bg,N):
    R=[];S=[]
    for r,(a_,b_) in zip(rows,spans):assert r[0]==1;R.append([1]+bg[:N]+[SEP]+r[1:]);S.append((a_+N+1,b_+N+1))
    return R,S
first=True
for seed in SEEDS:
    bg=np.load(E63/f'e2ttt_s{seed}.npz')['background'].tolist()
    for pair in PAIRS:
        fn=OUT/f'neu_lr_e2ttt_s{seed}_p{pair}.json'
        if fn.exists():log('exists',fn);continue
        t0=time.monotonic();meta=json.load(open(D/f'lr_s{seed}_p{pair}.json'));XR=json.load(open(D/f'lr_exr_s{seed}_p{pair}.json'));Z=np.load(D/f'lr_e2ttt_s{seed}_p{pair}.npz');PRV=json.load(open(PREV/f'lr_e2ttt_s{seed}_p{pair}.json'))
        NC=len(meta['cands']);Q=meta['queries'];R0=[list(map(int,r)) for r in meta['rows']['e2ttt']['rows']];S0=[tuple(s) for s in meta['rows']['e2ttt']['spans']]
        XRows=[list(map(int,r)) for r in XR['rows']['e2ttt']['rows']];XSp=[tuple(s) for s in XR['rows']['e2ttt']['spans']];XQ=XR['queries']
        maxr=max(len(r) for r in R0+XRows)-1;N=509-maxr;assert N>=256,N
        txt=tk.decode(bg[:N]);bad=[w for w in [meta['A'],meta['B'],meta['PA'],meta['PB']]+list(meta['never']) if w in txt];assert not bad,('neutral text contains world words',bad)
        nR0,nS0=neutral(R0,S0,bg,N);nX,nXS=neutral(XRows,XSp,bg,N);assert max(len(r) for r in nR0+nX)<512
        def rows_of(idx,RR,SS):return [RR[i*NC+c] for i in idx for c in range(NC)],[SS[i*NC+c] for i in idx for c in range(NC)]
        RES=dict(model='e2ttt',seed=seed,pair=pair,A=meta['A'],B=meta['B'],cands=meta['cands'],queries=Q,exr_queries=XQ,neutral_tokens=N,neutral_source='e63 E2-TTT data background (SQuAD tail), world words absent',scores={},checks={},timing={})
        def read(st,key,e=None):
            xi=[j for j,q in enumerate(XQ) if q['e']==e] if e else [j for j,q in enumerate(XQ)]
            xr,xs=rows_of(xi,XRows,XSp);nxr,nxs=rows_of(xi,nX,nXS)
            with B.Patch(m,st):
                out={'IMM0':{'Q':score_fixed(R0,S0).reshape(len(Q),NC).tolist(),'EXr':score_fixed(xr,xs).reshape(len(xi),NC).tolist()},
                     'NEU':{'Q':B.score_rows(m,nR0,nS0,bs=32).reshape(len(Q),NC).tolist(),'EXr':B.score_rows(m,nxr,nxs,bs=32).reshape(len(xi),NC).tolist()},'exr_index':xi}
            RES['scores'][key]=out;return out
        t=time.monotonic();o=read(None,'W0');RES['timing']['W0']=time.monotonic()-t;d=float(np.abs(np.asarray(o['IMM0']['Q'])-np.asarray(PRV['scores']['W0'])).max());RES['checks']['W0 IMM0 vs stored 1424 W0 (max abs)']=d;log(f'W0 IMM0 vs 1424 max {d:.3g}')
        if CHECK:assert d<=TOL,('stored W0 not reproduced',d)
        for v in ('orig','swap'):
            ids=Z[v].tolist()
            for e in EX:
                t=time.monotonic();pre=ids[:e*CH];cache,_=B.native(m,pre);st=B.fast_state(cache,L);assert int(st[0]['buf'])==0;del cache
                o=read(st,f'{v}_e{e}',e);del st;torch.cuda.empty_cache()
                ref=np.asarray(PRV['scores'][v][str(e)]['KVOFF']);d=float(np.abs(np.asarray(o['IMM0']['Q'])-ref).max());RES['checks'][f'{v} e{e} IMM0 vs stored 1424 KVOFF (max abs, all 1424 rows)']=d
                if CHECK:assert d<=TOL,('stored KV OFF not reproduced',v,e,d)
                RES['timing'][f'{v}_e{e}']=time.monotonic()-t;log(f'e2ttt s{seed} p{pair} {v} e{e}: IMM0 vs 1424 KVOFF max {d:.3g} | {time.monotonic()-t:.1f}s')
        RES['timing']['total_s']=time.monotonic()-t0;json.dump(RES,open(fn,'w'));log(f'wrote {fn} {RES["timing"]["total_s"]:.0f}s')
