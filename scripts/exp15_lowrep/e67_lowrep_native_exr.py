"""Recent Exact (EXr) for the native low-repetition streams, e1-e32 (Hans 12/31 00:05 KST "네 모델 모두 1–32회 추가 ... 기존 Early Exact와 Recent Exact를 동일한 상태에서 평가"; GPU; NEW file; e67_lowrep_native.py (job 1424) and its outputs unchanged; implementation thread 12/31).
Per (seed, pair, variant orig / swap) and read point e = 1, 2, 4, 8, 16, 32 the state is RECOMPUTED exactly as in e67_lowrep_native.py (TTT-Linear / TTT-MLP: one masked forward, recurrent-state rows lr 0; E2-TTT: one native forward, KV OFF = fast weights patched + fixed-length fresh rows, KV ON = cache deep-copied per query + token-by-token decode); from that ONE state both the early Exact rows (EX, chunks 0-3; the 1424 rows) and the Recent Exact rows (EXr of e67_lowrep_exr_prep.py, the 2 queries of read point e) are read; W0 for the EXr rows. The EX scores must reproduce the stored 1424 scores of the same rows (max |diff| <= --tol 0.05 with --check, recorded for every stream). Elapsed tokens since the end of each sentence and its window status (E2-TTT: full / partial / none in the 512-token window of the last row token) are copied from the EXr file. No states are saved (1424 saved e32).
  python3 e67_lowrep_native_exr.py --model tttlin|tttmlp|e2ttt --seed 231 --pair 0 --data D --prev P --out O [--check]"""
import sys,os,json,time,pathlib,copy
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'exp13_native_ttt'))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
MODEL=g('--model');SEED=int(g('--seed','231'));PAIR=int(g('--pair','0'));D=pathlib.Path(g('--data'));PREV=pathlib.Path(g('--prev'));OUT=pathlib.Path(g('--out'));CHECK='--check' in a;TOL=float(g('--tol','0.05'))
EX=[1,2,4,8,16,32];CH=1024;OUT.mkdir(parents=True,exist_ok=True);TOK='e2ttt' if MODEL=='e2ttt' else 'tttlin'
def log(*x):print(*x,flush=True)
meta=json.load(open(D/f'lr_s{SEED}_p{PAIR}.json'));XR=json.load(open(D/f'lr_exr_s{SEED}_p{PAIR}.json'));Z=np.load(D/f'lr_{TOK}_s{SEED}_p{PAIR}.npz');PRV=json.load(open(PREV/f'lr_{MODEL}_s{SEED}_p{PAIR}.json'))
NC=len(meta['cands']);Q=meta['queries'];exi=[i for i,q in enumerate(Q) if q['fmt']=='EX']
R0=[list(map(int,r)) for r in meta['rows'][TOK]['rows']];S0=[tuple(s) for s in meta['rows'][TOK]['spans']]
XRows=[list(map(int,r)) for r in XR['rows'][TOK]['rows']];XSp=[tuple(s) for s in XR['rows'][TOK]['spans']];XQ=XR['queries']
def rows_of(idx,RR,SS):return [RR[i*NC+c] for i in idx for c in range(NC)],[SS[i*NC+c] for i in idx for c in range(NC)]
EXR,EXS=rows_of(exi,R0,S0)
RES=dict(model=MODEL,seed=SEED,pair=PAIR,A=meta['A'],B=meta['B'],cands=meta['cands'],ex_queries=[Q[i] for i in exi],exr_queries=XQ,annotations=XR['annotations'][TOK],scores={'orig':{},'swap':{}},W0={},checks={},timing={})
def gold(q,v):own=0 if q['person']==meta['A'] else 1;return own if v=='orig' else 1-own
RES['gold']={v:{'EX':[gold(Q[i],v) for i in exi],'EXr':[gold(q,v) for q in XQ]} for v in ('orig','swap')}
def repro(v,e,rd,s):
    ref=np.asarray(PRV['scores'][v][str(e)][rd])[exi];d=float(np.abs(np.asarray(s)-ref).max());RES['checks'].setdefault('EX vs 1424 stored (max abs)',{})[f'{v} e{e} {rd}']=d
    if CHECK:assert d<=TOL,('1424 EX scores not reproduced',v,e,rd,d)
    return d
t0=time.monotonic()
if MODEL in ('tttlin','tttmlp'):
    if MODEL=='tttmlp':import e63_tttmlp_bind as M;T=M.T
    else:import e63_tttjax_bind as T
    T.NMAX=32*CH+64
    RN=T.Runner()
    for e in EX:
        xi=[j for j,q in enumerate(XQ) if q['e']==e];xr,xs=rows_of(xi,XRows,XSp);RES['W0'][str(e)]=RN.score(None,xr,xs).reshape(len(xi),NC).tolist()
    for v in ('orig','swap'):
        ids=Z[v].tolist()
        for e in EX:
            t=time.monotonic();pre=ids[:e*CH];st,P=RN.state(pre,len(pre));assert P==len(pre)==e*CH
            ex=RN.score(st,EXR,EXS).reshape(len(exi),NC);d=repro(v,e,'REC',ex);xi=[j for j,q in enumerate(XQ) if q['e']==e];xr,xs=rows_of(xi,XRows,XSp);xs_=RN.score(st,xr,xs).reshape(len(xi),NC)
            RES['scores'][v][str(e)]={'REC':{'EX':ex.tolist(),'EXr':xs_.tolist(),'exr_index':xi}};log(f'{MODEL} s{SEED} p{PAIR} {v} e{e}: EX vs 1424 max {d:.3g} | {time.monotonic()-t:.1f}s')
else:
    import torch
    import e63_e2ttt_bind_d as B
    m,snap=B.load();L=len(B.ttt_layers(m))
    @torch.no_grad()
    def score_fixed(rows,spans,T_=64,bs=64):
        res=[]
        for i in range(0,len(rows),bs):
            R=rows[i:i+bs];S=spans[i:i+bs];x=torch.full((bs,T_),2,dtype=torch.long,device='cuda')
            for j,r in enumerate(R):x[j,:len(r)]=torch.as_tensor(r)
            lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits.float(),-1)
            for j,(a_,b_) in enumerate(S):res.append(float(lp[j,a_-1:b_-1].gather(-1,x[j,a_:b_,None])[:,0].sum()))
        return np.asarray(res)
    @torch.no_grad()
    def step(tok,cache):
        o=m(input_ids=torch.tensor([[int(tok)]],device='cuda'),past_key_values=cache,use_cache=True);return torch.log_softmax(o.logits[0,-1].float(),-1),o.past_key_values
    @torch.no_grad()
    def kvon(cache,rows,spans):
        nq=len(rows)//NC;out=np.zeros((nq,NC))
        for qi in range(nq):
            r0=rows[qi*NC];a0,_=spans[qi*NC];pref=r0[1:a0];c1=copy.deepcopy(cache)
            for tk_ in pref:lp,c1=step(tk_,c1)
            for j in range(NC):
                r=rows[qi*NC+j];a_,b_=spans[qi*NC+j];cand=r[a_:b_];s=float(lp[cand[0]])
                if len(cand)>1:
                    c2=copy.deepcopy(c1)
                    for k_ in range(len(cand)-1):lp2,c2=step(cand[k_],c2);s+=float(lp2[cand[k_+1]])
                    del c2
                out[qi,j]=s
            del c1
        return out
    for e in EX:
        xi=[j for j,q in enumerate(XQ) if q['e']==e];xr,xs=rows_of(xi,XRows,XSp);RES['W0'][str(e)]=score_fixed(xr,xs).reshape(len(xi),NC).tolist()
    for v in ('orig','swap'):
        ids=Z[v].tolist()
        for e in EX:
            t=time.monotonic();pre=ids[:e*CH];cache,_=B.native(m,pre);st=B.fast_state(cache,L);assert int(st[0]['buf'])==0
            xi=[j for j,q in enumerate(XQ) if q['e']==e];xr,xs=rows_of(xi,XRows,XSp)
            with B.Patch(m,st):exoff=score_fixed(EXR,EXS).reshape(len(exi),NC);xoff=score_fixed(xr,xs).reshape(len(xi),NC)
            exon=kvon(cache,EXR,EXS);xon=kvon(cache,xr,xs);d1=repro(v,e,'KVOFF',exoff);d2=repro(v,e,'KVON',exon);del cache,st
            RES['scores'][v][str(e)]={'KVOFF':{'EX':exoff.tolist(),'EXr':xoff.tolist(),'exr_index':xi},'KVON':{'EX':exon.tolist(),'EXr':xon.tolist(),'exr_index':xi}}
            log(f'e2ttt s{SEED} p{PAIR} {v} e{e}: EX vs 1424 max KVOFF {d1:.3g} KVON {d2:.3g} | {time.monotonic()-t:.1f}s')
RES['timing']['total_s']=time.monotonic()-t0;fn=OUT/f'lr_exr_{MODEL}_s{SEED}_p{PAIR}.json';json.dump(RES,open(fn,'w'));log(f'wrote {fn} {RES["timing"]["total_s"]:.0f}s')
