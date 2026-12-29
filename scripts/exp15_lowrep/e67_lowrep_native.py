"""Low-repetition 2-fact streams, native TTT models (Hans 12/30 07:27 KST; GPU; NEW file; e63_* unchanged and imported; implementation thread 12/30).
Per (seed, pair) and variant (orig / swap): the 1024-token-chunk stream of e67_lowrep_prep.py (Llama-2 tokens for TTT-Linear / TTT-MLP, Mistral tokens for E2-TTT); reads after exposures e = 1, 2, 4, 8, 16, 32 (stream = exactly 1024 e tokens, BOS included).
  TTT-Linear / TTT-MLP (official JAX; e63_tttjax_bind / e63_tttmlp_bind): state after the stream = the final scan carry of ONE masked forward (fixed length 32 x 1024 + 64; updates stop at the last complete 16-token mini-batch = the end of the stream, 64 e updates); recurrent-state read = every row (BOS + prefix + candidate) fresh with the state patched in, lr 0 (frozen, rows independent); W0 = checkpoint state.
  E2-TTT (official PyTorch; e63_e2ttt_bind_d): state = ONE native forward over the stream (2 e fast-weight updates; pending buffer checked = 0); KV OFF = the fast weights patched in, every row fresh (position 0, attention sees only the row, fixed padded length 64 / batch 64); KV ON = the cache (fast weights, momenta, buffer, 512-token attention window holding both latest mentions) deep-copied per query, the row (prefix without BOS: the stream ends with '\\n\\n') continued token by token, each candidate from its own copy (no 512-token chunk completes inside a row: pending 0 and rows < 64 tokens: frozen); W0 = checkpoint fast weights, fresh rows.
SAVED: the full state after exposure 32 of every stream (TTT: inner state per layer + the last 3 stream tokens for the conv context; E2-TTT: every cache entry of every layer (fast weights, momenta, buffer, attention window)) for a later continuation to 64 / 128 without replaying; per stream the processed tokens and update counts.
  python3 e67_lowrep_native.py --model tttlin|tttmlp|e2ttt --seed 231 --pair 0 --data D --out O [--check]"""
import sys,os,json,time,pathlib,hashlib,copy
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'exp13_native_ttt'))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
MODEL=g('--model');SEED=int(g('--seed','231'));PAIR=int(g('--pair','0'));D=pathlib.Path(g('--data'));OUT=pathlib.Path(g('--out'));CHECK='--check' in a
EX=[1,2,4,8,16,32];CH=1024;OUT.mkdir(parents=True,exist_ok=True);SD=OUT/'states';SD.mkdir(parents=True,exist_ok=True)
TOK='e2ttt' if MODEL=='e2ttt' else 'tttlin'
def log(*x):print(*x,flush=True)
def sha(p):h=hashlib.sha256();h.update(open(p,'rb').read());return h.hexdigest()
meta=json.load(open(D/f'lr_s{SEED}_p{PAIR}.json'));Z=np.load(D/f'lr_{TOK}_s{SEED}_p{PAIR}.npz');ROWS=[list(map(int,r)) for r in meta['rows'][TOK]['rows']];SPANS=[tuple(s) for s in meta['rows'][TOK]['spans']];Q=meta['queries'];NQ=len(Q);NC=len(meta['cands'])
RES=dict(model=MODEL,seed=SEED,pair=PAIR,queries=Q,cands=meta['cands'],A=meta['A'],B=meta['B'],occ=meta['occ'],scores={'W0':None,'orig':{},'swap':{}},info={'orig':{},'swap':{}},checks={},timing={})
def gold_idx(q,v):own=0 if q['person']==meta['A'] else 1;return own if v=='orig' else 1-own
RES['gold']={v:[gold_idx(q,v) for q in Q] for v in ('orig','swap')}
t0=time.monotonic()
if MODEL in ('tttlin','tttmlp'):
    if MODEL=='tttmlp':import e63_tttmlp_bind as M;T=M.T
    else:import e63_tttjax_bind as T
    T.NMAX=32*CH+64
    import jax,jax.numpy as jnp
    RN=T.Runner()
    t=time.monotonic();RES['scores']['W0']=RN.score(None,ROWS,SPANS).reshape(NQ,NC).tolist();RES['timing']['W0_s']=time.monotonic()-t
    for v in ('orig','swap'):
        ids=Z[v].tolist()
        for e in EX:
            t=time.monotonic();pre=ids[:e*CH];st,P=RN.state(pre,len(pre));assert P==len(pre)==e*CH,(P,len(pre))
            fin=bool(all(bool(jnp.isfinite(x_).all()) for s_ in st for x_ in s_.values()));assert fin
            RES['scores'][v][str(e)]={'REC':RN.score(st,ROWS,SPANS).reshape(NQ,NC).tolist()}
            RES['info'][v][str(e)]=dict(tokens=len(pre),updates=P//16,update_unit='16-token mini-batch',finite=fin)
            if e==32:
                p=SD/f'{MODEL}_s{SEED}_p{PAIR}_{v}_e32.npz';np.savez(p,**{f'L{i:02d}_{k}':np.asarray(x_) for i,s_ in enumerate(st) for k,x_ in s_.items()},last_tokens=np.asarray(pre[-3:]),position=np.asarray(len(pre)));RES['info'][v]['32']['state']=dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size)
            RES['timing'].setdefault('read_s',[]).append(time.monotonic()-t)
            log(f'{MODEL} s{SEED} p{PAIR} {v} e{e}: tokens {len(pre)}, updates {P//16} | {time.monotonic()-t:.1f}s')
else:
    import torch
    import e63_e2ttt_bind_d as B
    m,snap=B.load();L=len(B.ttt_layers(m))
    @torch.no_grad()
    def score_fixed(rows,spans,T_=64,bs=64):
        res=[]
        for i in range(0,len(rows),bs):
            R=rows[i:i+bs];S=spans[i:i+bs];x=torch.full((bs,T_),2,dtype=torch.long,device='cuda')
            for j,r in enumerate(R):assert len(r)<=T_;x[j,:len(r)]=torch.as_tensor(r)
            lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits.float(),-1)
            for j,(a_,b_) in enumerate(S):res.append(float(lp[j,a_-1:b_-1].gather(-1,x[j,a_:b_,None])[:,0].sum()))
        return np.asarray(res)
    @torch.no_grad()
    def step(tok,cache):
        o=m(input_ids=torch.tensor([[int(tok)]],device='cuda'),past_key_values=cache,use_cache=True);return torch.log_softmax(o.logits[0,-1].float(),-1),o.past_key_values
    @torch.no_grad()
    def kvon(cache):
        out=np.zeros((NQ,NC))
        for qi in range(NQ):
            r0=ROWS[qi*NC];a0,_=SPANS[qi*NC];pref=r0[1:a0];c1=copy.deepcopy(cache)
            for tk_ in pref:lp,c1=step(tk_,c1)
            for j in range(NC):
                r=ROWS[qi*NC+j];a_,b_=SPANS[qi*NC+j];assert r[1:a_]==pref;cand=r[a_:b_];s=float(lp[cand[0]])
                if len(cand)>1:
                    c2=copy.deepcopy(c1)
                    for k_ in range(len(cand)-1):lp2,c2=step(cand[k_],c2);s+=float(lp2[cand[k_+1]])
                    del c2
                out[qi,j]=s
            del c1
        return out
    def to_cpu(x):
        if torch.is_tensor(x):return x.detach().cpu()
        if isinstance(x,dict):return {k:to_cpu(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return type(x)(to_cpu(v) for v in x)
        return x
    if CHECK:
        # KV ON decode = one full forward of stream + row (2-chunk stream, 4 rows; bf16 tolerance as 1423 check)
        ids=Z['orig'].tolist()[:2*CH];cache,_=B.native(m,ids);dec=[];full=[]
        cv=kvon_sub=None
        for qi in (0,NQ-1):
            r0=ROWS[qi*NC];a0,_=SPANS[qi*NC];pref=r0[1:a0];c1=copy.deepcopy(cache)
            for tk_ in pref:lp,c1=step(tk_,c1)
            for j in (0,1):
                r=ROWS[qi*NC+j];a_,b_=SPANS[qi*NC+j];cand=r[a_:b_];c2=copy.deepcopy(c1);s=float(lp[cand[0]])
                for k_ in range(len(cand)-1):lp2,c2=step(cand[k_],c2);s+=float(lp2[cand[k_+1]])
                dec.append(s);seq=ids+r[1:b_];o=len(ids)+(a_-1);x=torch.as_tensor(seq,device='cuda')[None]
                with torch.no_grad():lpf=torch.log_softmax(m(input_ids=x,use_cache=False).logits[0].float(),-1)
                full.append(float(sum(lpf[o+k_-1,seq[o+k_]] for k_ in range(b_-a_))))
        d=np.abs(np.asarray(dec)-np.asarray(full));RES['checks']['KV ON decode vs one full forward, 2-chunk stream, 4 rows (median, max)']=[float(np.median(d)),float(d.max())];log(f'check: KV ON decode vs full forward: median {np.median(d):.4f} max {d.max():.4f}');assert np.median(d)<=0.1,d;del cache
    t=time.monotonic();RES['scores']['W0']=score_fixed(ROWS,SPANS).reshape(NQ,NC).tolist();RES['timing']['W0_s']=time.monotonic()-t
    for v in ('orig','swap'):
        ids=Z[v].tolist();pos=meta['positions'][v]['e2ttt']
        for e in EX:
            t=time.monotonic();pre=ids[:e*CH];cache,_=B.native(m,pre);st=B.fast_state(cache,L);pend=int(st[0]['buf']);assert pend==0,('pending tokens',pend)
            fin=bool(all(torch.isfinite(x_[k]).all().item() for x_ in st for k in ('w0','w1','m0','m1')));assert fin
            last={lab:e*CH-pos[e-1][lab]['start'] for lab in ('first','second')}
            with B.Patch(m,st):off=score_fixed(ROWS,SPANS).reshape(NQ,NC)
            on=kvon(cache)
            RES['scores'][v][str(e)]={'KVOFF':off.tolist(),'KVON':on.tolist()}
            RES['info'][v][str(e)]=dict(tokens=len(pre),updates=len(pre)//512,update_unit='512-token TTT chunk',pending=pend,finite=fin,latest_mentions_tokens_before_end=last,mentions_in_window_per_fact=1)
            if e==32:
                p=SD/f'{MODEL}_s{SEED}_p{PAIR}_{v}_e32.pt';torch.save(dict(cache=[to_cpu(dict(cache[i])) if isinstance(cache[i],dict) else to_cpu(cache[i]) for i in range(L)],position=len(pre)),p);RES['info'][v]['32']['state']=dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size)
            del cache,st;RES['timing'].setdefault('read_s',[]).append(time.monotonic()-t)
            log(f'e2ttt s{SEED} p{PAIR} {v} e{e}: tokens {len(pre)}, updates {len(pre)//512}, pending {pend}, latest mentions {last} tokens before the end | {time.monotonic()-t:.1f}s')
RES['timing']['total_s']=time.monotonic()-t0;fn=OUT/f'lr_{MODEL}_s{SEED}_p{PAIR}.json';json.dump(RES,open(fn,'w'));log(f'wrote {fn} {RES["timing"]["total_s"]:.0f}s')
