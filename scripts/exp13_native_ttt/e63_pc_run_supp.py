"""[_supp (12/29): = e63_pc_run.py with the E2-TTT supplementary streams of e63_pc_supp.build_supp (repetitions raised until >= 8 complete repetitions are written into the fast weights); output pc_supp_e2ttt_s<world>.json]
Native-TTT positive control, GPU runner (Hans 12/29 KST; job 1418; NEW file; implementation thread 12/29). Streams / queries from e63_pc_common.build (facts only, n = 1 / 2 / 4 / 12, R = 1 / 8, fwd / rev, n = 2 place-swapped counterfactual; formats F1 training prefix / F2 paraphrase / F3 R1 question).
TTT-Linear / TTT-MLP (official JAX, env .venv-tttjax; e63_tttjax_bind / e63_tttmlp_bind unchanged, fixed length 4096 here): the stream (BOS + facts) is padded to a multiple of the 16-token mini-batch with separator tokens (count recorded; the padding tokens are written like any token), the native inner state after it = one forward with the lr mask; every candidate row (query prefix + candidate, a fresh row = the recurrent state kept, the 3-token conv context reset) is read FROZEN (ttt_lr_mult 0: no update inside the row, rows independent) and NATIVE (ttt_lr_mult 1: the row's own tokens keep updating the state while it is read) -> the frozen-vs-native difference; W0 = the checkpoint state, frozen.
E2-TTT MLP (env .venv-e2ttt2; e63_e2ttt_bind_d unchanged): KV REMOVED = the fast weights after the native forward over BOS + stream patched in, each row read fresh (< 512 tokens: no update, frozen); KV KEPT = one native forward over BOS + stream + prefix + candidate (the 512-token SWA window sees the end of the stream; the fast weights are updated natively at every completed 512-token TTT chunk, also inside the row if it crosses a boundary: counted); written / pending tokens per stream recorded (a stream shorter than 512 tokens leaves the fast weights at W0: only the attention can use it); W0 = checkpoint fast weights, fresh rows.
Output: one json per (model, world) with, per stream and query, the summed candidate log p under every read.
  python3 e63_pc_run.py --model tttlin|tttmlp|e2ttt --world 231 --pc DIR --out DIR"""
import sys,os,json,time,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e63_pc_common as C,e63_pc_supp as SUPP
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
MODEL=g('--model');W=int(g('--world','231'));PCD=pathlib.Path(g('--pc'));OUT=pathlib.Path(g('--out'));OUT.mkdir(parents=True,exist_ok=True)
pc=json.load(open(PCD/f'pc_{"e2ttt" if MODEL=="e2ttt" else "tttlin"}_s{W}.json'));streams=SUPP.build_supp(pc);assert MODEL=='e2ttt','supplementary streams are for E2-TTT';LIM=g('--limit');streams=streams if LIM is None else [x for x in streams if x['n'] in (1,2)][:int(LIM)//2]+[x for x in streams if x['n']==12][:int(LIM)-int(LIM)//2];bos=pc['bos'];sep=pc['sep'];t0=time.monotonic()
def pack(stream,lp_by_read,extra):
    rows=C.rows_of(pc,stream);qs=[]
    for qi,q in enumerate(stream['queries']):
        d=dict(fact=q['fact'],fmt=q['fmt'],cands=q['cands'],gold=q['gold'])
        for rd,v in lp_by_read.items():d[rd]=[float(v[j]) for j,(qq,_,_,_) in enumerate(rows) if qq==qi]
        qs.append(d)
    return dict({k:stream[k] for k in ('sid','n','set_idx','set','reps','order','cf')},stream_len=len(stream['tokens'])+1,queries=qs,**extra)
res=[]
if MODEL in ('tttlin','tttmlp'):
    if MODEL=='tttmlp':import e63_tttmlp_bind as M;T=M.T
    else:import e63_tttjax_bind as T
    T.NMAX=4096
    import jax,jax.numpy as jnp
    RN=T.Runner();frozen_fn=RN.rows_fn
    @jax.jit
    def native_fn(p,ids):return jax.nn.log_softmax(T.ROWM['m'].apply(p,ids,ttt_lr_mult=1.0).logits.astype(jnp.float32),-1)
    for st_ in streams:
        rows=C.rows_of(pc,st_);R=[r[2] for r in rows];Sp=[r[3] for r in rows]
        toks=[bos]+st_['tokens'];pad=(-len(toks))%16;tp=toks+[sep]*pad;assert len(tp)<=T.NMAX
        state,P=RN.state(tp,len(tp));assert P==len(tp)
        RN.rows_fn=frozen_fn;fz=RN.score(state,R,Sp);w0=RN.score(None,R,Sp);RN.rows_fn=native_fn;nt=RN.score(state,R,Sp);RN.rows_fn=frozen_fn
        res.append(pack(st_,dict(frozen=fz,native=nt,W0=w0),dict(pad_tokens=pad,written_tokens=P,state_W1_rel=float(np.mean([float(jnp.linalg.norm(x['W1']-RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_dense_0'])/jnp.linalg.norm(RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_dense_0'])) for x,k in zip(state,RN.keys)])))))
        if st_['sid']%20==0:print(f'{MODEL} world {W} stream {st_["sid"]}/{len(streams)} n {st_["n"]} R {st_["reps"]} len {len(toks)} pad {pad} | {time.monotonic()-t0:.0f}s',flush=True)
else:
    import torch
    import e63_e2ttt_bind_d as B
    m,snap=B.load();L=len(B.ttt_layers(m));TTC=B.TTC
    @torch.no_grad()
    def score_long(rows,spans,bs=16):
        out=[]
        for i in range(0,len(rows),bs):
            Rr=rows[i:i+bs];Ss=spans[i:i+bs];Tm=max(len(r) for r in Rr);x=torch.full((len(Rr),Tm),2,dtype=torch.long,device='cuda')
            for j,r in enumerate(Rr):x[j,:len(r)]=torch.as_tensor(r)
            lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits.float(),-1)
            for j,(a_,b_) in enumerate(Ss):out.append(float(lp[j,a_-1:b_-1].gather(-1,x[j,a_:b_,None])[:,0].sum()))
        return np.asarray(out)
    for st_ in streams:
        rows=C.rows_of(pc,st_);R=[r[2] for r in rows];Sp=[r[3] for r in rows];ctx=[bos]+st_['tokens']
        c,_=B.native(m,ctx);state=B.fast_state(c,L);del c
        with B.Patch(m,state):kvr=B.score_rows(m,R,Sp)
        w0=B.score_rows(m,R,Sp)
        RL=[ctx+r for r in R];SL=[(len(ctx)+a_,len(ctx)+b_) for a_,b_ in Sp];kvk=score_long(RL,SL)
        cross=sum(1 for r in RL if (len(r)-1)//TTC>len(ctx)//TTC)
        rel=float(np.mean([((x['w0'].float()-l.w0.data.float().reshape(x['w0'].shape)).norm()/l.w0.data.float().norm()).item() for x,l in zip(state,B.ttt_layers(m))]))
        res.append(pack(st_,dict(kv_removed=kvr,kv_kept=kvk,W0=w0),dict(written_tokens=len(ctx)-state[0]['buf'],pending_tokens=state[0]['buf'],rows_crossing_512_in_query=cross,state_w0_rel=rel)))
        if st_['sid']%20==0:print(f'e2ttt world {W} stream {st_["sid"]}/{len(streams)} n {st_["n"]} R {st_["reps"]} len {len(ctx)} written {len(ctx)-state[0]["buf"]} | {time.monotonic()-t0:.0f}s',flush=True)
json.dump(dict(model=MODEL,world=W,streams=res,sec=time.monotonic()-t0),open(OUT/f'pc_supp_{MODEL}_s{W}.json','w'));print(f'wrote {OUT}/pc_supp_{MODEL}_s{W}.json in {time.monotonic()-t0:.0f}s',flush=True)
