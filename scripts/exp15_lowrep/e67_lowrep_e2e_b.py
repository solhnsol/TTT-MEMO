"""[_b (12/31 KST, Hans 12/31 00:05 "Recent Exact ... 1–32회"): + the Recent Exact rows of e67_lowrep_exr_prep.py (lr_exr_s<seed>_p<pair>.json; per read point the 2 EXr queries, 16 candidates each) read at every read point from the SAME weights and contexts as the other formats (KV ON with the same context / hidden first chunk, KV OFF, W0 for both); the elapsed tokens and the window status of every EX / EXr sentence are copied into the output; the stream, the write and every other query / read are those of e67_lowrep_e2e.py (unchanged, the file of job 1425).]
Low-repetition 2-fact streams, TTT-E2E 3B Books 128K (Hans 12/30 07:27 KST; GPU; NEW file; the lab runner (e55_core.Ladder55.run_stream, arm 'NAT' = natural write: every token sees its 8-chunk window, clipped inner SGD, natural clip, the lab learning rate) and the packed reader (packing.Packed geometry) are imported unchanged; implementation thread 12/30).
Per (seed, pair) and variant (orig / swap): the llama3 stream of e67_lowrep_prep.py (1024-token chunks, chunk 0 starts with BOS), written NATIVELY chunk by chunk (one inner update per 1024-token chunk); after exposures e = 1, 2, 4, 8, 16, 32 the read hook gets the weights of that moment (frozen in every read: pure scoring functions; weight hash checked before / after the reads) and scores every query row (no filler: '\\n\\n' + prefix + candidate, llama3, as stage2.item_ids without the slot):
  KV ON  = the rows after the in-window context = the last min(e, 8) chunks of the stream (the 8192-token SWA window of the model; context K / V recomputed with the CURRENT weights, the in-window read convention of e59_win8read / e59_nametest: the stream tokens of the window are the same, the suffix K / V of older chunks are not those carried during writing (they were computed with older weights)); both latest mentions are in the last chunk; when the context fills the window (e >= 8) the FIRST context chunk is hidden from every row (uniform visibility: a row at packing offset o otherwise misses the first o window positions), so the rows see the last 7 chunks; positions continue after the context;
  KV OFF = the rows alone (positions from 0, fresh suffix state; packing.Packed.r0 geometry), same weights;
  W0 = the base weights, both reads (KV ON with the same context).
SAVED after exposure 32: the inner weights (save_state npz + hash) and the suffix SWA state carried by the writer (leaves npz) + the stream position, for a continuation (run_stream start_chunk = 32, weights0, sts0) without replaying.
  python3 e67_lowrep_e2e.py --seed 231 --pair 0 --data D --out O [--nch 32] | --verify --data D --out O [--vrows 32]"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
EX=[1,2,4,8,16,32];CH=1024
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))
    import e55_run as R55,e55_gpu as RG,e55_iso as ISO
    lg=lambda *x:print(*x,flush=True);t_all=time.monotonic()
    LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    D=pathlib.Path(a.data);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);SD=out/'states';SD.mkdir(parents=True,exist_ok=True)
    meta=json.load(open(D/f'lr_s{a.seed}_p{a.pair}.json'));Z=np.load(D/f'lr_llama3_s{a.seed}_p{a.pair}.npz');Q=meta['queries'];NC=len(meta['cands']);NQ=len(Q)
    rows=[(list(map(int,r)),(s[0]-1,s[1]-1)) for r,s in zip(meta['rows']['llama3']['rows'],meta['rows']['llama3']['spans'])]
    XR=json.load(open(D/f'lr_exr_s{a.seed}_p{a.pair}.json'));xrows=[(list(map(int,r)),(s[0]-1,s[1]-1)) for r,s in zip(XR['rows']['llama3']['rows'],XR['rows']['llama3']['spans'])];XQ=XR['queries']
    def xrows_e(e):idx=[j for j,q in enumerate(XQ) if q['e']==e];return idx,[xrows[j*NC+c] for j in idx for c in range(NC)]
    if a.verify:rows=rows[:a.vrows]
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);assert Wsl==8*CH
    HIDE=jnp.asarray(np.broadcast_to(np.arange(Wsl)<CH,(CH,Wsl)))
    @eqx.filter_jit
    def prefix_f(m,ids_,pos_,mask_):
        PS.PACK_PRE['mask']=mask_
        try:
            seq=Batch(input_ids=ids_,target_tokens=ids_,loss_masks=jnp.ones_like(ids_,dtype=bool),position_ids=pos_)
            return m.language_model.prefix_call(m.language_model.model.h.prefix_blocks,m.language_model.wte_call(ids_),PS._clone(rt32.state_prefix),seq).last_hidden_state
        finally:PS.PACK_PRE.clear()
    def mk_lp(hide):
        @eqx.filter_jit
        def lp(m,st,ids_,tg_,mk_,pref_,seg_,loc_):
            def one(i,t,k_,p,s,l):
                PS.PACK_SUF['seg']=s;PS.PACK_SUF['loc']=l
                if hide:PS.PACK_SUF['hide']=HIDE
                try:
                    r=m.language_model.suffix_call(prefix_outputs=p,state=st,seq=Batch(input_ids=i,target_tokens=t,loss_masks=k_))
                    lgt=r.logits.astype(jnp.float32);return jnp.take_along_axis(lgt,t[:,None],axis=-1)[:,0]-jax.nn.logsumexp(lgt,axis=-1)
                finally:PS.PACK_SUF.clear()
            return jax.vmap(one)(ids_,tg_,mk_,pref_,seg_,loc_)
        return lp
    LPH=mk_lp(True);LPN=mk_lp(False)
    class Reader:
        """rows read after context ctx (list of tokens, a multiple of 1024; None = no context); hide = hide the first 1024 context tokens from every row (prefix and suffix)"""
        def __init__(s,rows_,ctx,hide):
            GP=2;s.GP=GP;s.ctx=ctx;s.hide=hide;s.chunks,s.where=PS.pack_rows(rows_,CH);n=len(s.chunks);pad=(-n)%GP
            ids=np.stack([c[0] for c in s.chunks]+[s.chunks[-1][0]]*pad);seg=np.stack([c[1] for c in s.chunks]+[s.chunks[-1][1]]*pad);loc=np.stack([c[2] for c in s.chunks]+[s.chunks[-1][2]]*pad)
            s.ids=jnp.asarray(ids);s.seg=jnp.asarray(seg);s.loc=jnp.asarray(loc);s.nchunk=n;pr=[]
            with rt32.mesh,jax.default_matmul_precision('highest'):
                if ctx is not None:
                    TL=len(ctx);assert TL%CH==0 and TL<=Wsl and (not hide or TL==Wsl);s.T=LD._TailCtx(rt32,list(map(int,ctx)))
                for j in range(ids.shape[0]):
                    sj,lj=seg[j],loc[j]
                    if ctx is None:pr.append(prefix_f(rt32.base,jnp.asarray(ids[j]),jnp.asarray(lj),jnp.asarray(PS.prefix_mask(sj,Wsl))))
                    else:
                        full=np.concatenate([np.asarray(ctx,np.int32),ids[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);mk=PS.prefix_mask(np.concatenate([np.full(TL,-2,np.int32),sj]),Wsl)
                        if hide:mk[TL:,:CH]=False
                        pr.append(prefix_f(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk))[TL:])
                s.pref=jnp.stack(pr);seqs=[rt32.seq(list(x)) for x in ids];s.tg=jnp.stack([q.target_tokens for q in seqs]);s.mk=jnp.stack([q.loss_masks for q in seqs]);jax.block_until_ready(s.tg)
        def score(s,m32):
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                if s.ctx is not None:
                    for j in range(len(s.ctx)//CH):st,_=rt32.chunk_logp(m32,st,rt32.chunk(s.T._tail_seq,j),s.T._tail_pref[j*CH:(j+1)*CH])
                fn=LPH if s.hide else LPN;o=[]
                for g_ in range(0,s.ids.shape[0],s.GP):o.append(np.asarray(fn(m32,st,s.ids[g_:g_+s.GP],s.tg[g_:g_+s.GP],s.mk[g_:g_+s.GP],s.pref[g_:g_+s.GP],s.seg[g_:g_+s.GP],s.loc[g_:g_+s.GP])))
                lp=np.concatenate(o);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in s.where])
    W0_32=rd.to_fp32(rt.base);hp=lambda m:LD.reuse._hash_pytree(m.inner_parameters())[0]
    if a.verify:
        V={};ids=Z['orig'].tolist();ok=True
        for e in (1,8):
            ctx=ids[max(0,e-8)*CH:e*CH];hide=len(ctx)==Wsl;A_=Reader(rows,ctx,hide).score(W0_32);perm=list(range(len(rows)))[::-1];B_=Reader([rows[i] for i in perm],ctx,hide).score(W0_32);back=np.empty(len(perm));back[perm]=B_
            V[f'KV ON context e={e} ({len(ctx)} tokens, hide first {hide}): same rows reversed packing (max abs)']=float(np.abs(back-A_).max());ok&=V[f'KV ON context e={e} ({len(ctx)} tokens, hide first {hide}): same rows reversed packing (max abs)']<0.05
        xi,xr=xrows_e(8);ctx8=ids[0:8*CH];ra=Reader(xr,ctx8,True).score(W0_32);rb=Reader(xr[::-1],ctx8,True).score(W0_32)[::-1];V['EXr rows e=8 KV ON (8-chunk context, first hidden): reversed packing (max abs)']=float(np.abs(ra-rb).max());ok&=V['EXr rows e=8 KV ON (8-chunk context, first hidden): reversed packing (max abs)']<0.05
        N0=Reader(rows,None,False);a0=N0.score(W0_32);perm=list(range(len(rows)))[::-1];b0=Reader([rows[i] for i in perm],None,False).score(W0_32);back=np.empty(len(perm));back[perm]=b0;V['KV OFF same rows reversed packing (max abs)']=float(np.abs(back-a0).max());ok&=V['KV OFF same rows reversed packing (max abs)']<0.05
        L=ISO.Iso55(rt,save_dir=SD/'verify',canary=None);caught={}
        _rs=L.read_state
        def rs_wrap(*x):r_=_rs(*x);caught['sts']=r_;return r_
        L.read_state=rs_wrap
        def hook(k,m):
            h0=hp(m);m32=rd.to_fp32(m);s1=N0.score(m32);h1=hp(m);V['read leaves the weights unchanged (hash before == after)']=bool(h0==h1);V['KV OFF after 1 chunk vs W0 (mean abs diff)']=float(np.abs(s1-a0).mean());V['suffix state captured at the hook']=caught.get('sts') is not None;return {}
        r=L.run_stream('NAT',1,np.asarray(ids),read_chunks=[],canary_chunks=[],nch=1,tag='lr_verify',log=lg,read_hook=hook,hook_chunks=[0],chunks_meta=None,uv=None);r.pop('model',None)
        V['chunk 0 write: gnorm, clip coef, CE']=[r['log'][0]['gnorm'],r['log'][0]['coef'],r['log'][0]['ce']]
        ok&=V['read leaves the weights unchanged (hash before == after)'] and V['KV OFF after 1 chunk vs W0 (mean abs diff)']>0 and V['suffix state captured at the hook']
        for k_,v in V.items():lg(' ',k_,':',v)
        json.dump(dict(results=V,ok=bool(ok),backend=jax.default_backend()),open(out/f'lr_e2e_verify_s{a.seed}_p{a.pair}.json','w'),default=float);lg('LOWREP E2E VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    N0=Reader(rows,None,False);W0off=N0.score(W0_32).reshape(NQ,NC)
    RES=dict(model='e2e',seed=a.seed,pair=a.pair,queries=Q,cands=meta['cands'],A=meta['A'],B=meta['B'],occ=meta['occ'],scores={'W0':{'KVOFF':W0off.tolist()},'orig':{},'swap':{}},info={'orig':{},'swap':{}},timing={},kv_on_definition='RECOMPUTED KV: the last min(e, 8) stream chunks re-encoded with the weights of the read point (fp32 reader); NOT the online KV carried by the writer (computed chunk by chunk with the weights of that time); the online suffix state after exposure 32 is saved separately (info.<variant>.32.state.suffix_state)')
    RES['gold']={v:[(0 if q['person']==meta['A'] else 1) if v=='orig' else (1 if q['person']==meta['A'] else 0) for q in Q] for v in ('orig','swap')}
    for v in ('orig','swap'):
        ids=Z[v];L=ISO.Iso55(rt,save_dir=SD/f's{a.seed}_p{a.pair}_{v}',canary=None);L.rec_cache={};caught={}
        _rs=L.read_state
        def rs_wrap(*x,caught=caught,_rs=_rs):r_=_rs(*x);caught['sts']=r_;return r_
        L.read_state=rs_wrap
        def hook(k,m,v=v,ids=ids,L=L,caught=caught):
            e=k+1;t1=time.monotonic();h0=hp(m);m32=rd.to_fp32(m);ctx=list(map(int,ids[max(0,e-8)*CH:e*CH]));hide=len(ctx)==Wsl;R_=Reader(rows,ctx,hide)
            on=R_.score(m32).reshape(NQ,NC);w0on=R_.score(W0_32).reshape(NQ,NC);off=N0.score(m32).reshape(NQ,NC);h1=hp(m);assert h0==h1,'weights changed during the reads'
            xi,xr=xrows_e(e);RX=Reader(xr,ctx,hide);NX=Reader(xr,None,False);nx=len(xi)
            exr=dict(KVON=RX.score(m32).reshape(nx,NC).tolist(),W0_KVON=RX.score(W0_32).reshape(nx,NC).tolist(),KVOFF=NX.score(m32).reshape(nx,NC).tolist(),W0_KVOFF=NX.score(W0_32).reshape(nx,NC).tolist(),queries=[XQ[j] for j in xi],annotations=XR['annotations']['llama3'][str(e)])
            assert hp(m)==h0,'weights changed during the EXr reads'
            RES['scores'][v][str(e)]={'KVON':on.tolist(),'KVOFF':off.tolist(),'W0_KVON':w0on.tolist(),'EXr':exr}
            RES['info'][v][str(e)]=dict(tokens=e*CH,updates=e,update_unit='1024-token chunk',kv_on_context_chunks=len(ctx)//CH,first_context_chunk_hidden=hide,mentions_visible_per_fact=min(e,8)-(1 if hide else 0),read_s=time.monotonic()-t1)
            if e==max(EX):
                st=L.save_state(m,name=f'lr_e2e_s{a.seed}_p{a.pair}_{v}_e{e}.npz');leaves=jax.tree_util.tree_leaves(caught['sts']);p=SD/f'lr_e2e_s{a.seed}_p{a.pair}_{v}_e{e}_suffix_state.npz';np.savez(p,*[np.asarray(x) for x in leaves],position=np.asarray(e*CH))
                RES['info'][v][str(e)]['state']=dict(weights=st,suffix_state=str(p),suffix_leaves=len(leaves))
            lg(f'e2e s{a.seed} p{a.pair} {v} e{e}: KV ON context {len(ctx)//CH} chunks (first hidden {hide}) | read {time.monotonic()-t1:.0f}s');json.dump(RES,open(out/f'lr_e2e_s{a.seed}_p{a.pair}.json','w'));return {}
        t0=time.monotonic();r=L.run_stream('NAT',1,np.asarray(ids),read_chunks=[],canary_chunks=[],nch=a.nch,tag=f'lr_{v}',log=lg,read_hook=hook,hook_chunks=[e-1 for e in EX if e<=a.nch],chunks_meta=None,uv=None);r.pop('model',None);r.pop('sts_final',None)
        RES['info'][v]['write_log']=r['log'];RES['timing'][f'{v}_s']=time.monotonic()-t0;lg(f'e2e s{a.seed} p{a.pair} {v}: {a.nch} chunks written, mean |g| {np.mean([x["gnorm"] for x in r["log"]]):.3f}, mean clip coef {np.mean([x["coef"] for x in r["log"]]):.3f}, {time.monotonic()-t0:.0f}s');del L
    json.dump(RES,open(out/f'lr_e2e_s{a.seed}_p{a.pair}.json','w'));lg('wrote',out/f'lr_e2e_s{a.seed}_p{a.pair}.json',f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--pair',type=int,default=0);ap_.add_argument('--data');ap_.add_argument('--out');ap_.add_argument('--nch',type=int,default=32);ap_.add_argument('--verify',action='store_true');ap_.add_argument('--vrows',type=int,default=32);a=ap_.parse_args()
    run(a)
