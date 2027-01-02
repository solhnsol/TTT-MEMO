"""Table 1 re-read, TTT-E2E 3B low-repetition 2-fact streams with the MAIN-EXPERIMENT neutral context (coordinator 2027-01-02 18:29 KST: the KV OFF read of Table 1 saw the row alone; re-read E2E together with E2-TTT, with the SQuAD 8,192-token context of the main experiment, first 1,024 tokens hidden, and W0 read in the same context; GPU; NEW file; e67_lowrep_e2e_b.py (job 1425b) and its outputs unchanged, its reader code copied verbatim; the lab runner / packing / e55_run.out_tail_8192 imported unchanged; implementation thread 01/02).
Per (seed, pair, variant orig / swap): weights after exposures 1 and 8 = the stream RE-WRITTEN natively for 8 chunks exactly as 1425b (lab runner arm NAT, read hook after chunks 0 and 7); weights after exposure 32 = the npz SAVED by 1425b (hash checked against the 1425b record). Frozen reads (weight hash before == after):
  NEU  = rows after the neutral context H = BOS + 8192 SQuAD dev tokens (e55_run.out_tail_8192; forbidden words = the pair's names, places and the 14 never-exposed places) filling the 8192-token SWA window, FIRST CONTEXT CHUNK HIDDEN from every row (uniform visibility), the main-experiment R1 / fmtcross context H;
  OFF  = rows alone (the stored KV OFF read, packing r0 geometry) -> --check: must reproduce the stored 1425b KVOFF (all query rows) and EXr KVOFF at e1 / e8 / e32 and the stored W0 KVOFF (max |diff| <= --tol 0.05).
W0 (base weights) read both ways. Formats: all 1424 queries (EX = early Exact EXs, PN, R1) + the 2 Recent Exact (EXr) queries of each read point; the 16 candidates of the pair.
  python3 e75b_lowrep_e2e_neutral.py --seed 231 --pair 0 --data D --prev P --out O [--check] | --verify (CPU: builds the context and readers for 32 rows, one W0 read of each, no write)"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
EX=[1,8,32];CH=1024
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))
    import e55_run as R55,e55_gpu as RG,e55_iso as ISO
    lg=lambda *x:print(*x,flush=True);t_all=time.monotonic()
    LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    D=pathlib.Path(a.data);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);SD=out/'nosave';PREV=pathlib.Path(a.prev)
    meta=json.load(open(D/f'lr_s{a.seed}_p{a.pair}.json'));Z=np.load(D/f'lr_llama3_s{a.seed}_p{a.pair}.npz');Q=meta['queries'];NC=len(meta['cands']);NQ=len(Q)
    rows=[(list(map(int,r)),(s[0]-1,s[1]-1)) for r,s in zip(meta['rows']['llama3']['rows'],meta['rows']['llama3']['spans'])]
    XR=json.load(open(D/f'lr_exr_s{a.seed}_p{a.pair}.json'));xrows=[(list(map(int,r)),(s[0]-1,s[1]-1)) for r,s in zip(XR['rows']['llama3']['rows'],XR['rows']['llama3']['spans'])];XQ=XR['queries']
    def xrows_e(e):idx=[j for j,q in enumerate(XQ) if q['e']==e];return idx,[xrows[j*NC+c] for j in idx for c in range(NC)]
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
    forbid=[meta['A'],meta['B'],meta['PA'],meta['PB']]+list(meta['never']);ctxH=list(map(int,R55.out_tail_8192(LD,rt.tok,rt.bos,forbid)));assert len(ctxH)==Wsl and ctxH[0]==rt.bos
    PRV=json.load(open(PREV/f'lr_e2e_s{a.seed}_p{a.pair}.json'))
    if a.verify:
        r_=rows[:32];h=Reader(r_,ctxH,True).score(W0_32);o=Reader(r_,None,False).score(W0_32);ref=np.asarray(PRV['scores']['W0']['KVOFF']).reshape(-1)[:32];d=float(np.abs(o-ref).max())
        lg('VERIFY W0 OFF vs stored (32 rows) max',d,'| W0 NEU mean',float(h.mean()),'OFF mean',float(o.mean()),f'{time.monotonic()-t_all:.0f}s');assert d<=a.tol;return
    NH=Reader(rows,ctxH,True);N0=Reader(rows,None,False);RES=dict(model='e2e',seed=a.seed,pair=a.pair,queries=Q,exr_queries=XQ,cands=meta['cands'],A=meta['A'],B=meta['B'],context='H: BOS + 8192 SQuAD dev tokens (e55_run.out_tail_8192), first 1024 hidden from the rows',scores={},checks={},timing={})
    def chk(name,x,ref):
        d=float(np.abs(np.asarray(x)-np.asarray(ref)).max());RES['checks'][name]=d
        if a.check:assert d<=a.tol,(name,d)
        return d
    def readall(m32,e,key,q=True):
        xi,xr=xrows_e(e) if e else ([],[]);o=dict(NEU={'Q':NH.score(m32).reshape(NQ,NC).tolist()},OFF={'Q':N0.score(m32).reshape(NQ,NC).tolist()},exr_index=xi) if q else dict(NEU={},OFF={},exr_index=xi)
        if xr:o['NEU']['EXr']=Reader(xr,ctxH,True).score(m32).reshape(len(xi),NC).tolist();o['OFF']['EXr']=Reader(xr,None,False).score(m32).reshape(len(xi),NC).tolist()
        RES['scores'][key]=o;return o
    t=time.monotonic();o=readall(W0_32,None,'W0');RES['timing']['W0']=time.monotonic()-t;lg('W0 OFF vs stored max',chk('W0 OFF vs stored 1425b W0 KVOFF',o['OFF']['Q'],PRV['scores']['W0']['KVOFF']))
    for e in EX:
        xi,_=xrows_e(e)
        o=readall(W0_32,e,f'W0_exr_e{e}',q=False) if xi else None
        if o:lg(f'W0 EXr e{e} OFF vs stored max',chk(f'W0 EXr e{e} OFF vs stored W0_KVOFF',o['OFF']['EXr'],PRV['scores']['orig'][str(e)]['EXr']['W0_KVOFF']))
    for v in ('orig','swap'):
        ids=Z[v];L=ISO.Iso55(rt,save_dir=SD,canary=None);L.rec_cache={}
        def post(m,e,v=v):
            t1=time.monotonic();h0=hp(m);m32=rd.to_fp32(m);o=readall(m32,e,f'{v}_e{e}');assert hp(m)==h0,'weights changed during the reads'
            S=PRV['scores'][v][str(e)];d1=chk(f'{v} e{e} OFF vs stored KVOFF',o['OFF']['Q'],S['KVOFF']);d2=chk(f'{v} e{e} EXr OFF vs stored EXr KVOFF',o['OFF']['EXr'],S['EXr']['KVOFF'])
            RES['timing'][f'{v}_e{e}_read']=time.monotonic()-t1;lg(f'e2e s{a.seed} p{a.pair} {v} e{e}: OFF vs stored max {d1:.3g} / EXr {d2:.3g} | read {time.monotonic()-t1:.0f}s');json.dump(RES,open(out/f'neu_lr_e2e_s{a.seed}_p{a.pair}.json','w'))
        def hook(k,m,post=post):post(m,k+1);return {}
        t0=time.monotonic();r=L.run_stream('NAT',1,np.asarray(ids),read_chunks=[],canary_chunks=[],nch=8,tag=f'lrn_{v}',log=lg,read_hook=hook,hook_chunks=[0,7],chunks_meta=None,uv=None);r.pop('model',None);r.pop('sts_final',None);RES['timing'][f'{v}_write8']=time.monotonic()-t0
        info=PRV['info'][v]['32']['state']['weights'];m=L.load_state(info['_file']);assert hp(m)==info['_hash'],'saved e32 weights differ from the 1425b record';post(m,32);del L,m
    RES['timing']['total_s']=time.monotonic()-t_all;json.dump(RES,open(out/f'neu_lr_e2e_s{a.seed}_p{a.pair}.json','w'));lg('wrote',out/f'neu_lr_e2e_s{a.seed}_p{a.pair}.json',f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--pair',type=int,default=0);ap_.add_argument('--data',default='experiments/exp15_lowrep/data');ap_.add_argument('--prev',default='experiments/exp15_lowrep/e2e');ap_.add_argument('--out',default='experiments/exp15_lowrep/neutral');ap_.add_argument('--check',action='store_true');ap_.add_argument('--tol',type=float,default=0.05);ap_.add_argument('--verify',action='store_true');a=ap_.parse_args()
    run(a)
