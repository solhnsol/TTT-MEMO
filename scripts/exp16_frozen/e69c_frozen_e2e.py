"""[e69c, 12/31 implementation thread: e69b_frozen_e2e.py (job 1431c, rc=1 after ~35 min in the first world: JAX OOM on a 20.3 GiB allocation in _TailCtx (rt32.prefix of the 8192-token C2 context) after the C0 / C0e / C1f readers (and their reversed-order verify readers) had run in the same process; job 1420 built this 8192 context first, on a clean device) COPIED with: (1) context order C2 first (C2, C0, C0e, C1f), (2) every reader deleted right after scoring + gc.collect() + jax.clear_caches() between contexts, live device bytes logged, (3) the reversed-order verify only for C0e / C1f (C0 is checked against the stored 1420 N scores); scoring unchanged.]
[e69b, 12/31 implementation thread: e69_frozen_e2e.py (job 1431b, rc=1 in the GPU check: the C0 vs 1420 N comparison looked up the 1420 PO queries, which this read skips by design) COPIED with one fix: the comparison uses the 1420 base queries that are present (R1 / EX; PO skipped, counted); everything else unchanged.]
Frozen-weight positive control, TTT-E2E 3B at W0 (base weights, NO inner update; Hans 12/31 13:45 + 14:35 KST: "TTT-E2E W0 + KV ON"; GPU; NEW file; the lab runtime / packed reader of e64_fmtcross.py (job 1420) copied, every existing script unchanged; implementation thread 12/31).
Inputs = e69_frozen_prep.py (the same query, candidate and context TEXT as the HF models). Rows in the E2E read convention of job 1420 (stage2.item_ids: slot + '\\n\\n' + prefix + candidate, no BOS in the row, spans shifted for the targets):
  C0  = no context, slot = the 48 filler tokens (= context N of job 1420, the E2E KV OFF read; reproduced against the stored 1420 W0 N scores for the BindBench base queries);
  C0e = no context, empty slot (row = '\\n\\n' + prefix + candidate): the no-context baseline of C1f / C2 (same row geometry);
  C1f = facts only: the 1024-token context of the prep (BOS + filler + the 16 C1 sentences + separator; all visible: 1024 + row offset < 8192), empty slot;
  C2  = last window: the stored llama3 ids of the last 8 chunks as the context (8192 = the SWA window), first context chunk hidden from every row (uniform visibility, memory packed-read-offset-visibility; rows see chunks 121..127 = 7168 tokens), empty slot.
  PO (paraphrase with occupation) skipped by default (--skip-fmt PO; not requested for this control).
  python3 e69_frozen_e2e.py --ds bb,fq --seeds-bb ... --seeds-fq ... --prep D --out O [--ctx C0,C1,C2] [--verify] | --rows-only"""
import sys,os,json,time,pathlib,argparse,hashlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics',ROOT/'scripts/exp14_fmtcross'):sys.path.insert(0,str(p))
CH=1024;NC=16;BBO=ROOT/'experiments/exp14_fmtcross/p0'
def rows_of(tok,J,slot):
    import stage2
    rows=[]
    for q in J['queries']:
        for c in J['cands'][q['fact']]:
            c_=c if q.get('lead',' ')==' ' else c.lstrip();ids,span=stage2.item_ids(tok,slot,q['prefix'],c_);rows.append((ids,(span[0]-1,span[1]-1)))
    return rows
def slots(tok,J):
    import stage2
    return {'C0':stage2.make_slot(tok,None),'C0e':[],'C1f':[],'C2':[]}
def ctx_of(J,cn):return {'C2':J['contexts']['C2']['ids_llama3'],'C1f':J['contexts']['C1f']['ids_llama3']}.get(cn)
def rows_only(a):
    from tokenizers import Tokenizer
    import stage2
    tok=Tokenizer.from_file(str(ROOT/'data/tokenizer/llama3/tokenizer.json'))
    for ds,ss in (('bb',a.seeds_bb),('fq',a.seeds_fq)):
        for s in [int(x) for x in ss.split(',') if x]:
            J=json.load(open(pathlib.Path(a.prep)/f'{ds}_s{s}.json'));S=slots(tok,J);R={k:rows_of(tok,J,v) for k,v in S.items()}
            msg=''
            if ds=='bb':
                K=json.load(open(BBO/f'fmtcross_base_s{s}.json'));key={(q['fmt'],q['fact'],q['prefix']):i for i,q in enumerate(J['queries'])}
                ok=all(key.get((q['fmt'],q['fact'],q['prefix'])) is not None for q in K['queries']);msg=f'| 1420 base queries all present {ok}'
            print(f"{ds} s{s}: rows {len(R['C0'])}; C0e row tokens max {max(len(r[0]) for r in R['C0e'])}; C1f context {len(ctx_of(J,'C1f'))}; C0 row tokens max {max(len(r[0]) for r in R['C0'])}; C2 context {len(J['contexts']['C2']['ids_llama3'])} {msg}",flush=True)
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))
    import e55_run as R55,e55_gpu as RG
    lg=lambda *x:print(*x,flush=True);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);assert Wsl==8*CH;TL=Wsl
    HIDE=jnp.asarray(np.broadcast_to(np.arange(TL)<CH,(CH,TL)))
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
        """packed rows; ctx None = no context (C0 / C0e), else a context of whole 1024-token chunks (C1f 1024, all visible; C2 8192 with the first chunk hidden from every row)"""
        def __init__(s,rows_,ctx):
            GP=2;s.GP=GP;s.ctx=ctx;s.chunks,s.where=PS.pack_rows(rows_,CH);n=len(s.chunks);pad=(-n)%GP
            ids=np.stack([c[0] for c in s.chunks]+[s.chunks[-1][0]]*pad);seg=np.stack([c[1] for c in s.chunks]+[s.chunks[-1][1]]*pad);loc=np.stack([c[2] for c in s.chunks]+[s.chunks[-1][2]]*pad)
            s.ids=jnp.asarray(ids);s.seg=jnp.asarray(seg);s.loc=jnp.asarray(loc);s.nchunk=n;pr=[]
            with rt32.mesh,jax.default_matmul_precision('highest'):
                if ctx is not None:assert len(ctx)%CH==0 and len(ctx)<=TL;s.T=LD._TailCtx(rt32,list(map(int,ctx)));s.TLc=len(ctx);s.hide=len(ctx)==TL
                for j in range(ids.shape[0]):
                    sj,lj=seg[j],loc[j]
                    if ctx is None:pr.append(prefix_f(rt32.base,jnp.asarray(ids[j]),jnp.asarray(lj),jnp.asarray(PS.prefix_mask(sj,Wsl))))
                    else:
                        T_=s.TLc;full=np.concatenate([np.asarray(ctx,np.int32),ids[j]]);pos=np.concatenate([np.arange(T_,dtype=np.int32),T_+lj]);mk=PS.prefix_mask(np.concatenate([np.full(T_,-2,np.int32),sj]),Wsl)
                        if s.hide:mk[T_:,:CH]=False
                        pr.append(prefix_f(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk))[T_:])
                s.pref=jnp.stack(pr);seqs=[rt32.seq(list(x)) for x in ids];s.tg=jnp.stack([q.target_tokens for q in seqs]);s.mk=jnp.stack([q.loss_masks for q in seqs]);jax.block_until_ready(s.tg)
        def score(s,m32):
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                if s.ctx is not None:
                    for j in range(s.TLc//CH):st,_=rt32.chunk_logp(m32,st,rt32.chunk(s.T._tail_seq,j),s.T._tail_pref[j*CH:(j+1)*CH])
                fn=LPH if (s.ctx is not None and s.hide) else LPN;o=[]
                for g_ in range(0,s.ids.shape[0],s.GP):o.append(np.asarray(fn(m32,st,s.ids[g_:g_+s.GP],s.tg[g_:g_+s.GP],s.mk[g_:g_+s.GP],s.pref[g_:g_+s.GP],s.seg[g_:g_+s.GP],s.loc[g_:g_+s.GP])))
                lp=np.concatenate(o);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in s.where])
    import gc
    def free_dev():
        gc.collect();jax.clear_caches()
        try:lg(f'  live device bytes after freeing: {sum(x.nbytes for x in jax.live_arrays())/2**30:.1f} GiB')
        except Exception:pass
    W0_32=rd.to_fp32(rt.base);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);first=True
    for ds,ss in (('bb',a.seeds_bb),('fq',a.seeds_fq)):
        if ds not in a.ds.split(','):continue
        for seed in [int(x) for x in ss.split(',') if x]:
            J=json.load(open(pathlib.Path(a.prep)/f'{ds}_s{seed}.json'));J['queries']=[q for q in J['queries'] if q['fmt'] not in a.skip_fmt.split(',')];fn=out/f'e2e_{ds}_s{seed}.json';NQ=len(J['queries'])
            R=json.load(open(fn)) if fn.exists() and not a.rerun else dict(model='e2e',dataset=ds,seed=seed,text_sha=J['text_sha'],queries=J['queries'],cand_fact=J['cand_fact'],scores={},contexts={},native=dict(sliding_window=Wsl,note='C2: 8192-token window, first chunk hidden from the rows (7168 visible); C1f: 1024-token context, all visible; rows without BOS (E2E read convention); C0 = 48 filler tokens before the question (1420 context N); C0e = empty slot = the baseline of C1f / C2'),checks={},args=vars(a))
            S=slots(rt.tok,J)
            for cn in a.ctx.split(','):
                if cn in R['scores'] and not a.rerun:continue
                t=time.monotonic();rows=rows_of(rt.tok,J,S[cn]);ctx=ctx_of(J,cn)
                RD_=Reader(rows,ctx);sc=RD_.score(W0_32).reshape(NQ,NC);del RD_;free_dev();R['scores'][cn]=sc.tolist();R['contexts'][cn]=dict(tokens=(len(ctx) if ctx else 0)+len(S[cn]),visible_context_tokens=(TL-CH if cn=='C2' else (len(ctx) if ctx else 0)+len(S[cn])),sec=time.monotonic()-t)
                if a.verify and first and cn in ('C0e','C1f'):      # C2 = the 1420 H geometry (hidden first chunk), whose packing-order invariance 1420 verified; not repeated (cost)
                    perm=list(range(len(rows)))[::-1];RD_=Reader([rows[i] for i in perm],ctx);b=RD_.score(W0_32);del RD_;free_dev();back=np.empty(len(perm));back[perm]=b;d=float(np.abs(back-sc.reshape(-1)).max());R['checks'][f'{cn}: reversed packing order (max abs)']=d;lg(f'check {cn}: reversed packing order max abs {d:.3g}');assert d<a.tol,(cn,d)
                if a.verify and first and cn=='C0' and ds=='bb':
                    K=json.load(open(BBO/f'fmtcross_base_s{seed}.json'));N=np.asarray(K['scores']['W0']['N']);key={(q['fmt'],q['fact'],q['prefix']):i for i,q in enumerate(J['queries'])};pr_=[(key[(q['fmt'],q['fact'],q['prefix'])],j) for j,q in enumerate(K['queries']) if (q['fmt'],q['fact'],q['prefix']) in key];assert len(pr_)>=100,len(pr_);ix=[x for x,_ in pr_];jx=[y for _,y in pr_]
                    d=float(np.abs(sc[ix]-N[jx]).max());R['checks']['C0 vs 1420 N: queries compared (PO skipped)']=[len(pr_),len(K['queries'])];R['checks']['C0 vs stored 1420 W0 context N, base queries (max abs)']=d;lg(f'check C0 vs stored 1420 W0 N: max abs {d:.3g}');assert d<=a.tol,d
                json.dump(R,open(fn,'w'));lg(f'e2e {ds} s{seed} {cn}: {len(rows)} rows, {time.monotonic()-t:.0f}s')
            first=False
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--ds',default='bb,fq');ap.add_argument('--seeds-bb',default='231,232,233,234,235,236,237,238');ap.add_argument('--seeds-fq',default='211,212,213,214,215,216,217,218')
    ap.add_argument('--prep',default='experiments/exp16_frozen/prep');ap.add_argument('--out',default='experiments/exp16_frozen/e2e');ap.add_argument('--ctx',default='C2,C0,C0e,C1f');ap.add_argument('--skip-fmt',default='PO');ap.add_argument('--verify',action='store_true');ap.add_argument('--rerun',action='store_true');ap.add_argument('--tol',type=float,default=0.05);ap.add_argument('--rows-only',action='store_true');a=ap.parse_args()
    rows_only(a) if a.rows_only else run(a)
if __name__=='__main__':main()
