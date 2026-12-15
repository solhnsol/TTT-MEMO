"""Write x Read stage 3 reads (job 1389 'wxr3' = E59 [S1214-WXR-OK] generalisation read + [S1215-WXR-G2L] + the N / L pair reads; Hans 12/15 11:31 KST approved with three conditions; GPU; READ ONLY on the stored final weights; NEW file built on the read machinery of e59_cleanread.py / e59_nametest.py, which stay unchanged (job 1387 is running them); implementation thread 12/15; EXPLORATORY: seeds, contexts and metrics fixed before the results, every run reported).
(1) GENERALISATION read: W0 and every arm scored on the 16 x 16 candidates (gold + 11 exposed + 4 never exposed, items2) with the question rows seeing one of the 8 contexts of e59_genctx.py (chunks 120..127 of text the weights never wrote: G1B, G1O, G1N, G1L, G2N, G2O, G2La, G2Lb). The context is computed with the CLEAN rule of e59_grid.py on that context's own sentence layout, a fresh suffix state chained over its 8 chunks with the weights that are read; hidden from the question rows: the context's sentences of the question's own fact index (variant R8c) or every fact sentence (G1B, variant R8b), and the first context chunk (--hide-first rule of job 1377, always on). Stored like e59_cleanread: gen[W0 | arm][context] = 16 x 16 summed log p.
(2) PAIR read in the N and L contexts (P2x_X2, P2x_XL): the e59_nametest.py pair read (question fact f and partner g both hidden, only the two places scored, 16 x 11 pairs) in the X2 and XL contexts of the EXPERIMENT stream chunks 120..127, for W0 and EVERY arm (job 1387 has P2x_X2 only for X2F and P2x_XL only for XLF: those cells are the reproduction check).
  python3 e59_genread.py --seed 231 --out O --srcs 'ARM=PATTERN,...' [--gen G1B,...] [--pair-kinds X2,XL]      PATTERN = json of the e59_grid format ({seed} replaced)
  python3 e59_genread.py --seed 231 --verify [--out O]      W0, 4 questions: replacing the tokens of the own-index sentences of G1O leaves that question's G1O scores unchanged, replacing every fact sentence leaves G1B unchanged, both change the scores otherwise; the pair read in the X2 context: replacing f and g leaves the pair unchanged
  python3 e59_genread.py --selftest      CPU, no model: context tables and hide sets of the 8 contexts (seed 231)"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import e59_cleanread as CR,e59_nametest as NT,e59_genctx as GC
NREAD=16;CH=1024;NW=8;WIN=NW*CH;NEXP=12
def tables_for(chunks,k):
    sid,fid=CR.tail_tables(chunks,k);return sid,fid,CR.clean_tail(sid),CR.hide_sets(fid)
def selftest():
    import e59_grid as GR
    W,C=GC.contexts(231);k=127;cc=CR.ctx_chunks(k)
    for nm,c in C.items():
        sid,fid,CT,HS=tables_for(c['chunks'],k);assert len(sid)==WIN
        # fid of the context = the sentences of the answer-position rows (same spans)
        m=np.zeros(WIN,np.int64)-1
        for i,rows in enumerate(c['ap']):
            for d in rows:m[i*CH+d['span'][0]:i*CH+d['span'][1]]=d['fact']
        assert np.array_equal(m,fid),(nm,'sentence table differs from the answer positions')
        H=HS[c['hide']];assert H.shape==(NREAD,WIN)
        if c['hide']=='R8c':assert all(np.array_equal(H[q],fid==q) for q in range(NREAD))
        else:assert all(np.array_equal(H[q],fid>=0) for q in range(NREAD))
        KC=[GR.keep_clean(c['chunks'],x) for x in cc];assert all(x.shape==(CH,WIN+CH) for x in KC)
        for j,x in enumerate(cc):assert np.array_equal(CT[j*CH:(j+1)*CH,j*CH:(j+1)*CH],KC[j][:,WIN:]),(nm,'clean rule of the context = keep_clean')
    print('e59_genread selftest ok: 8 contexts, sentence tables = answer positions, hide sets (own index / all fact sentences), clean rule = e59_grid.keep_clean on each context layout')
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU checks only
    import e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_grid as GR,e59_forminfo as FI
    from e59_kvpos2 import items2,NEXP as NEXP_
    assert NEXP_==NEXP;NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;t_all=time.monotonic()
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True)
    U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    t0=time.monotonic();Wd=GC.Worlds(seed);w=Wd.w;enc=Wd.enc;ids0=Wd.ids0;UX=Wd.UX;G.build_items=lambda ww:items2(ww,UX);tkz=Wd.tk;ch=w['chunks']
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);NC=G.NCAND;lg(f'seed {seed}: worlds built {time.monotonic()-t0:.0f}s (stream sha {Wd.sha}, second world seed {Wd.wD["seed"]}, renamed {Wd.renamed})')
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);k=a.k;assert k==127,'the generalisation contexts are chunks 120..127';cc=CR.ctx_chunks(k);TL=len(cc)*CH;assert TL==Wsl,'the context must be the full 8-chunk window'
    @eqx.filter_jit
    def prefix_h(m,ids_,pos_,mask_):
        PS.PACK_PRE['mask']=mask_
        try:
            seq=Batch(input_ids=ids_,target_tokens=ids_,loss_masks=jnp.ones_like(ids_,dtype=bool),position_ids=pos_)
            return m.language_model.prefix_call(m.language_model.model.h.prefix_blocks,m.language_model.wte_call(ids_),PS._clone(rt32.state_prefix),seq).last_hidden_state
        finally:PS.PACK_PRE.clear()
    @eqx.filter_jit
    def state_step(m,st,c,pref_,kmask):
        s3_.S3SUF['kmask']=kmask
        try:return m.language_model.suffix_call(prefix_outputs=pref_,state=st,seq=c).new_state
        finally:s3_.S3SUF.clear()
    @eqx.filter_jit
    def lp_hide(m,st,ids_,tg_,mk_,pref_,seg_,loc_,hide_):
        def one(i,t,k_,p,s,l,h):
            PS.PACK_SUF['seg']=s;PS.PACK_SUF['loc']=l;PS.PACK_SUF['hide']=h
            try:
                r=m.language_model.suffix_call(prefix_outputs=p,state=st,seq=Batch(input_ids=i,target_tokens=t,loss_masks=k_))
                lgt=r.logits.astype(jnp.float32);return jnp.take_along_axis(lgt,t[:,None],axis=-1)[:,0]-jax.nn.logsumexp(lgt,axis=-1)
            finally:PS.PACK_SUF.clear()
        return jax.vmap(one)(ids_,tg_,mk_,pref_,seg_,loc_,hide_)
    FIRST=np.arange(TL)<CH      # --hide-first of job 1377, always on: every question row sees exactly the context chunks 121..127 whatever its packing offset
    class Ctx:
        """one generalisation context with its OWN sentence layout (clean rule, hide sets and state chain from that layout); 16 candidates per question"""
        def __init__(self,ctx_ids,chunks,hs,qsel=None):
            self.qsel=list(range(len(items))) if qsel is None else list(qsel);raw_=[raw[q*NC+c] for q in self.qsel for c in range(NC)];ctx=[int(t) for t in ctx_ids];assert len(ctx)==TL
            sid,fid,CT,HS=tables_for(chunks,k);self.KC=[jnp.asarray(GR.keep_clean(chunks,c)) for c in cc];self.fid=fid
            with rt32.mesh,jax.default_matmul_precision('highest'):self.T=LD._TailCtx(rt32,ctx);self.PK=PS.Packed(self.T,raw_,GP=2)
            PK=self.PK;npad=PK.ids.shape[0];seg_np=np.asarray(PK.seg);loc_np=np.asarray(PK.loc);ids_np=np.asarray(PK.ids);qmap=[dict() for _ in range(npad)];cnt={}
            for r,(c,_a,_b) in enumerate(PK.where):s=cnt.get(c,0);cnt[c]=s+1;qmap[c][s]=self.qsel[r//NC]
            for c in range(PK.nchunk,npad):qmap[c]=qmap[PK.nchunk-1]
            Hv=HS[hs]|FIRST[None,:];pref=[];hide=np.zeros((npad,CH,Wsl),bool);self.tailpref=None
            with rt32.mesh,jax.default_matmul_precision('highest'):
                for j in range(npad):
                    sj,lj=seg_np[j],loc_np[j];sf=np.concatenate([np.full(TL,-2,np.int32),sj]);mk=PS.prefix_mask(sf,Wsl);mk[:TL,:TL]&=CT
                    for s,q in qmap[j].items():
                        rows=np.where(sj==s)[0]
                        if len(rows)==0 or q>=NREAD:continue
                        mk[np.ix_(TL+rows,np.arange(TL))]&=~Hv[q][None,:];hide[j][np.ix_(rows,Wsl-TL+np.arange(TL))]=Hv[q][None,:]
                    full=np.concatenate([np.asarray(ctx,np.int32),ids_np[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);h=prefix_h(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk))
                    pref.append(h[TL:])
                    if self.tailpref is None:self.tailpref=h[:TL]
                self.VAR=(jnp.stack(pref),jnp.asarray(hide))
        def score(self,m32):
            T_=self.T;PK=self.PK;npad=PK.ids.shape[0]
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                for j in range(TL//CH):st=state_step(m32,st,rt32.chunk(T_._tail_seq,j),self.tailpref[j*CH:(j+1)*CH],self.KC[j])
                pref,hide=self.VAR;o=[]
                for g in range(0,npad,PK.GP):o.append(np.asarray(lp_hide(m32,st,PK.ids[g:g+PK.GP],PK.tg[g:g+PK.GP],PK.mk[g:g+PK.GP],pref[g:g+PK.GP],PK.seg[g:g+PK.GP],PK.loc[g:g+PK.GP],hide[g:g+PK.GP])))
                lp=np.concatenate(o);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in PK.where]).reshape(len(self.qsel),NC)[:NREAD].tolist()
    sid0,fid0,CT0,_=tables_for(ch,k);KC0=[jnp.asarray(GR.keep_clean(ch,c)) for c in cc];PAIRS=NT.pairs_of(items)
    class PairCtx:
        """the e59_nametest.py pair read (clean experiment layout, sentences of f and g hidden + the first context chunk) on altered context tokens"""
        def __init__(self,ctx_ids,pairs):
            self.pairs=pairs;ctx=[int(t) for t in ctx_ids];assert len(ctx)==TL;rows=[raw[f*NC+c] for f,j,g in pairs for c in (0,j)]
            with rt32.mesh,jax.default_matmul_precision('highest'):self.T=LD._TailCtx(rt32,ctx);self.PK=PS.Packed(self.T,rows,GP=2)
            PK=self.PK;npad=PK.ids.shape[0];seg_np=np.asarray(PK.seg);loc_np=np.asarray(PK.loc);ids_np=np.asarray(PK.ids);qmap=[dict() for _ in range(npad)];cnt={}
            for r,(c,_a,_b) in enumerate(PK.where):s=cnt.get(c,0);cnt[c]=s+1;qmap[c][s]=r//2
            for c in range(PK.nchunk,npad):qmap[c]=qmap[PK.nchunk-1]
            pref=[];hide=np.zeros((npad,CH,Wsl),bool);self.tailpref=None
            with rt32.mesh,jax.default_matmul_precision('highest'):
                for j in range(npad):
                    sj,lj=seg_np[j],loc_np[j];sf=np.concatenate([np.full(TL,-2,np.int32),sj]);mk=PS.prefix_mask(sf,Wsl);mk[:TL,:TL]&=CT0
                    for s,pi in qmap[j].items():
                        rws=np.where(sj==s)[0]
                        if len(rws)==0:continue
                        f,_j,g=pairs[pi];Hv=(fid0==f)|(fid0==g)|FIRST
                        mk[np.ix_(TL+rws,np.arange(TL))]&=~Hv[None,:];hide[j][np.ix_(rws,Wsl-TL+np.arange(TL))]=Hv[None,:]
                    full=np.concatenate([np.asarray(ctx,np.int32),ids_np[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);h=prefix_h(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk));pref.append(h[TL:])
                    if self.tailpref is None:self.tailpref=h[:TL]
                self.VAR=(jnp.stack(pref),jnp.asarray(hide))
        def score(self,m32):
            T_=self.T;PK=self.PK;npad=PK.ids.shape[0]
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                for j in range(TL//CH):st=state_step(m32,st,rt32.chunk(T_._tail_seq,j),self.tailpref[j*CH:(j+1)*CH],KC0[j])
                pref,hide=self.VAR;o=[]
                for g in range(0,npad,PK.GP):o.append(np.asarray(lp_hide(m32,st,PK.ids[g:g+PK.GP],PK.tg[g:g+PK.GP],PK.mk[g:g+PK.GP],pref[g:g+PK.GP],PK.seg[g:g+PK.GP],PK.loc[g:g+PK.GP],hide[g:g+PK.GP])))
                lp=np.concatenate(o);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in PK.where]).reshape(len(self.pairs),2).tolist()
    W0_32=rd.to_fp32(rt.base);t0=time.monotonic();_,GCX=GC.contexts(seed,Wd);lg(f'seed {seed}: generalisation contexts built {time.monotonic()-t0:.0f}s')
    for nm,c in GCX.items():full,first=GC.leak(Wd,c);assert full==0,(nm,'experiment name / place in the context');lg(f'  {nm}: {c["ref"]}; experiment names / places 0, candidate first-token hits {first}')
    if a.verify:
        rng=np.random.default_rng(seed);QS=[4,5,6,7];qs=1;R_={};ok=True;d=lambda X,Y,rows:float(np.abs(np.asarray(X)[rows]-np.asarray(Y)[rows]).max());oth=[q for q in range(len(QS)) if q!=qs]
        g1=GCX['G1O'];fid=tables_for(g1['chunks'],k)[1];base=g1['ids']
        A=Ctx(base,g1['chunks'],'R8c',QS).score(W0_32);Ab=Ctx(base,g1['chunks'],'R8b',QS).score(W0_32)
        p1=base.copy();m1=fid==QS[qs];p1[m1]=rng.choice(base,int(m1.sum()));B1=Ctx(p1,g1['chunks'],'R8c',QS).score(W0_32);B1b=Ctx(p1,g1['chunks'],'R8b',QS).score(W0_32)
        p2=base.copy();m2=fid>=0;p2[m2]=rng.choice(base,int(m2.sum()));B2b=Ctx(p2,g1['chunks'],'R8b',QS).score(W0_32);B2=Ctx(p2,g1['chunks'],'R8c',QS).score(W0_32)
        R_['G1O own-index sentences replaced: R8c of that question (must be 0)']=d(A,B1,[qs]);R_['... R8c of the other questions (must change)']=d(A,B1,oth);R_['... R8b = G1B of all questions (must be 0)']=d(Ab,B1b,slice(None))
        R_['every fact sentence replaced: G1B (must be 0)']=d(Ab,B2b,slice(None));R_['... R8c of all questions (must change)']=d(A,B2,slice(None));R_['G1O vs G1B at W0 (must differ)']=d(A,Ab,slice(None))
        ok&=R_['G1O own-index sentences replaced: R8c of that question (must be 0)']<=a.tol_same and R_['... R8b = G1B of all questions (must be 0)']<=a.tol_same and R_['every fact sentence replaced: G1B (must be 0)']<=a.tol_same
        ok&=R_['... R8c of the other questions (must change)']>a.tol_diff and R_['... R8c of all questions (must change)']>a.tol_diff and R_['G1O vs G1B at W0 (must differ)']>a.tol_diff
        alt=FI.build(w,ids0,tkz,'X2',enc)[0][cc[0]*CH:(cc[-1]+1)*CH];prs=[p for p in PAIRS if p[0]==QS[qs]][:2];f_,g0=prs[0][0],prs[0][2]
        A2=PairCtx(alt,prs).score(W0_32);q1=alt.copy();m_=(fid0==f_)|(fid0==g0);q1[m_]=rng.choice(alt,int(m_.sum()));B3=PairCtx(q1,prs).score(W0_32)
        R_['pair X2: sentences of f and g replaced: that pair (must be 0)']=d(A2,B3,[0]);R_['... the other pair of f (must change)']=d(A2,B3,[1])
        ok&=R_['pair X2: sentences of f and g replaced: that pair (must be 0)']<=a.tol_same and R_['... the other pair of f (must change)']>a.tol_diff
        for k_,v in R_.items():lg(' ',k_,':',v)
        if a.out:json.dump(dict(seed=seed,k=k,questions=QS,qstar=qs,results=R_,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'genread_verify_s{seed}.json','w'))
        lg('GENREAD VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    out=pathlib.Path(a.out);fn=out/f'genread_s{seed}.json';SRC={x.split('=')[0]:x.split('=')[1] for x in a.srcs.split(',') if x}
    GL=[x for x in a.gen.split(',') if x];PK_=[x for x in a.pair_kinds.split(',') if x];assert all(x in GCX for x in GL),GL
    t0=time.monotonic();CX={nm:Ctx(GCX[nm]['ids'],GCX[nm]['chunks'],GCX[nm]['hide']) for nm in GL};PX={}
    for kd in PK_:alt,_=FI.build(w,ids0,tkz,kd,enc);PX[kd]=PairCtx(alt[cc[0]*CH:(cc[-1]+1)*CH],PAIRS)
    lg(f'seed {seed}: read contexts {list(CX)} + pair contexts {list(PX)} prepared {time.monotonic()-t0:.0f}s')
    def score_all(m32):
        r={'gen':{},'pair':{}}
        for nm,C in CX.items():r['gen'][nm]=C.score(m32)
        for kd,C in PX.items():r['pair']['P2x_'+kd]=C.score(m32)
        return r
    RES=dict(seed=seed,k=k,ctx_chunks=cc,hide_first=True,stream_sha=Wd.sha,second_world_seed=Wd.wD['seed'],second_world_renamed=Wd.renamed,contexts={nm:dict(ref=GCX[nm]['ref'],hide=GCX[nm]['hide'],leak=GC.leak(Wd,GCX[nm])) for nm in GL},pairs=PAIRS,cand_fact=[items[f]['cand_fact'] for f in range(NREAD)],cand_exposed=[True]*NEXP+[False]*(NC-NEXP),args=vars(a))
    t0=time.monotonic();RES['W0']=score_all(W0_32);lg(f'seed {seed} W0: scored {time.monotonic()-t0:.0f}s');RES['arms']={};json.dump(RES,open(fn,'w'))
    for arm,pat in SRC.items():
        p=ROOT/pat.format(seed=seed)
        if not p.exists():lg(f'seed {seed} {arm}: source missing {p}, skipped');continue
        sj=json.load(open(p))
        if arm not in sj['arms']:lg(f'seed {seed} {arm}: not in {p}, skipped');continue
        fs=sj['arms'][arm]['reads'][str(a.final_e)]['final_state'];sf=pathlib.Path(fs['_file']);sf=sf if sf.is_absolute() and sf.exists() else ROOT/(str(sf).split('TTT-MEMO/',1)[-1] if sf.is_absolute() else sf);assert sf.exists(),('state file not found',fs['_file'],sf)
        m=rd.load_state(sf,fs['_hash']);t0=time.monotonic();m32=rd.to_fp32(m);RES['arms'][arm]=score_all(m32);lg(f'seed {seed} {arm}: scored {time.monotonic()-t0:.0f}s');del m,m32;json.dump(RES,open(fn,'w'))
    json.dump(RES,open(fn,'w'));lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--srcs',default='');ap_.add_argument('--k',type=int,default=127);ap_.add_argument('--final-e',type=int,default=128)
    ap_.add_argument('--gen',default=','.join(GC.GNAMES));ap_.add_argument('--pair-kinds',default='X2,XL');ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--verify',action='store_true');ap_.add_argument('--tol-same',type=float,default=1e-4);ap_.add_argument('--tol-diff',type=float,default=1e-2);a=ap_.parse_args()
    selftest() if a.selftest else run(a)
