"""Read-only check 'is it written but addressed to another context?' (job 1375 'cleanread' = E59 [H0304-FORMINFO-READ] / [S0303-OTHERFACTMIN] C2; GPU; READ ONLY on saved final weights; NEW file modelled on e59_win8read.py, which stays unchanged; implementation thread 12/04; Hans 12/04 KST; descriptive).
The R1 main read has a neutral context without any fact sentence. Here the question is read in the WRITE VIEW of the grid cells: context = the last 8 stream chunks (120..127, 8192 tokens), computed with the CLEAN rule of e59_grid.py (no context row sees a fact-sentence key except the rows of a sentence on their own sentence; prefix and suffix layers), fresh suffix state chained over the 8 chunks with the weights that are read. Every question (16 read facts) is scored on its 16 candidates (12 exposed + 4 never exposed):
  R8c  the question tokens see the clean context except the sentences of the question's OWN fact (= what a fact row sees under V2: the other 31 facts' sentences and the background);
  R8b  the question tokens see the clean BACKGROUND of the context only, no fact sentence at all (= the V3 view);
  R8x  as R8c, but the context tokens are the ALTERED stream of the arm (e59_forminfo.py kinds X2..X5; only for arms named X2F..X5F) = that arm's own write view.
W0 is scored with every variant; the analysis uses (arm - W0) scores and the matched binding of e59_ladder128_analyze.py. For comparison the natural-context reads R8 / R8m / R8a of e59_win8read.py already exist for the same weights (R8m = own fact hidden from the question tokens, context states natural, so the answer can still arrive through other positions; R8c closes that path).
  python3 e59_cleanread.py --seed 231 --out O --srcs 'ARM=PATTERN,...' [--k 127] [--final-e 128]      PATTERN = json of the e59_grid format ({seed} replaced)
  python3 e59_cleanread.py --seed 231 --verify [--out O]      W0 only: replacing the context tokens of one fact's sentences leaves that question's R8c scores unchanged, replacing all fact sentences leaves every R8b score unchanged, and both do change R8 (natural, nothing hidden)
  python3 e59_cleanread.py --selftest      numpy check of the masks"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
NREAD=16;CH=1024;NW=8;WIN=NW*CH
def ctx_chunks(k):return list(range(max(0,k-NW+1),k+1))
def tail_tables(chunks,k):
    """over the context tokens (TL): sentence index per token (-1 background), fact id per token (-1 background)"""
    cc=ctx_chunks(k);TL=len(cc)*CH;sid=np.full(TL,-1,np.int64);fid=np.full(TL,-1,np.int64);n=0
    for i,c in enumerate(cc):
        for x in chunks[c]['sents']:a,b=i*CH+int(x['start']),i*CH+int(x['end']);sid[a:b]=n;fid[a:b]=int(x['fact']);n+=1
    return sid,fid
def clean_tail(sid):
    """bool [TL, TL] (AND with the causal mask): the clean rule among the context tokens"""
    return (sid[None,:]<0)|(sid[:,None]==sid[None,:])
def hide_sets(fid):
    """bool [NREAD, TL]: context keys hidden from the question tokens; R8c own fact, R8b every fact sentence"""
    return {'R8c':np.stack([fid==f for f in range(NREAD)]),'R8b':np.broadcast_to(fid>=0,(NREAD,len(fid))).copy(),'R8':np.zeros((NREAD,len(fid)),bool)}
def selftest():
    import e59_grid as GR
    rng=np.random.default_rng(0)
    def chunk():
        s=[];p=5
        for f in rng.permutation(20):
            n=int(rng.integers(6,12));s.append(dict(fact=int(f),start=p,end=p+n));p+=n+int(rng.integers(1,20))
        return {'sents':s}
    chunks=[chunk() for _ in range(12)];k=11;sid,fid=tail_tables(chunks,k);C=clean_tail(sid);TL=len(sid);assert TL==WIN
    # the clean rule of the read context equals the clean rule of the write (e59_grid.keep_clean) chunk by chunk
    for j,c in enumerate(ctx_chunks(k)):
        kc=GR.keep_clean(chunks,c);rows=slice(j*CH,(j+1)*CH)
        assert np.array_equal(C[rows,j*CH:(j+1)*CH],kc[:,WIN:]),'current-chunk part'
        for jj in range(j):assert np.array_equal(C[rows,jj*CH:(jj+1)*CH],kc[:,(ctx_chunks(k)[jj]-c+NW)*CH:(ctx_chunks(k)[jj]-c+NW+1)*CH]),'window part'
    H=hide_sets(fid);assert H['R8c'].sum()==(fid>=0)[None,:].repeat(NREAD,0)[np.arange(NREAD)[:,None]==fid[None,:]].sum() and (H['R8b'].sum(1)==(fid>=0).sum()).all() and not (H['R8c']&~H['R8b']).any()
    print('e59_cleanread selftest ok: clean rule of the context = e59_grid.keep_clean, hide sets R8c (own fact) within R8b (all fact sentences)')
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU checks only
    import e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_leak_probe as LP,e59_grid as GR
    from e59_kvpos2 import items2,NEXP
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;t_all=time.monotonic()
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True)
    U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);S=R55.streams(w,enc);ids0,sha=S['A'];UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX);ids0=np.asarray(ids0);ch=w['chunks']
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);NC=G.NCAND
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);k=a.k;cc=ctx_chunks(k);TL=len(cc)*CH;assert TL==Wsl,'the context must be the full 8-chunk window';sid,fid=tail_tables(ch,k);CT=clean_tail(sid);HS=hide_sets(fid)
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
    KC=[jnp.asarray(GR.keep_clean(ch,c)) for c in cc];ONES=jnp.ones(WIN+CH,bool)
    FIRST=np.arange(TL)<CH      # --hide-first (job 1377): the first context chunk is hidden from every question row, so that every row sees chunks 121..127 completely whatever its packing offset (see e59_nametest.py); without the flag the read is the 1375 read
    class Ctx:
        """one context token sequence (the real chunks or an altered stream); variants = {name: (clean context?, hide set)}"""
        def __init__(self,ctx_ids,variants,qsel=None,first=False):
            self.qsel=list(range(len(items))) if qsel is None else list(qsel);raw_=[raw[q*NC+c] for q in self.qsel for c in range(NC)];self.variants=variants;ctx=[int(t) for t in ctx_ids];assert len(ctx)==TL
            with rt32.mesh,jax.default_matmul_precision('highest'):self.T=LD._TailCtx(rt32,ctx);self.PK=PS.Packed(self.T,raw_,GP=2)
            PK=self.PK;npad=PK.ids.shape[0];seg_np=np.asarray(PK.seg);loc_np=np.asarray(PK.loc);ids_np=np.asarray(PK.ids);qmap=[dict() for _ in range(npad)];cnt={}
            for r,(c,_a,_b) in enumerate(PK.where):s=cnt.get(c,0);cnt[c]=s+1;qmap[c][s]=self.qsel[r//NC]
            for c in range(PK.nchunk,npad):qmap[c]=qmap[PK.nchunk-1]
            self.VAR={};self.tailpref={}
            for name,(clean,hs) in variants.items():
                Hv=HS[hs]|(FIRST[None,:] if first else False);pref=[];hide=np.zeros((npad,CH,Wsl),bool)
                with rt32.mesh,jax.default_matmul_precision('highest'):
                    for j in range(npad):
                        sj,lj=seg_np[j],loc_np[j];sf=np.concatenate([np.full(TL,-2,np.int32),sj]);mk=PS.prefix_mask(sf,Wsl)
                        if clean:mk[:TL,:TL]&=CT
                        for s,q in qmap[j].items():
                            rows=np.where(sj==s)[0]
                            if len(rows)==0:continue
                            if q>=NREAD:continue
                            mk[np.ix_(TL+rows,np.arange(TL))]&=~Hv[q][None,:];hide[j][np.ix_(rows,Wsl-TL+np.arange(TL))]=Hv[q][None,:]
                        full=np.concatenate([np.asarray(ctx,np.int32),ids_np[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);h=prefix_h(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk))
                        pref.append(h[TL:])
                        if j==0 and clean not in self.tailpref:self.tailpref[clean]=h[:TL]
                    self.VAR[name]=(jnp.stack(pref),jnp.asarray(hide),clean)
        def score(self,m):
            m32=rd.to_fp32(m);T_=self.T;PK=self.PK;npad=PK.ids.shape[0];res={};sts={}
            with rt32.mesh,jax.default_matmul_precision('highest'):
                for clean,tp in self.tailpref.items():
                    st=PS._clone(rt32.state_suffix)
                    for j in range(TL//CH):st=state_step(m32,st,rt32.chunk(T_._tail_seq,j),tp[j*CH:(j+1)*CH],KC[j] if clean else ONES)
                    sts[clean]=st
                for nm,(pref,hide,clean) in self.VAR.items():
                    o=[]
                    for g in range(0,npad,PK.GP):o.append(np.asarray(lp_hide(m32,sts[clean],PK.ids[g:g+PK.GP],PK.tg[g:g+PK.GP],PK.mk[g:g+PK.GP],pref[g:g+PK.GP],PK.seg[g:g+PK.GP],PK.loc[g:g+PK.GP],hide[g:g+PK.GP])))
                    lp=np.concatenate(o);res[nm]=np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in PK.where]).reshape(len(self.qsel),NC)[:NREAD].tolist()
            del m32;return res
    real=ids0[cc[0]*CH:(cc[-1]+1)*CH]
    if a.voffset:      # job 1377 check: with --hide-first the scores of a question do not depend on where its rows sit in the packed chunk (question 5 packed alone vs after question 4), here in the altered context of kind XM; without the flag they do
        import e59_forminfo as FI
        alt,_=FI.build(w,ids0,LP.tk_load(),'XM',enc);ctxm=alt[cc[0]*CH:(cc[-1]+1)*CH];R_={}
        for nm,fl in (('hide-first',True),('raw',False)):
            A=Ctx(ctxm,{'R8x':(True,'R8c')},[5],first=fl).score(rt.base);B=Ctx(ctxm,{'R8x':(True,'R8c')},[4,5],first=fl).score(rt.base);R_[nm]=float(np.abs(np.asarray(A['R8x'])[0]-np.asarray(B['R8x'])[1]).max());lg(f'  offset check {nm}: max abs difference of the 16 scores of question 5 between the two packings {R_[nm]:.3e} ({time.monotonic()-t_all:.0f}s)')
            if a.out:json.dump(dict(seed=seed,results=R_,scores_alone=A['R8x'][0]),open(pathlib.Path(a.out)/f'cleanread_voffset_s{seed}.json','w'))
        ok=R_['hide-first']<=1e-3;lg('CLEANREAD OFFSET CHECK','OK' if ok else 'FAILED',R_);assert ok;return
    if a.verify:
        rng=np.random.default_rng(seed);V={'R8c':(True,'R8c'),'R8b':(True,'R8b'),'R8':(False,'R8')};t0=time.monotonic();QS=[4,5,6,7];qs=1;A=Ctx(real,V,QS,first=bool(a.hide_first)).score(rt.base);lg(f'verify: reference context scored {time.monotonic()-t0:.0f}s (questions {QS}, q* = fact {QS[qs]})')
        p1=real.copy();m1=fid==QS[qs];p1[m1]=rng.choice(real,int(m1.sum()));B1=Ctx(p1,V,QS,first=bool(a.hide_first)).score(rt.base)
        p2=real.copy();m2=fid>=0;p2[m2]=rng.choice(real,int(m2.sum()));B2=Ctx(p2,V,QS,first=bool(a.hide_first)).score(rt.base)
        d=lambda X,Y,v,rows:float(np.abs(np.asarray(X[v])[rows]-np.asarray(Y[v])[rows]).max());oth=[q for q in range(len(QS)) if q!=qs]
        R_={'own sentences of fact q* replaced: R8c of q* (must be 0)':d(A,B1,'R8c',[qs]),'... R8c of the other questions (must change)':d(A,B1,'R8c',oth),'... R8b of all questions (must be 0)':d(A,B1,'R8b',slice(None)),'... R8 natural of q* (must change)':d(A,B1,'R8',[qs]),
            'all fact sentences replaced: R8b of all questions (must be 0)':d(A,B2,'R8b',slice(None)),'... R8c of all questions (must change)':d(A,B2,'R8c',slice(None)),'R8c vs R8b at W0 (the other facts are seen: must differ)':d(A,A,'R8c',slice(None)) if False else float(np.abs(np.asarray(A['R8c'])-np.asarray(A['R8b'])).max())}
        ok=R_['own sentences of fact q* replaced: R8c of q* (must be 0)']<=a.tol_same and R_['... R8b of all questions (must be 0)']<=a.tol_same and R_['all fact sentences replaced: R8b of all questions (must be 0)']<=a.tol_same and R_['... R8c of the other questions (must change)']>a.tol_diff and R_['... R8 natural of q* (must change)']>a.tol_diff and R_['... R8c of all questions (must change)']>a.tol_diff and R_['R8c vs R8b at W0 (the other facts are seen: must differ)']>a.tol_diff
        for k_,v in R_.items():lg(' ',k_,':',v)
        if a.out:json.dump(dict(seed=seed,k=k,qstar=qs,results=R_,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'cleanread_verify_s{seed}.json','w'))
        lg('CLEANREAD VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    out=pathlib.Path(a.out);SRC={x.split('=')[0]:x.split('=')[1] for x in a.srcs.split(',') if x};kinds=sorted({arm[:2] for arm in SRC if arm[:2] in ('X2','X3','X4','X5')})
    HF=bool(a.hide_first);KL=[x for x in a.kinds.split(',') if x];t0=time.monotonic();CX={'real':Ctx(real,{'R8c':(True,'R8c'),'R8b':(True,'R8b')},first=HF)}
    if KL:      # job 1377: EVERY arm is read in the altered context of every listed kind (variant R8x_<kind>); --repro KIND adds that kind without --hide-first (R8x_<kind>_raw = the 1375 read R8x of the arm of that kind)
        import e59_forminfo as FI
        tkz=LP.tk_load();kinds=[]
        for kd in KL:alt,_=FI.build(w,ids0,tkz,kd,enc);CX[kd]=Ctx(alt[cc[0]*CH:(cc[-1]+1)*CH],{'R8x':(True,'R8c')},first=HF)
        if a.repro:alt,_=FI.build(w,ids0,tkz,a.repro,enc);CX[a.repro+'_raw']=Ctx(alt[cc[0]*CH:(cc[-1]+1)*CH],{'R8x':(True,'R8c')},first=False)
        lg(f'seed {seed}: contexts {list(CX)} over chunks {cc} built {time.monotonic()-t0:.0f}s (hide-first {HF})')
        def score_all(m,arm):
            r=CX['real'].score(m)
            for kd in CX:
                if kd!='real':r['R8x_'+kd]=CX[kd].score(m)['R8x']
            return r
    else:
        if kinds:
            import e59_forminfo as FI
            tkz=LP.tk_load()
            for kd in kinds:alt,_=FI.build(w,ids0,tkz,kd,enc);CX[kd]=Ctx(alt[cc[0]*CH:(cc[-1]+1)*CH],{'R8x':(True,'R8c')},first=HF)
        lg(f'seed {seed}: contexts {list(CX)} over chunks {cc} built {time.monotonic()-t0:.0f}s')
        def score_all(m,arm):
            r=CX['real'].score(m)
            for kd in kinds:
                if arm is None or arm[:2]==kd:r['R8x' if arm is not None else 'R8x_'+kd]=CX[kd].score(m)['R8x']
            return r
    RES=dict(seed=seed,k=k,ctx_chunks=cc,hide_first=HF,kinds=KL,variants=['R8c','R8b','R8x'],hidden_counts={v:HS[v].sum(1).tolist() for v in ('R8c','R8b')},cand_exposed=[True]*NEXP+[False]*(NC-NEXP),W0=score_all(rt.base,None),arms={},args=vars(a));fn=out/f'cleanread_s{seed}.json'
    for arm,pat in SRC.items():
        p=ROOT/pat.format(seed=seed)
        if not p.exists():lg(f'seed {seed} {arm}: source missing {p}, skipped');continue
        sj=json.load(open(p))
        if arm not in sj['arms']:lg(f'seed {seed} {arm}: not in {p}, skipped');continue
        fs=sj['arms'][arm]['reads'][str(a.final_e)]['final_state'];sf=pathlib.Path(fs['_file']);sf=sf if sf.is_absolute() and sf.exists() else ROOT/(str(sf).split('TTT-MEMO/',1)[-1] if sf.is_absolute() else sf);assert sf.exists(),('state file not found',fs['_file'],sf)
        m=rd.load_state(sf,fs['_hash']);t0=time.monotonic();RES['arms'][arm]=score_all(m,arm);lg(f'seed {seed} {arm}: scored {time.monotonic()-t0:.0f}s');del m;json.dump(RES,open(fn,'w'))
    json.dump(RES,open(fn,'w'));lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--srcs',default='');ap_.add_argument('--k',type=int,default=127);ap_.add_argument('--final-e',type=int,default=128);ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--verify',action='store_true');ap_.add_argument('--voffset',action='store_true');ap_.add_argument('--kinds',default='');ap_.add_argument('--hide-first',action='store_true');ap_.add_argument('--repro',default='');ap_.add_argument('--tol-same',type=float,default=1e-4);ap_.add_argument('--tol-diff',type=float,default=1e-2);a=ap_.parse_args()
    selftest() if a.selftest else run(a)
