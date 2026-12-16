"""FQA context dependence, read only (job 1391 'fqctx' = P0 #5, E59 [S1216-FQACTX] + [S1216-FQACTX-OK], Hans 12/16 14:04 KST "읽기 전용, E2E, 5열로 진행"; GPU; READ ONLY on the stored e128 weights; NEW file, no existing file is changed; implementation thread 12/16; EXPLORATORY: worlds, cells, contexts and metrics fixed before the results, every run reported).
TTT-E2E 3B on the FictionalQA web worlds 211..218 (fq_e2e.py install(): world, 16 items = own gold + 11 exposed other golds + 4 never-exposed control golds, 3 tokens each). Models: W0 and the stored final weights of V0F (= NAT), V2F, V3F, ISO1 (job 1380) and V2S (job 1382). No new write.
Read contexts (columns), all 8192 tokens, 16 x 16 summed log p per model:
  WEB  8 chunks of web text never used in writing (fq/worlds_web/web8_e2e.json = the 'ctxS' tail of the 1380 intro read), the R1 machinery (packing.Packed.r1), nothing hidden;
  R1   BOS + SQuAD 8191 (e55_run.out_tail_8192, the stored R1 of the write runs; re-read here on the same machine; the stored e128 R1 is the reproduction reference);
  R8c / R8b  the written chunks 120..127 under the clean rule (e59_cleanread.py definition), question rows see everything but the sentences of their own fact (R8c) or of every fact (R8b), first context chunk hidden (--hide-first of job 1387, every row sees chunks 121..127);
  X3   R8c on the e59_forminfo X3 stream (entity tokens kept, every other sentence token replaced by background of a chunk > 16 away; on FQ the entity tokens are the answer tokens: fq_e2e answer_positions has no name tokens).
PAIR reads (e59_nametest.py rule, question fact f and partner g hidden, two places scored, 16 x 11 pairs): P2 (R8c layout), P2b (every fact sentence hidden), P2x_X3 (X3 stream). WEB / R1 have no fact sentence: their pair D comes from the 16-candidate scores (analysis).
  python3 e59_fqctx.py --seed 211 --out O [--srcs 'ARM=PATTERN,...']      default srcs = the stored index jsons of jobs 1380 / 1382
  python3 e59_fqctx.py --seed 211 --verify --out O      W0, 4 questions: own-fact replacement leaves R8c of that question unchanged, every-fact replacement leaves R8b unchanged, pair read unchanged when f and g are replaced; all change otherwise
  python3 e59_fqctx.py --selftest      CPU, no model: FQ layout tables, hide sets, X3 stream, WEB / R1 tails, pair list (8 worlds)"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import fq_e2e as FQ
NREAD=16;CH=1024;NW=8;WIN=NW*CH;NEXP=12;K=127
E=ROOT/'experiments/exp07_write_ladder'
SRCS=f'V0F=experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/grid_s{{seed}}.json,V2F=experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/grid_s{{seed}}.json,V3F=experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/grid_s{{seed}}.json,ISO1=experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/cbo_s{{seed}}.json,V2S=experiments/exp07_write_ladder/fq_e2e_v2s/grid_s{{seed}}.json'
def setup(seed):
    """FQ world, items, stream, chunk layout, X3 stream, WEB and R1 tails (CPU part)"""
    FQ.install();import e55_run as R55,gen_facts as G,e59_cleanread as CR,e59_forminfo as FI,e59_leak_probe as LP
    from e59_kvpos2 import items2
    enc,w,tf=R55.build(type('A',(),dict(seed=seed))(),seed,read_apps={8,16,32,64,96,128});ids0=np.asarray(R55.streams(w,enc)['A'][0],np.int64);UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX)
    tk=LP.tk_load();x3,info=FI.build(w,ids0,tk,'X3',enc);cc=CR.ctx_chunks(K);sl=slice(cc[0]*CH,(cc[-1]+1)*CH)
    W8=json.load(open(FQ.WDIR.parent/'web8_e2e.json'))['ids'];assert len(W8)==WIN
    return dict(enc=enc,w=w,ids0=ids0,UX=UX,x3=x3,x3info=info,cc=cc,real=ids0[sl],x3ctx=x3[sl],web=np.asarray(W8,np.int64),R55=R55,G=G,CR=CR)
def selftest():
    import e59_nametest as NT,e59_grid as GR,e55_read as R
    for seed in range(211,219):
        S=setup(seed);w=S['w'];CR=S['CR'];sid,fid=CR.tail_tables(w['chunks'],K);HS=CR.hide_sets(fid);assert len(fid)==WIN
        assert set(np.unique(fid[fid>=0]).tolist())==set(range(16)),'every FQ fact has sentences in chunks 120..127'
        assert all(np.array_equal(HS['R8c'][q],fid==q) for q in range(NREAD)) and all(np.array_equal(HS['R8b'][q],fid>=0) for q in range(NREAD))
        ap,_,_=FQ.fq_answer_positions(w,None,128);keep=np.zeros(128*CH,bool);ins=np.zeros(128*CH,bool)
        for k in range(128):
            for d in ap[k]:
                ins[k*CH+d['span'][0]:k*CH+d['span'][1]]=True
                for p_ in d['place']:keep[k*CH+p_]=True
        ch_=S['x3']!=S['ids0'];assert not ch_[~ins].any() and not ch_[keep].any() and ch_[ins&~keep].mean()>0.9,'X3: only non-answer fact-sentence tokens change'
        P=R.plan(w,S['enc']);items=P['items'];assert len(items)==NREAD and all(len(it['cands'])==16 for it in items);pr=NT.pairs_of(items);assert len(pr)==176
        ov=lambda a,b,n=12:len({tuple(a[i:i+n]) for i in range(len(a)-n+1)}&{tuple(b[i:i+n]) for i in range(len(b)-n+1)})
        assert ov(S['web'].tolist(),S['ids0'].tolist())==0,'WEB tail shares text with the stream'
        print(f'  world {seed}: R8c / R8b hide sets ok, X3 changed {int(ch_.sum())} tokens (answers kept), WEB tail 8192 disjoint from the stream (12-grams), 176 pairs')
    print('e59_fqctx selftest ok')
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))
    seed=a.seed;lg=lambda *x:print(*x,flush=True);t_all=time.monotonic();S=setup(seed)
    import e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e59_grid as GR,e59_nametest as NT
    R55=S['R55'];G=S['G'];CR=S['CR'];w=S['w'];enc=S['enc'];ch=w['chunks']
    NM.register_engine();QR.K0=0;NM.K0=0
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True)
    LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);NC=G.NCAND;PAIRS=NT.pairs_of(items)
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);cc=S['cc'];TL=len(cc)*CH;assert TL==Wsl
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
    sid,fid=CR.tail_tables(ch,K);CT=CR.clean_tail(sid);KC=[jnp.asarray(GR.keep_clean(ch,c)) for c in cc];FIRST=np.arange(TL)<CH
    class HCtx:
        """clean context (real layout) with per-row hide sets; rows = list of (raw row, hide vector [TL]); scores [n rows]"""
        def __init__(self,ctx_ids,rows_hide):
            ctx=[int(t) for t in ctx_ids];assert len(ctx)==TL;self.n=len(rows_hide)
            with rt32.mesh,jax.default_matmul_precision('highest'):self.T=LD._TailCtx(rt32,ctx);self.PK=PS.Packed(self.T,[r for r,_ in rows_hide],GP=2)
            PK=self.PK;npad=PK.ids.shape[0];seg_np=np.asarray(PK.seg);loc_np=np.asarray(PK.loc);ids_np=np.asarray(PK.ids);qmap=[dict() for _ in range(npad)];cnt={}
            for r,(c,_a,_b) in enumerate(PK.where):s=cnt.get(c,0);cnt[c]=s+1;qmap[c][s]=r
            for c in range(PK.nchunk,npad):qmap[c]=qmap[PK.nchunk-1]
            pref=[];hide=np.zeros((npad,CH,Wsl),bool);self.tailpref=None
            with rt32.mesh,jax.default_matmul_precision('highest'):
                for j in range(npad):
                    sj,lj=seg_np[j],loc_np[j];sf=np.concatenate([np.full(TL,-2,np.int32),sj]);mk=PS.prefix_mask(sf,Wsl);mk[:TL,:TL]&=CT
                    for s,r in qmap[j].items():
                        rws=np.where(sj==s)[0]
                        if len(rws)==0:continue
                        Hv=rows_hide[r][1]|FIRST;mk[np.ix_(TL+rws,np.arange(TL))]&=~Hv[None,:];hide[j][np.ix_(rws,Wsl-TL+np.arange(TL))]=Hv[None,:]
                    full=np.concatenate([np.asarray(ctx,np.int32),ids_np[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);h=prefix_h(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk));pref.append(h[TL:])
                    if self.tailpref is None:self.tailpref=h[:TL]
                self.VAR=(jnp.stack(pref),jnp.asarray(hide))
        def score(self,m32):
            T_=self.T;PK=self.PK;npad=PK.ids.shape[0]
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                for j in range(TL//CH):st=state_step(m32,st,rt32.chunk(T_._tail_seq,j),self.tailpref[j*CH:(j+1)*CH],KC[j])
                pref,hide=self.VAR;o=[]
                for g in range(0,npad,PK.GP):o.append(np.asarray(lp_hide(m32,st,PK.ids[g:g+PK.GP],PK.tg[g:g+PK.GP],PK.mk[g:g+PK.GP],pref[g:g+PK.GP],PK.seg[g:g+PK.GP],PK.loc[g:g+PK.GP],hide[g:g+PK.GP])))
                lp=np.concatenate(o);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in PK.where])
    def cand_rows(qs,mode):
        return [(raw[q*NC+c],(fid==q) if mode=='own' else (fid>=0)) for q in qs for c in range(NC)]
    def pair_rows(prs,mode):
        return [(raw[f*NC+c],((fid==f)|(fid==g)) if mode=='pair' else (fid>=0)) for f,j,g in prs for c in (0,j)]
    def r1_reader(tail):
        with rt32.mesh,jax.default_matmul_precision('highest'):return PS.Packed(LD._TailCtx(rt32,[int(t) for t in tail]),raw,GP=2)
    def r1(PK,m32):
        with jax.default_matmul_precision('highest'):return np.asarray(PK.r1(m32)).reshape(-1,NC)[:NREAD]
    W0_32=rd.to_fp32(rt.base)
    if a.verify:
        rng=np.random.default_rng(seed);QS=[4,5,6,7];qs=1;R_={};d=lambda X,Y,rows:float(np.abs(np.asarray(X).reshape(len(QS),NC)[rows]-np.asarray(Y).reshape(len(QS),NC)[rows]).max());oth=[q for q in range(len(QS)) if q!=qs];base=S['real']
        A=HCtx(base,cand_rows(QS,'own')).score(W0_32);Ab=HCtx(base,cand_rows(QS,'all')).score(W0_32)
        p1=base.copy();m1=fid==QS[qs];p1[m1]=rng.choice(base,int(m1.sum()));B1=HCtx(p1,cand_rows(QS,'own')).score(W0_32);B1b=HCtx(p1,cand_rows(QS,'all')).score(W0_32)
        p2=base.copy();m2=fid>=0;p2[m2]=rng.choice(base,int(m2.sum()));B2=HCtx(p2,cand_rows(QS,'own')).score(W0_32);B2b=HCtx(p2,cand_rows(QS,'all')).score(W0_32)
        R_['own-fact sentences replaced: R8c of that question (must be 0)']=d(A,B1,[qs]);R_['... R8c of the other questions (must change)']=d(A,B1,oth);R_['... R8b (must be 0)']=d(Ab,B1b,slice(None))
        R_['every fact sentence replaced: R8b (must be 0)']=d(Ab,B2b,slice(None));R_['... R8c (must change)']=d(A,B2,slice(None));R_['R8c vs R8b at W0 (must differ)']=d(A,Ab,slice(None))
        prs=[p for p in PAIRS if p[0]==QS[qs]][:2];f_,g0=prs[0][0],prs[0][2];X=HCtx(base,pair_rows(prs,'pair')).score(W0_32).reshape(2,2);q1=base.copy();m_=(fid==f_)|(fid==g0);q1[m_]=rng.choice(base,int(m_.sum()));Y=HCtx(q1,pair_rows(prs,'pair')).score(W0_32).reshape(2,2)
        R_['pair: sentences of f and g replaced, that pair (must be 0)']=float(np.abs(X[0]-Y[0]).max());R_['... the other pair of f (must change)']=float(np.abs(X[1]-Y[1]).max())
        ok=all(v<=a.tol_same for k_,v in R_.items() if 'must be 0' in k_) and all(v>a.tol_diff for k_,v in R_.items() if 'must change' in k_ or 'must differ' in k_)
        for k_,v in R_.items():lg(' ',k_,':',v)
        if a.out:json.dump(dict(seed=seed,questions=QS,qstar=qs,results=R_,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'fqctx_verify_s{seed}.json','w'))
        lg('FQCTX VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    out=pathlib.Path(a.out);fn=out/f'fqctx_s{seed}.json';SRC={x.split('=')[0]:x.split('=')[1] for x in a.srcs.split(',') if x}
    t0=time.monotonic();allq=list(range(NREAD))
    CX={'R8c':HCtx(S['real'],cand_rows(allq,'own')),'R8b':HCtx(S['real'],cand_rows(allq,'all')),'X3':HCtx(S['x3ctx'],cand_rows(allq,'own'))}
    PX={'P2':HCtx(S['real'],pair_rows(PAIRS,'pair')),'P2b':HCtx(S['real'],pair_rows(PAIRS,'all')),'P2x_X3':HCtx(S['x3ctx'],pair_rows(PAIRS,'pair'))}
    RX={'WEB':r1_reader(S['web']),'R1':r1_reader(R55.out_tail_8192(LD,rt.tok,rt.bos,R55.forbid_list(w)))}
    lg(f'world {seed}: contexts {list(CX)} + pair {list(PX)} + R1-machinery {list(RX)} prepared {time.monotonic()-t0:.0f}s (X3 changed tokens {S["x3info"]["changed_tokens"]})')
    def score_all(m32):
        r={'cand':{},'pair':{}}
        for nm,C in CX.items():r['cand'][nm]=C.score(m32).reshape(NREAD,NC).tolist()
        for nm,PK in RX.items():r['cand'][nm]=r1(PK,m32).tolist()
        for nm,C in PX.items():r['pair'][nm]=C.score(m32).reshape(len(PAIRS),2).tolist()
        return r
    RES=dict(seed=seed,k=K,ctx_chunks=cc,hide_first=True,pairs=PAIRS,cand_fact=[items[f]['cand_fact'] for f in range(NREAD)],cand_exposed=[True]*NEXP+[False]*(NC-NEXP),world_sha=FQ.STATE.get('world_sha'),x3_changed=S['x3info']['changed_tokens'],args=vars(a),arms={},final_state={})
    t0=time.monotonic();RES['W0']=score_all(W0_32);lg(f'world {seed} W0: scored {time.monotonic()-t0:.0f}s');json.dump(RES,open(fn,'w'))
    for arm,pat in SRC.items():
        p=ROOT/pat.format(seed=seed)
        if not p.exists():lg(f'world {seed} {arm}: source missing {p}, skipped');continue
        sj=json.load(open(p))
        if arm not in sj['arms']:lg(f'world {seed} {arm}: not in {p}, skipped');continue
        fs=sj['arms'][arm]['reads'][str(a.final_e)]['final_state'];sf=pathlib.Path(fs['_file']);sf=sf if sf.is_absolute() and sf.exists() else ROOT/(str(sf).split('TTT-MEMO/',1)[-1] if sf.is_absolute() else sf);assert sf.exists(),('state file not found',fs['_file'],sf)
        m=rd.load_state(sf,fs['_hash']);t0=time.monotonic();m32=rd.to_fp32(m);RES['arms'][arm]=score_all(m32);RES['final_state'][arm]=fs;lg(f'world {seed} {arm}: scored {time.monotonic()-t0:.0f}s');del m,m32;json.dump(RES,open(fn,'w'))
    json.dump(RES,open(fn,'w'));lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=211);ap_.add_argument('--out');ap_.add_argument('--srcs',default=SRCS);ap_.add_argument('--final-e',type=int,default=128);ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--verify',action='store_true');ap_.add_argument('--tol-same',type=float,default=1e-4);ap_.add_argument('--tol-diff',type=float,default=1e-2);a=ap_.parse_args()
    selftest() if a.selftest else run(a)
