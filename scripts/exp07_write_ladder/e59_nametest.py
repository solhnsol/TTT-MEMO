"""Name test on saved weights (job 1376 'nametest' = E59 [S0404-NAMETEST]; Hans 12/04 KST; GPU; READ ONLY; NEW file built on the read machinery of e59_cleanread.py / e59_win8read.py, both unchanged; implementation thread 12/04; descriptive). Does the answer follow the NAME when the context is the one the weights were written in?
(1) PAIR read ('two facts hidden'). Context = the last 8 stream chunks (120..127) under the clean rule (as e59_cleanread.py). For a question about read fact f and a partner g (each of the 11 exposed wrong candidates of the item in turn), the question tokens see the context except the sentences of BOTH f and g; only two candidates are scored: the place of f (correct) and the place of g. Both places are equally exposed in the stream and neither is visible, so elimination cannot pick one; chance = 0 for the difference. Variants: P2 real context (the V2 write view minus one sentence per chunk), P2x the arm's own altered context (arms X2F..X5F), P2b clean background only (no fact sentence: the V3 view; f and g hidden trivially). Stored: [16 questions, 11 partners, 2] summed log p for W0 and every arm.
(2) COLLISION read (for NAT; any arm can be given). Context = the same 8 chunks in their NATURAL state, nothing hidden but the first context chunk (the NAT write view), but in the context copy of question f the PLACE tokens of f's own 8 mentions are replaced by another place h: CU h = the item's first never-exposed candidate (index 12), CE h = the item's first exposed wrong candidate (index 1; that fact's own sentences stay as they are), C0 nothing replaced (reference = the R8 read of e59_win8read.py). All 16 candidates are scored. If the weights hold the relation the original place (index 0) gains over W0 although the context says h.
UNIFORM VISIBILITY (both reads): the first context chunk (120) is hidden from every question row, see FIRST in the code; the question sees chunks 121..127 completely, whatever its packing offset (the stored R8 / R8m / R8a / R8c / R8b reads do not have this: there a row at packing offset o misses the first o tokens of chunk 120 in the suffix layers).
  python3 e59_nametest.py --seed 231 --out O --pair-srcs 'ARM=PATTERN,...' --col-srcs 'NAT=PATTERN,...'      PATTERN = json with reads[e]['final_state'] ({seed} replaced)
  python3 e59_nametest.py --seed 231 --verify [--out O] [--win8 WIN8_JSON]      W0 only, one question
  python3 e59_nametest.py --selftest"""
import sys,os,json,time,pathlib,argparse,random
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import e59_cleanread as CR
NREAD=16;CH=1024;NW=8;WIN=NW*CH;NEXP=12
def pairs_of(items):
    """(question f, candidate index j, partner fact g) for the 11 exposed wrong candidates of every item"""
    out=[]
    for f in range(NREAD):
        cf=items[f]['cand_fact'];assert cf[0]==f
        for j in range(1,NEXP):assert 0<=cf[j]<NREAD and cf[j]!=f;out.append((f,j,int(cf[j])))
    return out
def replace_place(ctx,ap_ctx,f,new_tok,fit):
    """context tokens with the place tokens of fact f's mentions replaced; ap_ctx = [(chunk offset, answer_positions rows)]"""
    out=np.array(ctx,np.int64,copy=True);n=0
    for off,rows in ap_ctx:
        for d in rows:
            if int(d['fact'])!=f:continue
            v=new_tok if (len(d['place'])==len(new_tok) and d['place'][0]!=d['span'][0]) else fit(len(d['place']),d['place'][0]!=d['span'][0])
            for p_,v_ in zip(d['place'],v):out[off+p_]=v_
            n+=1
    return out,n
def selftest():
    items=[{'cand_fact':[f]+[(f+1+i)%16 for i in range(11)]+[-1]*4} for f in range(16)];P=pairs_of(items);assert len(P)==176 and all(g!=f for f,j,g in P)
    ctx=np.arange(40);out,n=replace_place(ctx,[(0,[dict(fact=3,place=[5,6],span=(2,9)),dict(fact=4,place=[12,13],span=(10,20))]),(20,[dict(fact=3,place=[2,3],span=(2,9))])],3,[100,101],lambda L,lead:[7]*L)
    assert n==2 and out[5]==100 and out[6]==101 and out[12]==12 and list(out[22:24])==[7,7] and (out!=ctx).sum()==4
    print('e59_nametest selftest ok: pair list (16 x 11), place replacement')
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU checks only
    import e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_leak_probe as LP,e59_grid as GR,e59_forminfo as FI
    from e59_kvpos2 import items2
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;t_all=time.monotonic()
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True)
    U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);S=R55.streams(w,enc);ids0,sha=S['A'];UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX);ids0=np.asarray(ids0);ch=w['chunks']
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);NC=G.NCAND;tkz=LP.tk_load();tok=lambda t:tkz.encode(t,add_special_tokens=False).ids
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);k=a.k;cc=CR.ctx_chunks(k);TL=len(cc)*CH;assert TL==Wsl;sid,fid=CR.tail_tables(ch,k);CT=CR.clean_tail(sid);real=ids0[cc[0]*CH:(cc[-1]+1)*CH];PAIRS=pairs_of(items)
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
    KC=[jnp.asarray(GR.keep_clean(ch,c)) for c in cc]
    FIRST=np.arange(TL)<CH      # UNIFORM VISIBILITY: a question row packed at offset o of its 1024-token chunk cannot see the first o context tokens in the suffix layers (the sliding window counts the packed index), so rows of one read would see different parts of the first context chunk; here the first context chunk (120) is hidden from EVERY question row (prefix and suffix layers), so every row sees exactly chunks 121..127 (chunk 120 still shapes the context states)
    class PairCtx:
        """clean context (real or altered tokens); rows = for every pair the two candidate rows (place of f, place of g); hide = sentences of f and g ('pair') or every fact sentence ('all')"""
        def __init__(self,ctx_ids,variants,pairs,clean=True,per=2):
            self.clean=clean;self.pairs=pairs;self.per=per;ctx=[int(t) for t in ctx_ids];assert len(ctx)==TL;rows=[raw[f*NC+c] for f,j,g in pairs for c in ((0,j) if per==2 else range(NC))]
            with rt32.mesh,jax.default_matmul_precision('highest'):self.T=LD._TailCtx(rt32,ctx);self.PK=PS.Packed(self.T,rows,GP=2)
            PK=self.PK;npad=PK.ids.shape[0];seg_np=np.asarray(PK.seg);loc_np=np.asarray(PK.loc);ids_np=np.asarray(PK.ids);qmap=[dict() for _ in range(npad)];cnt={}
            for r,(c,_a,_b) in enumerate(PK.where):s=cnt.get(c,0);cnt[c]=s+1;qmap[c][s]=r//self.per
            for c in range(PK.nchunk,npad):qmap[c]=qmap[PK.nchunk-1]
            self.VAR={};self.tailpref=None
            for name,mode in variants.items():
                pref=[];hide=np.zeros((npad,CH,Wsl),bool)
                with rt32.mesh,jax.default_matmul_precision('highest'):
                    for j in range(npad):
                        sj,lj=seg_np[j],loc_np[j];sf=np.concatenate([np.full(TL,-2,np.int32),sj]);mk=PS.prefix_mask(sf,Wsl)
                        if clean:mk[:TL,:TL]&=CT
                        for s,pi in qmap[j].items():
                            rws=np.where(sj==s)[0]
                            if len(rws)==0:continue
                            f,_j,g=pairs[pi];Hv=(fid>=0) if mode=='all' else (np.zeros(TL,bool) if mode=='none' else ((fid==f)|(fid==g)))
                            Hv=Hv|FIRST
                            mk[np.ix_(TL+rws,np.arange(TL))]&=~Hv[None,:];hide[j][np.ix_(rws,Wsl-TL+np.arange(TL))]=Hv[None,:]
                        full=np.concatenate([np.asarray(ctx,np.int32),ids_np[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);h=prefix_h(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk));pref.append(h[TL:])
                        if self.tailpref is None:self.tailpref=h[:TL]
                    self.VAR[name]=(jnp.stack(pref),jnp.asarray(hide))
        def score(self,m32):
            T_=self.T;PK=self.PK;npad=PK.ids.shape[0];res={}
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                for j in range(TL//CH):st=state_step(m32,st,rt32.chunk(T_._tail_seq,j),self.tailpref[j*CH:(j+1)*CH],KC[j] if self.clean else jnp.ones(WIN+CH,bool))
                for nm,(pref,hide) in self.VAR.items():
                    o=[]
                    for g in range(0,npad,PK.GP):o.append(np.asarray(lp_hide(m32,st,PK.ids[g:g+PK.GP],PK.tg[g:g+PK.GP],PK.mk[g:g+PK.GP],pref[g:g+PK.GP],PK.seg[g:g+PK.GP],PK.loc[g:g+PK.GP],hide[g:g+PK.GP])))
                    lp=np.concatenate(o);res[nm]=np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in PK.where]).reshape(len(self.pairs),self.per).tolist()
            return res
    ap,miss,tot=LP.answer_positions(w,tkz,len(ch));assert miss==0;ap_ctx=[(i*CH,ap[c]) for i,c in enumerate(cc)]
    def col_ctx(f,var):
        """context of the collision read for question f -> (tokens, index of the context place among the candidates, mentions replaced)"""
        if var=='C0':return real,0,0
        j=NEXP if var=='CU' else 1;word=items[f]['cands'][j].strip();v2=tok(' '+word);ctx,n=replace_place(real,ap_ctx,f,v2,lambda L,lead:FI._fit(tok,word,L,lead));return ctx,j,n
    def col_score(f,var,models):
        """natural context (the question's own copy), nothing hidden but the first context chunk; 16 candidates"""
        ctx,j,n=col_ctx(f,var);C=PairCtx(ctx,{'N':'none'},[(f,0,f)],clean=False,per=NC);out={nm:C.score(m32)['N'][0] for nm,m32 in models.items()};del C;return out,j,n
    def load(pat,arm):
        p=ROOT/pat.format(seed=seed)
        if not p.exists():lg(f'seed {seed} {arm}: source missing {p}, skipped');return None
        sj=json.load(open(p))
        if arm not in sj['arms']:lg(f'seed {seed} {arm}: not in {p}, skipped');return None
        fs=sj['arms'][arm]['reads'][str(a.final_e)]['final_state'];sf=pathlib.Path(fs['_file']);sf=sf if sf.is_absolute() and sf.exists() else ROOT/(str(sf).split('TTT-MEMO/',1)[-1] if sf.is_absolute() else sf);assert sf.exists(),('state file not found',fs['_file'],sf);return rd.load_state(sf,fs['_hash'])
    W0_32=rd.to_fp32(rt.base)
    if a.verify:
        rng=np.random.default_rng(seed);f=5;R_={};ok=True
        # collision read: C0 must reproduce the stored R8 read of e59_win8read.py at W0; CU / CE move the context place up
        sc={v:col_score(f,v,{'W0':W0_32}) for v in (('C0',) if a.vpath=='only' else ('C0','CU','CE'))};lg(f'verify: collision contexts of question {f} scored {time.monotonic()-t_all:.0f}s')
        if a.vpath:      # code-path check on the same device: the natural context with nothing hidden through the pair machinery must equal the R1 machinery (C0) for the gold and the 11 exposed wrong candidates of question f
            prf=[p for p in PAIRS if p[0]==f];N_=np.asarray(PairCtx(real,{'N':'none'},prf,clean=False).score(W0_32)['N']);c0=np.asarray(sc['C0'][0]['W0']);R_['same rows at other packing offsets (16-candidate layout vs pair layout), natural context: max abs']=float(max(np.abs(N_[:,0]-c0[0]).max(),np.abs(N_[:,1]-c0[1:NEXP]).max()));ok&=R_['same rows at other packing offsets (16-candidate layout vs pair layout), natural context: max abs']<a.tol_eq
            if a.vpath=='only':
                for k_,v in R_.items():lg(' ',k_,':',v)
                lg('C0 scores',c0.tolist());return
        if a.win8 and os.path.exists(a.win8) and a.vpath!='only':
            ref=np.asarray(json.load(open(a.win8))['W0']['R8'][f]);lg('  C0 scores',np.round(np.asarray(sc['C0'][0]['W0']),3).tolist());lg('  stored R8',np.round(ref,3).tolist());R_['C0 vs stored R8 of e59_win8read (W0, 16 candidates; max abs)']=float(np.abs(np.asarray(sc['C0'][0]['W0'])-ref).max())      # reported only: the stored R8 has no uniform visibility (rows at later packing offsets miss the start of chunk 120) and comes from the GPU
        for v in ('CU','CE'):
            s0=np.asarray(sc['C0'][0]['W0']);s1=np.asarray(sc[v][0]['W0']);j=sc[v][1];R_[f'{v}: mentions replaced / context place index / its score C0 -> {v} / gold score C0 -> {v}']=[sc[v][2],j,float(s0[j]),float(s1[j]),float(s0[0]),float(s1[0])];ok&=(sc[v][2]==len(cc))&((s1[j]-s0[j]>1.0) or v=='CE')&(s1[0]-s0[0]<-1.0)      # CE: the other fact's place is already in the context at C0, so only the fall of the original place is required
        # pair read: two pairs of question f; replacing the context tokens of f and of the partner changes nothing for that pair, replacing a third fact does
        prs=[p for p in PAIRS if p[0]==f][:2];V={'P2':'pair','P2b':'all'};A=PairCtx(real,V,prs).score(W0_32);g0=prs[0][2];third=[x for x in range(32) if x not in (f,prs[0][2],prs[1][2])][0]
        p1=real.copy();m1=(fid==f)|(fid==g0);p1[m1]=rng.choice(real,int(m1.sum()));B1=PairCtx(p1,V,prs).score(W0_32)
        p2=real.copy();m2=fid==third;p2[m2]=rng.choice(real,int(m2.sum()));B2=PairCtx(p2,V,prs).score(W0_32)
        d=lambda X,Y,v,r:float(np.abs(np.asarray(X[v])[r]-np.asarray(Y[v])[r]).max())
        R_['pair read: sentences of f and partner g replaced: P2 of the pair (f, g) (must be 0)']=d(A,B1,'P2',[0]);R_['... P2 of the other pair of f (g is visible there: must change)']=d(A,B1,'P2',[1]);R_['... P2b (must be 0)']=d(A,B1,'P2b',slice(None))
        R_['pair read: a third fact replaced: P2 (must change)']=d(A,B2,'P2',slice(None));R_['... P2b (must be 0)_']=d(A,B2,'P2b',slice(None))
        ok&=(R_['pair read: sentences of f and partner g replaced: P2 of the pair (f, g) (must be 0)']<=a.tol_same)&(R_['... P2b (must be 0)']<=a.tol_same)&(R_['... P2b (must be 0)_']<=a.tol_same)&(R_['... P2 of the other pair of f (g is visible there: must change)']>a.tol_diff)&(R_['pair read: a third fact replaced: P2 (must change)']>a.tol_diff)
        for k_,v in R_.items():lg(' ',k_,':',v)
        if a.out:json.dump(dict(seed=seed,k=k,question=f,results=R_,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'nametest_verify_s{seed}.json','w'),default=float)
        lg('NAMETEST VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    out=pathlib.Path(a.out);fn=out/f'nametest_s{seed}.json';parse=lambda s:{x.split('=')[0]:x.split('=')[1] for x in s.split(',') if x};PSRC=parse(a.pair_srcs);CSRC=parse(a.col_srcs)
    RES=dict(seed=seed,k=k,ctx_chunks=cc,pairs=PAIRS,cand_fact=[items[f]['cand_fact'] for f in range(NREAD)],pair={'W0':{},'arms':{}},col={'variants':['C0','CU','CE'],'ctx_index':{'C0':0,'CU':NEXP,'CE':1},'W0':{},'arms':{}},args=vars(a))
    if PSRC:
        kinds=sorted({arm[:2] for arm in PSRC if arm[:2] in ('X2','X3','X4','X5','XL')});t0=time.monotonic();CX={'real':PairCtx(real,{'P2':'pair','P2b':'all'},PAIRS)}
        for kd in kinds:alt,_=FI.build(w,ids0,tkz,kd,enc);CX[kd]=PairCtx(alt[cc[0]*CH:(cc[-1]+1)*CH],{'P2x':'pair'},PAIRS)
        lg(f'seed {seed}: pair contexts {list(CX)} built {time.monotonic()-t0:.0f}s ({len(PAIRS)} pairs)')
        def pair_all(m32,arm):
            r=CX['real'].score(m32)
            for kd in kinds:
                if arm is None or arm[:2]==kd:r['P2x' if arm is not None else 'P2x_'+kd]=CX[kd].score(m32)['P2x']
            return r
        RES['pair']['W0']=pair_all(W0_32,None)
        for arm,pat in PSRC.items():
            m=load(pat,arm)
            if m is None:continue
            t0=time.monotonic();m32=rd.to_fp32(m);RES['pair']['arms'][arm]=pair_all(m32,arm);del m,m32;lg(f'seed {seed} pair {arm}: scored {time.monotonic()-t0:.0f}s');json.dump(RES,open(fn,'w'))
        del CX
    if CSRC:
        models={'W0':W0_32}
        for arm,pat in CSRC.items():
            m=load(pat,arm)
            if m is not None:models[arm]=rd.to_fp32(m);del m
        t0=time.monotonic();acc={nm:{v:[] for v in ('C0','CU','CE')} for nm in models};nrep={}
        for v in ('C0','CU','CE'):
            for f in range(NREAD):
                sc,j,n=col_score(f,v,models);nrep.setdefault(v,[]).append(n)
                for nm in models:acc[nm][v].append(sc[nm])
            lg(f'seed {seed} collision {v}: 16 questions x {list(models)} scored {time.monotonic()-t0:.0f}s')
        RES['col']['W0']=acc['W0'];RES['col']['arms']={nm:acc[nm] for nm in models if nm!='W0'};RES['col']['mentions_replaced']=nrep
    json.dump(RES,open(fn,'w'));lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--pair-srcs',default='');ap_.add_argument('--col-srcs',default='');ap_.add_argument('--k',type=int,default=127);ap_.add_argument('--final-e',type=int,default=128);ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--verify',action='store_true');ap_.add_argument('--win8',default='');ap_.add_argument('--vpath',default='');ap_.add_argument('--tol-same',type=float,default=1e-4);ap_.add_argument('--tol-diff',type=float,default=1e-2);ap_.add_argument('--tol-eq',type=float,default=0.05);a=ap_.parse_args()
    selftest() if a.selftest else run(a)
