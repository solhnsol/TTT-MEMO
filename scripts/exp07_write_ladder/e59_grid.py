"""Two-axis hiding grid on the U12 world (job 1373 'grid' = E59 [S0212-GRID] + R1..R3; GPU; NEW file, no existing file is changed; implementation thread 12/02; Hans 12/02 KST; EXPLORATORY: seeds and the main metric are fixed before the results, every run is reported).
World / stream / write rule / reads are those of NAT (job 1371) and the ladder (1366): U12 (32 facts = 16 read + 16 extra, every fact exactly once per chunk), TTT-E2E 3B, 128 chunks, one clipped SGD step per chunk (natural clip, same lr), R1 = neutral 8192-token tail + question, 16 x 16 candidate scores (12 exposed + 4 never exposed) stored per read, final weights saved (8-chunk window reads and the generation eval run on them with e59_win8read.py / e59_geneval.py).

VISIBILITY axis = what the rows of a fact sentence see at the moment of the write. The rows of a sentence [a, b) are a0 = a-1 (the '\\n\\n' before it, which predicts its first token) .. b-1. One rule for all 32 facts and for everything exposed BEFORE the sentence (earlier chunks of the 8192-token window and the current chunk alike):
  V0  nothing hidden (NAT).
  V1  the earlier mentions of the SAME fact are hidden from the fact rows. Everything else is seen in its natural state.
  V2  V1 + no indirect path: everything else is seen in its CLEAN state (the state a position has when no row has ever seen a fact sentence other than the sentence it belongs to). Other facts' sentences stay visible (their clean states carry nothing of this fact).
  V3  V2 + all other fact sentences that came before are hidden (the background, in its clean state, stays visible).
  V4  V3 + the background that came before is hidden: the fact rows see their own sentence (with the '\\n\\n' before it) only.
LOSS axis: F = all tokens of the chunk (token mean, the TTT rule), S = the tokens of the 32 fact sentences only (token mean over them).
In column F the loss of the non-fact tokens always comes from the NATURAL forward (nothing hidden, natural carried window), whatever the V level; so within a column the V levels differ only in what the fact rows see, and at one V level F - S is the background-token loss only.

HOW (two streams in one forward). The chunk is processed as two stacked copies of its 1024 positions: a BASE stream (N = natural, or C = clean) and a WRITE stream W. Keys = [carried 8192-token window of the base stream | base copy of the chunk | W copy of the chunk]. Base rows see only the window and the base copy (N: everything; C: no fact-sentence key except a sentence's own rows on their own sentence = the D rule of P1d, here also inside the current chunk). The W rows of a fact sentence see base keys before a0 (filtered by the V level) and the W copy of their own block [a0, row]. Positions (RoPE) of the two copies are identical. Prefix layers (24, frozen): precomputed once per seed, chunk by chunk, with a rolling window of the base K,V. Suffix layers (8, written): the same stacked forward inside the differentiated loss, so the gradient flows through the current-chunk keys of the base stream as in the natural write; the carried suffix state is the base stream's (advanced with the weights at the start of the chunk, engine rule) and is a constant.
  V1 = [N | W], V2 = [C | W]; V3 = the fact rows of the clean stream C itself (single forward); V4 = single forward with the self-only keep; V0 = N.
Cells (arm names): V0F (= NAT, only for the check against 1371) V1F V2F V3F V4F V0S V1S V2S V3S V4S. Requested first: V1F,V2F,V3F,V4F,V0S,V2S,V4S.
Per chunk: gradient norms (total, natural-loss part, fact-row part), clip coefficient, CE of the natural stream, CE of the fact rows in the write stream, update norm.
Output: grid_s<seed>.json in the e59_kvmulti format (arms -> steps / reads{e: dS1, final_state} / diverged; W0_R1; cand_exposed), one arm per cell; cells already present are skipped (resume).
  python3 e59_grid.py --seed 231 --out O [--cells V1F,V2F,V3F,V4F,V0S,V2S,V4S] [--nch 128] [--expo 8,16,32,64,96,128] [--save-final] [--check NAT_DIR]
  python3 e59_grid.py --seed 231 --verify [--vk 2]      forward-only checks at W0 (stream equivalences and information-flow tests by perturbing the stream)
  python3 e59_grid.py --selftest                        numpy checks of the masks (no jax)
CPU: CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_FLAGS=--xla_gpu_deterministic_ops=true"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8;WIN=NW*CH;NREAD=16
LEVELS=('V0','V1','V2','V3','V4')
XKINDS=('X1','X2','X3','X4','X5','XL')      # job 1374 (E59 [S0303-FORMINFO-R1]): V2 with the clean base stream computed on an ALTERED token stream (e59_forminfo.py); X1 = the real stream = V2
CELLS=tuple(v+l for l in 'FS' for v in LEVELS+XKINDS)
DEFAULT_CELLS='V1F,V2F,V3F,V4F,V0S,V2S,V4S'
BASE_OF={'V0':'N','V1':'N','V2':'C','V3':'C','V4':'N','X1':'C','X2':'C','X3':'C','X4':'C','X5':'C','XL':'C'}      # XL (job 1387): the X2 nouns in the fixed ledger frames of e59_forminfo

# ---------------------------------------------------------------- masks (numpy only)
def blocks(chunk):
    """sorted (fact, a0, a, b) of the chunk's fact sentences; a0 = the row before the sentence"""
    out=sorted((int(x['start']),int(x['end']),int(x['fact'])) for x in chunk['sents'])
    return [(f,max(a-1,0),a,b) for a,b,f in out]
def fact_rows(chunk):
    """bool [CH]: row i predicts a token of a fact sentence (i in [a0, b-1))"""
    m=np.zeros(CH,bool)
    for f,a0,a,b in blocks(chunk):m[a0:b-1]=True
    return m
def nat_mask(k):
    """bool [CH, WIN+CH]: the natural sliding-window causal mask of chunk k (key column j <-> absolute position k*CH-WIN+j)"""
    qi=(k*CH+np.arange(CH))[:,None];kj=(k*CH-WIN+np.arange(WIN+CH))[None,:]
    return (qi>=kj)&(qi-kj<WIN)&(kj>=0)
def col_fact(chunks,k):
    """int [WIN+CH]: fact id of the key column (-1 background, -2 chunk absent) for the window + current chunk of chunk k"""
    fid=np.full(WIN+CH,-2,np.int64)
    for c in range(max(0,k-NW),k+1):
        off=(c-k+NW)*CH;fid[off:off+CH]=-1
        for x in chunks[c]['sents']:fid[off+int(x['start']):off+int(x['end'])]=int(x['fact'])
    return fid
def keep_clean(chunks,k):
    """bool [CH, WIN+CH] (to be AND-ed with the natural mask): the CLEAN rule = no row sees a fact-sentence key (window or current chunk), except the rows of a sentence on their own sentence"""
    fid=col_fact(chunks,k);kp=np.broadcast_to(fid<0,(CH,WIN+CH)).copy()
    for f,a0,a,b in blocks(chunks[k]):kp[a:b,WIN+a:WIN+b]=True
    return kp
def keep_self(chunks,k):
    """bool [CH, WIN+CH]: V4 = the rows of a block [a0, b) see only their own block; every other row sees only itself; no window"""
    kp=np.zeros((CH,WIN+CH),bool);kp[np.arange(CH),WIN+np.arange(CH)]=True
    for f,a0,a,b in blocks(chunks[k]):kp[a0:b,WIN+a0:WIN+b]=True
    return kp
def mask_dual(chunks,k,level,base=None):
    """bool [2CH, WIN+2CH], the complete attention mask of the stacked forward (rows: base copy, W copy; columns: window, base copy, W copy)"""
    base=base or BASE_OF[level];nm=nat_mask(k);fid=col_fact(chunks,k);M=np.zeros((2*CH,WIN+2*CH),bool)
    M[:CH,:WIN+CH]=nm&keep_clean(chunks,k) if base=='C' else nm
    M[CH+np.arange(CH),WIN+CH+np.arange(CH)]=True                      # W rows outside the blocks are unused: they see only themselves
    col=np.arange(WIN+CH)
    for f,a0,a,b in blocks(chunks[k]):
        if level=='V0':ok=np.ones(WIN+CH,bool)
        elif level in ('V1','V2'):ok=fid!=f
        elif level=='V3':ok=fid==-1
        elif level=='V4':ok=np.zeros(WIN+CH,bool)
        else:raise KeyError(level)
        ok=ok&(col<WIN+a0)
        M[CH+a0:CH+b,:WIN+CH]=nm[a0:b]&ok[None,:]
        M[CH+a0:CH+b,WIN+CH+a0:WIN+CH+b]=np.tril(np.ones((b-a0,b-a0),bool))
    return M
def loss_weights(chunk,valid,loss):
    """-> (weights of the natural-stream rows, weights of the fact rows of the write stream), float32 [CH] each. F: token mean over all valid rows (fact rows from the write stream, the others from the natural stream); S: token mean over the fact rows"""
    valid=np.asarray(valid,bool);fr=fact_rows(chunk)&valid;bg=valid&~fr
    if loss=='F':n=valid.sum();return (bg/n).astype(np.float32),(fr/n).astype(np.float32)
    if loss=='S':return np.zeros(CH,np.float32),(fr/fr.sum()).astype(np.float32)
    raise KeyError(loss)
def selftest():
    rng=np.random.default_rng(0)
    def chunk():
        s=[];p=5
        for f in rng.permutation(6):
            n=int(rng.integers(6,12));s.append(dict(fact=int(f),start=p,end=p+n));p+=n+int(rng.integers(1,30))
        return {'sents':s}
    chunks=[chunk() for _ in range(12)]
    for k in (0,1,3,9,11):
        nm=nat_mask(k);fid=col_fact(chunks,k);bl=blocks(chunks[k]);fr=fact_rows(chunks[k])
        assert nm[:,WIN:].sum()==CH*(CH+1)//2 and nm[:,:WIN].any()==(k>0) and (fid==-2).sum()==max(0,NW-k)*CH
        assert fr.sum()==sum(b-1-a0 for f,a0,a,b in bl) and all(b0<=a1 for (_,_,_,b0),(_,a1,_,_) in zip(bl,bl[1:])),'blocks must not overlap'
        import e59_relay as RL
        base=(k*CH-WIN+np.arange(WIN+CH))>=0;assert np.array_equal(keep_clean(chunks,k)&nm,RL.keep_Drec(chunks,k,base)&nm),'clean rule != keep_Drec of e59_relay (P1d)'
        prev={}
        for lv in LEVELS:
            M=mask_dual(chunks,k,lv);top=M[:CH];bot=M[CH:]
            assert not top[:,WIN+CH:].any() and np.array_equal(top[:,:WIN+CH],nm&keep_clean(chunks,k) if BASE_OF[lv]=='C' else nm)
            for f,a0,a,b in bl:
                r=bot[a0:b];base_part=r[:,:WIN+CH];own=r[:,WIN+CH:]
                assert not base_part[:,WIN+a0:].any(),'a fact row sees a base key at or after its own block'
                assert np.array_equal(own[:,a0:b],np.tril(np.ones((b-a0,b-a0),bool))) and own.sum()==(b-a0)*(b-a0+1)//2
                seen=base_part.any(0)
                if lv!='V0':assert not seen[fid==f].any(),'own earlier mention visible'
                if lv in ('V3','V4'):assert not seen[fid>=0].any()
                if lv=='V4':assert not seen.any()
                if lv=='V0':assert np.array_equal(base_part,nm[a0:b]&(np.arange(WIN+CH)<WIN+a0)[None,:])
                inw=(np.arange(WIN+CH)<WIN)&(np.arange(WIN+CH)>b)      # window columns inside the 8192-token distance of every row of the block
                if lv in ('V1','V2') and k>0:assert seen[(fid>=0)&(fid!=f)&inw].all() and seen[(fid==-1)&inw].all()
                if lv in prev:assert not (base_part&~prev[lv][(f,a0)]).any(),'visibility must shrink from one level to the next'
            inb=np.zeros(CH,bool)
            for f,a0,a,b in bl:inb[a0:b]=True
            assert np.array_equal(bot[~inb].sum(1),np.ones((~inb).sum(),int)) and bot[~inb][:,WIN+CH:].sum()==(~inb).sum()
            nxt={'V0':'V1','V1':'V2','V2':'V3','V3':'V4'}.get(lv)
            if nxt:prev[nxt]={(f,a0):bot[a0:b,:WIN+CH] for f,a0,a,b in bl}
        ks=keep_self(chunks,k);assert not ks[:,:WIN].any() and ks[:,WIN:].diagonal().all()
        for f,a0,a,b in bl:assert ks[a0:b,WIN+a0:WIN+b].all() and ks[a0:b].sum()==(b-a0)**2
        valid=np.ones(CH,bool);valid[-1]=False
        wn,ww=loss_weights(chunks[k],valid,'F');assert abs(wn.sum()+ww.sum()-1)<1e-5 and not ((wn>0)&(ww>0)).any() and ((ww>0)==(fr&valid)).all()
        wn,ww=loss_weights(chunks[k],valid,'S');assert wn.sum()==0 and abs(ww.sum()-1)<1e-5
    print('e59_grid selftest ok: natural mask, clean rule (= keep_Drec), self-only keep, stacked masks V0..V4 (nesting, own block, no later base key), loss weights F / S')

# ---------------------------------------------------------------- engine
GD={}
def install():
    """patch SWA once: (1) prefix layers: stacked two-stream attention over [window | base copy | W copy] with the mask GD['pmask'] (records the base copy's K,V of the layer); (2) suffix layers: the same with GD['smask'], the carried state being the base stream's"""
    import jax,jax.numpy as jnp
    from ttt.model import attention as A
    SWA=A.SWA
    if getattr(SWA,'_grid_patched',False):return
    prev_full=SWA.full_sw_attention;prev_call=SWA.__call__
    def full_dual(self,hidden_states,seq,state):
        if 'pmask' not in GD:return prev_full(self,hidden_states,seq,state)
        Kc,Vc=state;q0=GD['q0'];n=hidden_states.shape[0]//2
        pos=q0+jnp.concatenate([jnp.arange(n,dtype=jnp.int32),jnp.arange(n,dtype=jnp.int32)])
        xq,xk,xv=self.get_attention_input(hidden_states,position_ids=pos)
        GD['rec']=(xk[:n],xv[:n])
        K=jnp.concatenate([Kc.astype(xk.dtype),xk],axis=0);V=jnp.concatenate([Vc.astype(xv.dtype),xv],axis=0)
        o=jax.nn.dot_product_attention(xq,K,V,mask=GD['pmask'],implementation='xla');o=self._merge_heads(o)
        return (self.get_attention_output(o),state)
    def call_dual(self,hidden_states,seq,state,is_prefix=False):
        if is_prefix or 'smask' not in GD:return prev_call(self,hidden_states,seq,state,is_prefix=is_prefix)
        n=self.mini_batch_size;W=self.window_size;assert hidden_states.shape[0]==2*n
        xq,xk,xv=self.project_qkv(hidden_states);xq,xk,xv=self._split_heads((xq,xk,xv))
        if self.config.qk_norm:
            rms=A.maybe_double_remat(A.nn.RMSNorm.__call__,prevent_cse=True,policy_remat=self.config.remat_rms,policy_remat_bwd=self.config.remat_rms_bwd)
            xq=jax.vmap(jax.vmap(lambda x:rms(self.q_norm,x)))(xq);xk=jax.vmap(jax.vmap(lambda x:rms(self.k_norm,x)))(xk)
        prev_k,prev_v=state.get(self.kv_cache_index);prev_k,prev_v=self._split_heads((prev_k,prev_v))
        kb=jnp.concatenate([prev_k,xk[:n]],axis=0);vb=jnp.concatenate([prev_v,xv[:n]],axis=0)
        new_kv=self._merge_heads((kb[-W:],vb[-W:]))                    # the carried state is the base stream's
        pw=jnp.arange(W+n,dtype=jnp.int32);pc=pw[-n:]
        xq=self.apply_rope(xq,position_ids=jnp.concatenate([pc,pc]))
        K=self.apply_rope(jnp.concatenate([kb,xk[n:]],axis=0),position_ids=jnp.concatenate([pw,pc]))
        V=jnp.concatenate([vb,xv[n:]],axis=0)
        o=self.core_attention_op(xq,K,V,GD['smask']);o=self.get_attention_output(o)
        cid=state.get(self.chunk_index);state=state.set(self.kv_cache_index,new_kv);state=state.set(self.chunk_index,cid+1)
        return (o,state)
    SWA.full_sw_attention=full_dual;SWA.__call__=call_dual;SWA._grid_patched=True
class Engine:
    """lab runtime + the jitted single / stacked forwards. One instance per process."""
    def __init__(self,seed,lg):
        import jax,jax.numpy as jnp,equinox as eqx
        if jax.default_backend()=='cpu':
            _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU checks only (no cudnn); the GPU job keeps the engine kernels
        import e55_run as R55,e55_iso as ISO,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U
        NM.register_engine();QR.K0=0;NM.K0=0
        U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3,C=R55.lab();install()
        from ttt.model.data import Batch
        self.jax,self.jnp,self.eqx,self.LD,self.s3,self.R55,self.G,self.ISO,self.Batch=jax,jnp,eqx,LD,s3,R55,G,ISO,Batch
        self.seed=seed;self.lg=lg;rt=self.rt=LD.Runtime()
        enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);S=R55.streams(w,enc);ids0,sha=S['A'];assert sha==G.stream_sha(G.realize(w))
        self.enc,self.w,self.ids0,self.chunks=enc,w,np.asarray(ids0),w['chunks'];self.nch=w['n_chunks']
        for c in self.chunks:assert sorted(int(x['fact']) for x in c['sents'])==list(range(32)),'every fact exactly once per chunk'
        self.L=ISO.Iso55(rt,save_dir=None,canary=None)
        cfg=rt.cfg.model;blocks_=rt.base.language_model.model.h.prefix_blocks;self.nl=int(jax.tree_util.tree_leaves(blocks_)[0].shape[0]);self.nh=int(cfg.num_attention_heads);self.hd=int(cfg.hidden_size)//self.nh
        S3SUF=s3.S3SUF
        @eqx.filter_jit
        def prefix_dual(m,ids2,Kst,Vst,q0,mask):
            h=m.language_model.wte_call(ids2);bl=m.language_model.model.h.prefix_blocks
            GD['pmask']=mask;GD['q0']=q0
            try:
                seq_=Batch(input_ids=ids2,target_tokens=ids2,loss_masks=jnp.ones_like(ids2,dtype=bool))
                def body(x,xs):
                    blk,Kc,Vc=xs;y,_=blk(x,(Kc,Vc),seq_,is_prefix=True);K,V=GD['rec'];return y,(K,V)
                h,(Ks,Vs)=jax.lax.scan(body,h,(bl,Kst,Vst))
            finally:GD.clear()
            return h,Ks,Vs
        def nll_of(o,c):
            lgt=o.logits.astype(jnp.float32);return jax.scipy.special.logsumexp(lgt,axis=-1)-jnp.take_along_axis(lgt,c.target_tokens[:,None],axis=-1)[:,0]
        def loss_single(mm,st,c,pref,kmask,wt):
            S3SUF['kmask']=kmask
            try:o=mm.language_model.suffix_call(prefix_outputs=pref,state=st,seq=c)
            finally:S3SUF.clear()
            nll=nll_of(o,c);return jnp.sum(wt*nll),(nll,o.new_state)
        def loss_dual(mm,st,c2,pref2,mask2,wt2):
            GD['smask']=mask2
            try:o=mm.language_model.suffix_call(prefix_outputs=pref2,state=st,seq=c2)
            finally:GD.clear()
            nll=nll_of(o,c2);return jnp.sum(wt2*nll),(nll,o.new_state)
        @eqx.filter_jit
        def grad_single(m,st,c,pref,kmask,wt):
            (_l,(nll,ns)),g=eqx.filter_value_and_grad(loss_single,has_aux=True)(m,st,c,pref,kmask,wt);return g.inner_parameters(),nll,ns
        @eqx.filter_jit
        def grad_dual(m,st,c2,pref2,mask2,wt2):
            (_l,(nll,ns)),g=eqx.filter_value_and_grad(loss_dual,has_aux=True)(m,st,c2,pref2,mask2,wt2);return g.inner_parameters(),nll,ns
        @eqx.filter_jit
        def fwd_single(m,st,c,pref,kmask):
            _l,(nll,ns)=loss_single(m,st,c,pref,kmask,jnp.zeros(c.target_tokens.shape,jnp.float32));return nll,ns
        @eqx.filter_jit
        def fwd_dual(m,st,c2,pref2,mask2):
            _l,(nll,ns)=loss_dual(m,st,c2,pref2,mask2,jnp.zeros(c2.target_tokens.shape,jnp.float32));return nll,ns
        @eqx.filter_jit
        def gadd(a,b):return jax.tree.map(lambda x,y:x+y,a,b)
        @eqx.filter_jit
        def gnorm(g):return LD.optax.global_norm(g)
        self.prefix_dual,self.grad_single,self.grad_dual,self.fwd_single,self.fwd_dual,self.gadd,self.gnorm=prefix_dual,grad_single,grad_dual,fwd_single,fwd_dual,gadd,gnorm
    def seq_of(self,ids,nch):
        ids=np.asarray(ids)[:nch*CH];mask=np.zeros(nch*CH,bool);mask[:len(ids)-1]=True;return self.rt.seq(ids,mask=mask)
    def chunk2(self,c):
        jnp=self.jnp;return self.Batch(input_ids=jnp.concatenate([c.input_ids,c.input_ids]),target_tokens=jnp.concatenate([c.target_tokens,c.target_tokens]),loss_masks=jnp.concatenate([c.loss_masks,c.loss_masks]))
    def prefixes(self,ids,nch,need,log_every=16,alt=None):
        """weight-independent part, chunk by chunk with rolling base windows -> dict name -> list over chunks of host arrays [CH, hidden]: 'N' natural, 'W1' (V1 fact rows over N), 'C' clean, 'W2' (V2 fact rows over C), 'W4' (self only), and for the checks 'W0' (V0 over N), 'W3' (V3 over C), 'W4d' (V4 as a stacked forward)"""
        jax,jnp=self.jax,self.jnp;rt=self.rt;m=rt.base;dt=m.language_model.wte_call(jnp.zeros(2,jnp.int32)).dtype;z=lambda:jnp.zeros((self.nl,WIN,self.nh,self.hd),dt)
        out={n:[] for n in need};t0=time.monotonic();host=lambda x:np.asarray(jax.device_get(x))
        streams={'N':[n for n in ('W1','W0','W4d') if n in need],'C':[n for n in ('W2','W3') if n in need]};lv={'W1':'V1','W0':'V0','W4d':'V4','W2':'V2','W3':'V3'}
        top={}                                       # token ids of the base copy when they differ from the real chunk (altered streams of the X cells: names 'C<kind>' base, 'W<kind>' fact rows)
        for kind in (alt or {}):
            if 'W'+kind in need or 'C'+kind in need:streams['C'+kind]=['W'+kind] if 'W'+kind in need else [];lv['W'+kind]='V2';top['C'+kind]=np.asarray(alt[kind]);assert len(top['C'+kind])>=nch*CH
        win={b:(z(),z()) for b in streams if streams[b] or b in need or (b=='N' and 'W4' in need)}
        with rt.mesh:
            for k in range(nch):
                ids_k=jnp.asarray(ids[k*CH:(k+1)*CH],dtype=jnp.int32);q0=jnp.int32(k*CH)
                for b in win:
                    Kw,Vw=win[b];names=streams[b] or [None];rec=None;rule='N' if b=='N' else 'C'
                    ids2=jnp.concatenate([jnp.asarray(top[b][k*CH:(k+1)*CH],dtype=jnp.int32),ids_k]) if b in top else jnp.concatenate([ids_k,ids_k])
                    for nm in names:
                        level=lv.get(nm,'V4');h,Ks,Vs=self.prefix_dual(m,ids2,Kw,Vw,q0,jnp.asarray(mask_dual(self.chunks,k,level,base=rule)))
                        if nm:out[nm].append(host(h[CH:]))
                        if rec is None:
                            rec=(Ks,Vs)
                            if b in need:out[b].append(host(h[:CH]))
                    if b=='N' and 'W4' in need:out['W4'].append(host(self.L.prefix_masked(m,ids_k,Kw,Vw,q0,jnp.asarray(keep_self(self.chunks,k)))))
                    win[b]=(jnp.concatenate([Kw[:,CH:],rec[0].astype(dt)],axis=1),jnp.concatenate([Vw[:,CH:],rec[1].astype(dt)],axis=1))
                if (k+1)%log_every==0 or k==nch-1:self.lg(f'  prefix streams {sorted(need)}: chunk {k+1}/{nch} {time.monotonic()-t0:.0f}s')
        return out
NEED={'V0':('N',),'V1':('N','W1'),'V2':('C','W2'),'V3':('C',),'V4':('W4',),**{x:('C'+x,'W'+x) for x in XKINDS}}
def needs(cells):
    s=set()
    for c in cells:
        s|=set(NEED[c[:2]])
        if c[2]=='F':s.add('N')
    return s
def run(a):
    lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);t_all=time.monotonic()
    cells=[c for c in a.cells.split(',') if c];assert all(c in CELLS for c in cells),cells
    fn=out/f'grid_s{seed}.json';RES=json.load(open(fn)) if fn.exists() else None
    E=Engine(seed,lg);jax,jnp,eqx,LD,rt,L,G,R55=E.jax,E.jnp,E.eqx,E.LD,E.rt,E.L,E.G,E.R55
    import e55_read as R,e55_gpu as RG
    from e59_kvpos2 import items2,NEXP
    EXPO=[int(x) for x in a.expo.split(',')];NCH=a.nch;LASTE=max(EXPO);assert LASTE<=NCH<=E.nch
    w,enc,ids0,chunks=E.w,E.enc,E.ids0,E.chunks
    # reads: exactly the R1 of e59_kvmulti.run (neutral 8192-token tail, 16 x 16 candidates: 12 exposed + 4 never exposed, fp32, highest matmul precision)
    rt32=LD.runtime_fp32();rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX);P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);out_tail=R55.out_tail_8192(LD,rt.tok,rt.bos,R55.forbid_list(w))
    with rt32.mesh,jax.default_matmul_precision('highest'):Pout=LD.packing.Packed(LD._TailCtx(rt32,list(out_tail)),raw,GP=2)
    def read_S(m):
        with jax.default_matmul_precision('highest'):return np.asarray(Pout.r1(rd.to_fp32(m))).reshape(len(items),G.NCAND)[:NREAD].copy()
    def margin(S_):
        g=np.asarray([items[i]['gold_idx'] for i in range(NREAD)]);i=np.arange(NREAD);S_=S_[:,:NEXP];gold=S_[i,g];w_=S_.copy();w_[i,g]=-np.inf;return gold-w_.max(1)
    W0S=read_S(rt.base);lg(f'seed {seed}: W0 margin of the 16 read facts mean {margin(W0S).mean():.3f}')
    if RES is None:RES=dict(seed=seed,expo=EXPO,nch=NCH,W0_R1=W0S.tolist(),cand_exposed=[True]*NEXP+[False]*(G.NCAND-NEXP),arms={},args=vars(a),fact_rows_per_chunk=[int(fact_rows(chunks[k]).sum()) for k in range(NCH)])
    else:assert RES['nch']==NCH and RES['expo']==EXPO and np.allclose(RES['W0_R1'],W0S,atol=1e-3),'the existing grid file was written with other settings'
    todo=[c for c in cells if not (c in RES['arms'] and not a.redo)]
    if not todo:lg(f'seed {seed}: all cells present in {fn}');return
    import e59_leak_probe as LP
    tkz=LP.tk_load();ap,miss,tot=LP.answer_positions(w,tkz,NCH);assert miss==0
    def ans_rows(k):
        """rows (NLL index = token position - 1) predicting the first / second place token of every fact of chunk k, and the same restricted to sentences where the place comes AFTER the name (the answer in the binding sense)"""
        r={n:[] for n in ('p1','p2','p1_after','p2_after','p1_read','p2_read')}
        for d in ap[k]:
            if len(d['place'])!=2 or d['place'][0]<1:continue
            a1,a2=d['place'][0]-1,d['place'][1]-1;r['p1'].append(a1);r['p2'].append(a2)
            if d['order']=='name_first':r['p1_after'].append(a1);r['p2_after'].append(a2)
            if d['fact']<NREAD:r['p1_read'].append(a1);r['p2_read'].append(a2)
        return r
    ALT={}
    if any(c[:2] in XKINDS for c in todo):
        import e59_forminfo as FI
        for kind in sorted({c[:2] for c in todo if c[:2] in XKINDS}):
            ALT[kind],inf=FI.build(w,ids0[:NCH*CH],tkz,kind,enc);RES.setdefault('alt_info',{})[kind]={k_:v for k_,v in inf.items() if k_!='tables'};RES.setdefault('alt_tables',{})[kind]=inf.get('tables');lg(f'  altered stream {kind}: {inf["changed_tokens"]} tokens changed in {inf["sentences"]} sentences')
    PF=E.prefixes(ids0,NCH,needs(todo),alt=ALT);seq=E.seq_of(ids0,NCH);ones=jnp.ones(WIN+CH,bool);st_all=LD.clone_state(rt.state_all);dev=jnp.asarray
    for cell in todo:
        level,loss=cell[:2],cell[2];m=rt.base;stN=LD.clone_state(rt.state_suffix);stC=LD.clone_state(rt.state_suffix);st0=LD.clone_state(rt.state_suffix);rec=dict(level=level,loss=loss,steps=[],reads={});t0=time.monotonic();L.save_dir=out/'states'/f's{seed}_{cell}'
        with rt.mesh:
            for k in range(NCH):
                tk=time.monotonic();c=rt.chunk(seq,k);valid=np.asarray(c.loss_masks,bool);wn,ww=loss_weights(chunks[k],valid,loss);fr=ww>0;gN=gW=None;nllN=nllW=None;z=np.zeros(CH,np.float32)
                if level=='V1' and loss=='F':            # one stacked forward carries both losses
                    g,nll2,stN=E.grad_dual(m,stN,E.chunk2(c),dev(np.concatenate([PF['N'][k],PF['W1'][k]])),dev(mask_dual(chunks,k,'V1')),dev(np.concatenate([wn,ww])));nll2=np.asarray(nll2,np.float32);nllN,nllW=nll2[:CH],nll2[CH:]
                else:
                    if wn.any() or level=='V0':
                        gN,nllN,stN=E.grad_single(m,stN,c,dev(PF['N'][k]),ones,dev(wn+ww if level=='V0' else wn));nllN=np.asarray(nllN,np.float32)
                        if level=='V0':nllW=nllN
                    if level=='V1':g_,nll2,stN=E.grad_dual(m,stN,E.chunk2(c),dev(np.concatenate([PF['N'][k],PF['W1'][k]])),dev(mask_dual(chunks,k,'V1')),dev(np.concatenate([z,ww])));gW=g_;nllW=np.asarray(nll2,np.float32)[CH:]
                    elif level=='V2':gW,nll2,stC=E.grad_dual(m,stC,E.chunk2(c),dev(np.concatenate([PF['C'][k],PF['W2'][k]])),dev(mask_dual(chunks,k,'V2')),dev(np.concatenate([z,ww])));nllW=np.asarray(nll2,np.float32)[CH:]
                    elif level in XKINDS:gW,nll2,stC=E.grad_dual(m,stC,E.chunk2(c),dev(np.concatenate([PF['C'+level][k],PF['W'+level][k]])),dev(mask_dual(chunks,k,'V2')),dev(np.concatenate([z,ww])));nllW=np.asarray(nll2,np.float32)[CH:]
                    elif level=='V3':gW,nllW,stC=E.grad_single(m,stC,c,dev(PF['C'][k]),dev(keep_clean(chunks,k)),dev(ww));nllW=np.asarray(nllW,np.float32)
                    elif level=='V4':gW,nllW,_=E.grad_single(m,st0,c,dev(PF['W4'][k]),dev(keep_self(chunks,k)),dev(ww));nllW=np.asarray(nllW,np.float32)
                    g=gN if gW is None else (gW if gN is None else E.gadd(gN,gW))
                ent=dict(k=k)
                if gN is not None and gW is not None:ent['gnorm_nat_part']=float(E.gnorm(gN));ent['gnorm_fact_part']=float(E.gnorm(gW))
                newp,gn,coef=L.sgd_apply(m,st_all,g);un=L.norm_between(newp,m);m=L.set_inner(m,newp);del g,gN,gW,newp
                ent.update(gnorm=float(gn),coef=float(coef),update_norm=un,ce=(float(nllN[valid].mean()) if nllN is not None else None),ce_fact=float(nllW[fr].mean()),ce_fact_nat=(float(nllN[fr].mean()) if nllN is not None else None),sec=time.monotonic()-tk)
                AR=ans_rows(k)
                for n_,rows_ in AR.items():
                    if rows_:
                        ent['ce_'+n_]=float(nllW[rows_].mean())
                        if nllN is not None:ent['ce_'+n_+'_nat']=float(nllN[rows_].mean())
                rec['steps'].append(ent)
                if k%8==0:lg(f'  {cell} chunk {k+1}/{NCH} {ent["sec"]:.1f}s |g| {ent["gnorm"]:.3f} coef {ent["coef"]:.3f} ce_fact {ent["ce_fact"]:.3f}'+(f' ce {ent["ce"]:.3f}' if ent['ce'] is not None else ''))
                e=k+1
                if e in EXPO:
                    d=dict(dS1=(read_S(m)-W0S).tolist())
                    if e==LASTE and a.save_final:d['final_state']=L.save_state(m,name=f'final_{cell}_s{seed}.npz')
                    rec['reads'][str(e)]=d
        st=rec['steps'];rec['sec']=time.monotonic()-t0;rec['diverged']=bool((not all(np.isfinite([x['gnorm'] for x in st]))) or np.mean([x['ce_fact'] for x in st[-8:]])>8.0 or (st[-1]['ce'] is not None and np.mean([x['ce'] for x in st[-8:]])>4.0))
        RES['arms'][cell]=rec;json.dump(RES,open(fn,'w'),default=float)
        lg(f'seed {seed} {cell}: {NCH} chunks in {rec["sec"]:.0f}s, mean |g| {np.mean([x["gnorm"] for x in st]):.3f}, mean coef {np.mean([x["coef"] for x in st]):.3f}, last-8 fact CE {np.mean([x["ce_fact"] for x in st[-8:]]):.3f}, diverged {rec["diverged"]}, R1 margin at {LASTE}: {margin(W0S+np.asarray(rec["reads"][str(LASTE)]["dS1"])).mean():.3f}')
        del m
    lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
    if a.check:
        b=json.load(open(pathlib.Path(a.check)/f'kvmulti_s{seed}.json'))['arms']['NAT']['steps'];A=RES['arms'];CHK={}
        rel=lambda x,y:abs(x-y)/max(abs(y),1e-30)
        if 'V0F' in A:CHK['V0F_vs_NAT1371_gnorm_rel']=[rel(A['V0F']['steps'][k]['gnorm'],b[k]['gnorm']) for k in range(min(NCH,4))];CHK['V0F_vs_NAT1371_ce_abs']=[abs(A['V0F']['steps'][k]['ce']-b[k]['ce']) for k in range(min(NCH,4))]
        if 'V1F' in A:CHK['V1F_chunk0_vs_NAT1371_gnorm_rel']=rel(A['V1F']['steps'][0]['gnorm'],b[0]['gnorm']);CHK['V1F_chunk1_vs_NAT1371_gnorm_rel']=rel(A['V1F']['steps'][1]['gnorm'],b[1]['gnorm'])
        for c in A:CHK[c+'_diverged']=A[c]['diverged']
        json.dump(CHK,open(out/f'grid_checks_s{seed}.json','w'));lg('GRID CHECKS',CHK)
        tol=a.check_tol
        if 'V0F' in A:assert max(CHK['V0F_vs_NAT1371_gnorm_rel'])<tol and max(CHK['V0F_vs_NAT1371_ce_abs'])<tol,('V0F does not reproduce NAT 1371',CHK)
        if 'V1F' in A:assert CHK['V1F_chunk0_vs_NAT1371_gnorm_rel']<tol,('V1F chunk 0 (nothing earlier to hide) must equal NAT',CHK)
        assert not any(A[c]['diverged'] for c in A),('diverged',CHK)
def verify(a):
    """forward-only checks at W0 on the real model: (A) stream equivalences in chunk vk, (B) information flow: replace tokens of the stream and see which fact-row losses of chunk vk change"""
    lg=lambda *x:print(*x,flush=True);seed=a.seed;E=Engine(seed,lg);jax,jnp,LD,rt=E.jax,E.jnp,E.LD,E.rt;chunks=E.chunks;K=a.vk;assert K>=1;dev=jnp.asarray;ones=jnp.ones(WIN+CH,bool)
    need={'N','C','W0','W1','W2','W3','W4','W4d'}
    def fwd(ids):
        """per-row NLL of chunk K (weights W0, chains advanced over chunks 0..K-1) for every stream"""
        PF=E.prefixes(ids,K+1,need,log_every=1000);seq=E.seq_of(ids,K+1);m=rt.base;stN=LD.clone_state(rt.state_suffix);stC=LD.clone_state(rt.state_suffix);st0=LD.clone_state(rt.state_suffix);o={}
        with rt.mesh:
            for k in range(K+1):
                c=rt.chunk(seq,k);c2=E.chunk2(c);cat=lambda x,y:dev(np.concatenate([PF[x][k],PF[y][k]]))
                if k==K:
                    for nm,lv,b,st in (('W0','V0','N',stN),('W1','V1','N',stN),('W4d','V4','N',stN),('W2','V2','C',stC),('W3','V3','C',stC)):
                        nll,_=E.fwd_dual(m,st,c2,cat(b,nm),dev(mask_dual(chunks,k,lv,base=b)));nll=np.asarray(nll,np.float32);o[nm]=nll[CH:];o[b+'|'+nm]=nll[:CH]
                    o['W4'],_=E.fwd_single(m,st0,c,dev(PF['W4'][k]),dev(keep_self(chunks,k)))
                nN,stN_=E.fwd_single(m,stN,c,dev(PF['N'][k]),ones);nC,stC_=E.fwd_single(m,stC,c,dev(PF['C'][k]),dev(keep_clean(chunks,k)))
                if k==K:o['N']=nN;o['C']=nC
                stN,stC=stN_,stC_
        return {n:np.asarray(v,np.float32) for n,v in o.items()}
    ids0=E.ids0[:(K+1)*CH].copy();t0=time.monotonic();A=fwd(ids0);lg(f'verify seed {seed} chunk {K}: reference forward {time.monotonic()-t0:.0f}s');fr=fact_rows(chunks[K]);R={}
    mx=lambda x,y,rows:float(np.abs(x[rows]-y[rows]).max())
    # (A) equivalences (same information by construction; numerics: bf16)
    R['A1 base rows of [N|W] = natural single forward (all rows)']=max(mx(A['N|W0'],A['N'],slice(None)),mx(A['N|W1'],A['N'],slice(None)),mx(A['N|W4d'],A['N'],slice(None)))
    R['A2 base rows of [C|W] = clean single forward (all rows)']=max(mx(A['C|W2'],A['C'],slice(None)),mx(A['C|W3'],A['C'],slice(None)))
    R['A3 V0 fact rows of the write stream = natural forward']=mx(A['W0'],A['N'],fr)
    R['A4 V3 fact rows of the write stream = clean stream']=mx(A['W3'],A['C'],fr)
    R['A5 V4 stacked = V4 single (self-only keep)']=mx(A['W4d'],A['W4'],fr)
    R['scale: mean fact-row NLL N / W1 / W2 / C(V3) / W4']=[float(A[n][fr].mean()) for n in ('N','W1','W2','C','W4')]
    R['differences between levels (max abs over fact rows) V1-V0 / V2-V1 / V3-V2 / V4-V3']=[mx(A['W1'],A['N'],fr),mx(A['W2'],A['W1'],fr),mx(A['C'],A['W2'],fr),mx(A['W4'],A['C'],fr)]
    # (B) information flow
    rng=np.random.default_rng(seed);bl=blocks(chunks[K]);fstar=[f for f,a0,a,b in bl][len(bl)//2];f_,a0,a_,b=[x for x in bl if x[0]==fstar][0];rows=np.zeros(CH,bool);rows[a0:b-1]=True
    pool=ids0.copy()
    def perturb(sel):
        """sel(c, pos array, fid of positions) -> bool mask of positions of chunk c to replace by random stream tokens"""
        ids=ids0.copy()
        for c in range(K+1):
            fid=np.full(CH,-1);
            for x in chunks[c]['sents']:fid[int(x['start']):int(x['end'])]=int(x['fact'])
            mk=sel(c,np.arange(CH),fid);n=int(mk.sum())
            if n:ids[c*CH:(c+1)*CH][mk]=rng.choice(pool,n)
        return ids
    tests={'P_self (fact f* earlier sentences replaced)':lambda c,p,fid:(fid==fstar)&(c<K),
           'P_other (all other facts sentences before the block replaced)':lambda c,p,fid:(fid>=0)&(fid!=fstar)&((c<K)|(p<a0)),
           'P_bg (all background before the block replaced)':lambda c,p,fid:(fid<0)&((c<K)|(p<a0)),
           'P_after (everything after the block replaced)':lambda c,p,fid:(c==K)&(p>=b)}
    expect={'P_self (fact f* earlier sentences replaced)':dict(same=('W2','C','W4'),diff=('N','W1')),
            'P_other (all other facts sentences before the block replaced)':dict(same=('C','W4'),diff=('N','W1','W2')),
            'P_bg (all background before the block replaced)':dict(same=('W4',),diff=('N','W1','W2','C')),
            'P_after (everything after the block replaced)':dict(same=('N','W1','W2','C','W4'),diff=())}
    name={'N':'V0','W1':'V1','W2':'V2','C':'V3','W4':'V4'};ok=True
    if a.vskip_flow:tests={}
    for tn,sel in tests.items():
        t0=time.monotonic();B=fwd(perturb(sel));d={name[n]:mx(A[n],B[n],rows) for n in name};R[f'B {tn}: max |d NLL| on the rows of f* per level']=d
        for n in expect[tn]['same']:ok&=d[name[n]]<=a.tol_same
        for n in expect[tn]['diff']:ok&=d[name[n]]>a.tol_diff
        lg(f'  {tn}: {({k_:round(v,6) for k_,v in d.items()})}  expected unchanged {[name[n] for n in expect[tn]["same"]]}, changed {[name[n] for n in expect[tn]["diff"]]}  ({time.monotonic()-t0:.0f}s)')
    for k_,v in R.items():lg(' ',k_,':',v)
    mean=lambda x,y,rows:float(np.abs(x[rows]-y[rows]).mean())
    R['A mean |d NLL| of the five equivalences (A1..A5)']=[max(mean(A['N|W0'],A['N'],slice(None)),mean(A['N|W1'],A['N'],slice(None))),mean(A['C|W2'],A['C'],slice(None)),mean(A['W0'],A['N'],fr),mean(A['W3'],A['C'],fr),mean(A['W4d'],A['W4'],fr)]
    eq=max(R[k_] for k_ in R if k_[:2] in ('A1','A2','A3','A4','A5'));eqm=max(R['A mean |d NLL| of the five equivalences (A1..A5)']);ok&=(eq<=a.tol_eq)&(eqm<=a.tol_eq_mean)      # two code paths in bf16: per-row differences of ~0.1 nat are rounding (CPU 12/02: max 0.06-0.11 where the level differences are 7-17 nat)
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True);json.dump(dict(flow_tests=not a.vskip_flow,seed=seed,chunk=K,fstar=fstar,block=[a0,b],results=R,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'grid_verify_s{seed}_k{K}{"_eq" if a.vskip_flow else ""}.json','w'),default=float)
    lg('GRID VERIFY',('OK' if ok else 'FAILED'),f'(equivalence max {eq:.2e} / mean {eqm:.2e}, tolerances {a.tol_eq} / {a.tol_eq_mean})');assert ok,'verify failed'
def verify_x(a):
    """forward-only checks of the altered-stream cells at W0, chunk vk (job 1374): T1 the X path with the real stream = V2; T2 an altered stream changes what the fact rows see; T3 with a fixed altered stream, replacing the REAL tokens of the other facts' sentences changes nothing for the rows of f* (they see the altered copies only); T4 replacing the ALTERED copies of f*'s own sentences changes nothing (own earlier mentions hidden, own current sentence is the real write copy); T5 replacing the altered copies of the other facts' sentences does change them"""
    import e59_forminfo as FI,e59_leak_probe as LP
    lg=lambda *x:print(*x,flush=True);seed=a.seed;E=Engine(seed,lg);jax,jnp,LD,rt=E.jax,E.jnp,E.LD,E.rt;chunks=E.chunks;K=a.vk;assert K>=1;dev=jnp.asarray;n=(K+1)*CH;tkz=LP.tk_load()
    def fwd(ids_real,ids_alt,v2=False):
        PF=E.prefixes(ids_real,K+1,{'C','W2'} if v2 else {'CXa','WXa'},log_every=1000,alt=None if v2 else {'Xa':ids_alt});cb,wb=('C','W2') if v2 else ('CXa','WXa');seq=E.seq_of(ids_real,K+1);m=rt.base;st=LD.clone_state(rt.state_suffix)
        with rt.mesh:
            for k in range(K+1):
                c=rt.chunk(seq,k);nll,st=E.fwd_dual(m,st,E.chunk2(c),dev(np.concatenate([PF[cb][k],PF[wb][k]])),dev(mask_dual(chunks,k,'V2')))
        return np.asarray(nll,np.float32)[CH:]
    real=E.ids0[:n].copy();XK=[x for x in a.vkinds.split(',') if x];ALT={kd:FI.build(E.w,E.ids0,tkz,kd,E.enc)[0][:n] for kd in XK};fr=fact_rows(chunks[K]);bl=blocks(chunks[K]);fstar,a0,a_,b=bl[len(bl)//2];rows=np.zeros(CH,bool);rows[a0:b-1]=True;rng=np.random.default_rng(seed)
    def perturb(ids,sel):
        ids=ids.copy()
        for c in range(K+1):
            fid=np.full(CH,-1)
            for x in chunks[c]['sents']:fid[int(x['start']):int(x['end'])]=int(x['fact'])
            mk=sel(c,np.arange(CH),fid);nn=int(mk.sum())
            if nn:ids[c*CH:(c+1)*CH][mk]=rng.choice(real,nn)
        return ids
    other=lambda c,p,fid:(fid>=0)&(fid!=fstar)&((c<K)|(p<a0));own=lambda c,p,fid:(fid==fstar)
    mx=lambda x,y,r:float(np.abs(x[r]-y[r]).max());R={};ok=True;t0=time.monotonic()
    V2=fwd(real,None,v2=True);X1=fwd(real,real);R['T1 X path with the real stream vs V2 (max |d NLL|, all fact rows)']=mx(X1,V2,fr);ok&=R['T1 X path with the real stream vs V2 (max |d NLL|, all fact rows)']<=a.tol_same
    lg(f'  T1 {R["T1 X path with the real stream vs V2 (max |d NLL|, all fact rows)"]:.2e} ({time.monotonic()-t0:.0f}s)')
    for kd in XK:
        A=fwd(real,ALT[kd]);d2=mx(A,V2,fr);d3=mx(fwd(perturb(real,other),ALT[kd]),A,rows);d4=mx(fwd(real,perturb(ALT[kd],own)),A,rows);d5=mx(fwd(real,perturb(ALT[kd],other)),A,rows)
        R[kd]=dict(T2_vs_V2_all_fact_rows=d2,mean_fact_nll=float(A[fr].mean()),T3_real_other_replaced=d3,T4_alt_own_replaced=d4,T5_alt_other_replaced=d5);ok&=(d2>a.tol_diff)&(d3<=a.tol_same)&(d4<=a.tol_same)&(d5>a.tol_diff);lg(f'  {kd}: {R[kd]} ({time.monotonic()-t0:.0f}s)')
    R['mean fact-row NLL of V2']=float(V2[fr].mean())
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True);json.dump(dict(seed=seed,chunk=K,fstar=fstar,results=R,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'grid_verify_x_s{seed}_k{K}_{"".join(XK)}.json','w'),default=float)
    lg('GRID VERIFY X',('OK' if ok else 'FAILED'),R);assert ok,'verify-x failed'
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--cells',default=DEFAULT_CELLS);ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--expo',default='8,16,32,64,96,128');ap_.add_argument('--save-final',action='store_true');ap_.add_argument('--redo',action='store_true')
    ap_.add_argument('--check',default='');ap_.add_argument('--check-tol',type=float,default=0.02);ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--verify',action='store_true');ap_.add_argument('--verify-x',action='store_true');ap_.add_argument('--vkinds',default='X2,X3,X4');ap_.add_argument('--vk',type=int,default=2);ap_.add_argument('--vskip-flow',action='store_true');ap_.add_argument('--tol-eq',type=float,default=0.3);ap_.add_argument('--tol-eq-mean',type=float,default=0.03);ap_.add_argument('--tol-same',type=float,default=1e-4);ap_.add_argument('--tol-diff',type=float,default=1e-2);a=ap_.parse_args()
    if a.selftest:selftest()
    elif a.verify_x:verify_x(a)
    elif a.verify:verify(a)
    else:run(a)
