"""Context eviction (P0 #3; job 1386 'evict' = E59 [S1214-EVICT] + [S1214-EVICT-OK], Hans 12/14 20:36 KST; GPU; NEW file, no existing file is changed; implementation thread 12/14; EXPLORATORY: seeds, arms, read points and metrics fixed before the results, every run reported).
TTT-E2E 3B x U12, seeds 231-234 (then 235-238 by the same procedure), arms W0 / NAT / ISO1, the state at exposure 128. PHASE 1 = the stored write code, UNCHANGED (NAT = e59_kvmulti.run as e59_nat.py / job 1371, ISO1 = e59_cbo.run --arms ISO1, W0 = no write) with the online unmasked reader of job 1384 (e59_onlinenll rule: natural full-stream prefix of the frozen prefix layers, the reader's OWN suffix cache advanced with the weights at the start of every chunk and carried; W0 / NAT / ISO1 alike, the whole original stream) kept alive at the stream end, together with the final weights. Then fact-free text is appended to the stream (positions continue, no BOS):
  S = SQuAD dev paragraphs (the R1 source; e55_run.out_tail_8192 order and filter, longer, no BOS): MAIN, 64 chunks;  B = stream-like narrative text (the unused half of the world's background pool, e59_intro / job 1378 construction, 12-gram disjoint from the stream): auxiliary, 32 chunks.
  (ga) weights FIXED: the final weights read the tail, the reader cache is carried (advanced with the fixed weights);  (na) TTT CONTINUES: on every tail chunk the usual rule (no mask, loss on the whole chunk, clipped SGD, same lr, cache advanced with the weights at the start of the chunk), same for all arms; W0 (na) only at t = 0, 8192, 16384, 32768, 65536 on S. At t = 0 (ga) = (na) (check).
Read points (t = tail tokens after the stream end): S: 0..10240 step 1024, 12288, 16384, 24576, 32768 (both conditions) + the boundary grid 7296..8064 step 128 (both conditions) + (na) only 49152, 65536.  B: 0, 4096, 7168, 8192, 9216, 12288, 16384, 32768 (both conditions; W0 (ga) only).
READ (new, position-exact): the 16 x 16 candidate rows of R1 (items2: gold + 11 exposed + 4 never exposed; R1 row format) are packed into 1024-token chunks AFTER the r = t mod 1024 tail tokens of the current chunk; a row token at logical position q sees a key at position k iff 0 <= q - k <= 8191 in EVERY layer (the official SWA rule) and the key is context (window / tail) or its own row. Prefix layers (frozen W0): the window keys / values are the natural full-sequence record (Iso55.record of stream + tail), positions = absolute positions; suffix layers: the carried reader cache (window = the previous 8192 positions) + the partial tail chunk + the rows, RoPE positions consistent (packing._rope with per-token positions). Nothing of the read enters the cache or the weights. The old packed reader (exp05 packing._mask / prefix_mask, s3 'ctx') masks the window by ARRAY index, so a row at packed offset o misses the o oldest window tokens; that is why a new function is needed (the oldest tokens are the facts here).
  Contrasts on S (ga): CUT read at t = 8192, 9216, 16384 (only the last 8192 tokens, everything recomputed from scratch with the fixed weights; carried - cut = indirect transfer); R1 check: BOS + the first 8191 SQuAD tokens recomputed (= the R1 context) read with the new function vs the stored R1 at e128 (difference = old packing offsets + numerics, reported); bf16 re-read of one point (read noise, reported).
Stored per read: raw 16 x 16 scores (fp32 reads: fp32 weights, highest matmul precision; the bf16 cache as it was carried), the full-vocabulary argmax at the two answer positions of the gold row (generation exact match hints 0 / 1 without generation), per fact the position of every in-window mention's first place token and d = answer-prediction position - last mention's first place token. (na): per tail chunk CE, gradient norm, clip coefficient, update norm, tail NLL. Metrics in the analysis: absolute top-1 (Hans: figure axis), matched binding (e59_intro_analyze.meas), rank, log-prob, exact match, familiarity.
Checks (stop the run): engine match at r = 0 / 256 / 768 / 896 (the row written right after r tail tokens through the engine's own prefix_masked with the recorded window and the plain suffix with the carried cache, max abs log-prob <= --tol-engine), packed = single at r = 0 / 256 / 768 (<= --tol-pack). Reported: phase-1 reproduction of the stored runs (e128 R1 dS of NAT 1371 / ISO1 1363), true append (stream + row through rt.prefix, bf16 both sides), R1 check, bf16 re-read; numpy unit tests of the position masks (--selftest). Reads are pure functions of (weights, cache, window): they never change the weights or the cache.
  python3 e59_evict.py --seed 231 --arm NAT|ISO1|W0 --out O [--smoke] | --selftest"""
import sys,os,json,time,pathlib,argparse,hashlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;W=8192;NW=8;NREAD=16;NCH=128
S_GRID=list(range(0,10241,1024))+[12288,16384,24576,32768];S_BOUND=list(range(7296,8065,128));S_NA_ONLY=[49152,65536]
B_GRID=[0,4096,7168,8192,9216,12288,16384,32768];CUT_T=[8192,9216,16384];W0_NA=[0,8192,16384,32768,65536]
S_CH=64;B_CH=32
def plan(arm,smoke=False):
    """{(tail, cond): sorted read points}"""
    if smoke:return {('S','ga'):[0,1024,7424,8064,8192],('S','na'):[0,1024,2048]},None      # smoke: full-length S tail (the 192-chunk record / prefix shapes of the real run), few reads
    P={('S','ga'):sorted(set(S_GRID+S_BOUND)),('S','na'):sorted(set(S_GRID+S_BOUND+S_NA_ONLY)),('B','ga'):list(B_GRID),('B','na'):list(B_GRID)}
    if arm=='W0':P[('S','na')]=list(W0_NA);del P[('B','na')]
    return P,None
# ---------------- position masks (numpy reference + jax builders share the same formula)
def suffix_mask_np(p,seg,Wn=W):
    """[n, Wn + n]: window key j (position -Wn + j relative to the chunk start) visible iff j >= p_i + 1 (0 <= q - k <= Wn - 1); current keys: 0 <= p_i - p_k <= Wn - 1 and (key is context seg -2 or the same segment)"""
    p=np.asarray(p);seg=np.asarray(seg);win=np.arange(Wn)[None,:]>=p[:,None]+1;d=p[:,None]-p[None,:]
    cur=(d>=0)&(d<=Wn-1)&((seg[None,:]==-2)|(seg[None,:]==seg[:,None]));return np.concatenate([win,cur],1)
def prefix_mask_np(qpos,seg,wpos,Wn=W):
    qpos=np.asarray(qpos);seg=np.asarray(seg);kpos=np.concatenate([np.asarray(wpos),qpos]);kseg=np.concatenate([np.full(len(wpos),-2),seg]);d=qpos[:,None]-kpos[None,:]
    return (d>=0)&(d<=Wn-1)&((kseg[None,:]==-2)|(kseg[None,:]==seg[:,None]))
def layout(raw,r):
    """pack the rows after r context tokens: -> list of (row ids [CH-r], seg [CH-r], loc [CH-r]) and where [(chunk, a, b)] in packed-chunk coords (logp indices)"""
    import packing as PK
    assert max(len(ids) for ids,_ in raw)<=CH-r,('a row does not fit after r context tokens',r)
    return PK.pack_rows(raw,CH-r)
def chunk_arrays(ctx,pk):
    """one read chunk: context tokens ctx (r) + packed rows -> ids [CH], seg [CH] (-2 context, row segment ids, -1 padding), p [CH] (positions relative to the chunk start)"""
    ids_r,seg_r,loc_r=pk;r=len(ctx);ids=np.concatenate([np.asarray(ctx,np.int32),ids_r]).astype(np.int32);seg=np.concatenate([np.full(r,-2,np.int32),seg_r]).astype(np.int32)
    p=np.concatenate([np.arange(r,dtype=np.int32),r+np.asarray(loc_r,np.int32)]).astype(np.int32);assert len(ids)==CH and len(seg)==CH and len(p)==CH;return ids,seg,p
POS={}
def install_pos():
    """patch SWA (on top of s3 / packing, which stay inert): prefix mode 'ctxpos' (explicit positions + position mask with a K/V window), suffix mask 'posseg' (position mask over the carried window state); inert unless POS / PACK_SUF['posseg'] are set while tracing"""
    import jax,jax.numpy as jnp,s3,packing as PK
    from ttt.model import attention as _att
    SWA=_att.SWA
    if getattr(SWA,'_evict_patched',False):return
    prev_full=SWA.full_sw_attention;prev_mask=SWA.sw_causal_mask
    def full_pos(self,hidden_states,seq,state):
        if POS.get('mode')!='ctxpos':return prev_full(self,hidden_states,seq,state)
        Kc,Vc=state;qpos=POS['qpos'];seg=POS['seg'];wpos=POS['wpos'];Wn=Kc.shape[0]
        xq,xk,xv=self.get_attention_input(hidden_states,position_ids=qpos)
        K=jnp.concatenate([Kc.astype(xk.dtype),xk],axis=0);V=jnp.concatenate([Vc.astype(xv.dtype),xv],axis=0)
        kpos=jnp.concatenate([wpos,qpos]);kseg=jnp.concatenate([jnp.full((Wn,),-2,jnp.int32),seg]);d=qpos[:,None]-kpos[None,:]
        mask=(d>=0)&(d<=W-1)&((kseg[None,:]==-2)|(kseg[None,:]==seg[:,None]))
        o=jax.nn.dot_product_attention(xq,K,V,mask=mask,implementation='xla');o=self._merge_heads(o);return (self.get_attention_output(o),state)
    def mask_pos(self,chunk_id):
        if 'posseg' not in PK.PACK_SUF:return prev_mask(self,chunk_id)
        p=PK.PACK_SUF['loc'];seg=PK.PACK_SUF['posseg'];Wn=self.window_size;assert Wn==W,Wn
        win=jnp.arange(Wn)[None,:]>=p[:,None]+1;d=p[:,None]-p[None,:]
        cur=(d>=0)&(d<=Wn-1)&((seg[None,:]==-2)|(seg[None,:]==seg[:,None]));return jnp.concatenate([win,cur],axis=1)
    SWA.full_sw_attention=full_pos;SWA.sw_causal_mask=mask_pos;SWA._evict_patched=True
class Tools:
    """jitted pieces bound to the runtime: natural forward of a stream chunk (NLL + new state), TTT grad, position-exact prefix / suffix of a read chunk, plain engine path for the engine-match check"""
    def __init__(self,rt):
        import jax,jax.numpy as jnp,equinox as eqx,s3,packing as PK
        from ttt.model.data import Batch
        install_pos();self.jax,self.jnp=jax,jnp;S3SUF=s3.S3SUF;self.rt=rt;ones=jnp.ones(W+CH,bool)
        def nll_of(o,c):
            lgt=o.logits.astype(jnp.float32);return jax.scipy.special.logsumexp(lgt,axis=-1)-jnp.take_along_axis(lgt,c.target_tokens[:,None],axis=-1)[:,0]
        @eqx.filter_jit
        def fwd(m,st,c,pref):
            S3SUF.clear();o=m.language_model.suffix_call(prefix_outputs=pref,state=st,seq=c);return nll_of(o,c),o.new_state
        def loss(mm,st,c,pref,wt):
            S3SUF['kmask']=ones
            try:o=mm.language_model.suffix_call(prefix_outputs=pref,state=st,seq=c)
            finally:S3SUF.clear()
            nll=nll_of(o,c);return jnp.sum(wt*nll),(nll,o.new_state)
        @eqx.filter_jit
        def grad(m,st,c,pref,wt):
            (_l,(nll,ns)),g=eqx.filter_value_and_grad(loss,has_aux=True)(m,st,c,pref,wt);return g.inner_parameters(),nll,ns
        @eqx.filter_jit
        def prefix_pos(m,ids,Kst,Vst,qpos,seg,wpos):
            h=m.language_model.wte_call(ids);blocks=m.language_model.model.h.prefix_blocks
            POS.update(mode='ctxpos',qpos=qpos,seg=seg,wpos=wpos)
            try:
                sq=Batch(input_ids=ids,target_tokens=ids,loss_masks=jnp.ones_like(ids,dtype=bool),position_ids=qpos)
                def body(x,xs):
                    blk,Kc,Vc=xs;y,_=blk(x,(Kc,Vc),sq,is_prefix=True);return y,None
                h,_=jax.lax.scan(body,h,(blocks,Kst,Vst))
            finally:POS.clear()
            return h
        @eqx.filter_jit
        def suffix_pos(m,st,ids,tg,pref,p,seg):
            PK.PACK_SUF['loc']=p;PK.PACK_SUF['posseg']=seg
            try:o=m.language_model.suffix_call(prefix_outputs=pref,state=st,seq=Batch(input_ids=ids,target_tokens=tg,loss_masks=jnp.ones_like(ids,dtype=bool)))
            finally:PK.PACK_SUF.clear()
            lgt=o.logits.astype(jnp.float32);lp=jnp.take_along_axis(lgt,tg[:,None],axis=-1)[:,0]-jax.scipy.special.logsumexp(lgt,axis=-1);return lp,jnp.argmax(lgt,axis=-1).astype(jnp.int32)
        @eqx.filter_jit
        def suffix_plain(m,st,ids,tg,pref):
            S3SUF.clear();o=m.language_model.suffix_call(prefix_outputs=pref,state=st,seq=Batch(input_ids=ids,target_tokens=tg,loss_masks=jnp.ones_like(ids,dtype=bool)))
            lgt=o.logits.astype(jnp.float32);return jnp.take_along_axis(lgt,tg[:,None],axis=-1)[:,0]-jax.scipy.special.logsumexp(lgt,axis=-1)
        self.fwd,self.grad,self.prefix_pos,self.suffix_pos,self.suffix_plain=fwd,grad,prefix_pos,suffix_pos,suffix_plain
def to32_state(st):
    import jax,jax.numpy as jnp
    return jax.tree.map(lambda x:x.astype(jnp.float32) if hasattr(x,'dtype') and jnp.issubdtype(x.dtype,jnp.floating) else x,st)
def gpu_mem():
    """device memory in use / peak (GiB) if the allocator reports it"""
    try:
        import jax;st=jax.devices()[0].memory_stats() or {};d={k:round(st[k]/2**30,1) for k in ('bytes_in_use','peak_bytes_in_use','bytes_limit') if k in st}
    except Exception:d={}
    if not d:      # the platform allocator reports no stats: ask the driver
        import subprocess
        try:d={'nvidia_smi_used_GiB':round(float(subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20).stdout.split()[0])/1024,1)}
        except Exception as e:d={'n/a':str(e)[:40]}
    return d
def tree_hash(x):
    import jax
    h=hashlib.sha256()
    for l in jax.tree_util.tree_leaves(x):
        if hasattr(l,'dtype'):h.update(np.asarray(jax.device_get(l)).tobytes())
    return h.hexdigest()[:16]
class Reader:
    """reads the 16 x 16 rows at an absolute position with the carried window / cache"""
    def __init__(self,T,rt,rt32,rd,raw,eos,lg):
        self.T=T;self.rt=rt;self.rt32=rt32;self.rd=rd;self.raw=raw;self.eos=eos;self.lg=lg;self.NC=16;self.n_items=len(raw)//16;self.cache={}
    def packs(self,r):
        if r not in self.cache:self.cache[r]=layout(self.raw,r)
        return self.cache[r]
    def read(self,m,st,Kwin,Vwin,cstart,ctx,fp32=True,rows=None):
        """m = weights, st = suffix cache at the chunk start, Kwin / Vwin [layers, W, kv, hd] = natural prefix K / V of positions cstart - W .. cstart - 1, ctx = the tail tokens of the current chunk before the read (r). -> scores [n_items, 16], argmax tokens at the two answer positions of the gold rows [n_items, 2], per-row logp lists"""
        jax,jnp=self.T.jax,self.T.jnp;r=len(ctx);raw=self.raw if rows is None else rows;chunks,where=(layout(raw,r) if rows is not None else self.packs(r))
        mm=self.rd.to_fp32(m) if fp32 else m;base=self.rt32.base if fp32 else self.rt.base;stx=to32_state(st) if fp32 else st
        wpos=jnp.asarray(cstart-W+np.arange(W),jnp.int32);Kw=jnp.asarray(Kwin);Vw=jnp.asarray(Vwin);LP=[];AM=[]
        prec='highest' if fp32 else 'default'
        with self.rt.mesh,jax.default_matmul_precision(prec):
            for pk in chunks:
                ids,seg,p=chunk_arrays(ctx,pk);tg=np.concatenate([ids[1:],[self.eos]]).astype(np.int32)
                pref=self.T.prefix_pos(base,jnp.asarray(ids),Kw,Vw,jnp.asarray(cstart+p),jnp.asarray(seg),wpos)
                lp,am=self.T.suffix_pos(mm,stx,jnp.asarray(ids),jnp.asarray(tg),pref,jnp.asarray(p),jnp.asarray(seg));LP.append(np.asarray(lp));AM.append(np.asarray(am))
        del mm,stx,Kw,Vw,pref
        sc=np.asarray([LP[c][r+a:r+b].sum() for c,a,b in where]);out=dict(S=sc.reshape(-1,self.NC) if rows is None else sc)
        if rows is None:
            g=[where[i*self.NC] for i in range(self.n_items)];out['top2']=[[int(AM[c][r+a]),int(AM[c][r+a+1]) if a+1<b else -1] for c,a,b in g]
        return out
def tail_S(LD,R55,tok,forbid,n_tokens):
    """SQuAD dev paragraphs in the R1 order with the R1 filter (no world name), joined by a blank line, NO BOS, >= n_tokens"""
    d=json.load(open(LD.ROOT/'data/squad/dev-v1.1.json'));paras=[' '.join(p['context'].split()) for x in d['data'] for p in x['paragraphs']]
    paras=[x for x in paras if not any(nm in x for nm in forbid)];text='\n\n'.join(paras);ids=LD.stage2.enc(tok,text).ids;assert len(ids)>=n_tokens,(len(ids),n_tokens)
    r1=[t for t in R55.out_tail_8192(LD,tok,0,forbid)][1:];assert ids[:len(r1)]==r1,'the S tail must start with the R1 context tokens'
    return ids[:n_tokens],text[:200]
def tail_B(G,enc,w,seed,cell,nch,ids_stream,ROOT_):
    bg=G.default_bg_pool(seed,enc,G.reference_grams(enc,ROOT_),books=G.cell_books(cell));half=len(bg)//2;units=G.make_units(bg[half:],enc,w['sep'])
    t=[int(x) for c in G.bg_stream(nch,enc,units,seed,w['sep']) for x in c['ids']];assert len(t)==nch*CH
    grams=lambda x,n=12:{tuple(x[i:i+n]) for i in range(0,len(x)-n+1)};ov=len(grams(t)&grams([int(x) for x in ids_stream]));assert ov==0,('the stream-like tail shares text with the stream',ov);return t
def mention_positions(ap,nch):
    """per read fact: absolute positions of the first place token of every mention (all chunks)"""
    M={f:[] for f in range(NREAD)}
    for k in range(nch):
        for dd in ap[k]:
            if int(dd['fact'])<NREAD and dd['place']:M[int(dd['fact'])].append(k*CH+int(dd['place'][0]))
    return M
def run(a):
    lg=lambda *x:print(*x,flush=True);seed=a.seed;arm=a.arm;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);t_all=time.monotonic()
    import jax,jax.numpy as jnp,e59_onlinenll as ON,e55_iso as ISO,e55_run as R55,e55_read as R,e55_gpu as RG,gen_facts as G,e59_u12 as U
    from e59_kvpos2 import items2
    CAP={}
    LD0,_s30,_C0=R55.lab();_rf=LD0.runtime_fp32;LD0.runtime_fp32=lambda *aa,**kk:CAP.setdefault('rt32',_rf(*aa,**kk))      # ONE fp32 model copy per process: the write script's and phase 2's runtime_fp32() return the same object
    P,smoke_chunks=plan(arm,a.smoke);w,ids0,sha,ap=ON.world(seed);MEN=mention_positions(ap,NCH)
    # ---------------- phase 1: the stored write with the online reader kept alive
    class KeepReader(ON.Reader):
        def step(self,m):
            assert self.k<self.nch,('more reader steps than chunks',self.k)
            k=self.k;rt=self.rt
            with rt.mesh:c=rt.chunk(self.seq,k);nll,st=self.fwd(m,self.st,c,self.pref[k*CH:(k+1)*CH])
            self.nll[k]=np.asarray(nll,np.float32);self.valid[k]=np.asarray(c.loss_masks,bool);self.st=st;self.k+=1
    if arm=='W0':
        import e57_natmask_run as NM,e57_qband_run as QR
        NM.register_engine();QR.K0=0;NM.K0=0;LD,_s3,_C=R55.lab();rt=LD.Runtime();RDR=KeepReader(rt,ids0,NCH,lg)
        for k in range(NCH):RDR.step(rt.base)
        m=rt.base
    else:
        orig=ISO.Iso55.set_inner
        def set_inner(self,mo,newp):
            if 'R' not in CAP:CAP['R']=KeepReader(self.rt,ids0,NCH,lg);CAP['rt']=self.rt
            CAP['R'].step(mo);res=orig(self,mo,newp)
            if CAP['R'].k==NCH:CAP['m']=res
            return res
        ISO.Iso55.set_inner=set_inner
        if arm=='ISO1':
            import e59_cbo as CB
            CB.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo='8,16,32,64,96,128',save_final=False,selftest=False,check=False,arms='ISO1',base_dir='experiments/exp07_write_ladder/kvmulti'))
        else:
            import e59_kvmulti as KV,e59_kvpos2 as KP
            KP.CONDS['NAT']=('nat','NAT');KV.ARMS={'NAT':'NAT'};KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo='8,16,32,64,96,128',save_final=False,selftest=False))
        ISO.Iso55.set_inner=orig;RDR=CAP['R'];rt=CAP['rt'];m=CAP['m'];LD,_s3,_C=R55.lab();assert RDR.k==NCH
        if arm=='ISO1':
            r_=json.load(open(out/f'cbo_s{seed}.json'));assert all(e['n_packed']==1 for e in r_['arms']['ISO1']['steps']),'ISO1: one packed step per chunk is required for the reader hook'
    RDR.pref=None;RDR.seq=None;ON.SHARED.clear()      # the stream-only natural prefix of the phase-1 reader (device) is not needed any more: phase 2 builds its own over stream + tail
    import gc,contextlib;gc.collect()      # phase-1 closures (Packed readers, fp32 runtime of the write script) before the read runtime is built
    lg(f'seed {seed} {arm}: phase 1 done ({time.monotonic()-t_all:.0f}s); stream online NLL (all) {float(RDR.nll[RDR.valid].mean()):.4f}; GPU {gpu_mem()}')
    # ---------------- reader tools, rows, tails
    rt32=LD.runtime_fp32()      # built outside any mesh, as in the stored scripts
    MESH=contextlib.ExitStack();MESH.enter_context(rt.mesh)      # phase 2 runs entirely inside the runtime mesh (the model's attention uses with_sharding_constraint; the engine calls everything under rt.mesh); the inner 'with rt.mesh' blocks are re-entrant
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc=G.load_enc(str(ROOT/'data/tokenizer/llama3/tokenizer.json'));UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX);items=R.plan(w,enc)['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND)
    T=Tools(rt);RDX=Reader(T,rt,rt32,rd,raw[:NREAD*16],rt.eos,lg);L=ISO.Iso55(rt,save_dir=None,canary=None);st_all=LD.clone_state(rt.state_all)
    fb=R55.forbid_list(w);nS=(smoke_chunks or S_CH)*CH;nB=(smoke_chunks or B_CH)*CH
    tS,_=tail_S(LD,R55,rt.tok,fb,nS);tails={'S':tS}
    if any(k[0]=='B' for k in P):tails['B']=tail_B(G,enc,w,seed,U.CELL,nB//CH,ids0,ROOT)
    span_off=[int(raw[i*16][1][0]) for i in range(NREAD)]      # logp index of the first answer token in the gold row (row-relative)
    gold_ids=[[int(x) for x in raw[i*16][0][raw[i*16][1][0]+1:raw[i*16][1][1]+1]] for i in range(NREAD)]
    RES=dict(gold_ids=gold_ids,seed=seed,arm=arm,plan={f'{k[0]}|{k[1]}':v for k,v in P.items()},smoke=bool(a.smoke),stream_sha=sha,mentions={str(f):v for f,v in MEN.items()},span_off=span_off,reads={},ttt={},checks={},args=vars(a))
    fn=out/f'evict_{arm}_s{seed}.json';save=lambda:json.dump(RES,open(fn,'w'),default=float)
    if arm!='W0':      # phase-1 reproduction of the stored run (R1 dS at the shared exposures, W0 R1), reported
        kv=out/(f'cbo_s{seed}.json' if arm=='ISO1' else f'kvmulti_s{seed}.json');ref=pathlib.Path(a.iso_ref if arm=='ISO1' else a.nat_ref)/(f'cbo_s{seed}.json' if arm=='ISO1' else f'kvmulti_s{seed}.json')
        if ref.exists():
            jn,jo=json.load(open(kv)),json.load(open(ref));A,B=jn['arms'][arm]['reads'],jo['arms'][arm]['reads'];sh=sorted(set(A)&set(B),key=int)
            RES['checks']['phase1_repro']=dict(ref=str(ref),W0_max_abs=float(np.abs(np.asarray(jn['W0_R1'])-np.asarray(jo['W0_R1'])).max()),dS_max_abs={e:float(np.abs(np.asarray(A[e]['dS1'])-np.asarray(B[e]['dS1'])).max()) for e in sh})
        else:RES['checks']['phase1_repro']=dict(ref=str(ref),missing=True)
        lg('  phase-1 reproduction',RES['checks']['phase1_repro'])
    st0=RDR.st;RES['checks']['final_weights_hash']=tree_hash(m.inner_parameters())
    def dist(t,offs):
        """per fact: d = answer-prediction position - last mention's first place token (offs = absolute position of the read rows' start)"""
        return [int(offs+span_off[f]-max(MEN[f])) for f in range(NREAD)]
    for tail in [x for x in ('S','B') if x in tails]:
        ids_full=np.concatenate([ids0[:NCH*CH],np.asarray(tails[tail],np.int64)]);nt=len(tails[tail])//CH;total=NCH+nt
        t0=time.monotonic()
        with rt.mesh:Kh,Vh,_h=L.record(ids_full)
        lo=(NCH-NW)*CH;Kh=np.ascontiguousarray(Kh[:,lo:]);Vh=np.ascontiguousarray(Vh[:,lo:]);del _h
        win=lambda cs:(Kh[:,cs-W-lo:cs-lo],Vh[:,cs-W-lo:cs-lo])
        mask=np.zeros(total*CH,bool);mask[:total*CH-1]=True;seq=rt.seq(ids_full,mask=mask)
        with rt.mesh:pref=rt.prefix(rt.base,seq)
        lg(f'  tail {tail}: {nt} chunks, record + prefix {time.monotonic()-t0:.0f}s, GPU {gpu_mem()}')
        for cond in ('ga','na'):
            pts=P.get((tail,cond))
            if not pts:continue
            mm=m;st=st0;logs=[];t1=time.monotonic()
            cmax=min(nt,-(-max(pts)//CH))      # tail chunks needed to reach the last read point of this condition
            for c in range(cmax+1):
                cs=(NCH+c)*CH
                for t in [x for x in pts if c*CH<=x<(c+1)*CH]:
                    r=t-c*CH;ctx=list(tails[tail][c*CH:c*CH+r]);Kw,Vw=win(cs);o=RDX.read(mm,st,Kw,Vw,cs,ctx)
                    o['d']=dist(t,cs+r);o['S']=o['S'].tolist();RES['reads'][f'{tail}|{cond}|{t}']=o
                if c==cmax:break
                ch=rt.chunk(seq,NCH+c);pc=pref[(NCH+c)*CH:(NCH+c+1)*CH]
                with rt.mesh:
                    if cond=='ga':nll,st=T.fwd(mm,st,ch,pc);logs.append(dict(c=c,nll=float(np.asarray(nll)[np.asarray(ch.loss_masks,bool)].mean())))
                    else:
                        v=np.asarray(ch.loss_masks,np.float32);g,nll,stn=T.grad(mm,st,ch,pc,jnp.asarray(v/v.sum()));newp,gn,coef=L.sgd_apply(mm,st_all,g);del g;un=L.norm_between(newp,mm);mm=L.set_inner(mm,newp);st=stn
                        logs.append(dict(c=c,ce=float((np.asarray(nll)*v).sum()/v.sum()),gnorm=float(gn),coef=float(coef),update_norm=un))
            RES['ttt'][f'{tail}|{cond}']=logs;lg(f'  {tail}|{cond}: {len(pts)} reads, {len(logs)} tail chunks, {time.monotonic()-t1:.0f}s, GPU {gpu_mem()}');save()
        if tail=='S':
            # (ga) contrasts: cut reads, R1 check, bf16 re-read; read checks at r = 0 / 256 / 896: engine match, true append, packed = single
            def fresh(ctx_ids):
                n=len(ctx_ids)//CH;assert n*CH==len(ctx_ids)
                with rt.mesh:Kc,Vc,_=L.record(np.asarray(ctx_ids,np.int64))
                mk=np.ones(n*CH,bool);sq=rt.seq(np.asarray(ctx_ids,np.int64),mask=mk)
                with rt.mesh:pf=rt.prefix(rt.base,sq);s=LD.clone_state(rt.state_suffix)
                with rt.mesh:
                    for j in range(n):_n,s=T.fwd(m,s,rt.chunk(sq,j),pf[j*CH:(j+1)*CH])
                return Kc[:,(n-NW)*CH:n*CH],Vc[:,(n-NW)*CH:n*CH],s,n*CH
            cut_pts=[x for x in CUT_T if x<=len(tails['S'])] if not a.smoke else [8192]
            for t in cut_pts:
                ctx_ids=list(ids_full[NCH*CH+t-W:NCH*CH+t]);Kc,Vc,s,cs=fresh(ctx_ids);o=RDX.read(m,s,Kc,Vc,cs,[]);o['S']=o['S'].tolist();o['d']=dist(t,NCH*CH+t);RES['reads'][f'S|cut|{t}']=o
            Kc,Vc,s,cs=fresh([rt.bos]+list(tails['S'][:W-1]));o=RDX.read(m,s,Kc,Vc,cs,[]);RES['reads']['S|r1check']=dict(S=o['S'].tolist())
            kv=(out/(f'cbo_s{seed}.json' if arm=='ISO1' else f'kvmulti_s{seed}.json')) if arm!='W0' else pathlib.Path(a.nat_ref)/f'kvmulti_s{seed}.json'
            if kv.exists():      # R1 check = old packing offsets AND the bf16 context of fresh() vs the fp32 stored R1 together (reported, not a pass / fail)
                j=json.load(open(kv));sr1=np.asarray(j['W0_R1'])[:NREAD]+(np.asarray(j['arms'][arm]['reads']['128']['dS1'])[:NREAD] if arm!='W0' else 0.0);RES['checks']['r1check_vs_stored_R1_max_abs (old packing offsets + bf16 context)']=float(np.abs(np.asarray(o['S'])-sr1).max())
            cs0=NCH*CH;Kw,Vw=win(cs0);o32=RES['reads']['S|ga|0'];o16=RDX.read(m,st0,Kw,Vw,cs0,[],fp32=False);RES['checks']['bf16_vs_fp32_read_t0_max_abs']=float(np.abs(np.asarray(o16['S'])-np.asarray(o32['S'])).max())
            mm32=rd.to_fp32(m);s32=to32_state(st0);row_ids,(ra,rb)=raw[0];eng={};pvs={}
            for r in (0,256,768,896):
                ctx=list(tails['S'][:r]);ch_=ctx+list(row_ids);ch_=ch_+[row_ids[-1]]*(CH-len(ch_));tg=np.asarray(ch_[1:]+[rt.eos],np.int32)
                with rt.mesh,jax.default_matmul_precision('highest'):
                    pref_e=L.prefix_masked(rt32.base,jnp.asarray(ch_,jnp.int32),jnp.asarray(Kw),jnp.asarray(Vw),jnp.int32(cs0),jnp.ones(W+CH,bool));lp_e=np.asarray(T.suffix_plain(mm32,s32,jnp.asarray(ch_,jnp.int32),jnp.asarray(tg),pref_e))
                single=RDX.read(m,st0,Kw,Vw,cs0,ctx,rows=[raw[0]]);eng[r]=float(abs(float(lp_e[r+ra:r+rb].sum())-float(single['S'][0])))      # the row written right after the r tail tokens, plain engine causal sliding mask (array index = position here)
                if r==896:continue      # capacity 128 < two rows: packed = alone by construction there; r = 768 holds 3 rows per chunk
                sub=[raw[i] for i in (17,40,95,130,201)];alone=[float(RDX.read(m,st0,Kw,Vw,cs0,ctx,rows=[x])['S'][0]) for x in sub];packed=RDX.read(m,st0,Kw,Vw,cs0,ctx,rows=sub)['S'];pvs[r]=float(np.abs(np.asarray(alone)-np.asarray(packed)).max())
            RES['checks']['engine_match_max_abs']=eng;RES['checks']['packed_vs_single_max_abs']=pvs
            # true append (r = 0, bf16 both sides): stream + row through rt.prefix (the engine's natural full-sequence prefix) and the plain suffix with the carried cache vs the new read in bf16 (reported)
            ch_=list(row_ids)+[row_ids[-1]]*(CH-len(row_ids));ids_ap=np.concatenate([ids0[:NCH*CH],np.asarray(ch_,np.int64)]);mk=np.zeros(len(ids_ap),bool);mk[:len(ids_ap)-1]=True;sq=rt.seq(ids_ap,mask=mk)
            with rt.mesh:
                pf=rt.prefix(rt.base,sq);c_=rt.chunk(sq,NCH);lp_a=np.asarray(T.suffix_plain(m,st0,c_.input_ids,c_.target_tokens,pf[NCH*CH:(NCH+1)*CH]))
            b16=RDX.read(m,st0,Kw,Vw,cs0,[],fp32=False,rows=[raw[0]]);RES['checks']['true_append_bf16_max_abs']=float(abs(float(lp_a[ra:rb].sum())-float(b16['S'][0])));del pf
            lg('  checks',{k:v for k,v in RES['checks'].items()})
        del Kh,Vh,pref;save()
    MESH.close();RES['sec']=time.monotonic()-t_all;save();ck=RES['checks']
    bad=[k for k,ok in (('engine_match_max_abs',all(v<=a.tol_engine for v in ck.get('engine_match_max_abs',{0:0}).values())),('packed_vs_single_max_abs',all(v<=a.tol_pack for v in ck.get('packed_vs_single_max_abs',{0:0}).values()))) if not ok]
    lg('wrote',fn,f'{RES["sec"]:.0f}s');assert not bad,('evict checks failed',bad,ck)
def selftest():
    import e55_run as R55;R55.lab()      # sys.path of the lab modules (packing needs ttt); XLA_FLAGS must contain --xla_gpu_deterministic_ops=true
    # suffix mask: window key j visible iff j >= p + 1; positions of a row after r context tokens
    p=np.array([0,1,2,3,5,6]);seg=np.array([-2,-2,-2,0,1,1]);M=suffix_mask_np(p,seg,Wn=8)
    assert M[0,:8].tolist()==[False]+[True]*7 and M[3,:8].tolist()==[False]*4+[True]*4 and M[5,:8].tolist()==[False]*7+[True]
    cur=M[:,8:];assert cur[3,:3].all() and cur[3,3] and not cur[3,4:].any() and cur[5,4] and cur[5,5] and cur[5,:3].all() and not cur[5,3] and not cur[0,1:].any()
    # prefix mask agrees with the suffix mask when the window is the previous Wn positions
    q=100+p;wp=100-8+np.arange(8);Mp=prefix_mask_np(q,seg,wp,Wn=8);assert (Mp==M).all()
    # a row at array offset 0 with r = 0: position mask == the plain causal sliding mask of the engine (array index = position)
    n=5;pz=np.arange(n);sz=np.zeros(n,int);Mz=suffix_mask_np(pz,sz,Wn=8);qi=np.arange(n)[:,None];kj=np.arange(-8,n)[None,:];eng=(qi>=kj)&(qi-kj<=7);assert (Mz==eng).all()
    # packing after r context tokens: chunk arrays keep the context first and rows after it
    raw=[(list(range(10,10+L)),(L-4,L-1)) for L in (12,9,15)];import packing as PK
    for r in (0,300,1000):
        ch,wh=PK.pack_rows(raw,CH-r)
        for pk in ch:
            ids,sg,pp=chunk_arrays(list(range(r)),pk);assert len(ids)==CH and (sg[:r]==-2).all() and (pp[:r]==np.arange(r)).all() and pp[r]==r
        assert all(r+b<=CH for c,a,b in wh)
    # the plan
    P,_=plan('NAT');assert P[('S','ga')][0]==0 and 8064 in P[('S','ga')] and 65536 in P[('S','na')] and 65536 not in P[('S','ga')] and len(P[('S','ga')])==22 and P[('B','ga')]==B_GRID
    P0,_=plan('W0');assert ('B','na') not in P0 and P0[('S','na')]==W0_NA
    print('e59_evict selftest ok: position masks (suffix = prefix, offset-0 row = engine causal sliding mask), packing after context, read plan')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--arm',default='NAT');ap_.add_argument('--out');ap_.add_argument('--smoke',action='store_true');ap_.add_argument('--tol-engine',type=float,default=0.05);ap_.add_argument('--tol-pack',type=float,default=0.02);ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--nat-ref',default='experiments/exp07_write_ladder/nat_pod');ap_.add_argument('--iso-ref',default='experiments/exp07_write_ladder/redo1/iso1');a=ap_.parse_args()
    selftest() if a.selftest else run(a)
