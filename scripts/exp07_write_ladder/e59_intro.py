"""Intro curve: NAT vs ISO read after 8 chunks of plain background TTT (job 1378 'intro' = E59 [S0504-INTROREAD-R4]; Hans 12/05 KST; GPU; NEW file, no existing file is changed; implementation thread 12/05; EXPLORATORY: seeds and main metric fixed before the results, every run reported).
PHASE 1 (the fact writing) is the UNCHANGED code of the stored runs, called from here: NAT = e59_kvmulti.run exactly as e59_nat.py calls it (job 1371), ISO1 = e59_cbo.run --arms ISO1 (jobs 1363 / 1366). This file only listens: it taps the R1 read that those scripts do at every exposure point (packing.Packed.r1 on the neutral 8192-token SQuAD tail), the weights handed to it (Reader55.to_fp32), and, for NAT, the natural prefix K,V record and the carried suffix state of the stream (Iso55.record / read_state). At every tapped read the R1 scores are compared with the stored run of the same seed (reference json); the run STOPS when they are not identical (--tol, default 0).
PHASE 2, at exposures 8, 16, 32, 64, 96, 128 (a COPY of the weights; the main stream goes on untouched):
  ctx   the R1 read itself = background as context only (the stored number);
  bg    8 chunks of plain TTT (nothing hidden, loss on every token, the engine's clipped SGD step, same lr) on the SAME 8192 SQuAD tokens that R1 uses as its context, then the R1 read with the new weights (the R1 machinery recomputes the 8-chunk context with the weights that are read, so the two reads differ only in the weights).
  Window at the start of the 8 chunks: NAT = the natural carried window of the stream (prefix K,V of the last 8 stream chunks, the carried suffix state; the tail continues the stream at the next positions); ISO1 and W0 = empty window (fresh state, positions from 0).
At the LAST exposure (128) also: NAT with the empty window (bg0), the same two reads with 8 chunks of STREAM-LIKE background (the unused half of the world's background pool, no fact sentence; tail of 8192 tokens) = ctxS / bgS (and bgS0 for NAT), and the weights after the SQuAD TTT are saved (generation eval with e59_geneval.py). W0 gets the same reads once (empty window).
Stored per read: the full 16 x 16 candidate scores (12 exposed + 4 never exposed), raw. Per background chunk: CE before the step, gradient norm, clip coefficient, update norm.
Built-in checks: (a) reference identity (above); (b) the empty-window TTT of this file on the first stream chunks from W0 reproduces the engine's own NAT steps (gradient norm, CE) and (c) the natural-window TTT continued over the NEXT stream chunks after the first exposure point reproduces the engine's next steps (NAT only) -> both within --step-tol.
  python3 e59_intro.py --seed 231 --arm NAT|ISO1 --out O --ref REF_JSON [--nch 128] [--points 8,16,32,64,96,128] [--tol 0] | --selftest"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8;WIN=NW*CH;NREAD=16
EXPO={'NAT':'8,16,32,64,96,128','ISO1':'8,16,32,48,64,80,96,112,128'}      # the read points of the stored runs (1371 / 1363, 1366)
def nat_stack_mask(kk):
    """stacked natural mask of e59_grid.prefix_dual for chunk index kk: base rows natural, the unused second copy sees only itself"""
    import e59_grid as GR
    M=np.zeros((2*CH,WIN+2*CH),bool);M[:CH,:WIN+CH]=GR.nat_mask(kk);M[CH+np.arange(CH),WIN+CH+np.arange(CH)]=True;return M
def selftest():
    import e59_grid as GR
    for kk in (0,3,8,130):
        M=nat_stack_mask(kk);assert np.array_equal(M[:CH,:WIN+CH],GR.nat_mask(kk)) and not M[:CH,WIN+CH:].any() and M[CH:].sum()==CH
    assert EXPO['NAT'].split(',')[-1]=='128' and set('8,16,32,64,96,128'.split(','))<=set(EXPO['ISO1'].split(','))
    print('e59_intro selftest ok: natural stacked mask, read points')
def main(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':os.environ['E59_CPU_TEST']='1'      # e59_kvmulti: xla attention on CPU (checks only)
    import e55_run as R55,e55_read as R,e55_gpu as RG,e55_iso as ISO,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_grid as GR
    from e59_kvpos2 import items2
    lg=lambda *x:print(*x,flush=True);seed=a.seed;arm=a.arm;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);t_all=time.monotonic()
    expo=[int(x) for x in (a.expo or EXPO[arm]).split(',')];POINTS=[int(x) for x in a.points.split(',')];LASTP=max(POINTS);assert set(POINTS)<=set(expo) and LASTP==max(expo)==a.nch,('points must be read points of the stored run and end at nch',POINTS,expo,a.nch)
    REF=json.load(open(a.ref)) if a.ref else None;ref_arm={'NAT':'NAT','ISO1':'ISO1'}[arm]
    if REF is not None:assert REF['seed']==seed and ref_arm in REF['arms'],('reference file does not hold this seed / arm',a.ref)
    fn=out/f'intro_{arm}_s{seed}.json'
    RES=dict(seed=seed,arm=arm,nch=a.nch,expo=expo,points=POINTS,ref=a.ref,tol=a.tol,W0={},reads={},ttt={},checks={'ref_max_abs':{}},arms={},args=vars(a))
    ST={'n':0,'busy':False};T={}
    # ---------------- taps (listen only)
    ORIG_FP32=RG.Reader55.to_fp32
    def tap_fp32(self,m):
        if not ST['busy']:ST['m']=m;ST['rd']=self
        return ORIG_FP32(self,m)
    RG.Reader55.to_fp32=tap_fp32
    _init=ISO.Iso55.__init__
    def init(self,*aa,**kk):
        _init(self,*aa,**kk);rec0=self.record;rs0=self.read_state
        def record(ids,progress=None):
            r=rec0(ids);ST['rec']=(r[0],r[1]);return r
        def read_state(m,st,c,pref_):
            r=rs0(m,st,c,pref_);ST['st']=r;return r
        self.record=record;self.read_state=read_state
    ISO.Iso55.__init__=init
    def tools(rd):
        """built at the first tapped read (the W0 read): jitted natural forward / write step of e59_grid, the tails, the Packed reader of the stream-background tail"""
        LD,s3,C=R55.lab();rt=rd.rt;rt32=rd.rt32;GR.install();GD=GR.GD
        from ttt.model.data import Batch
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
        def loss_single(mm,st,c,pref,kmask,wt):
            S3SUF['kmask']=kmask
            try:o=mm.language_model.suffix_call(prefix_outputs=pref,state=st,seq=c)
            finally:S3SUF.clear()
            lgt=o.logits.astype(jnp.float32);nll=jax.scipy.special.logsumexp(lgt,axis=-1)-jnp.take_along_axis(lgt,c.target_tokens[:,None],axis=-1)[:,0];return jnp.sum(wt*nll),(nll,o.new_state)
        @eqx.filter_jit
        def grad_single(m,st,c,pref,kmask,wt):
            (_l,(nll,ns)),g=eqx.filter_value_and_grad(loss_single,has_aux=True)(m,st,c,pref,kmask,wt);return g.inner_parameters(),nll,ns
        L=ISO.Iso55(rt,save_dir=out/'states'/f's{seed}_{arm}',canary=None);cfg=rt.cfg.model;nl=int(jax.tree_util.tree_leaves(rt.base.language_model.model.h.prefix_blocks)[0].shape[0]);nh=int(cfg.num_attention_heads);hd=int(cfg.hidden_size)//nh
        dt=rt.base.language_model.wte_call(jnp.zeros(2,jnp.int32)).dtype;zeros=lambda:jnp.zeros((nl,WIN,nh,hd),dt);ones=jnp.ones(WIN+CH,bool);st_all=LD.clone_state(rt.state_all)
        def ttt(m,ids,n,start,window=None,state=None,tag=''):
            """n chunks of plain TTT on ids (n*CH tokens) from weights m; start = chunk index of the first chunk (0 with an empty window); window = (K,V) natural prefix window of chunk `start` or None (empty); state = carried suffix state or None (fresh) -> (weights, per-chunk log)"""
            ids=np.asarray(ids)[:n*CH];assert len(ids)==n*CH;mask=np.zeros(n*CH,bool);mask[:n*CH-1]=True;seq=rt.seq(ids,mask=mask);Kw,Vw=window if window is not None else (zeros(),zeros());st=state if state is not None else LD.clone_state(rt.state_suffix);log=[]
            with rt.mesh:
                for j in range(n):
                    kk=start+j;ids_j=jnp.asarray(ids[j*CH:(j+1)*CH],dtype=jnp.int32);h,Ks,Vs=prefix_dual(rt.base,jnp.concatenate([ids_j,ids_j]),Kw,Vw,jnp.int32(kk*CH),jnp.asarray(nat_stack_mask(kk)))
                    Kw=jnp.concatenate([Kw[:,CH:],Ks.astype(dt)],axis=1);Vw=jnp.concatenate([Vw[:,CH:],Vs.astype(dt)],axis=1)
                    c=rt.chunk(seq,j);valid=np.asarray(c.loss_masks,np.float32);g,nll,st=grad_single(m,st,c,h[:CH],ones,jnp.asarray(valid/valid.sum()));newp,gn,coef=L.sgd_apply(m,st_all,g);del g;un=L.norm_between(newp,m);m=L.set_inner(m,newp)
                    log.append(dict(j=j,chunk_index=kk,ce=float((np.asarray(nll,np.float32)*valid).sum()/valid.sum()),gnorm=float(gn),coef=float(coef),update_norm=un))
            return m,log
        # tails: the SQuAD tail of R1 (taken from the Packed object that the stored code built) and 8 chunks of stream-like background from the unused half of the world's pool
        cell=U.CELL;ci=OR.register_cell(cell);enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);ids0=np.asarray(R55.streams(w,enc)['A'][0],np.int64)
        bg=G.default_bg_pool(seed,enc,G.reference_grams(enc,ROOT),books=G.cell_books(cell));half=len(bg)//2;units=G.make_units(bg[half:],enc,w['sep']);bgt=np.asarray([t for c in G.bg_stream(NW,enc,units,seed,w['sep']) for t in c['ids']],np.int64);assert len(bgt)==WIN
        grams=lambda x,n=12:{tuple(x[i:i+n]) for i in range(0,len(x)-n+1)};ov=len(grams(bgt.tolist())&grams(ids0.tolist()));assert ov==0,('the stream-background tail shares text with the stream',ov)
        T.update(LD=LD,rt=rt,rt32=rt32,L=L,ttt=ttt,ids0=ids0,bgt=bgt,w=w,enc=enc);return T
    def r1(P,m):
        """R1 read of weights m (bf16 model) through the stored machinery, without tapping"""
        ST['busy']=True
        try:
            with jax.default_matmul_precision('highest'):return np.asarray(ORIG_R1(P,ORIG_FP32(ST['rd'],m))).reshape(-1,T['NC'])[:NREAD]
        finally:ST['busy']=False
    def save():json.dump(RES,open(fn,'w'),default=float)
    def stop(msg):
        RES['stopped']=msg;save();lg('INTRO STOP:',msg);os._exit(3)
    def on_read(P,S16):
        idx=ST['n'];ST['n']+=1;m=ST['m']
        if idx==0:
            tools(ST['rd']);LD=T['LD'];rt=T['rt'];rt32=T['rt32'];T['P']=P;T['NC']=int(S16.shape[1]);T['tail']=np.asarray(P.T.tail_ids,np.int64);assert len(T['tail'])==WIN and S16.shape[0]>=NREAD
            RES['W0']['ctx']=S16[:NREAD].tolist();T['W0S']=S16[:NREAD].copy()
            if REF is not None:
                d=float(np.abs(T['W0S']-np.asarray(REF['W0_R1'])).max());RES['checks']['ref_max_abs']['W0']=d;lg(f'  intro check W0 R1 vs reference: max abs {d:.3e}')
                if d>a.tol:stop(f'W0 R1 scores differ from the reference ({d})')
            t0=time.monotonic();m2,log=T['ttt'](m,T['tail'],NW,0);RES['ttt']['W0|bg']=log;RES['W0']['bg']=r1(P,m2).tolist();del m2
            # check (b): the empty-window TTT of this file on the first stream chunks = the engine's own NAT steps (compared after phase 1)
            _m,log=T['ttt'](m,T['ids0'],a.nchk,0);RES['checks']['ttt_stream_first_chunks']=log;del _m
            # stream-background tail: its own Packed reader over the same rows
            UX=G.fresh_places(T['w'],T['enc'],4);G.build_items=lambda ww:items2(ww,UX);items=R.plan(T['w'],T['enc'])['items'];raw=R55.rows_for(LD,rt,items)
            with rt32.mesh,jax.default_matmul_precision('highest'):PS_=LD.packing.Packed(LD._TailCtx(rt32,[int(t) for t in T['bgt']]),raw,GP=2)
            assert np.array_equal(np.asarray(PS_.ids),np.asarray(P.ids)) and PS_.where==P.where,'the rows of the stream-background reader differ from the R1 rows';T['PS']=PS_
            RES['W0']['ctxS']=r1(PS_,m).tolist();m2,log=T['ttt'](m,T['bgt'],NW,0);RES['ttt']['W0|bgS']=log;RES['W0']['bgS']=r1(PS_,m2).tolist();del m2
            lg(f'  intro W0: bg / bgS TTT and reads {time.monotonic()-t0:.0f}s; W0 bg-TTT CE {[round(x["ce"],3) for x in RES["ttt"]["W0|bg"]]}');save();return
        e=expo[idx-1] if idx-1<len(expo) else None
        if e is None:return
        if REF is not None and str(e) in REF['arms'][ref_arm]['reads']:
            d=float(np.abs((S16[:NREAD]-T['W0S'])-np.asarray(REF['arms'][ref_arm]['reads'][str(e)]['dS1'])).max());RES['checks']['ref_max_abs'][str(e)]=d;lg(f'  intro check {arm} e{e} R1 vs reference: max abs {d:.3e}')
            if d>a.tol:stop(f'{arm} e{e}: R1 scores differ from the reference ({d}); phase 1 is not the stored run')
        if e not in POINTS:return
        t0=time.monotonic();P=T['P'];rd_={'ctx':S16[:NREAD].tolist()};nat=arm=='NAT'
        def window():
            Kh,Vh=ST['rec'];return T['L'].ctx_kv(Kh,Vh,e),ST['st']
        def run(tail,natural,key):
            if natural:(Kw,Vw),st=window();m2,log=T['ttt'](m,tail,NW,e,window=(Kw,Vw),state=st)
            else:m2,log=T['ttt'](m,tail,NW,0)
            RES['ttt'][f'{e}|{key}']=log;return m2
        m2=run(T['tail'],nat,'bg');rd_['bg']=r1(P,m2).tolist()
        if e==LASTP:
            T['L'].save_dir=out/'states'/f's{seed}_{arm}';RES['arms'][arm+'bg']={'reads':{str(e):{'final_state':T['L'].save_state(m2,name=f'final_{arm}bg_s{seed}.npz'),'dS1':(np.asarray(rd_['bg'])-T['W0S']).tolist()}}}
        del m2
        if e==LASTP:
            if nat:
                m2=run(T['tail'],False,'bg0');rd_['bg0']=r1(P,m2).tolist();RES['arms'][arm+'bg0']={'reads':{str(e):{'final_state':T['L'].save_state(m2,name=f'final_{arm}bg0_s{seed}.npz'),'dS1':(np.asarray(rd_['bg0'])-T['W0S']).tolist()}}};del m2
            PS_=T['PS'];rd_['ctxS']=r1(PS_,m).tolist();m2=run(T['bgt'],nat,'bgS');rd_['bgS']=r1(PS_,m2).tolist();del m2
            if nat:m2=run(T['bgt'],False,'bgS0');rd_['bgS0']=r1(PS_,m2).tolist();del m2
        if nat and 'ttt_stream_next_chunks' not in RES['checks'] and e+a.nchk<=a.nch:      # check (c): natural-window continuation over the next stream chunks = the engine's next steps
            (Kw,Vw),st=window();_m,log=T['ttt'](m,T['ids0'][e*CH:(e+a.nchk)*CH],a.nchk,e,window=(Kw,Vw),state=st);RES['checks']['ttt_stream_next_chunks']=dict(e=e,log=log);del _m
        RES['reads'][str(e)]=rd_;save();lg(f'  intro {arm} e{e}: reads {list(rd_)} ({time.monotonic()-t0:.0f}s); bg-TTT CE {[round(x["ce"],3) for x in RES["ttt"][f"{e}|bg"]]} coef {[round(x["coef"],2) for x in RES["ttt"][f"{e}|bg"]]}')
    LD,_s3,_C=R55.lab();ORIG_R1=LD.packing.Packed.r1
    def tap_r1(self,m32):
        S=ORIG_R1(self,m32)
        if not ST['busy'] and len(self.T.tail_ids)==WIN:on_read(self,np.asarray(S).reshape(-1,G.NCAND))
        return S
    LD.packing.Packed.r1=tap_r1
    # ---------------- phase 1: the stored code, unchanged
    p1=out/'phase1'/arm;p1.mkdir(parents=True,exist_ok=True)
    if arm=='NAT':
        import e59_kvmulti as KV,e59_kvpos2 as KP
        KP.CONDS['NAT']=('nat','NAT');KV.ARMS={'NAT':'NAT'};KV.run(argparse.Namespace(seed=seed,out=str(p1),nch=a.nch,expo=','.join(map(str,expo)),save_final=False,selftest=False));steps=json.load(open(p1/f'kvmulti_s{seed}.json'))['arms']['NAT']['steps'];eng=[dict(gnorm=s['gnorm'],ce=s['ce']) for s in steps]
    else:
        import e59_cbo as CB
        CB.run(argparse.Namespace(seed=seed,out=str(p1),nch=a.nch,expo=','.join(map(str,expo)),save_final=False,selftest=False,check=False,arms='ISO1',base_dir='experiments/exp07_write_ladder/kvmulti'));eng=None
    # ---------------- checks after phase 1
    missing=[e for e in POINTS if str(e) not in RES['reads']];assert not missing,('exposure points without a tapped read',missing)
    rel=lambda x,y:abs(x-y)/max(abs(y),1e-30);CK=RES['checks']
    if eng is not None:
        b=CK['ttt_stream_first_chunks'];CK['first_chunks_gnorm_rel']=[rel(b[j]['gnorm'],eng[j]['gnorm']) for j in range(len(b))];CK['first_chunks_ce_abs']=[abs(b[j]['ce']-eng[j]['ce']) for j in range(len(b))]
        if 'ttt_stream_next_chunks' in CK:c=CK['ttt_stream_next_chunks'];CK['next_chunks_gnorm_rel']=[rel(c['log'][j]['gnorm'],eng[c['e']+j]['gnorm']) for j in range(len(c['log']))];CK['next_chunks_ce_abs']=[abs(c['log'][j]['ce']-eng[c['e']+j]['ce']) for j in range(len(c['log']))]
    RES['sec']=time.monotonic()-t_all;save();lg('INTRO CHECKS',{k:v for k,v in CK.items() if k not in ('ttt_stream_first_chunks','ttt_stream_next_chunks')})
    if eng is not None:
        bad=[k for k in ('first_chunks_gnorm_rel','next_chunks_gnorm_rel','first_chunks_ce_abs','next_chunks_ce_abs') if k in CK and max(CK[k])>a.step_tol]
        assert not bad,('the TTT of this file does not reproduce the engine steps',bad,CK)
    lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--arm',default='NAT');ap_.add_argument('--out');ap_.add_argument('--ref',default='');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--expo',default='');ap_.add_argument('--points',default='8,16,32,64,96,128');ap_.add_argument('--tol',type=float,default=0.0);ap_.add_argument('--step-tol',type=float,default=0.02);ap_.add_argument('--nchk',type=int,default=2);ap_.add_argument('--selftest',action='store_true');a=ap_.parse_args()
    selftest() if a.selftest else main(a)
