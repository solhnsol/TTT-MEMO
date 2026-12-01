"""Generation eval on saved ladder weights (job 1372 'geneval'; GPU; READ ONLY; new file; implementation thread 12/01; Hans 12/01 12:46 / 12:47 KST: a cheap auxiliary eval + a first-token hint condition). Same read setup as the R1 matched binding metric: context = BOS + SQuAD dev 8192 tokens (e55_run.out_tail_8192), question = the item prefix of the R1 row (e59_kvpos2.items2), fp32 weights, highest matmul precision. For each of the 16 read facts the answer is GREEDY-generated for exactly the token length of the gold place, after a hint of h gold tokens (h = 0, 1, 2; h >= the answer length is skipped). The generated answer (hint + completion) is classified as:
  correct (= the gold place) | other_read (= the place of another read fact; exposed in the stream; split into listed = among the 11 exposed wrong candidates of the item, and unlisted) | extra (= a place of the 16 extra facts; exposed, never asked) | unexposed (= one of the 4 never-exposed candidate places) | other.
Per arm and seed: the rates and correct - other_read ("binding" rate, the generation analogue of matched binding), at W0 and on the 128-exposure final weights of P0s / P1s (1348), P1d (1362), L2 / L2b / L2c (1366), ISO1 (1363 / 1366) and NAT (1371, if --srcs names it).
  python3 e59_geneval.py --seed 231 --out O --srcs 'ARM=PATTERN,...' [--hints 0,1,2]"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
NREAD=16
def classify(gen,gold,listed,unlisted,extra,unexp):
    g=tuple(gen)
    if g==tuple(gold):return 'correct'
    if g in listed:return 'other_read_listed'
    if g in unlisted:return 'other_read_unlisted'
    if g in extra:return 'extra'
    if g in unexp:return 'unexposed'
    return 'other'
def summarize(cls):
    n=len(cls);c={k:sum(1 for x in cls if x==k)/n for k in ('correct','other_read_listed','other_read_unlisted','extra','unexposed','other')}
    c['other_read']=c['other_read_listed']+c['other_read_unlisted'];c['binding']=c['correct']-c['other_read'];return c
def selftest():
    L={(5,6)};U={(7,8)};X={(9,1)};Q={(3,3)}
    assert classify([1,2],[1,2],L,U,X,Q)=='correct' and classify([5,6],[1,2],L,U,X,Q)=='other_read_listed' and classify([7,8],[1,2],L,U,X,Q)=='other_read_unlisted' and classify([9,1],[1,2],L,U,X,Q)=='extra' and classify([3,3],[1,2],L,U,X,Q)=='unexposed' and classify([4,4],[1,2],L,U,X,Q)=='other'
    s=summarize(['correct','other_read_listed','other','correct']);assert abs(s['binding']-0.25)<1e-12 and abs(s['correct']-0.5)<1e-12
    print('e59_geneval selftest ok: classification, rates')
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU smoke only (no cudnn)
    import e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U
    from e59_kvpos2 import items2,NEXP
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);t_all=time.monotonic()
    U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX)
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);NC=G.NCAND;tok=rt.tok
    tail=list(R55.out_tail_8192(LD,tok,rt.bos,R55.forbid_list(w)))
    with rt32.mesh,jax.default_matmul_precision('highest'):T_=LD._TailCtx(rt32,tail)
    # per read item: prefix ids, gold tokens, candidate token sets
    Q=[]
    for i in range(NREAD):
        rows=raw[i*NC:(i+1)*NC];ids0,(a0,b0)=rows[items[i]['gold_idx']];pre=list(ids0[:a0+1]);cand=[tuple(r[0][r[1][0]+1:r[1][1]+1]) for r in rows]
        assert all(list(r[0][:r[1][0]+1])==pre for r in rows),'candidate rows must share the prefix'
        Q.append(dict(pre=pre,gold=cand[items[i]['gold_idx']],cands=cand,cand_fact=items[i]['cand_fact']))
    golds=[q['gold'] for q in Q];enc_=lambda t:tuple(LD.stage2.enc(tok,' '+t).ids)
    extra={enc_(f['P']) for f in w['facts'] if f['id']>=NREAD}
    for i,q in enumerate(Q):
        q['listed']={c for c,fid in zip(q['cands'],q['cand_fact']) if fid>=0 and c!=q['gold']};q['unlisted']={golds[j] for j in range(NREAD) if j!=i}-q['listed'];q['unexp']={c for c,fid in zip(q['cands'],q['cand_fact']) if fid<0}
    W=int(rt32.cfg.model.sliding_window_size);TL=len(tail)
    @eqx.filter_jit
    def prefix_h(m,ids_,pos_,mask_):
        PS.PACK_PRE['mask']=mask_
        try:
            seq=Batch(input_ids=ids_,target_tokens=ids_,loss_masks=jnp.ones_like(ids_,dtype=bool),position_ids=pos_)
            return m.language_model.prefix_call(m.language_model.model.h.prefix_blocks,m.language_model.wte_call(ids_),PS._clone(rt32.state_prefix),seq).last_hidden_state
        finally:PS.PACK_PRE.clear()
    @eqx.filter_jit
    def argmax_packed(m,st,ids_,tg_,mk_,pref_,seg_,loc_):
        def one(i,t,k,p,s,l):
            PS.PACK_SUF['seg']=s;PS.PACK_SUF['loc']=l
            try:return jnp.argmax(m.language_model.suffix_call(prefix_outputs=p,state=st,seq=Batch(input_ids=i,target_tokens=t,loss_masks=k)).logits.astype(jnp.float32),axis=-1)
            finally:PS.PACK_SUF.clear()
        return jax.vmap(one)(ids_,tg_,mk_,pref_,seg_,loc_)
    def next_tokens(m32,st,seqs):
        """greedy next token after each sequence (same packed read as R1: tail prefix outputs, per-row segments, tail suffix state)"""
        pad=int(seqs[0][-1]);rows=[(list(s_)+[pad],(len(s_)-1,len(s_))) for s_ in seqs];chunks,where=PS.pack_rows(rows,1024);n=len(chunks);padn=(-n)%2
        ids=np.stack([c[0] for c in chunks]+[chunks[-1][0]]*padn);seg=np.stack([c[1] for c in chunks]+[chunks[-1][1]]*padn);loc=np.stack([c[2] for c in chunks]+[chunks[-1][2]]*padn);pref=[]
        with rt32.mesh,jax.default_matmul_precision('highest'):
            for j in range(ids.shape[0]):
                full=np.concatenate([np.asarray(tail,np.int32),ids[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+loc[j]]);sf=np.concatenate([np.full(TL,-2,np.int32),seg[j]])
                pref.append(prefix_h(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(PS.prefix_mask(sf,W)))[TL:])
            pref=jnp.stack(pref);sq=[rt32.seq(list(x)) for x in ids];tg=jnp.stack([q.target_tokens for q in sq]);mk=jnp.stack([q.loss_masks for q in sq]);outs=[]
            for g in range(0,ids.shape[0],2):outs.append(np.asarray(argmax_packed(m32,st,jnp.asarray(ids[g:g+2]),tg[g:g+2],mk[g:g+2],pref[g:g+2],jnp.asarray(seg[g:g+2]),jnp.asarray(loc[g:g+2]))))
        am=np.concatenate(outs);return [int(am[c,a_]) for c,a_,b_ in where]
    HINTS=[int(x) for x in a.hints.split(',')]
    def evaluate(m):
        m32=rd.to_fp32(m)
        with rt32.mesh:
            st=PS._clone(rt32.state_suffix)
            for j in range(TL//1024):st,_=rt32.chunk_logp(m32,st,rt32.chunk(T_._tail_seq,j),T_._tail_pref[j*1024:(j+1)*1024])
        res={}
        for h in HINTS:
            act=[i for i,q in enumerate(Q) if h<len(q['gold'])];gen={i:list(Q[i]['gold'][:h]) for i in act}
            for step in range(max((len(Q[i]['gold'])-h for i in act),default=0)):
                todo=[i for i in act if len(gen[i])<len(Q[i]['gold'])]
                if not todo:break
                nx=next_tokens(m32,st,[Q[i]['pre']+gen[i] for i in todo])
                for i,t in zip(todo,nx):gen[i].append(t)
            cls={i:classify(gen[i],Q[i]['gold'],Q[i]['listed'],Q[i]['unlisted'],extra,Q[i]['unexp']) for i in act}
            res[str(h)]=dict(n_items=len(act),gen={str(i):gen[i] for i in act},cls={str(i):cls[i] for i in act},rates=summarize(list(cls.values())) if act else None)
        del m32;return res
    RES=dict(seed=seed,hints=HINTS,gold={str(i):list(q['gold']) for i,q in enumerate(Q)},n_extra=len(extra),W0=evaluate(rt.base),arms={},args=vars(a));lg(f'seed {seed} W0:',{h:RES['W0'][h]['rates'] for h in RES['W0']})
    SRC={x.split('=')[0]:x.split('=')[1] for x in a.srcs.split(',')} if a.srcs else {}
    for arm,pat in SRC.items():
        p=ROOT/pat.format(seed=seed)
        if not p.exists():lg(f'seed {seed} {arm}: source missing {p}, skipped');continue
        sj=json.load(open(p));fs=sj['arms'][arm]['reads'][str(a.final_e)]['final_state'];sf=pathlib.Path(fs['_file']);sf=sf if sf.is_absolute() and sf.exists() else ROOT/(str(sf).split('TTT-MEMO/',1)[-1] if sf.is_absolute() else sf);assert sf.exists(),('state file not found',fs['_file'],sf);m=rd.load_state(sf,fs['_hash']);t0=time.monotonic();RES['arms'][arm]=evaluate(m);del m      # state path: relative (server runs) and absolute pod paths both resolve under ROOT
        lg(f'seed {seed} {arm} ({time.monotonic()-t0:.0f}s):',{h:{k:round(v,3) for k,v in RES['arms'][arm][h]['rates'].items()} for h in RES['arms'][arm] if RES['arms'][arm][h]['rates']})
        json.dump(RES,open(out/f'geneval_s{seed}.json','w'))
    json.dump(RES,open(out/f'geneval_s{seed}.json','w'));lg('wrote',out/f'geneval_s{seed}.json',f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--srcs',default='');ap_.add_argument('--hints',default='0,1,2');ap_.add_argument('--final-e',type=int,default=128);ap_.add_argument('--selftest',action='store_true');a=ap_.parse_args()
    selftest() if a.selftest else run(a)
