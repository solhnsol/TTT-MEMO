"""Qwen3-4B U12 clean re-read with the FIRST CONTEXT CHUNK HIDDEN (job 1393 'qwen_hideread', E59 [S1216-QWENHIDE]; Hans 12/17 KST card "가림 재읽기 실행"; GPU, reads only, no write; NEW file, nothing existing is changed; implementation thread 12/17; descriptive, no threshold).
Weights: W0 (the base model, fast weights at their start values) and the stored final fast weights of jobs 1379 / 1390 (experiments/exp09_qwen_ttt/grid/states/final_<arm>_s<seed>.pt, arms NAT, V2F, V3F; the sha256 of every loaded state is checked against final_state._hash of the stored json), seeds 231-238.
Reads = the 'clean' / 'pair' extras of e59_qwen_grid.py (lines 178-188, the same code copied: context = stream chunks 120..127 encoded under the clean rule, rows scored one by one, fp32 readout):
  R8c / R8b           as stored (first context chunk visible) -> REPRODUCTION of the stored values (max |new - stored| per arm and seed);
  R8cH / R8bH         the same with the first context chunk hidden from every question row (as E2E job 1387 / e59_cleanread.py --hide-first: the question sees chunks 121..127);
  P2 / P2b            the stored pair reads (already hide the first chunk) -> reproduction.
  python3 e59_qwen_hideread.py --states DIR --stored-dirs D1,D2 --seeds 231,...,238 --arms W0,NAT,V2F,V3F --out O <the job 1379 COMMON arguments> | --selftest"""
import sys,json,time,hashlib,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'exp07_write_ladder'));sys.path.insert(0,str(HERE.parent/'exp07_write_ladder'/'e57'))
import numpy as np
import e59_qwen_grid as QG
CH=QG.CH;NW=QG.NW;NREAD=QG.NREAD;NC=QG.NC
def state_hash(st):
    h=hashlib.sha256()
    for n in sorted(st):h.update(st[n].numpy().tobytes())
    return h.hexdigest()
def stored_json(dirs,arm,seed):
    for d in dirs:
        p=Path(d)/f'e59qg_{arm}_s{seed}.json'
        if p.exists():return p
    raise FileNotFoundError((arm,seed,dirs))
def run(a):
    import torch
    from transformers import DynamicCache
    import qwen_runtime as QR,e59_cleanread as CR,e59_nametest as NT
    from qwen_runtime import parts
    if a.threads:torch.set_num_threads(a.threads)
    E,QL2=QG.get_E();QL2.OPT.update(slide_read=False,slide_write=False,nv7=True,sqs=True);CB=E.CB
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);dev,mdir,tok,bos,model,lcfg=E.QL.build(a);assert a.chunk==CH and a.window_chunks==NW
    rd={'bf16':None,'fp32':torch.float32}[a.readout_dtype] if not a.tiny else None;init=QR.lora_state(model);dec,head=parts(model);lg=lambda *x:print(*x,flush=True);pad=tok.token_to_id('<|endoftext|>')
    class reading:
        def __enter__(s):
            s.was=model.training;model.eval();s.orig=None
            if rd is not None:s.orig=next(p.dtype for n,p in model.named_parameters() if not QR.is_lora(n));QR.cast_base_(model,rd)
        def __exit__(s,*x):
            if s.orig is not None:QR.cast_base_(model,s.orig)
            model.train(s.was)
    HK={'mask':None}
    def _hook(mod,args,kwargs):
        if HK['mask'] is None:return None
        kwargs=dict(kwargs);kwargs['attention_mask']=HK['mask'];return args,kwargs
    hooks=[l.self_attn.register_forward_pre_hook(_hook,with_kwargs=True) for l in dec.layers]
    def fwd(ids,pos,cache,mask,use_cache=True):
        HK['mask']=mask
        try:return dec(input_ids=ids,position_ids=pos,past_key_values=cache,use_cache=use_cache).last_hidden_state
        finally:HK['mask']=None
    @torch.no_grad()
    def enc_ctx(ids,cmask=None):
        x=torch.tensor(ids,dtype=torch.long,device=dev)[None];T=x.shape[1];cache=DynamicCache();fwd(x,torch.arange(T,device=dev)[None],cache,None if cmask is None else torch.from_numpy(cmask).to(dev)[None,None]);return [(l.keys,l.values) for l in cache.layers],T
    @torch.no_grad()
    def score(kv,T,rws,vis=None,batch=None):
        batch=batch or a.readout_batch;res=[]
        for g0 in range(0,len(rws),batch):
            grp=rws[g0:g0+batch];B=len(grp);L=max(len(r[0]) for r in grp);ids=torch.full((B,L),pad,dtype=torch.long,device=dev)
            for i,(x,_) in enumerate(grp):ids[i,:len(x)]=torch.tensor(x,dtype=torch.long,device=dev)
            qi=(T+torch.arange(L,device=dev))[:,None];kj=torch.arange(T+L,device=dev)[None,:];m=(kj<=qi)
            m=m[None].expand(B,L,T+L).clone()
            if vis is not None:
                v=torch.from_numpy(np.stack(vis[g0:g0+batch])).to(dev);m[:,:,:T]&=v[:,None,:]
            cache=DynamicCache(ddp_cache_data=[(k_.expand(B,-1,-1,-1),v_.expand(B,-1,-1,-1)) for k_,v_ in kv]);hs=fwd(ids,(T+torch.arange(L,device=dev))[None].expand(B,L),cache,m[:,None])
            for i,(x,(a_,b_)) in enumerate(grp):
                lp=head(hs[i,a_-1:b_-1]).float().log_softmax(-1);t=torch.tensor(x[a_:b_],dtype=torch.long,device=dev);res.append(float(lp.gather(1,t[:,None]).double().sum()))
            del hs,cache
        return res
    reads=[int(x) for x in a.reads.split(',')];SUM=[]
    for seed in [int(x) for x in a.seeds.split(',')]:
        tf=QR.tokenizer_file(mdir);enc,w,stream,sha,items=CB.build_world(tf,seed,a.cell,reads);rows,nt=CB.item_rows(tok,items);assert len(rows)==NREAD*NC
        nch=len(stream)//CH if not a.max_chunks else a.max_chunks;stream=stream[:nch*CH];chunks=w['chunks']
        KL=nch-1;cc=CR.ctx_chunks(KL);TL=len(cc)*CH;real=[int(t) for t in stream[cc[0]*CH:(cc[-1]+1)*CH]];sid,fid=CR.tail_tables(chunks,KL);causal=np.tril(np.ones((TL,TL),bool));CLEAN=causal&CR.clean_tail(sid);FIRST=(np.arange(TL)<CH) if len(cc)==NW else np.zeros(TL,bool)
        assert FIRST.any(),'the context must hold the full 8-chunk window'
        PAIRS=NT.pairs_of(items);cand_fact=[it['cand_fact'] for it in items]
        for arm in a.arms.split(','):
            fn=out/f'e59qh_{arm}_s{seed}.json'
            if fn.exists() and not a.rerun:lg('exists',fn);continue
            t0=time.monotonic();sj=stored_json(a.stored_dirs.split(','),arm,seed);S=json.load(open(sj))
            assert S['meta']['stream_sha']==sha and S['meta']['cand_fact']==cand_fact and [list(p) for p in S['pairs']]==[list(p) for p in PAIRS],('world / candidates / pairs differ from the stored run',arm,seed)
            if arm=='W0':st=init;hsh=None
            else:
                sf=Path(a.states)/f'final_{arm}_s{seed}.pt';st=torch.load(sf,map_location='cpu');hsh=state_hash(st);assert hsh==S['final_state']['_hash'],('stored final weights differ from the run',arm,seed,hsh)
            QR.load_lora_state_(model,st);tl=time.monotonic()-t0
            with reading():
                kv,T=enc_ctx(real,CLEAN)
                vc=[fid!=(i//NC) for i in range(len(rows))];vb=[fid<0]*len(rows)
                R={'R8c':score(kv,T,rows,vc),'R8b':score(kv,T,rows,vb),'R8cH':score(kv,T,rows,[v&~FIRST for v in vc]),'R8bH':score(kv,T,rows,[v&~FIRST for v in vb])}
                R={k:np.asarray(v).reshape(NREAD,NC).tolist() for k,v in R.items()}
                prw=[rows[f*NC+c] for f,j,g in PAIRS for c in (0,j)];v2=[~((fid==f)|(fid==g)|FIRST) for f,j,g in PAIRS for _ in (0,1)];vp=[~((fid>=0)|FIRST)]*len(prw)
                P={'P2':np.asarray(score(kv,T,prw,v2)).reshape(len(PAIRS),2).tolist(),'P2b':np.asarray(score(kv,T,prw,vp)).reshape(len(PAIRS),2).tolist()};del kv
            sc,sp=S['extra']['clean'],S['extra']['pair'];dif={k:float(np.abs(np.asarray(R[k])-np.asarray(sc[k])).max()) for k in ('R8c','R8b')};dif.update({k:float(np.abs(np.asarray(P[k])-np.asarray(sp[k])).max()) for k in ('P2','P2b')})
            hid={'R8cH-R8c mean':float(np.mean(np.asarray(R['R8cH'])-np.asarray(R['R8c']))),'R8bH-R8b mean':float(np.mean(np.asarray(R['R8bH'])-np.asarray(R['R8b'])))}
            json.dump(dict(arm=arm,seed=seed,stored_json=str(sj),stored_md5=hashlib.md5(open(sj,'rb').read()).hexdigest(),state_sha256=hsh,stream_sha=sha,ctx_chunks=cc,hidden_first_tokens=int(FIRST.sum()),clean=R,pair=P,repro_max_abs=dif,hide_shift=hid,pairs=PAIRS,cand_fact=cand_fact,sec_load=tl,sec=time.monotonic()-t0,args=vars(a)),open(fn,'w'),default=float)
            lg(f'{arm} s{seed}: load {tl:.0f}s total {time.monotonic()-t0:.0f}s; reproduction max |new - stored| {dif}; first chunk hidden, mean shift {hid}');SUM.append((arm,seed,dif))
        QR.load_lora_state_(model,init)
    for h in hooks:h.remove()
    mx=max((max(d.values()) for _,_,d in SUM),default=float('nan'));lg(f'QWEN HIDEREAD done: {len(SUM)} reads; largest reproduction difference over every arm, seed and read {mx:.3g}')
def parser():
    ap=QG.parser();ap.add_argument('--states',default='experiments/exp09_qwen_ttt/grid/states');ap.add_argument('--stored-dirs',default='experiments/exp09_qwen_ttt/grid_pod/grid,experiments/exp09_qwen_ttt/grid');ap.set_defaults(arms='W0,NAT,V2F,V3F');return ap
def selftest():
    """tiny Qwen-shaped model on CPU, U12 Qwen world, 9 chunks: e59_qwen_grid writes V2F (state saved) and its clean / pair reads; this script re-reads W0 and V2F: the stored reads are reproduced exactly (CPU), the loaded state hash matches, a changed state is refused, the hidden-first reads differ from the plain ones and hide exactly one chunk (1024 context tokens)"""
    import tempfile,torch
    sys.argv=[sys.argv[0]];td=Path(tempfile.mkdtemp())
    base=['--tiny','--device','cpu','--max-chunks','9','--chunk','1024','--reads','9','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','99','--world-seed','231','--cell','u12_k32','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8']
    QG.EXTRAS.update(W0=('clean','pair'),V2F=('clean','pair'));g=QG.parser().parse_args(base+['--out',str(td/'g'),'--arms','V2F']);torch.manual_seed(0);QG.run(g)      # only the reads this script repeats (the intro / collision extras are not needed here)
    h=parser().parse_args(base+['--out',str(td/'h'),'--arms','W0,V2F','--seeds','231','--states',str(td/'g'/'states'),'--stored-dirs',str(td/'g')]);torch.manual_seed(0);run(h)
    for arm in ('W0','V2F'):
        r=json.load(open(td/'h'/f'e59qh_{arm}_s231.json'));assert max(r['repro_max_abs'].values())<=1e-6,(arm,r['repro_max_abs']);assert r['hidden_first_tokens']==CH and r['ctx_chunks']==list(range(1,9))
        assert np.abs(np.asarray(r['clean']['R8cH'])-np.asarray(r['clean']['R8c'])).max()>1e-6 and np.abs(np.asarray(r['clean']['R8bH'])-np.asarray(r['clean']['R8b'])).max()>1e-6,arm
    st=torch.load(td/'g'/'states'/'final_V2F_s231.pt');k=sorted(st)[0];st[k]=st[k]+1e-3;torch.save(st,td/'g'/'states'/'final_V2F_s231.pt')
    try:run(parser().parse_args(base+['--out',str(td/'h2'),'--arms','V2F','--seeds','231','--states',str(td/'g'/'states'),'--stored-dirs',str(td/'g')]));raise SystemExit('a changed state was not refused')
    except AssertionError as ex:assert 'stored final weights differ' in str(ex)
    print('e59_qwen_hideread selftest ok (tiny model: stored clean / pair reads reproduced exactly, state hash checked, hidden-first reads differ)',td)
if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    else:
        import torch
        a=parser().parse_args();torch.manual_seed(0);run(a)
