"""[e60_xmodel_mb.py = e60_xmodel_m.py (md5 440641c2, job 1403) + the last-chunk fix (12/25: job 1402 failed at the read point k = 127, the last chunk has 1023 targets: the OWN-read NLL is padded to the chunk length like the ORIG NLL; the selftest now runs 16 chunks so that the last chunk is a read point)]
[e60_xmodel_m.py = e60_xmodel.py (md5 11491c89, used by job 1402, unchanged) + two changes for the Mistral port (12/25): the reader loads the tokenizer through the run's own loader (world_text.load_tokenizer, wrapped by e60_mistral), and own_keep takes the native sliding window (module SWA; None = off)]
Cross-model minimal visibility experiment on HF decoder LMs (Qwen3-1.7B-Base, Mistral-7B-v0.1, ...) (jobs 1402+; Hans 12/22 request "신규 모델 최소 실험 구성" + 12/25 approval of the model list; GPU; NEW file, e59_qwen_ladder.py / e59_qwen_run.py / inner.py / qwen_runtime.py and every mask file UNCHANGED; implementation thread 12/25; EXPLORATORY; no threshold).
Base = the Qwen U12 ladder (e59_qwen_ladder.install on e59_qwen_run: U12 world built with the model's tokenizer, E2E read items (12 exposed + 4 never exposed), fullmlp fast weights of the last --lora-layers layers (fp32), fixed per-chunk update norm --step-norm, R1 reads 'out' / 'nv7' / 'sqs' at --reads, W0 R1).
WRITE arms (Hans: W0 / NAT / ISO1 / own-earlier-mentions-hidden):
  W0S   no update; the reader below runs on the base weights (online NLL and the visibility reads of W0);
  NAT   e59_qwen_run NAT (natural carried KV, loss = whole chunk);
  POWN  NEW: the P-type ladder arm with the e59_hidearms 'SAME' keep (the sentence rows cannot see the earlier mentions of their OWN fact in the window; everything else natural; carried KV natural; loss = whole chunk) = the E2E P-type counterpart of 'V1F' (the visibility cross of job 1399 used P-type masks too);
  P1s   the ladder P1s arm (C0 keep: every earlier fact sentence hidden from the sentence rows; added 12/25 Hans "추천대로" = 5 write conditions);
  ISO1  the ladder ISO1 arm (16 read-fact sentences as isolated rows).
READER (new; identical for every arm): a separate natural chain (inner.DetachedWriter, the model's own attention over the carried window) advanced at every chunk with the weights right BEFORE that chunk's update (hook on Fixed.step; W0S: base weights). Per chunk: NLL of every token (online NLL, unmasked). At every 8th chunk k = 7, 15, ...: the same chunk again with the OWN keep (the sentence rows of fact f do not see the window keys of fact f's earlier sentences) -> visible (ORIG) / hidden (OWN) place NLL of the 16 read facts, D_own = OWN - ORIG.
  python3 e60_xmodel.py <e59_qwen_run args: --model-id M --world-seed S --cell u12_k32 --fast fullmlp --lora-layers N --step-norm T --window-chunks W --reads 1,8,16,32,64,128 --readout-dtype fp32 --tail-len 8192> --arms W0S,NAT,POWN,P1s,ISO1 --out O | --selftest"""
import sys,os,json,math,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'scripts/exp07_write_ladder'));sys.path.insert(0,str(ROOT/'scripts/exp07_write_ladder/e57'))
import numpy as np
import e59_qwen_ladder as QL2
NREAD=16;EVERY=8;SWA=None
QL2.WRITE_UV['POWN']='SAME'
if 'POWN' not in QL2.LADDER:QL2.LADDER=tuple(QL2.LADDER)+('POWN',)
def own_keep(chunks,k,off,CH):
    """bool [CH, off+CH] (True = visible) for the reader's OWN read: natural (causal current chunk, whole carried window) except that the rows of every fact sentence of chunk k do not see the window keys of the same fact's earlier sentences"""
    n=off//CH;fid=np.full(off,-1,np.int64)
    for i in range(n):
        c=k-n+i
        for x in chunks[c]['sents']:fid[i*CH+int(x['start']):i*CH+int(x['end'])]=int(x['fact'])
    m=np.zeros((CH,off+CH),bool);m[:,:off]=True;m[:,off:]=np.tril(np.ones((CH,CH),bool))
    if SWA:qi=off+np.arange(CH)[:,None];kj=np.arange(off+CH)[None,:];m&=(qi-kj)<SWA      # native sliding window (Mistral port: 4096); None = the model's whole carried window
    for x in chunks[k]['sents']:
        a,b,f=int(x['start']),int(x['end']),int(x['fact']);m[a:b,:off]&=(fid!=f)[None,:]
    return m
def place_table(w,stream,tk,ap,k,CH):
    P=[f['P'] for f in w['facts']];rows=[]
    for d in ap[k]:
        if int(d['fact'])>=NREAD:continue
        lead=d['place'][0]!=d['span'][0];first=int(stream[k*CH+d['place'][0]]);nf=sum(tk.encode((' ' if lead else '')+p,add_special_tokens=False).ids[0]==first for p in P)
        r=sum(1 for e in ap[k] if e['span'][0]<d['span'][0])
        for j,t in enumerate(d['place']):rows.append(dict(ix=int(t-1),fact=int(d['fact']),j=j,ntok=len(d['place']),order=d['order'],rank=int(r),n_first=int(max(nf,1))))
    return rows
class Reader:
    def __init__(s,E,model,w,stream,dev,CH,win,nch,tk):
        import torch,e59_leak_probe as LP
        s.torch=torch;s.model=model;s.w=w;s.stream=stream;s.dev=dev;s.CH=CH;s.nch=nch;s.k=0;s.W=E.IN.DetachedWriter(model,CH,win,dev)
        s.KS=[k for k in range(EVERY-1,nch,EVERY)];ap,miss,tot=LP.answer_positions(w,tk,nch);assert miss==0;s.TB={k:place_table(w,stream,tk,ap,k,CH) for k in s.KS}
        s.FACT={}
        for k in s.KS:
            f=np.zeros(CH,bool)
            for x in w['chunks'][k]['sents']:f[max(int(x['start'])-1,0):max(int(x['end'])-1,0)]=True
            s.FACT[k]=f
        s.nll=np.zeros((nch,CH),np.float32);s.valid=np.zeros((nch,CH),bool);s.res={}
        dec,s.head=E.parts(model);s.HK={'mask':None}
        def hook(mod,args,kwargs):
            if s.HK['mask'] is None:return None
            kwargs=dict(kwargs);kwargs['attention_mask']=s.HK['mask'];return args,kwargs
        s.dec=dec;s.hooks=[l.self_attn.register_forward_pre_hook(hook,with_kwargs=True) for l in dec.layers]
    def _fwd(s,ids,mask=None):
        torch=s.torch;cache,off=s.W.past();L=ids.shape[0];pos=(off+torch.arange(L,device=s.dev))[None];s.HK['mask']=mask
        try:hs=s.dec(input_ids=ids[None],position_ids=pos,past_key_values=cache,use_cache=True).last_hidden_state[0]
        finally:s.HK['mask']=None
        return hs,[(l.keys[:,:,-L:].detach(),l.values[:,:,-L:].detach()) for l in cache.layers],off
    def step(s):
        torch=s.torch;k=s.k;assert k<s.nch,('more reader steps than chunks',k);CH=s.CH;n=len(s.stream);c0=k*CH;e=min((k+1)*CH,n);last=min(e,n-1)
        ids=torch.tensor(s.stream[c0:e],dtype=torch.long,device=s.dev);tgt=torch.tensor(s.stream[c0+1:last+1],dtype=torch.long,device=s.dev);nt=tgt.shape[0]
        with torch.no_grad():
            hs,kv,off=s._fwd(ids);nl=torch.nn.functional.cross_entropy(s.head(hs[:nt]).float(),tgt,reduction='none');s.nll[k,:nt]=nl.cpu().numpy();s.valid[k,:nt]=True
            if k in s.TB:
                m=torch.from_numpy(own_keep(s.w['chunks'],k,off,CH)[:e-c0]).to(s.dev)[None,None];hs2,_,_=s._fwd(ids,m);nl2=torch.nn.functional.cross_entropy(s.head(hs2[:nt]).float(),tgt,reduction='none').cpu().numpy();nl2=np.concatenate([nl2,np.zeros(CH-nt,np.float32)]);nl1=s.nll[k]
                v=s.valid[k];s.res[k]={nm:dict(place=[float(x[t['ix']]) for t in s.TB[k]],fact_mean=float(x[s.FACT[k]&v].mean()),bg_mean=float(x[~s.FACT[k]&v].mean())) for nm,x in (('ORIG',nl1),('OWN',nl2))};s.res[k]['window_chunks']=off//CH
        s.W.push(kv,off);s.k+=1
    def close(s):
        for h in s.hooks:h.remove()
        s.W.reset()
def install():
    import torch
    E=QL2.install();orig=E.run.__globals__['run_arm'];QR=E.QR
    def run_arm_x(a,arm,w,stream,k_range,model,dev,T,fix,CH_,sep,log=print,ST=None):
        from tokenizers import Tokenizer
        tk=E.WT.load_tokenizer(QR.tokenizer_file(QR.resolve_model(QR.MODEL_IDS.get(a.model_id,a.model_id)) if not a.tiny else (QR.cached_snapshot(QR.MODEL_IDS.get(a.model_id,a.model_id)) or QR.qwen_snapshot_dir(QR.INSTRUCT_ID))));nch=len(stream)//CH_;R=Reader(E,model,w,stream,dev,CH_,a.window_chunks,nch,tk);t0=time.monotonic()
        try:
            if arm=='W0S':
                for k in k_range:R.step();yield k,dict(k=k,ce=float(np.mean(R.nll[k][R.valid[k]])),reader_only=True)
            else:
                st0=fix.step
                def st(lf,*aa,**kw):R.step();return st0(lf,*aa,**kw)
                fix.step=st
                try:yield from orig(a,arm,w,stream,k_range,model,dev,T,fix,CH_,sep,log,ST)
                finally:fix.step=st0
            assert R.k==nch,(arm,'reader steps',R.k,'chunks',nch)
            out=Path(a.out);np.savez_compressed(out/f'xmodel_onlinenll_{arm}_s{a.world_seed}.npz',nll=R.nll,valid=R.valid)
            json.dump(dict(arm=arm,seed=a.world_seed,model_id=a.model_id,window_chunks=a.window_chunks,read_points=R.KS,keeps=['ORIG','OWN'],tables={str(k):R.TB[k] for k in R.KS},reads={str(k):R.res[k] for k in R.KS},online_nll_mean=float(R.nll[R.valid].mean()),sec=time.monotonic()-t0),open(out/f'xmodel_{arm}_s{a.world_seed}.json','w'))
            print(f'{arm} s{a.world_seed}: xmodel reader saved; online NLL {R.nll[R.valid].mean():.4f}; place ORIG {np.mean([np.mean(R.res[k]["ORIG"]["place"]) for k in R.KS]):.3f} OWN {np.mean([np.mean(R.res[k]["OWN"]["place"]) for k in R.KS]):.3f}',flush=True)
        finally:R.close()
    E.ARMS=tuple(E.ARMS)+tuple(x for x in ('W0S','POWN') if x not in E.ARMS);E.run.__globals__['run_arm']=run_arm_x;E.run.__globals__['ARMS']=E.ARMS
    return E
def selftest():
    """tiny Qwen-shaped model on CPU, U12 world 231, 9 chunks (one read point k = 7 with a 7-chunk window): own_keep brute force; all 4 arms run; the reader of W0S = base weights at every chunk (chunk 0 of every arm equals W0S); OWN differs from ORIG; NAT reader NLL of chunk k ~ the NAT write CE of chunk k (same weights, same natural window)"""
    import tempfile,torch,e59_u12 as U
    ch=[{'sents':[dict(fact=f,start=30*f+5,end=30*f+20) for f in range(4)]} for _ in range(3)]
    m=own_keep(ch,2,2048,1024)
    for f in range(4):
        a,b=30*f+5,30*f+20
        for c in range(2):
            for g in range(4):
                cols=slice(c*1024+30*g+5,c*1024+30*g+20);assert m[a:b,cols].all()==(g!=f) and m[a:b,cols].any()==(g!=f),(f,c,g)
    assert m[0:5,:2048].all() and (m[:,2048:]==np.tril(np.ones((1024,1024),bool))).all()
    print('own_keep brute-force check ok',flush=True)
    E=install();td=Path(tempfile.mkdtemp());sys.argv=[sys.argv[0]]
    base=['--tiny','--device','cpu','--max-chunks','16','--chunk','1024','--reads','1,16','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','2','--world-seed','231','--cell','u12_k32','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8','--fast','fullmlp']
    a=E.parser().parse_args(base+['--out',str(td),'--arms','W0S,NAT,POWN,P1s,ISO1']);torch.manual_seed(0);E.run(a)
    X={x:json.load(open(td/f'xmodel_{x}_s231.json')) for x in ('W0S','NAT','POWN','P1s','ISO1')};Z={x:np.load(td/f'xmodel_onlinenll_{x}_s231.npz') for x in X};J={x:json.load(open(td/f'e59q_{x}_s231.json')) for x in X}
    for x in X:
        assert X[x]['read_points']==[7,15] and X[x]['reads']['7']['window_chunks']==7,x;v=Z[x]['valid'][0]
        assert np.abs(Z[x]['nll'][0][v]-Z['W0S']['nll'][0][v]).max()<1e-4,('chunk 0 = base weights',x)
        o=np.asarray(X[x]['reads']['7']['ORIG']['place']);w_=np.asarray(X[x]['reads']['7']['OWN']['place']);assert np.abs(o-w_).max()>1e-6,('OWN must differ from ORIG',x)
        assert len(J[x]['steps'])==(0 if x=='W0S' else 16),(x,len(J[x]['steps']))
    for x in ('NAT','POWN','P1s','ISO1'):assert np.abs(Z[x]['nll'][1:]-Z['W0S']['nll'][1:]).max()>1e-5,('later chunks must differ from W0',x)
    ce=np.asarray([s_['ce'] for s_ in J['NAT']['steps']]);rn=np.asarray([Z['NAT']['nll'][k][Z['NAT']['valid'][k]].mean() for k in range(16)]);d=np.abs(ce-rn).max();assert d<1e-3,('NAT reader vs write CE',d)
    print(f'e60_xmodel selftest ok (tiny Qwen, U12 world 231, 16 chunks (read points 7 and 15 = the last chunk): 5 arms, reader = pre-update weights (NAT reader vs write CE max {d:.1e}), chunk 0 = W0, OWN != ORIG)',td,flush=True)
if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    else:
        import torch
        E=install();a=E.parser().parse_args();torch.manual_seed(0);E.run(a)
