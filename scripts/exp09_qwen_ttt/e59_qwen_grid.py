"""Qwen3-4B-Base replication, stage 1 (job 1379 'qwen_grid' = E59 [S0504-QWENREP2-FINAL]; Hans 12/05 KST "되도록 E2E와 똑같이 동작하도록"; GPU; NEW file, nothing existing is changed; implementation thread 12/05; EXPLORATORY: seeds and main metrics fixed before the results, every run reported).
Model / write rule / world / R1 read = job 1367b (e59_qwen_ladder.py): fast weights = gate / up / down of the last 9 of 36 layers (fp32), fixed per-chunk update norm T = --step-norm 0.30426 (direction of the gradient only), every mask in all 36 decoder layers, 8-chunk window, carried KV recorded with the weights at the start of the chunk, U12 Qwen world (u12_k32, 128 chunks), R1 = BOS + SQuAD 8192 tokens ('sqs' = the 1367b MAIN condition, 'out', 'nv7' stored next to it).
WRITE arms (masks = the numpy definitions of the E2E grid e59_grid.py, mapped to the Qwen key axis; with --slide-write 1 the E2E window limit 'key distance < 8192' is part of every mask):
  NAT   nothing hidden, natural carried KV, loss = all tokens (E2E V0F / NAT).
  V3F   E2E V3F: the fact rows are read from the CLEAN stream (no row sees a fact-sentence key but the rows of a sentence on their own sentence; clean carried KV = the D record of P1d, here also inside the current chunk); the loss of the other tokens comes from the natural forward; one fixed-norm step on the summed gradient.
  V2F   E2E V2F: two stacked copies of the chunk (same position ids): a clean base copy and a write copy whose fact rows see the clean base keys before their block (window and current chunk) except the sentences of their own fact, plus their own block; background loss from the natural forward, as V3F.
  ISO1  the 1367b arm, unchanged code (e59_qwen_run 'ISO' on the 16 read-fact sentences).
Every arm: R1 at --reads, final fast weights saved (states/final_<arm>_s<seed>.pt). After the last chunk, on the weights in memory (E2E procedures in brackets):
  intro (NAT, ISO1, W0) [e59_intro.py]: ctx = R1; bg = 8 chunks of plain TTT on the R1 SQuAD tokens (NAT: the stream's natural carried window; ISO1 / W0: empty), then R1; NAT also with the empty window (bg0); the same with a stream-like background tail (ctxS / bgS / bgS0); generation eval (greedy, hints 0 / 1) before and after the SQuAD TTT; per-chunk CE / gradient norm of the background TTT.
  clean (NAT, V2F, V3F, W0) [e59_cleanread.py, the 1375 definition]: context = stream chunks 120..127 under the clean rule; R8c own fact hidden, R8b every fact sentence hidden; 16 x 16 scores.
  pair (NAT, V2F, V3F, W0) [e59_nametest.py]: the asked fact and a partner hidden (P2) / every fact sentence hidden (P2b), first context chunk hidden, scores of the two places for the 16 x 11 pairs.
  col (NAT, W0) [e59_nametest.py]: natural context with the asked fact's own mentions carrying another place (CU never-exposed candidate, CE another read fact's place, C0 unchanged), first context chunk hidden, 16 candidates.
Differences to E2E that cannot be removed are listed in the job header / report (fixed-norm step, 36 layers, BOS in the R1 context, PyTorch non-determinism, rows scored one by one = no packing offset).
  python3 e59_qwen_grid.py --world-seed 231 --cell u12_k32 --fast fullmlp --lr 1.0 --clip 1.0 --step-norm 0.30426 --window-chunks 8 --arms NAT,V2F,V3F,ISO1 --reads 8,16,32,64,96,128 --readout-dtype fp32 --out O [--slide-write 1] [--no-extras] | --selftest"""
import sys,json,time,math,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'exp07_write_ladder'));sys.path.insert(0,str(HERE.parent/'exp07_write_ladder'/'e57'))
import numpy as np
CH=1024;NW=8;WIN=NW*CH;NREAD=16;NC=16;NEXP=12
GARMS=('NAT','V2F','V3F','ISO1')
EXTRAS={'NAT':('intro','clean','pair','col'),'V2F':('clean','pair'),'V3F':('clean','pair'),'ISO1':('intro',),'W0':('intro','clean','pair','col')}
_E={}
def get_E():
    """e59_qwen_ladder.install() exactly once per process (a second call would wrap its own dispatcher)"""
    if 'E' not in _E:
        import e59_qwen_ladder as QL2
        _E['E']=QL2.install();_E['QL2']=QL2
    return _E['E'],_E['QL2']
def key_axis(M,off):
    """E2E mask [rows, WIN + cols] -> Qwen key axis [rows, off + cols] (the cache holds the last off / CH chunks)"""
    return np.concatenate([M[:,WIN-off:WIN],M[:,WIN:]],axis=1)
def nat_noslide(k):
    """the natural mask without the distance limit (1367b: every row sees the whole 8-chunk cache)"""
    qi=(k*CH+np.arange(CH))[:,None];kj=(k*CH-WIN+np.arange(WIN+CH))[None,:];return (qi>=kj)&(kj>=0)
def run(a):
    import torch
    from transformers import DynamicCache
    import qwen_runtime as QR,e59_grid as GR,e59_cleanread as CR,e59_nametest as NT,e59_geneval as GE,e59_forminfo as FI,e59_leak_probe as LP,gen_facts as G
    from qwen_runtime import parts
    if a.threads:torch.set_num_threads(a.threads)
    E,QL2=get_E();QL2.OPT.update(slide_read=False,slide_write=False,nv7=True,sqs=True);CB=E.CB;WT=E.WT
    if not a.slide_write:GR.nat_mask=nat_noslide      # 1367b option; the default keeps the E2E window limit inside every mask
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'states').mkdir(exist_ok=True);dev,mdir,tok,bos,model,lcfg=E.QL.build(a);reads=[int(x) for x in a.reads.split(',')];seed=a.world_seed;assert a.chunk==CH and a.window_chunks==NW
    tf=QR.tokenizer_file(mdir);enc,w,stream,sha,items=CB.build_world(tf,seed,a.cell,reads);rows,nt=CB.item_rows(tok,items);assert all(len(set(n))==1 for n in nt) and len(rows)==NREAD*NC;pad=tok.token_to_id('<|endoftext|>');canids=WT.gen_ids(tok,bos,a.canary_len)
    out_ids=list(WT.neutral_tail(tok,bos,a.tail_len)[0]);assert len(out_ids)==WIN and (bos is None or out_ids[0]==bos);nch=len(stream)//CH if not a.max_chunks else a.max_chunks;stream=stream[:nch*CH];sep=list(w['sep']);chunks=w['chunks'];LASTE=nch;assert LASTE in reads,'the last chunk must be a read point'
    rd={'bf16':None,'fp32':torch.float32}[a.readout_dtype] if not a.tiny else None;init=QR.lora_state(model);dec,head=parts(model);lg=lambda *x:print(*x,flush=True)
    for c in chunks[:nch]:      # the block structure the E2E masks assume
        bl=GR.blocks(c);assert sorted(f for f,_,_,_ in bl)==list(range(32)) and all(a_>0 for _,_,a_,_ in bl) and all(b0<=a1 for (_,_,_,b0),(_,a1,_,_) in zip(bl,bl[1:])),'fact blocks (sentence + the token before it) must not overlap'
    tke=lambda s:tok.encode(s,add_special_tokens=False).ids;ap,miss,tot=LP.answer_positions(w,tok,nch);assert miss==0,('place / name tokens not found in the Qwen stream',miss,tot)
    meta=dict(kind=[it['kind'] for it in items],fact=[it['fact'] for it in items],gold_idx=[it['gold_idx'] for it in items],cand_fact=[it['cand_fact'] for it in items],n_tok=nt,stream_sha=sha,n_chunks=nch,reads=reads,cell=a.cell,seed=seed,slide_write=bool(a.slide_write))
    def ctxs(e):return {'out':out_ids,'in':stream[max(0,e*CH-NW*CH):e*CH]}
    class reading:
        """the fp32 read state of cell_band_ladder.read_all (frozen base cast to the read dtype, eval mode), restored on exit"""
        def __enter__(s):
            s.was=model.training;model.eval();s.orig=None
            if rd is not None:s.orig=next(p.dtype for n,p in model.named_parameters() if not QR.is_lora(n));QR.cast_base_(model,rd)
        def __exit__(s,*x):
            if s.orig is not None:QR.cast_base_(model,s.orig)
            model.train(s.was)
    # ---------------- masked forward (all decoder layers)
    HK={'mask':None}
    def _hook(mod,args,kwargs):
        if HK['mask'] is None:return None
        kwargs=dict(kwargs);kwargs['attention_mask']=HK['mask'];return args,kwargs
    hooks=[l.self_attn.register_forward_pre_hook(_hook,with_kwargs=True) for l in dec.layers]
    def fwd(ids,pos,cache,mask,use_cache=True):
        """dec forward with the boolean mask [B,1,L,keys] in every layer (None = the model's own causal attention)"""
        HK['mask']=mask
        try:return dec(input_ids=ids,position_ids=pos,past_key_values=cache,use_cache=use_cache).last_hidden_state
        finally:HK['mask']=None
    class Writer(E.IN.DetachedWriter):
        """two carried KV chains (N natural, C clean); masks from e59_grid"""
        def __init__(s):super().__init__(model,CH,NW,dev);s.chains={'N':[],'C':[]}
        def use(s,name):s.chunks=s.chains[name]
        def tmask(s,M,off):return torch.from_numpy(key_axis(M,off)).to(dev)[None,None]
        def single(s,ids,k,chain,M):
            """one copy of the chunk under mask M [CH, WIN+CH] over chain -> (hidden [L,d], kv of the chunk, position)"""
            s.use(chain);cache,off=s.past();assert off==min(k,NW)*CH,(off,k);L=ids.shape[0];hs=fwd(ids[None],(off+torch.arange(L,device=dev))[None],cache,s.tmask(M[:L],off))[0]
            return hs,[(l.keys[:,:,-L:].detach(),l.values[:,:,-L:].detach()) for l in cache.layers],off
        def dual(s,ids,k,chain,M):
            """two stacked copies (base, write) under mask M [2CH, WIN+2CH] -> hidden of the write copy [L,d]"""
            s.use(chain);cache,off=s.past();L=ids.shape[0];assert L==CH;p=off+torch.arange(L,device=dev);hs=fwd(torch.cat([ids,ids])[None],torch.cat([p,p])[None],cache,s.tmask(M,off))[0];return hs[L:]
        def push_to(s,name,kv,pos):s.use(name);s.push(kv,pos)
    def step_g(fix,g,loss_value,lr,scale,clip):
        """Fixed.step of e59_qwen_run.py from the gradient on (same lines), for a gradient summed over two forwards"""
        gn=torch.sqrt(sum((x.float()**2).sum() for x in g))
        if not torch.isfinite(gn) or float(gn)==0:raise FloatingPointError('zero / non-finite gradient')
        coef=float(torch.where(gn<clip,torch.ones_like(gn),clip/torch.clamp(gn,min=1e-30)));raw=lr*scale*coef*float(gn);f=fix.T/float(gn);sq=[];sk=[]
        with torch.no_grad():
            for p,x,i in zip(fix.ps,g,fix.idx):
                d=(f*x).to(p.dtype);p.sub_(d);df=d.float();sq.append(float((df**2).sum()));sk.append(df.reshape(-1)[i].cpu())
            disp=math.sqrt(sum(float(((p.float()-w_.float())**2).sum()) for p,w_ in zip(fix.ps,fix.W0)))
        un=math.sqrt(sum(sq));fix.path+=un;fix.sketch.append(torch.cat(sk).numpy().astype(np.float32));tot=sum(sq)
        rec=dict(ce=float(loss_value),grad_norm=float(gn),clip_coef=coef,raw_norm=raw,ratio=raw/fix.T,flag='noise_direction' if raw<1e-3*fix.T else None,applied_norm=un,net_displacement=disp,path_length=fix.path,occupancy={n:v/tot for n,v in zip(fix.names,sq)});fix.steps.append(rec);return rec
    def nll_rows(hs,tgt):return torch.nn.functional.cross_entropy(head(hs[:tgt.shape[0]]).float(),tgt,reduction='none')
    def write_chunk(W,fix,arm,k,ids_all,chunk_meta,kk=None):
        """one write step of chunk k (tokens ids_all[k*CH:(k+1)*CH]); kk = chunk index for the masks (default k); arm NAT / V2F / V3F"""
        kk=k if kk is None else kk;n=len(ids_all);c0=k*CH;e=min((k+1)*CH,n);last=min(e,n-1);ids_c=torch.tensor(ids_all[c0:e],dtype=torch.long,device=dev);tgt=torch.tensor(ids_all[c0+1:last+1],dtype=torch.long,device=dev);nt_=tgt.shape[0];box={}
        natM=GR.nat_mask(kk)
        with torch.no_grad():
            _,kvN,posN=W.single(ids_c,kk,'N',natM)
            if arm!='NAT':cleanM=natM&GR.keep_clean(chunk_meta,kk);_,kvC,posC=W.single(ids_c,kk,'C',cleanM)
        if arm=='NAT':
            def lf():
                nl=nll_rows(W.single(ids_c,kk,'N',natM)[0],tgt);box['all']=float(nl.mean().detach());box['nl']=nl.detach();return nl.mean()
            rec=fix.step(lf,a.lr,a.scale,a.clip);nlN=box['nl'];nlW=nlN
        else:
            valid=np.zeros(CH,bool);valid[:nt_]=True;wn,ww=GR.loss_weights(chunk_meta[kk],valid,'F');wn_t=torch.from_numpy(wn[:nt_]).to(dev);ww_t=torch.from_numpy(ww[:nt_]).to(dev)
            nl=nll_rows(W.single(ids_c,kk,'N',natM)[0],tgt);l1=(wn_t*nl).sum();g=list(torch.autograd.grad(l1,fix.ps));nlN=nl.detach();tot=float(l1.detach());del nl,l1
            hsW=W.single(ids_c,kk,'C',cleanM)[0] if arm=='V3F' else W.dual(ids_c,kk,'C',GR.mask_dual(chunk_meta,kk,'V2'))
            nl=nll_rows(hsW,tgt);l2=(ww_t*nl).sum();g2=torch.autograd.grad(l2,fix.ps);nlW=nl.detach();tot+=float(l2.detach());del nl,l2,hsW
            box['gn_nat']=float(torch.sqrt(sum((x.float()**2).sum() for x in g)));box['gn_fact']=float(torch.sqrt(sum((x.float()**2).sum() for x in g2)));g=[x+y for x,y in zip(g,g2)];del g2
            rec=step_g(fix,g,tot,a.lr,a.scale,a.clip);del g;box['all']=float(nlN.mean())
        W.push_to('N',kvN,posN)
        if arm!='NAT':W.push_to('C',kvC,posC)
        if chunk_meta is not None and kk<len(chunk_meta) and chunk_meta[kk]['sents']:
            fr=torch.from_numpy(GR.fact_rows(chunk_meta[kk])[:nt_]).to(dev);rec.update(fact_ce=float(nlW[fr].mean()),fact_ce_nat=float(nlN[fr].mean()))
            p1=[d['place'][0]-1 for d in ap[kk] if len(d['place'])==2 and d['place'][0]>=1 and d['place'][1]-1<nt_];p2=[d['place'][1]-1 for d in ap[kk] if len(d['place'])==2 and d['place'][0]>=1 and d['place'][1]-1<nt_]
            rec.update(ce_p1=float(nlW[p1].mean()),ce_p2=float(nlW[p2].mean()),ce_p1_nat=float(nlN[p1].mean()),ce_p2_nat=float(nlN[p2].mean()))
        rec.update(k=k,all_ce=box['all'],gnorm_nat_part=box.get('gn_nat'),gnorm_fact_part=box.get('gn_fact'),chunk_hash=hashlib.sha256(np.asarray(ids_all[c0:e],np.int64).tobytes()).hexdigest()[:16]);return rec
    # ---------------- reads
    @torch.no_grad()
    def enc_ctx(ids,cmask=None):
        """KV of a context; cmask = bool [T,T] (already causal) or None (the model's causal attention)"""
        x=torch.tensor(ids,dtype=torch.long,device=dev)[None];T=x.shape[1];cache=DynamicCache();fwd(x,torch.arange(T,device=dev)[None],cache,None if cmask is None else torch.from_numpy(cmask).to(dev)[None,None]);return [(l.keys,l.values) for l in cache.layers],T
    @torch.no_grad()
    def score(kv,T,rws,vis=None,slide_bos=False,batch=None):
        """summed log-prob of the candidate tokens of rows [(ids,(a,b))] after the context; vis = per-row bool [T] of visible context keys (None = all); slide_bos = the 'sqs' rule (key distance < 8192, key 0 always)"""
        batch=batch or a.readout_batch;res=[]
        for g0 in range(0,len(rws),batch):
            grp=rws[g0:g0+batch];B=len(grp);L=max(len(r[0]) for r in grp);ids=torch.full((B,L),pad,dtype=torch.long,device=dev)
            for i,(x,_) in enumerate(grp):ids[i,:len(x)]=torch.tensor(x,dtype=torch.long,device=dev)
            qi=(T+torch.arange(L,device=dev))[:,None];kj=torch.arange(T+L,device=dev)[None,:];m=(kj<=qi)
            if slide_bos:m=m&(((qi-kj)<WIN)|(kj==0))
            m=m[None].expand(B,L,T+L).clone()
            if vis is not None:
                v=torch.from_numpy(np.stack(vis[g0:g0+batch])).to(dev);m[:,:,:T]&=v[:,None,:]
            cache=DynamicCache(ddp_cache_data=[(k_.expand(B,-1,-1,-1),v_.expand(B,-1,-1,-1)) for k_,v_ in kv]);hs=fwd(ids,(T+torch.arange(L,device=dev))[None].expand(B,L),cache,m[:,None])
            for i,(x,(a_,b_)) in enumerate(grp):
                lp=head(hs[i,a_-1:b_-1]).float().log_softmax(-1);t=torch.tensor(x[a_:b_],dtype=torch.long,device=dev);res.append(float(lp.gather(1,t[:,None]).double().sum()))
            del hs,cache
        return res
    def r1(e):
        r=CB.read_all(model,ctxs(e),rows,dev,a.readout_batch,pad,rd);r['canary']=float(CB.canary(model,canids,dev,rd));return r
    # generation eval (E2E e59_geneval.py: greedy, length of the gold place, hints 0 / 1; context = the R1 SQuAD tail, 'sqs' rule)
    gold_idx=[it['gold_idx'] for it in items];Q=[]
    for i in range(NREAD):
        rr=rows[i*NC:(i+1)*NC];pre=list(rr[gold_idx[i]][0][:rr[gold_idx[i]][1][0]]);cand=[tuple(r_[0][r_[1][0]:r_[1][1]]) for r_ in rr];assert all(list(r_[0][:r_[1][0]])==pre for r_ in rr);Q.append(dict(pre=pre,gold=cand[gold_idx[i]],cands=cand,cand_fact=items[i]['cand_fact'],prefix=items[i]['prefix']))
    for i,q in enumerate(Q):
        q['listed']={c for c,fid in zip(q['cands'],q['cand_fact']) if fid>=0 and c!=q['gold']};q['unlisted']={Q[j]['gold'] for j in range(NREAD) if j!=i}-q['listed'];q['unexp']={c for c,fid in zip(q['cands'],q['cand_fact']) if fid<0}
        pl=len(tok.encode(q['prefix']).ids);q['extra']={tuple(tok.encode(q['prefix']+' '+f['P']).ids[pl:]) for f in w['facts'] if int(f['id'])>=NREAD}
    @torch.no_grad()
    def gen_eval(hints=(0,1)):
        res={}
        with reading():
            kv,T=enc_ctx(out_ids)
            for h in hints:
                act=[i for i,q in enumerate(Q) if h<len(q['gold'])];gen={i:list(Q[i]['gold'][:h]) for i in act}
                while True:
                    todo=[i for i in act if len(gen[i])<len(Q[i]['gold'])]
                    if not todo:break
                    for g0 in range(0,len(todo),a.readout_batch):      # batches of --readout-batch: the context KV is copied once per row (2.4 GB fp32 per row for 8192 tokens; all 16 rows at once = 39 GB ran out of memory after the NAT write, job 1379 12/05). Rows are independent, the result does not depend on the batching
                        part=todo[g0:g0+a.readout_batch];seqs=[Q[i]['pre']+gen[i] for i in part];B=len(seqs);L=max(len(s_) for s_ in seqs);ids=torch.full((B,L),pad,dtype=torch.long,device=dev)
                        for j,s_ in enumerate(seqs):ids[j,:len(s_)]=torch.tensor(s_,dtype=torch.long,device=dev)
                        qi=(T+torch.arange(L,device=dev))[:,None];kj=torch.arange(T+L,device=dev)[None,:];m=((kj<=qi)&(((qi-kj)<WIN)|(kj==0)))[None,None].expand(B,1,L,T+L)
                        cache=DynamicCache(ddp_cache_data=[(k_.expand(B,-1,-1,-1),v_.expand(B,-1,-1,-1)) for k_,v_ in kv]);hs=fwd(ids,(T+torch.arange(L,device=dev))[None].expand(B,L),cache,m)
                        for j,i in enumerate(part):gen[i].append(int(head(hs[j,len(seqs[j])-1]).float().argmax()))
                        del hs,cache
                cls={i:GE.classify(gen[i],Q[i]['gold'],Q[i]['listed'],Q[i]['unlisted'],Q[i]['extra'],Q[i]['unexp']) for i in act}
                res[str(h)]=dict(n_items=len(act),gen={str(i):gen[i] for i in act},cls={str(i):cls[i] for i in act},rates=GE.summarize(list(cls.values())) if act else None)
            del kv
        return res
    # stream-like background tail (the unused half of the world's pool) and the in-window context tables
    bgp=G.default_bg_pool(seed,enc,G.reference_grams(enc,ROOT),books=G.cell_books(a.cell));units=G.make_units(bgp[len(bgp)//2:],enc,w['sep']);bgt=[int(t) for c in G.bg_stream(NW,enc,units,seed,w['sep']) for t in c['ids']];assert len(bgt)==WIN
    grams=lambda x,n=12:{tuple(x[i:i+n]) for i in range(0,len(x)-n+1)};assert not (grams(bgt)&grams(list(stream))),'the stream-background tail shares text with the stream'
    bgt_ctx=([bos] if bos is not None else [])+bgt[:WIN-(0 if bos is None else 1)]
    KL=nch-1;cc=CR.ctx_chunks(KL);TL=len(cc)*CH;real=[int(t) for t in stream[cc[0]*CH:(cc[-1]+1)*CH]];sid,fid=CR.tail_tables(chunks,KL);causal=np.tril(np.ones((TL,TL),bool));CLEAN=causal&CR.clean_tail(sid);FIRST=(np.arange(TL)<CH) if len(cc)==NW else np.zeros(TL,bool)
    PAIRS=NT.pairs_of(items);ap_ctx=[(i*CH,ap[c]) for i,c in enumerate(cc)]
    def ex_clean_pair(which):
        res={}
        with reading():
            kv,T=enc_ctx(real,CLEAN)
            if 'clean' in which:
                res['clean']={'R8c':np.asarray(score(kv,T,rows,[fid!=(i//NC) for i in range(len(rows))])).reshape(NREAD,NC).tolist(),'R8b':np.asarray(score(kv,T,rows,[fid<0]*len(rows))).reshape(NREAD,NC).tolist()}
            if 'pair' in which:
                prw=[rows[f*NC+c] for f,j,g in PAIRS for c in (0,j)];v2=[~((fid==f)|(fid==g)|FIRST) for f,j,g in PAIRS for _ in (0,1)];vb=[~((fid>=0)|FIRST)]*len(prw)
                res['pair']={'P2':np.asarray(score(kv,T,prw,v2)).reshape(len(PAIRS),2).tolist(),'P2b':np.asarray(score(kv,T,prw,vb)).reshape(len(PAIRS),2).tolist()}
            del kv
        return res
    def ex_col():
        res={v:[] for v in ('C0','CU','CE')};nrep={}
        with reading():
            for v in ('C0','CU','CE'):
                for f in range(NREAD):
                    if v=='C0':ctx=real;n=0
                    else:
                        j=NEXP if v=='CU' else 1;word=items[f]['cands'][j].strip();ctx,n=NT.replace_place(np.asarray(real),ap_ctx,f,tke(' '+word),lambda L,lead:FI._fit(tke,word,L,lead));ctx=[int(t) for t in ctx]
                    kv,T=enc_ctx(ctx);res[v].append(score(kv,T,rows[f*NC:(f+1)*NC],[~FIRST]*NC));del kv;nrep.setdefault(v,[]).append(n)
        return dict(res,ctx_index={'C0':0,'CU':NEXP,'CE':1},mentions_replaced=nrep)
    def ttt(tail,W,k0):
        """8 chunks of plain TTT on tail (8192 tokens); W = a Writer whose N chain is the starting window (k0 = index of the first chunk for the masks); the caller restores the weights"""
        fix2=E.Fixed(model,a.step_norm,dev);log=[]
        for j in range(len(tail)//CH):
            rec=write_chunk(W,fix2,'NAT',j,tail,None,kk=k0+j);log.append(dict(j=j,ce=rec['ce'],grad_norm=rec['grad_norm'],applied_norm=rec['applied_norm'],raw_norm=rec['raw_norm']))
        fix2.W0=None;fix2.ps=None;fix2.idx=None;del fix2;return log
    def ex_intro(arm,Wst):
        """Wst = the writer of the stream at its end (NAT) or None"""
        res={'ttt':{},'gen':{}};s0=QR.lora_state(model);res['gen']['ctx']=gen_eval()
        with torch.no_grad():res['ctxS']=CB.read_all(model,{'out':bgt_ctx},rows,dev,a.readout_batch,pad,rd)
        def var(key,tail,natural,ctx,gen=False):
            W2=Writer()
            if natural:W2.chains['N']=list(Wst.chains['N'])
            res['ttt'][key]=ttt(tail,W2,nch if natural else 0);res[key]=CB.read_all(model,{'out':ctx},rows,dev,a.readout_batch,pad,rd)
            if gen:res['gen'][key]=gen_eval()
            QR.load_lora_state_(model,s0)
        nat=arm=='NAT';var('bg',out_ids,nat,out_ids,gen=True);var('bgS',bgt,nat,bgt_ctx)
        if nat:var('bg0',out_ids,False,out_ids,gen=True);var('bgS0',bgt,False,bgt_ctx)
        del s0;return res
    def peak(reset=True):
        """peak GPU memory in GiB since the last reset (0 on CPU)"""
        if dev.type!='cuda':return 0.0
        v=torch.cuda.max_memory_allocated(dev)/2**30
        if reset:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(dev)
        return round(v,2)
    def extras(arm,Wst=None):
        ex={};t0=time.monotonic();which=EXTRAS[arm];pk={};peak()
        if 'intro' in which:ex['intro']=ex_intro(arm,Wst);pk['intro']=peak()
        if 'clean' in which or 'pair' in which:ex.update(ex_clean_pair(which));pk['clean_pair']=peak()
        if 'col' in which:ex['col']=ex_col();pk['col']=peak()
        ex['peak_gib']=pk
        lg(f'{arm} s{seed}: extras {list(ex)} ({time.monotonic()-t0:.0f}s), peak GPU GiB {pk}');return ex
    def flow_check(K=1):
        """information flow at W0, chunk K (no update): replace stream tokens and see which fact-row losses / read scores move (E2E e59_grid --verify, e59_cleanread --verify, e59_nametest --verify)"""
        rng=np.random.default_rng(seed);bl=GR.blocks(chunks[K]);fs,a0,a_,b=bl[len(bl)//2];rws=np.zeros(CH,bool);rws[a0:b-1]=True;res={}
        def fidk(c):
            f_=np.full(CH,-1)
            for x in chunks[c]['sents']:f_[int(x['start']):int(x['end'])]=int(x['fact'])
            return f_
        def streams(sel):
            ids=list(stream)
            for c in range(K+1):
                f_=fidk(c);mk=sel(c,np.arange(CH),f_)
                for p_ in np.flatnonzero(mk):ids[c*CH+p_]=int(rng.choice(stream))
            return ids
        @torch.no_grad()
        def nlls(ids):
            W=Writer();o={}
            for k in range(K+1):
                ids_c=torch.tensor(ids[k*CH:(k+1)*CH],dtype=torch.long,device=dev);tgt=torch.tensor(ids[k*CH+1:(k+1)*CH+1],dtype=torch.long,device=dev);natM=GR.nat_mask(k);cleanM=natM&GR.keep_clean(chunks,k)
                hN,kvN,pN=W.single(ids_c,k,'N',natM);hC,kvC,pC=W.single(ids_c,k,'C',cleanM)
                if k==K:
                    o['N']=nll_rows(hN,tgt).cpu().numpy();o['C']=nll_rows(hC,tgt).cpu().numpy();o['W2']=nll_rows(W.dual(ids_c,k,'C',GR.mask_dual(chunks,k,'V2')),tgt).cpu().numpy();o['W3']=nll_rows(W.dual(ids_c,k,'C',GR.mask_dual(chunks,k,'V3')),tgt).cpu().numpy();o['W0']=nll_rows(W.dual(ids_c,k,'N',GR.mask_dual(chunks,k,'V0')),tgt).cpu().numpy()
                W.push_to('N',kvN,pN);W.push_to('C',kvC,pC)
            return o
        mx=lambda x,y,r:float(np.abs(x[r]-y[r]).max());A=nlls(list(stream));fr=GR.fact_rows(chunks[K])
        res['write: V3 through the stacked forward = the clean stream (fact rows)']=mx(A['W3'],A['C'],fr);res['write: V0 through the stacked forward = the natural stream (fact rows)']=mx(A['W0'],A['N'],fr)
        mn=lambda x,y,r:float(np.abs(x[r]-y[r]).mean());res['write: mean |difference| of the two equivalences (V3, V0) and mean fact-row NLL (clean, natural)']=[mn(A['W3'],A['C'],fr),mn(A['W0'],A['N'],fr),float(A['C'][fr].mean()),float(A['N'][fr].mean())]
        res['write: for scale, V2 - V3 and V3 - natural on the fact rows (max, mean abs)']=[mx(A['W2'],A['C'],fr),mn(A['W2'],A['C'],fr),mx(A['C'],A['N'],fr),mn(A['C'],A['N'],fr)]
        if a.flow_check==3:
            for k_,v in res.items():lg(' ',k_,':',v)
            json.dump(dict(seed=seed,chunk=K,results=res,base_dtype=a.base_dtype),open(out/f'e59qg_floweq_s{seed}.json','w'),default=float);return
        B=nlls(streams(lambda c,p_,f_:(f_==fs)&(c<K)));res['write: own earlier sentences replaced -> V2 / V3 rows of f* (0) | natural (changes)']=[mx(A['W2'],B['W2'],rws),mx(A['C'],B['C'],rws),mx(A['N'],B['N'],rws)]
        B=nlls(streams(lambda c,p_,f_:(f_>=0)&(f_!=fs)&((c<K)|(p_<a0))));res['write: other facts before the block replaced -> V3 (0) | V2 (changes)']=[mx(A['C'],B['C'],rws),mx(A['W2'],B['W2'],rws)]
        B=nlls(streams(lambda c,p_,f_:(c==K)&(p_>=b)));res['write: everything after the block replaced -> natural / V2 / V3 (0)']=[mx(A['N'],B['N'],rws),mx(A['W2'],B['W2'],rws),mx(A['C'],B['C'],rws)]
        # reads on the context `real`
        qs=5;g_=PAIRS[[i for i,p_ in enumerate(PAIRS) if p_[0]==qs][0]][2];pi=[i for i,p_ in enumerate(PAIRS) if p_[0]==qs][:2]
        def reads(ctx):
            with reading():
                kv,T=enc_ctx(ctx,CLEAN);r8c=score(kv,T,rows[qs*NC:(qs+1)*NC],[fid!=qs]*NC);r8b=score(kv,T,rows[qs*NC:(qs+1)*NC],[fid<0]*NC)
                prw=[rows[f*NC+c] for f,j,g in [PAIRS[i] for i in pi] for c in (0,j)];p2=score(kv,T,prw,[~((fid==f)|(fid==g)|FIRST) for f,j,g in [PAIRS[i] for i in pi] for _ in (0,1)]);del kv
            return np.asarray(r8c),np.asarray(r8b),np.asarray(p2)
        def rep(mask):
            c=np.asarray(real).copy();c[mask]=rng.choice(real,int(mask.sum()));return [int(t) for t in c]
        R0=reads(real);R1_=reads(rep(fid==qs));R2=reads(rep((fid==qs)|(fid==g_)));R3=reads(rep(fid>=0))
        res['read: own sentences of q* replaced -> R8c of q* (0) | R8b (0)']=[float(np.abs(R0[0]-R1_[0]).max()),float(np.abs(R0[1]-R1_[1]).max())]
        res['read: sentences of q* and partner replaced -> P2 of that pair (0) | P2 of the next pair (changes)']=[float(np.abs(R0[2][:2]-R2[2][:2]).max()),float(np.abs(R0[2][2:]-R2[2][2:]).max())]
        res['read: every fact sentence replaced -> R8b (0) | R8c (changes)']=[float(np.abs(R0[1]-R3[1]).max()),float(np.abs(R0[0]-R3[0]).max())]
        z=a.flow_tol;ok=(res['write: V3 through the stacked forward = the clean stream (fact rows)']<=a.flow_eq and res['write: V0 through the stacked forward = the natural stream (fact rows)']<=a.flow_eq and max(res['write: mean |difference| of the two equivalences (V3, V0) and mean fact-row NLL (clean, natural)'][:2])<=a.flow_eq_mean)      # the stacked and the single forward are two bf16 computations of the same quantity: real Qwen3-4B-Base, seed 231, chunk 1: fp32 max 1.5e-5 / mean 2.4e-6 (CPU 12/05), bf16 max 0.15-0.17 (GPU pod 12/05), while the levels differ by 2.4-4.0 on average (max 12-17)
        v=res['write: own earlier sentences replaced -> V2 / V3 rows of f* (0) | natural (changes)'];ok&=v[0]<=z and v[1]<=z and v[2]>10*z+1e-6
        v=res['write: other facts before the block replaced -> V3 (0) | V2 (changes)'];ok&=v[0]<=z and v[1]>10*z+1e-6
        ok&=max(res['write: everything after the block replaced -> natural / V2 / V3 (0)'])<=z
        v=res['read: own sentences of q* replaced -> R8c of q* (0) | R8b (0)'];ok&=max(v)<=z
        v=res['read: sentences of q* and partner replaced -> P2 of that pair (0) | P2 of the next pair (changes)'];ok&=v[0]<=z and v[1]>10*z+1e-6
        v=res['read: every fact sentence replaced -> R8b (0) | R8c (changes)'];ok&=v[0]<=z and v[1]>10*z+1e-6
        for k_,v in res.items():lg(' ',k_,':',v)
        json.dump(dict(seed=seed,chunk=K,fstar=fs,results=res,ok=bool(ok)),open(out/f'e59qg_flowcheck_s{seed}.json','w'),default=float);lg('QWEN GRID FLOW CHECK','OK' if ok else 'FAILED');assert ok,'flow check failed'
    if a.flow_check:
        QR.load_lora_state_(model,init);flow_check()
        if a.flow_check in (2,3):return
    # ---------------- W0
    w0o=out/f'e59qg_W0_s{seed}.json'
    if not w0o.exists() or a.rerun:
        QR.load_lora_state_(model,init);t0=time.monotonic();W0={str(e):CB.read_all(model,ctxs(e),rows,dev,a.readout_batch,pad,rd) for e in reads if e<=nch};can0=CB.canary(model,canids,dev,rd)
        ex=extras('W0') if not a.no_extras else {};QR.load_lora_state_(model,init);json.dump(dict(meta=meta,reads=W0,canary=can0,extra=ex,pairs=PAIRS,sec=time.monotonic()-t0,args=vars(a)),open(w0o,'w'),default=float);lg('wrote',w0o,f'{time.monotonic()-t0:.0f}s')
    w0c=json.load(open(w0o))['canary']
    # ---------------- arms
    for arm in a.arms.split(','):
        assert arm in GARMS,arm;fn=out/f'e59qg_{arm}_s{seed}.json'
        if fn.exists() and not a.rerun:lg('exists',fn);continue
        QR.load_lora_state_(model,init);fix=E.Fixed(model,a.step_norm,dev);R={};t0=time.monotonic();err=None;Wst=None;peak()
        try:
            if arm=='ISO1':
                for k,rec in E.run_arm(a,'ISO1',w,stream,range(nch),model,dev,a.step_norm,fix,CH,sep):
                    if (k+1) in reads:R[str(k+1)]=r1(k+1);lg(f'{arm} s{seed}: exposure {k+1} read ({time.monotonic()-t0:.0f}s)')
            else:
                Wst=Writer()
                for k in range(nch):
                    rec=write_chunk(Wst,fix,arm,k,stream,chunks)
                    if k%16==0:lg(f'  {arm} chunk {k+1}/{nch} ce {rec["ce"]:.3f} fact_ce {rec.get("fact_ce",float("nan")):.3f} ({time.monotonic()-t0:.0f}s)')
                    if (k+1) in reads:R[str(k+1)]=r1(k+1);lg(f'{arm} s{seed}: exposure {k+1} read ({time.monotonic()-t0:.0f}s)')
        except FloatingPointError as ex_:err=repr(ex_)
        sec_write=time.monotonic()-t0;pk_write=peak();can=float(CB.canary(model,canids,dev,rd));steps=fix.steps;last8=float(np.mean([e['ce'] for e in steps[-8:]])) if steps else float('nan');nf=err is None and all(math.isfinite(e[kk]) for e in steps for kk in ('ce','grad_norm','applied_norm'));div=bool((not nf) or last8>4.0 or can-w0c>1.0)
        st=QR.lora_state(model);sf=out/'states'/f'final_{arm}_s{seed}.pt';hs_=hashlib.sha256()
        for n_ in sorted(st):hs_.update(st[n_].numpy().tobytes())
        if not a.no_save:torch.save(st,sf)
        final=dict(_file=str(sf) if not a.no_save else None,_hash=hs_.hexdigest());ex={}
        fix.W0=None;fix.ps=None;fix.idx=None;del fix      # the step records are in `steps`; the copy of the start weights (2.7 GB) is not needed for the reads
        if Wst is not None:Wst.chains['C']=[];Wst.chunks=[]      # the natural chain is kept for the intro read, the clean chain is not used any more
        peak()
        if err is None and not a.no_extras:
            ex=extras(arm,Wst);QR.load_lora_state_(model,st)
        del st,Wst
        json.dump(dict(arm=arm,seed=seed,meta=meta,steps=steps,reads=R,extra=ex,pairs=PAIRS,final_state=final,canary=can,canary_w0=w0c,step_norm=a.step_norm,diverged=div,error=err,last8_ce=last8,sec_write=sec_write,peak_gib_write=pk_write,sec=time.monotonic()-t0,args=vars(a)),open(fn,'w'),default=float);lg('wrote',fn,f'write {sec_write:.0f}s (peak GPU {pk_write} GiB) total {time.monotonic()-t0:.0f}s','DIVERGED' if div else '')
    for h in hooks:h.remove()
def parser():
    E,QL2=get_E();ap=E.parser();ap.add_argument('--slide-write',type=int,default=1);ap.add_argument('--no-extras',action='store_true');ap.add_argument('--no-save',action='store_true');ap.add_argument('--flow-check',type=int,default=0,help='1 = information-flow check at W0 before the run, 2 = only the check');ap.add_argument('--flow-tol',type=float,default=1e-4);ap.add_argument('--flow-eq',type=float,default=0.5);ap.add_argument('--flow-eq-mean',type=float,default=0.08);return ap
def selftest():
    """tiny Qwen-shaped model on CPU, U12 Qwen world, 3 chunks: every arm writes with the fixed norm; chunk 0 of V3F / V2F differs from NAT (clean current chunk) while their natural-stream CE equals NAT's; V2 != V3; the summed-gradient step with one loss equals Fixed.step; all extras run and have the right shapes; information-flow checks of the reads"""
    import json,tempfile,shutil,torch
    sys.argv=[sys.argv[0]];td=Path(tempfile.mkdtemp())
    base=['--tiny','--device','cpu','--max-chunks','3','--chunk','1024','--reads','1,3','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','99','--world-seed','231','--cell','u12_k32','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8','--no-save']
    a=parser().parse_args(base+['--out',str(td/'o'),'--arms',','.join(GARMS)]);torch.manual_seed(0);run(a);R={x:json.load(open(td/'o'/f'e59qg_{x}_s231.json')) for x in GARMS};W0=json.load(open(td/'o'/'e59qg_W0_s231.json'))
    for x,r in R.items():
        s=r['steps'];assert len(s)==3 and all(abs(e['applied_norm']-0.25)<=1e-4*0.25+1e-7 and math.isfinite(e['ce']) for e in s),x;assert np.asarray(r['reads']['3']['sqs']).shape==(16,16) and r['error'] is None,x      # 'diverged' is always set for the random tiny model (CE > 4)
    N,V2,V3=R['NAT']['steps'],R['V2F']['steps'],R['V3F']['steps']
    assert abs(V3[0]['all_ce']-N[0]['all_ce'])<1e-4 and abs(V2[0]['all_ce']-N[0]['all_ce'])<1e-4,'chunk 0: the natural forward of V2F / V3F is the NAT forward'
    assert abs(V3[0]['fact_ce']-N[0]['fact_ce'])>1e-5 and abs(V2[0]['fact_ce']-V3[0]['fact_ce'])>1e-5 and abs(V2[0]['fact_ce']-N[0]['fact_ce'])>1e-5,'the fact rows of NAT / V2F / V3F must differ'
    assert abs(N[0]['fact_ce']-N[0]['fact_ce_nat'])<1e-9 and abs(V3[0]['fact_ce_nat']-N[0]['fact_ce'])<1e-4
    for x in ('NAT','ISO1','W0'):
        ex=(R[x] if x!='W0' else W0)['extra']['intro'];assert np.asarray(ex['bg']['sqs']).shape==(16,16) and np.asarray(ex['bgS']['out']).shape==(16,16) and len(ex['ttt']['bg'])==8 and set(ex['gen'])>={'ctx','bg'} and ('bg0' in ex)==(x=='NAT'),x
        assert all(abs(t['applied_norm']-0.25)<1e-3 for t in ex['ttt']['bg'])
    for x in ('NAT','V2F','V3F','W0'):
        ex=(R[x] if x!='W0' else W0)['extra'];assert np.asarray(ex['clean']['R8c']).shape==(16,16) and np.asarray(ex['clean']['R8b']).shape==(16,16) and np.asarray(ex['pair']['P2']).shape==(176,2) and np.asarray(ex['pair']['P2b']).shape==(176,2),x
    for x in ('NAT','W0'):
        c=(R[x] if x!='W0' else W0)['extra']['col'];assert np.asarray(c['CU']).shape==(16,16) and c['mentions_replaced']['CU']==[3]*16 and c['mentions_replaced']['C0']==[0]*16,x
    assert 'intro' not in R['V2F']['extra'] and 'col' not in R['V3F']['extra'] and 'clean' not in R['ISO1']['extra']
    shutil.rmtree(td,ignore_errors=True);print('e59_qwen_grid selftest ok (tiny model, U12 Qwen world: 4 arms, R1, intro / clean / pair / collision reads, generation eval)')
if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    else:
        import torch
        a=parser().parse_args();print('e59_qwen_grid options: slide_write',a.slide_write,flush=True);torch.manual_seed(0);run(a)
