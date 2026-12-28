"""[_d (12/28): bug fix after 1411d (checks 1-5 passed, the pilot stopped at the W0 read): Patch(m, None) zipped the layers with None (TypeError); now a None state = the checkpoint fast weights for every layer. Everything else = e63_e2ttt_bind_c.py.]
[_c (12/28): memory fix after 1411c (OOM in check 5 at the 128K forward): the cached SWA window (fla Cache: x[:, -512:].contiguous(), a no-op on a contiguous slice) and the tail buffers of chunk_ttt_momentum are VIEWS of the full-length per-layer k / v, so every layer's cache entry kept its whole k / v alive (measured: 64 MiB storage behind a 512-token window at 16K, +0.2 GiB per 1K tokens). A forward hook on every TTT layer replaces the cached recurrent-state tensors by contiguous copies right after the layer (values identical; official files unchanged); everything else = e63_e2ttt_bind_b.py.]
[_b (12/28): smoke checks 2 / 3 corrected after job 1411b: the max over the whole vocabulary of |log p diff| is dominated by bf16 rounding (outputs at a position depend on the sequence length at bf16 level: hidden-state differences of one bf16 ulp; very low-probability tokens then differ by > 1 nat); the checks now use the KL divergence, the target-token |log p diff| (mean / median) and top-1 agreement, and check 2 adds a decode that crosses a TTT update inside the cache path (1024 -> 1560, update at 1536). Check 3 clears the SWA KV by zero-length tensors (None breaks the cache update). Everything else = e63_e2ttt_bind.py (job 1411b), unchanged.]
Native-TTT BindBench on E2-TTT MLP 1.3B (zeyun-zhong/e2-ttt-mlp-1.3B-15B; job 1411 smoke / 1412 main; Hans 12/28 KST "랩 A100에서 E²-TTT MLP 1.3B 스모크 테스트 ... 스모크 결과에서 수치적으로 안정적이고 정상적인 추론이 확인되면 4시드 본 실행"; GPU; runs in the separate PyTorch environment /home/solhnsol/workspace/ext/.venv-e2ttt with the official e2_ttt package (github.com/zeyun-zhong/E2-TTT @0d1da37, unchanged); NEW file; implementation thread 12/28; EXPLORATORY, no threshold; the binding direction is NOT a criterion for the main run).
Model facts used (code read 12/28): every layer = sliding-window attention (window 512, local RoPE) + a TTT branch whose fast weights (w0, w1) are updated once per 512-token TTT chunk (closed-form momentum + decay); in eval mode the first forward call over a sequence runs chunk_ttt_momentum (all complete 512-token chunks applied, momentum carried across chunks, the incomplete tail kept as a token buffer) and returns the 9-item recurrent state (w0, w1, buf_k, buf_v, buf_lr, buf_log_decay, buf_log_momentum, m_w0, m_w1) and the SWA KV (attn_state) separately in the cache; further calls are token-by-token only (assert l == 1).
State at an exposure point = ONE native forward over BOS + stream[: end of exposure e] (the update rule is the model's own; nothing is approximated); the tokens after the last complete 512-token TTT chunk are still in the buffer (not yet written) and are recorded per exposure (pending tokens, which read facts have their last mention there).
FROZEN READ with the SWA KV removed: the layer parameters (w0, w1) are replaced by the state's (w0, w1) and every candidate row (BOS + question + candidate, < 512 tokens) is scored by a fresh forward without cache: the attention sees only the row, the TTT branch reads the patched fast weights and never updates (no 512-token chunk completes); the parameters are restored after every read. Candidate contamination is impossible by construction (every row starts from the same patched weights; checked: alone vs batched vs reversed order, parameters bit-identical before / after) and in-row updates cannot occur (checked: a cache-based token-by-token decode of a row leaves w0 / w1 / momentum unchanged).
Reads per exposure e in {1, 2, 4, 8, 16, 32, 64, 128}: IMM = right after the exposure (KV removed); DEL<B> = after B tokens of neutral background (SQuAD, no world name / place) streamed natively after the exposure, B in {512, 2048, 8192} (KV removed); W0 = the checkpoint's fast weights. Streams: U12 (32 facts per 1280-token chunk, 16 read + 16 extra) and FACT-ONLY (the same fact sentences without background). Items: 16 read facts x 16 candidates (gold, 11 exposed others, 4 never exposed). Measures (analysis): familiarity, matched binding (vs W0), answer / candidate-set / within-set NLL over the 12 exposed, top-1, rank; online NLL of the stream (one native forward).
  smoke:  python3 e63_e2ttt_bind.py smoke --data D --out O [--seed 231]
  run:    python3 e63_e2ttt_bind.py run --data D --out O --seed 231 [--expo 1,2,4,8,16,32,64,128] [--bg 512,2048,8192] [--streams u12,factonly]"""
import sys,os,json,time,math,glob,pathlib,copy
import numpy as np
import torch
HUB=pathlib.Path.home()/'.cache/huggingface/hub'
MID='models--zeyun-zhong--e2-ttt-mlp-1.3B-15B';CHM=1280;TTC=512
def log(*x):print(*x,flush=True)
def load():
    import e2_ttt  # registers the config / model classes
    from transformers import AutoModelForCausalLM
    snap=sorted(glob.glob(str(HUB/MID/'snapshots/*')))[0]
    m=AutoModelForCausalLM.from_pretrained(snap,torch_dtype=torch.bfloat16).cuda().eval();install_hooks(m);return m,snap
def ttt_layers(m):return [b.attn for b in m.model.layers]
def _detach_buffers(mod,inp,out):
    pkv=out[2] if isinstance(out,tuple) and len(out)>2 else None
    if pkv is None or len(pkv)<=mod.layer_idx:return
    st=pkv[mod.layer_idx];rs=st.get('recurrent_state') if isinstance(st,dict) else None
    if rs is not None and isinstance(rs,(tuple,list)):st['recurrent_state']=tuple(x.contiguous().clone() if torch.is_tensor(x) else x for x in rs)
    at=st.get('attn_state') if isinstance(st,dict) else None
    if at is not None:st['attn_state']=[x.clone() for x in at]      # the cached 512-token window is a slice x[:, -512:] of the full-length k / v; .contiguous() on it is a no-op, so the whole tensor stayed alive
def install_hooks(m):
    for l in ttt_layers(m):l.register_forward_hook(_detach_buffers)
@torch.no_grad()
def native(m,ids,want_nll=False):
    """one native eval forward over ids (list / array incl. BOS) -> (cache, per-token NLL or None)"""
    from fla.models.utils import Cache
    x=torch.as_tensor(np.asarray(ids,np.int64),device='cuda')[None];cache=Cache()
    out=m.model(input_ids=x,past_key_values=cache,use_cache=True);h=out.last_hidden_state;nll=None
    if want_nll:
        nl=[]
        for s in range(0,h.shape[1]-1,8192):
            lg=m.lm_head(h[0,s:min(s+8192,h.shape[1]-1)]).float();tg=x[0,s+1:s+1+lg.shape[0]];nl.append((torch.logsumexp(lg,-1)-lg.gather(-1,tg[:,None])[:,0]).cpu())
        nll=torch.cat(nl).numpy()
    return out.past_key_values,nll
def fast_state(cache,L):
    """per layer (w0, w1, m_w0, m_w1, pending buffer length) from the cache"""
    out=[]
    for i in range(L):
        rs=cache[i]['recurrent_state'];out.append(dict(w0=rs[0].detach().clone(),w1=rs[1].detach().clone(),m0=rs[7].detach().clone(),m1=rs[8].detach().clone(),buf=int(rs[2].shape[-1])))
    return out
class Patch:
    """temporarily replace the layer fast-weight parameters by a state's (w0, w1)"""
    def __init__(s,m,state):s.m=m;s.state=state
    def __enter__(s):
        s.orig=[]
        lays=ttt_layers(s.m)
        for lay,st in zip(lays,s.state if s.state is not None else [None]*len(lays)):
            s.orig.append((lay.w0.data.clone(),lay.w1.data.clone()))
            if st is not None:lay.w0.data.copy_(st['w0'].reshape(lay.w0.shape).to(lay.w0.dtype));lay.w1.data.copy_(st['w1'].reshape(lay.w1.shape).to(lay.w1.dtype))
        return s
    def __exit__(s,*a):
        for lay,(w0,w1) in zip(ttt_layers(s.m),s.orig):lay.w0.data.copy_(w0);lay.w1.data.copy_(w1)
@torch.no_grad()
def score_rows(m,rows,spans,bs=64):
    """summed log p of the candidate tokens of each row (fresh forward, no cache; rows < 512 tokens, right padding)"""
    res=[]
    for i in range(0,len(rows),bs):
        R=rows[i:i+bs];S=spans[i:i+bs];T=max(len(r) for r in R);assert T<TTC,'rows must stay below one TTT chunk (no in-row update)'
        x=torch.full((len(R),T),2,dtype=torch.long,device='cuda')
        for j,r in enumerate(R):x[j,:len(r)]=torch.as_tensor(r)
        lg=m(input_ids=x,use_cache=False).logits.float();lp=torch.log_softmax(lg,-1)
        for j,(a,b) in enumerate(S):res.append(float(lp[j,a-1:b-1].gather(-1,x[j,a:b,None])[:,0].sum()))
    return np.asarray(res)
def item_rows(items):
    rows=[];spans=[]
    for it in items:
        for c in it['cands']:r=list(it['prefix'])+list(c);rows.append(r);spans.append((len(it['prefix']),len(r)))
    return rows,spans
def read(m,state,items):
    rows,spans=item_rows(items)
    with Patch(m,state):s=score_rows(m,rows,spans)
    return s.reshape(len(items),-1)
def wnorm(st):return dict(w0=float(np.mean([x['w0'].float().norm().item() for x in st])),w1=float(np.mean([x['w1'].float().norm().item() for x in st])),finite=bool(all(torch.isfinite(x['w0']).all().item() and torch.isfinite(x['w1']).all().item() for x in st)))
def load_data(D,seed):
    z=np.load(f'{D}/e2ttt_s{seed}.npz');meta=json.load(open(f'{D}/e2ttt_s{seed}.json'));return z,meta
def expo_info(meta,e,prefix_len,stream='u12',fo_len=None):
    """pending (unwritten) tokens after the exposure and which read facts have their last mention inside them"""
    pend=prefix_len%TTC;written=prefix_len-pend;facts=[]
    if stream=='u12':
        k=e-1
        for f,s_,en in meta['sents'][k]:
            if f<16 and 1+k*CHM+en>written:facts.append(f)
    return dict(prefix_tokens=prefix_len,pending_tokens=pend,written_tokens=written,read_facts_last_mention_pending=facts)
def run(a):
    m,snap=load();L=len(ttt_layers(m));z,meta=load_data(a.data,a.seed);bos=meta['bos'];items=meta['items'];out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    EX=[int(x) for x in a.expo.split(',')];BG=[int(x) for x in a.bg.split(',') if x];res=dict(seed=a.seed,snapshot=snap,expo=EX,bg=BG,streams={},timing={})
    torch.cuda.reset_peak_memory_stats();t0=time.monotonic();res['W0']=read(m,None,items).tolist();res['timing']['read_W0_s']=time.monotonic()-t0
    st0=[dict(w0=l.w0.data,w1=l.w1.data) for l in ttt_layers(m)];res['W0_norm']=wnorm(st0)
    bg=z['background'].tolist()
    for sname in a.streams.split(','):
        if sname=='u12':S=z['stream'].tolist();ends={e:e*CHM for e in EX}
        else:
            S=z['factonly'].tolist();cl=np.cumsum(meta['factonly_len']);ends={e:int(cl[e-1]) for e in EX}
        R=res['streams'][sname]={}
        t=time.monotonic();_,nll=native(m,[bos]+S,want_nll=True);R['online_nll']=dict(mean=float(nll.mean()),per_chunk=[float(nll[max(0,(k*CHM if sname=='u12' else int(np.r_[0,cl][k]))):(k+1)*CHM if sname=='u12' else int(cl[k])].mean()) for k in range(128)]);res['timing'][f'{sname}_online_nll_s']=time.monotonic()-t;del nll
        for e in EX:
            pre=[bos]+S[:ends[e]];E=R[str(e)]={}
            t=time.monotonic();cache,_=native(m,pre);st=fast_state(cache,L);del cache;E['info']=expo_info(meta,e,len(pre),sname);E['norm']=wnorm(st);E['IMM']=read(m,st,items).tolist();res['timing'].setdefault(f'{sname}_imm_s',[]).append(time.monotonic()-t)
            for B in BG:
                t=time.monotonic();cache,_=native(m,pre+bg[:B]);stb=fast_state(cache,L);del cache;E[f'DEL{B}']=read(m,stb,items).tolist();E[f'DEL{B}_norm']=wnorm(stb);E[f'DEL{B}_pending']=(len(pre)+B)%TTC;res['timing'].setdefault(f'{sname}_del{B}_s',[]).append(time.monotonic()-t);del stb
            del st;log(f'seed {a.seed} {sname} e{e}: prefix {len(pre)} pending {E["info"]["pending_tokens"]} | w0 norm {E["norm"]["w0"]:.2f} finite {E["norm"]["finite"]} | {time.monotonic()-t:.1f}s')
    res['peak_mem_gb']=torch.cuda.max_memory_allocated()/2**30;res['total_s']=time.monotonic()-t0
    json.dump(res,open(out/f'e2ttt_bind_s{a.seed}.json','w'));log(f'wrote {out}/e2ttt_bind_s{a.seed}.json; total {res["total_s"]:.0f}s, peak memory {res["peak_mem_gb"]:.1f} GiB')
def smoke(a):
    """the 6 smoke checks of Hans 12/28; prints CHECK lines and writes smoke json; exits non-zero only on a broken invariant (numerics / freezing / carry)"""
    from fla.models.utils import Cache
    m,snap=load();L=len(ttt_layers(m));z,meta=load_data(a.data,a.seed);bos=meta['bos'];items=meta['items'];out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);R=dict(snapshot=snap,checks={});torch.cuda.reset_peak_memory_stats();T0=time.monotonic()
    from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(snap)
    # 1 loading and normal LM inference
    lm=z['lmtext'].tolist();_,nll=native(m,[bos]+lm[:2048],want_nll=True);prompt='The capital of France is';ids=tk(prompt,return_tensors='pt').input_ids.cuda()
    g=m.generate(ids,max_new_tokens=24,do_sample=False);gen=tk.decode(g[0][ids.shape[1]:]);R['checks']['1_lm']=dict(dclm_nll_2k=float(nll.mean()),generation=gen);log(f'CHECK1 DCLM NLL first 2048 tokens {nll.mean():.3f} nats/token; greedy "{prompt}" -> {gen!r}');assert np.isfinite(nll).all() and nll.mean()<6.0
    # 2 carry of fast weights, momentum, buffer and SWA KV in the cache path vs one forward: (a) prefix 1000 (buffer 488) -> 60 tokens one by one (the buffer fills at 1024 -> one update inside the cache path); (b) prefix 1024 (buffer empty) -> 536 tokens (update at 1536)
    def cmp(lp,full,tg):
        a=lp.gather(-1,tg[:,None])[:,0];b=full.gather(-1,tg[:,None])[:,0];d=(a-b).abs()
        return dict(kl_mean=float((lp.exp()*(lp-full)).sum(-1).mean()),target_dlogp_mean=float(d.mean()),target_dlogp_median=float(d.median()),target_dlogp_max=float(d.max()),top1_agree=float((lp.argmax(-1)==full.argmax(-1)).float().mean()),vocab_max_dlogp=float((lp-full).abs().max()))
    R['checks']['2_carry']={}
    for P,N in ((1000,1060),(1024,1560)):
        seq=[bos]+lm[:N];x=torch.as_tensor(seq,device='cuda')[None]
        with torch.no_grad():
            full=torch.log_softmax(m(input_ids=x[:,:N],use_cache=False).logits[0,P:N].float(),-1);cache=Cache();o=m(input_ids=x[:,:P],past_key_values=cache,use_cache=True);cache=o.past_key_values;steps=[]
            for t in range(P,N):o=m(input_ids=x[:,t:t+1],past_key_values=cache,use_cache=True);cache=o.past_key_values;steps.append(torch.log_softmax(o.logits[0,-1].float(),-1))
        r=cmp(torch.stack(steps),full,x[0,P+1:N+1]);r['buffer_after']=fast_state(cache,L)[0]['buf'];R['checks']['2_carry'][f'{P}-{N}']=r
        log(f'CHECK2 cache token-by-token {P}->{N} vs one forward: KL mean {r["kl_mean"]:.2e}, target |dlogp| mean {r["target_dlogp_mean"]:.3f} median {r["target_dlogp_median"]:.3f} max {r["target_dlogp_max"]:.3f}, top-1 agree {r["top1_agree"]:.3f} (vocab max {r["vocab_max_dlogp"]:.2f}, bf16 tails); buffer after {r["buffer_after"]}')
        assert r['kl_mean']<0.02 and r['top1_agree']>=0.9 and r['target_dlogp_median']<0.05,('cache carry',P,N,r)
    # 3 SWA KV removal with the fast weights kept: prefix 1024 (buffer empty) -> (A) patched-weight fresh read of a row, (B) cache with the attn_state emptied (zero-length), token-by-token decode of the row, (C) cache with the KV kept
    row=items[0]['prefix']+items[0]['cands'][0];pre=[bos]+lm[:1023]
    with torch.no_grad():
        c,_=native(m,pre);stt=fast_state(c,L);assert stt[0]['buf']==0
        with Patch(m,stt):la=torch.log_softmax(m(input_ids=torch.as_tensor(row,device='cuda')[None],use_cache=False).logits[0].float(),-1)
        cB=copy.deepcopy(c)
        for i in range(L):
            k_,v_=cB[i]['attn_state'];cB[i]['attn_state']=[k_[:, :0].contiguous(),v_[:, :0].contiguous()]
        lb=[];lc=[];cC=c
        for t,tok in enumerate(row):
            ob=m(input_ids=torch.tensor([[tok]],device='cuda'),past_key_values=cB,use_cache=True);cB=ob.past_key_values;lb.append(torch.log_softmax(ob.logits[0,-1].float(),-1))
            oc=m(input_ids=torch.tensor([[tok]],device='cuda'),past_key_values=cC,use_cache=True);cC=oc.past_key_values;lc.append(torch.log_softmax(oc.logits[0,-1].float(),-1))
        lb=torch.stack(lb);lc=torch.stack(lc);tg=torch.as_tensor(row[1:]+[row[-1]],device='cuda')
    rB=cmp(la,lb,tg);rC=cmp(la,lc,tg);R['checks']['3_kv_removal']=dict(patched_vs_cleared_kv=rB,patched_vs_kept_kv=rC)
    log(f'CHECK3 KV removal: patched-weight fresh read vs cache with the SWA KV emptied (fast weights kept): KL mean {rB["kl_mean"]:.2e}, top-1 agree {rB["top1_agree"]:.3f}, target |dlogp| median {rB["target_dlogp_median"]:.3f}; vs KV kept: KL mean {rC["kl_mean"]:.2e} (must be clearly larger)')
    assert rB['kl_mean']<0.02 and rB['top1_agree']>=0.9 and rC['kl_mean']>5*rB['kl_mean']
    # 4 freezing: (a) contamination: alone vs batched vs reversed, parameters bit-identical; (b) in-row update: cache-based decode of a row leaves w0 / w1 / momentum unchanged; lr = 0 test: 512 tokens decoded one by one with base_lr = 0 from a state with non-zero momentum
    c,_=native(m,[bos]+lm[:4096]);st4=fast_state(c,L);rows,spans=item_rows(items[:2]);p0=[(l.w0.data.clone(),l.w1.data.clone()) for l in ttt_layers(m)]
    with Patch(m,st4):
        sb=score_rows(m,rows,spans);sr=score_rows(m,rows[::-1],spans[::-1])[::-1];sa=np.asarray([score_rows(m,[r],[s_])[0] for r,s_ in zip(rows,spans)]);sp=[(l.w0.data.clone(),l.w1.data.clone()) for l in ttt_layers(m)]
    p1=[(l.w0.data,l.w1.data) for l in ttt_layers(m)];same=all(torch.equal(a_[0],b_[0]) and torch.equal(a_[1],b_[1]) for a_,b_ in zip(p0,p1));patched_ok=all(torch.equal(a_[0],b_[0]) for a_,b_ in zip(sp,[(x['w0'].reshape(l.w0.shape).to(l.w0.dtype),) for x,l in zip(st4,ttt_layers(m))]))
    cb=copy.deepcopy(c);r0=fast_state(cb,L)
    with torch.no_grad():
        for tok in rows[0]:cb=m(input_ids=torch.tensor([[tok]],device='cuda'),past_key_values=cb,use_cache=True).past_key_values
    r1=fast_state(cb,L);inrow=max(max((x['w0'].float()-y['w0'].float()).abs().max().item(),(x['w1'].float()-y['w1'].float()).abs().max().item(),(x['m0'].float()-y['m0'].float()).abs().max().item()) for x,y in zip(r0,r1))
    for l in ttt_layers(m):l._blr=l.base_lr;l.base_lr=0.0
    cz=copy.deepcopy(c);z0=fast_state(cz,L)
    with torch.no_grad():
        for tok in lm[4096:4096+TTC]:cz=m(input_ids=torch.tensor([[tok]],device='cuda'),past_key_values=cz,use_cache=True).past_key_values
    for l in ttt_layers(m):l.base_lr=l._blr
    cn=copy.deepcopy(c)
    with torch.no_grad():
        for tok in lm[4096:4096+TTC]:cn=m(input_ids=torch.tensor([[tok]],device='cuda'),past_key_values=cn,use_cache=True).past_key_values
    z1=fast_state(cz,L);n1=fast_state(cn,L)
    rel=lambda A,B:float(np.mean([(x['w0'].float()-y['w0'].float()).norm().item()/y['w0'].float().norm().item() for x,y in zip(A,B)]))
    R['checks']['4_freeze']=dict(batched_vs_alone_max=float(np.abs(sb-sa).max()),batched_vs_reversed_max=float(np.abs(sb-sr).max()),params_restored_bit_identical=same,patched_params_equal_state=patched_ok,inrow_decode_max_change_w_and_m=inrow,inrow_buffer=r1[0]['buf']-r0[0]['buf'],lr0_rel_change_w0_one_chunk=rel(z1,z0),normal_rel_change_w0_one_chunk=rel(n1,z0),momentum_norm_before=float(np.mean([x['m0'].float().norm().item() for x in z0])))
    log(f'CHECK4 freeze: (a) batched vs alone max {R["checks"]["4_freeze"]["batched_vs_alone_max"]:.2e}, vs reversed {R["checks"]["4_freeze"]["batched_vs_reversed_max"]:.2e}, parameters restored bit-identical {same}; (b) a row decoded through the cache: max change of w0 / w1 / momentum {inrow:.2e} (buffer +{R["checks"]["4_freeze"]["inrow_buffer"]}); lr = 0 for one 512-token chunk: relative change of w0 {R["checks"]["4_freeze"]["lr0_rel_change_w0_one_chunk"]:.2e} (momentum carried, norm {R["checks"]["4_freeze"]["momentum_norm_before"]:.3e}) vs normal lr {R["checks"]["4_freeze"]["normal_rel_change_w0_one_chunk"]:.2e}')
    assert same and inrow==0.0 and R['checks']['4_freeze']['batched_vs_alone_max']<0.5
    # 5 long-stream stability: DCLM 131072 tokens and the BindBench stream, NLL per range; fast-weight norm at 2K / 8K / 32K / 64K / 128K
    t=time.monotonic();_,nl=native(m,[bos]+lm,want_nll=True);rng=[(0,2048),(2048,8192),(8192,32768),(32768,65536),(65536,131071)];R['checks']['5_long']=dict(dclm_nll={f'{a_}-{b_}':float(nl[a_:b_].mean()) for a_,b_ in rng},finite=bool(np.isfinite(nl).all()),sec_128k=time.monotonic()-t,norms={})
    for P in (2048,8192,32768,65536,131072):c,_=native(m,[bos]+lm[:P-1]);R['checks']['5_long']['norms'][str(P)]=wnorm(fast_state(c,L));del c
    S=z['stream'].tolist();_,ns=native(m,[bos]+S,want_nll=True);R['checks']['5_long']['bindbench_nll']={f'{a_}-{b_}':float(ns[a_:b_].mean()) for a_,b_ in rng+[(131071,len(ns))]};R['checks']['5_long']['bindbench_finite']=bool(np.isfinite(ns).all())
    log(f'CHECK5 long stream: DCLM NLL per range {R["checks"]["5_long"]["dclm_nll"]}; finite {R["checks"]["5_long"]["finite"]}; 128K forward {R["checks"]["5_long"]["sec_128k"]:.1f}s; fast-weight norms {R["checks"]["5_long"]["norms"]}; BindBench stream NLL {R["checks"]["5_long"]["bindbench_nll"]}')
    assert R['checks']['5_long']['finite'] and R['checks']['5_long']['bindbench_finite']
    R['peak_mem_gb_checks']=torch.cuda.max_memory_allocated()/2**30;R['checks_s']=time.monotonic()-T0;json.dump(R,open(out/'e2ttt_smoke_checks.json','w'))
    # 6 pilot: 1 seed, exposures 1 / 8 / 32 / 128, IMM and DEL2048 (+ DEL512 / DEL8192 at 128), U12 stream
    del m;torch.cuda.empty_cache()
    a.expo='1,8,32,128';a.bg='512,2048,8192';a.streams='u12';run(a)
    log(f'E2TTT SMOKE PASSED (checks {R["checks_s"]:.0f}s, peak memory {R["peak_mem_gb_checks"]:.1f} GiB)')
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--data');ap.add_argument('--out');ap.add_argument('--seed',type=int,default=231);ap.add_argument('--expo',default='1,2,4,8,16,32,64,128');ap.add_argument('--bg',default='512,2048,8192');ap.add_argument('--streams',default='u12,factonly');a=ap.parse_args()
    smoke(a) if a.mode=='smoke' else run(a)
