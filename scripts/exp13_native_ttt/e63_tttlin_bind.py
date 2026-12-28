"""Native-TTT BindBench on TTT-Linear 1.3B Pile 8K (job 1413 smoke / 1414 main; Hans 12/28 KST "E²-TTT와 TTT-Linear 1.3B 모두 진행 ... TTT-Linear는 recurrent state를 유지한 채 평가"; GPU; PyTorch environment /home/solhnsol/workspace/ext/.venv-e2ttt; NEW file; implementation thread 12/28; EXPLORATORY, no threshold; the binding direction is NOT a criterion for the main run).
Checkpoint: RetentionLabs/TTT-Linear-1.3B-Base-Pile-8k (HF safetensors + modeling_ttt.py = the official ttt-lm-pytorch model code; a third-party conversion of Test-Time-Training/ttt-linear-1.3b-pile-8k, whose official files are JAX train states) -> its sanity is checked by the DCLM / stream NLL of the smoke. Model facts (code read 12/28): no attention; per layer a TTT-Linear hidden state (W1, b1 per head) updated every mini-batch of 16 tokens (eta = ttt_base_lr x learned lr / head_dim; no momentum), a 4-tap pre-conv and q/k convs; the cache supports one multi-token call (length a multiple of 16) and then token-by-token calls only.
State at an exposure point = ONE native forward with a fresh TTTCache over BOS + stream truncated to a multiple of 16 (the last <= 15 tokens are recorded as pending); W1 / b1 per layer are read from the cache.
FROZEN READ (recurrent state kept): the layer parameters W1 / b1 are replaced by the state's and ttt_base_lr is set to 0 (eta = 0: no update anywhere in the row, checked: W1 / b1 in a cache after the row are bit-identical); every row (BOS + question + candidate) is scored by a fresh forward without cache (the 3-token conv states start empty, as a new document); parameters and lr are restored after every read. Candidate contamination is impossible by construction (checked: alone vs batched vs reversed, parameters bit-identical).
Reads per exposure e in {1, 2, 4, 8, 16, 32, 64, 128}: IMM, DEL<B> (B in 512 / 2048 / 8192 tokens of neutral SQuAD background streamed natively), W0 (checkpoint state); streams U12 and FACT-ONLY; items, measures and output format as e63_e2ttt_bind.py.
  python3 e63_tttlin_bind.py smoke|run --data D --out O [--seed 231] [--expo ...] [--bg ...] [--streams ...]"""
import sys,os,json,time,glob,pathlib,copy
import numpy as np
import torch
HUB=pathlib.Path.home()/'.cache/huggingface/hub';MID='models--RetentionLabs--TTT-Linear-1.3B-Base-Pile-8k';CHM=1280;MB=16
def log(*x):print(*x,flush=True)
def load(dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    snap=sorted(glob.glob(str(HUB/MID/'snapshots/*')))[0];m=AutoModelForCausalLM.from_pretrained(snap,trust_remote_code=True,torch_dtype=dtype).cuda().eval();return m,snap
def ttt_layers(m):return [l.seq_modeling_block for l in m.model.layers]
@torch.no_grad()
def native(m,ids,want_nll=False):
    """one native forward with a fresh cache over ids truncated to a multiple of 16 -> (state list, pending, nll)"""
    n=len(ids)//MB*MB;x=torch.as_tensor(np.asarray(ids[:n],np.int64),device='cuda')[None]
    out=m.model(input_ids=x,use_cache=True,return_dict=True);cache=out.past_key_values if hasattr(out,'past_key_values') and out.past_key_values is not None else out[1]
    st=[dict(W1=cache.ttt_params_dict['W1_states'][i][0].clone(),b1=cache.ttt_params_dict['b1_states'][i][0].clone()) for i in range(len(m.model.layers))];nll=None
    if want_nll:
        h=out.last_hidden_state if hasattr(out,'last_hidden_state') else out[0];nl=[]
        for s in range(0,n-1,8192):
            lg=m.lm_head(h[0,s:min(s+8192,n-1)]).float();tg=x[0,s+1:s+1+lg.shape[0]];nl.append((torch.logsumexp(lg,-1)-lg.gather(-1,tg[:,None])[:,0]).cpu())
        nll=torch.cat(nl).numpy()
    return st,len(ids)-n,nll
class Patch:
    def __init__(s,m,state):s.m=m;s.state=state
    def __enter__(s):
        s.orig=[(l.W1.data.clone(),l.b1.data.clone()) for l in ttt_layers(s.m)];s.lr=s.m.config.ttt_base_lr
        if s.state is not None:
            for l,st in zip(ttt_layers(s.m),s.state):l.W1.data.copy_(st['W1'].to(l.W1.dtype));l.b1.data.copy_(st['b1'].to(l.b1.dtype))
        s.m.config.ttt_base_lr=0.0;return s
    def __exit__(s,*a):
        for l,(w,b) in zip(ttt_layers(s.m),s.orig):l.W1.data.copy_(w);l.b1.data.copy_(b)
        s.m.config.ttt_base_lr=s.lr
@torch.no_grad()
def score_rows(m,rows,spans,bs=64):
    res=[]
    for i in range(0,len(rows),bs):
        R=rows[i:i+bs];S=spans[i:i+bs];T=max(len(r) for r in R);x=torch.full((len(R),T),2,dtype=torch.long,device='cuda')
        for j,r in enumerate(R):x[j,:len(r)]=torch.as_tensor(r)
        lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits.float(),-1)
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
def wnorm(st):return dict(W1=float(np.mean([x['W1'].float().norm().item() for x in st])),b1=float(np.mean([x['b1'].float().norm().item() for x in st])),finite=bool(all(torch.isfinite(x['W1']).all().item() for x in st)))
def load_data(D,seed):return np.load(f'{D}/tttlin_s{seed}.npz'),json.load(open(f'{D}/tttlin_s{seed}.json'))
def run(a):
    m,snap=load();z,meta=load_data(a.data,a.seed);bos=meta['bos'];items=meta['items'];out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    EX=[int(x) for x in a.expo.split(',')];BG=[int(x) for x in a.bg.split(',') if x];res=dict(seed=a.seed,snapshot=snap,expo=EX,bg=BG,streams={},timing={})
    torch.cuda.reset_peak_memory_stats();t0=time.monotonic();res['W0']=read(m,None,items).tolist();res['timing']['read_W0_s']=time.monotonic()-t0
    res['W0_norm']=wnorm([dict(W1=l.W1.data,b1=l.b1.data) for l in ttt_layers(m)]);bg=z['background'].tolist()
    for sname in a.streams.split(','):
        if sname=='u12':S=z['stream'].tolist();ends={e:e*CHM for e in EX};bnd=[k*CHM for k in range(129)]
        else:S=z['factonly'].tolist();cl=np.cumsum(meta['factonly_len']);ends={e:int(cl[e-1]) for e in EX};bnd=[0]+[int(x) for x in cl]
        R=res['streams'][sname]={};t=time.monotonic();_,_,nll=native(m,[bos]+S,want_nll=True);R['online_nll']=dict(mean=float(nll.mean()),per_chunk=[float(nll[bnd[k]:min(bnd[k+1],len(nll))].mean()) for k in range(128)]);res['timing'][f'{sname}_online_nll_s']=time.monotonic()-t
        for e in EX:
            pre=[bos]+S[:ends[e]];E=R[str(e)]={};t=time.monotonic();st,pend,_=native(m,pre);E['info']=dict(prefix_tokens=len(pre),pending_tokens=pend);E['norm']=wnorm(st);E['IMM']=read(m,st,items).tolist();res['timing'].setdefault(f'{sname}_imm_s',[]).append(time.monotonic()-t)
            for B in BG:
                t=time.monotonic();cut=len(pre)//MB*MB;stb,pb,_=native(m,pre[:cut]+bg[:B]);E[f'DEL{B}']=read(m,stb,items).tolist();E[f'DEL{B}_norm']=wnorm(stb);E[f'DEL{B}_dropped_exposure_tokens']=len(pre)-cut;res['timing'].setdefault(f'{sname}_del{B}_s',[]).append(time.monotonic()-t)
            log(f'seed {a.seed} {sname} e{e}: prefix {len(pre)} pending {pend} | W1 norm {E["norm"]["W1"]:.2f} finite {E["norm"]["finite"]} | {time.monotonic()-t:.1f}s')
    res['peak_mem_gb']=torch.cuda.max_memory_allocated()/2**30;res['total_s']=time.monotonic()-t0
    json.dump(res,open(out/f'tttlin_bind_s{a.seed}.json','w'));log(f'wrote {out}/tttlin_bind_s{a.seed}.json; total {res["total_s"]:.0f}s, peak memory {res["peak_mem_gb"]:.1f} GiB')
def smoke(a):
    m,snap=load();z,meta=load_data(a.data,a.seed);bos=meta['bos'];items=meta['items'];out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);R=dict(snapshot=snap,checks={});torch.cuda.reset_peak_memory_stats();T0=time.monotonic()
    from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(snap);lm=z['lmtext'].tolist()
    _,_,nll=native(m,[bos]+lm[:2048],want_nll=True);ids=tk('The capital of France is',return_tensors='pt').input_ids.cuda()
    with torch.no_grad():
        cur=ids
        for _ in range(16):cur=torch.cat([cur,m(input_ids=cur,use_cache=False).logits[:,-1:].argmax(-1)],1)
    gen=tk.decode(cur[0][ids.shape[1]:]);R['checks']['1_lm']=dict(dclm_nll_2k=float(nll.mean()),generation=gen);log(f'CHECK1 DCLM NLL first 2048 tokens {nll.mean():.3f}; greedy -> {gen!r}');assert np.isfinite(nll).all() and nll.mean()<6.0
    # 2 carry: prefix 1024 (cache) then 48 tokens one by one (3 mini-batch updates) vs one forward over 1072 tokens
    seq=[bos]+lm[:1071];x=torch.as_tensor(seq,device='cuda')[None]
    with torch.no_grad():
        full=torch.log_softmax(m(input_ids=x,use_cache=False).logits[0,1024:].float(),-1);o=m.model(input_ids=x[:,:1024],use_cache=True,return_dict=True);cache=o.past_key_values if getattr(o,'past_key_values',None) is not None else o[1];steps=[]
        for t in range(1024,1072):
            oo=m(input_ids=x[:,t:t+1],cache_params=cache,use_cache=True);steps.append(torch.log_softmax(oo.logits[0,-1].float(),-1))
    d=(torch.stack(steps)-full).abs().max().item();R['checks']['2_carry']=dict(max_abs_logprob=d);log(f'CHECK2 cached token-by-token (3 mini-batch updates) vs single forward: max |log p diff| {d:.3e}');assert d<0.1
    # 4 freezing
    st4,_,_=native(m,[bos]+lm[:4096]);rows,spans=item_rows(items[:2]);p0=[(l.W1.data.clone(),l.b1.data.clone()) for l in ttt_layers(m)]
    with Patch(m,st4):
        sb=score_rows(m,rows,spans);sr=score_rows(m,rows[::-1],spans[::-1])[::-1];sa=np.asarray([score_rows(m,[r],[s_])[0] for r,s_ in zip(rows,spans)])
        r=rows[0];n=(len(r)+MB-1)//MB*MB;rp=r+[2]*(n-len(r))
        with torch.no_grad():
            o=m.model(input_ids=torch.as_tensor(rp,device='cuda')[None],use_cache=True,return_dict=True);c=o.past_key_values if getattr(o,'past_key_values',None) is not None else o[1]
        inrow=max(max((c.ttt_params_dict['W1_states'][i][0]-l.W1.data).abs().max().item(),(c.ttt_params_dict['b1_states'][i][0]-l.b1.data).abs().max().item()) for i,l in enumerate(ttt_layers(m)))
    lr_on=read_leak=None
    p1=[(l.W1.data,l.b1.data) for l in ttt_layers(m)];same=all(torch.equal(a_[0],b_[0]) and torch.equal(a_[1],b_[1]) for a_,b_ in zip(p0,p1))
    # size of the in-row leak if the update were NOT frozen (lr kept): same patched state, normal lr
    for l,st in zip(ttt_layers(m),st4):l.W1.data.copy_(st['W1']);l.b1.data.copy_(st['b1'])
    sl=score_rows(m,rows,spans)
    for l,(w,b) in zip(ttt_layers(m),p0):l.W1.data.copy_(w);l.b1.data.copy_(b)
    R['checks']['4_freeze']=dict(batched_vs_alone_max=float(np.abs(sb-sa).max()),batched_vs_reversed_max=float(np.abs(sb-sr).max()),params_restored_bit_identical=same,inrow_state_change_lr0=inrow,frozen_vs_unfrozen_score_max=float(np.abs(sb-sl).max()))
    log(f'CHECK4 freeze: (a) batched vs alone {R["checks"]["4_freeze"]["batched_vs_alone_max"]:.2e}, vs reversed {R["checks"]["4_freeze"]["batched_vs_reversed_max"]:.2e}, parameters restored bit-identical {same}; (b) lr = 0: W1 / b1 after a row max change {inrow:.2e}; frozen vs unfrozen (in-row TTT updates) candidate score max diff {R["checks"]["4_freeze"]["frozen_vs_unfrozen_score_max"]:.3f}')
    assert same and inrow==0.0 and R['checks']['4_freeze']['batched_vs_alone_max']<0.5
    # 5 long stream
    t=time.monotonic();_,_,nl=native(m,[bos]+lm,want_nll=True);rng=[(0,2048),(2048,8192),(8192,32768),(32768,65536),(65536,len(nl))];R['checks']['5_long']=dict(dclm_nll={f'{a_}-{b_}':float(nl[a_:b_].mean()) for a_,b_ in rng},finite=bool(np.isfinite(nl).all()),sec_128k=time.monotonic()-t,norms={})
    for P in (2048,8192,32768,65536,131072):st,_,_=native(m,[bos]+lm[:P-1]);R['checks']['5_long']['norms'][str(P)]=wnorm(st)
    _,_,ns=native(m,[bos]+z['stream'].tolist(),want_nll=True);R['checks']['5_long']['bindbench_nll']={f'{a_}-{b_}':float(ns[a_:b_].mean()) for a_,b_ in rng[:-1]+[(65536,len(ns))]};R['checks']['5_long']['bindbench_finite']=bool(np.isfinite(ns).all())
    log(f'CHECK5 long stream: DCLM NLL per range {R["checks"]["5_long"]["dclm_nll"]}; finite {R["checks"]["5_long"]["finite"]}; 128K forward {R["checks"]["5_long"]["sec_128k"]:.1f}s; W1 norms {R["checks"]["5_long"]["norms"]}; BindBench NLL {R["checks"]["5_long"]["bindbench_nll"]}')
    assert R['checks']['5_long']['finite'] and R['checks']['5_long']['bindbench_finite']
    R['peak_mem_gb_checks']=torch.cuda.max_memory_allocated()/2**30;R['checks_s']=time.monotonic()-T0;json.dump(R,open(out/'tttlin_smoke_checks.json','w'))
    del m;torch.cuda.empty_cache();a.expo='1,8,32,128';a.bg='512,2048,8192';a.streams='u12';run(a)
    log(f'TTTLIN SMOKE PASSED (checks {R["checks_s"]:.0f}s, peak memory {R["peak_mem_gb_checks"]:.1f} GiB)')
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--data');ap.add_argument('--out');ap.add_argument('--seed',type=int,default=231);ap.add_argument('--expo',default='1,2,4,8,16,32,64,128');ap.add_argument('--bg',default='512,2048,8192');ap.add_argument('--streams',default='u12,factonly');a=ap.parse_args()
    smoke(a) if a.mode=='smoke' else run(a)
