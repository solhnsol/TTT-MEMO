"""[e70b, 12/31 implementation thread: e70_lowrep_frozen.py (job 1432, rc=1 at the first json.dump after its GPU checks passed: numpy int64 / bool in the per-query annotations) COPIED with (1) every annotation cast to python int / bool and json.dump(default=) for numpy scalars, (2) --tiny: a random tiny model of the same family / tokenizer (CPU check of the whole run incl. the save step); everything else unchanged.]
Low-repetition 2-fact streams, FROZEN pretrained LLM baseline (Hans 12/31 13:30 + 13:36 KST: Llama-3.2-3B / Qwen3-4B / Mistral-7B with pretrained weights fixed, no TTT update; KV ON = the accessible stream context kept, KV OFF = no stream; exposures 1, 2, 4, 8, 16, 32; Recent Exact, Early Exact, paraphrase without occupation, R1; top-1, rank, matched binding, place-swap effect, KV ON / OFF paired difference, accessible prior mentions; native attention of each model; GPU; NEW file; implementation thread 12/31).
Data: experiments/exp15_lowrep/data (e67_lowrep_prep.py / e67_lowrep_exr_prep.py; the same 16 pairs, orig / swap streams, queries and 16 candidates as jobs 1424 / 1425b / 1425c / 1427). The stream TEXT = the llama3 stream decoded chunk by chunk (Llama-3.2-3B: the stored llama3 ids themselves); every other model tokenises each 1024-llama3-token chunk text separately, so the chunk boundaries (and the read points) are exact; BOS = the model's own (Qwen: <|endoftext|>).
Rows: tokens(prefix + ' ' + candidate) (the stored llama3 rows = '\\n\\n' + prefix + ' ' + candidate; the stream already ends with the '\\n\\n' separator, so the row starts right after it); scored = summed log p of the candidate tokens (fp32 logits).
KV ON at read point e: the stream prefix of e chunks is run ONCE (incremental cache, chunk by chunk), each row is appended to that cache and scored, then the cache is cropped back (no copy; Mistral sliding-window layers: a copy of the cache is used instead, checked in --selftest). If the prefix + row exceeds the model's max positions (Mistral at e32), the earliest tokens are dropped (BOS kept) and the count is recorded. KV OFF = BOS + row, once per pair (the rows do not depend on the stream, so orig / swap share it; = the W0 read of the frozen model).
Per query and read point: accessible prior mentions = the person's fact sentences (one per chunk) whose end lies inside the directly visible context (Llama / Qwen: the whole kept prefix; Mistral: the last 4096 tokens incl. the row), and whether the Exact source sentence (EX: chunk q['chunk']; EXr: its chunk) is directly visible.
  python3 e70b_lowrep_frozen.py --model llama|qwen|mistral --data D --out O [--seeds 231,...] [--pairs 0,1,2,3] [--exposures 1,2,4,8,16,32] [--check] | --selftest"""
import sys,os,json,time,glob,argparse,copy
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'scripts/exp16_frozen'))
CH=1024;EXP=[1,2,4,8,16,32]
def chunk_ids(tok,model,Z,L3):
    """-> list of 128 token lists (chunk 0 starts with the model BOS)"""
    ids=list(map(int,Z));out=[]
    for k in range(len(ids)//CH):
        c=ids[k*CH:(k+1)*CH]
        if model=='llama':out.append(c if k else [tok.bos]+c[1:]);continue
        body=c[1:] if k==0 else c;t=tok.enc(L3.decode(body));out.append(([tok.bos] if k==0 else [])+t)
    return out
def rows_of(tok,qs,cands):
    rows=[]
    for q in qs:
        p=tok.enc(q['prefix'])
        for c in cands:
            f=tok.enc(q['prefix']+' '+c)
            if not (f[:len(p)]==p and len(f)>len(p)):f=p+tok.enc(' '+c)
            rows.append((f,len(p),len(f)))
    return rows
def score_cached(model,kv,T,rows,dev,sliding):
    import torch
    res=[]
    with torch.no_grad():
        for r,a_,b_ in rows:
            c=copy.deepcopy(kv) if sliding else kv
            x=torch.tensor([r],device=dev);o=model(input_ids=x,position_ids=(T+torch.arange(len(r),device=dev))[None],past_key_values=c,use_cache=True)
            lp=o.logits[0].float().log_softmax(-1);t=torch.tensor(r[a_:b_],device=dev);res.append(float(lp[a_-1:b_-1].gather(1,t[:,None]).double().sum()))
            if not sliding:c.crop(T)
            del o,lp
    return res
def score_full(model,ctx,rows,dev):
    import torch
    res=[]
    with torch.no_grad():
        for r,a_,b_ in rows:
            lp=model(input_ids=torch.tensor([ctx+r],device=dev)).logits[0].float().log_softmax(-1);T=len(ctx);t=torch.tensor(r[a_:b_],device=dev);res.append(float(lp[T+a_-1:T+b_-1].gather(1,t[:,None]).double().sum()))
    return res
def prefill(model,ids,dev,kv=None,start=0,step=4096):
    import torch
    from transformers import DynamicCache
    kv=kv if kv is not None else DynamicCache(config=model.config)
    with torch.no_grad():
        for s in range(0,len(ids),step):
            x=torch.tensor([ids[s:s+step]],device=dev);model(input_ids=x,position_ids=(start+s+torch.arange(x.shape[1],device=dev))[None],past_key_values=kv,use_cache=True)
    return kv
def run(a):
    import torch
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    import e69_frozen_run as FR
    dev=torch.device(a.device);path=FR.snap(a.model);tok=FR.Tok(path,FR.MODELS[a.model][1]);L3=Tokenizer.from_file(str(ROOT/'data/tokenizer/llama3/tokenizer.json'));lg=lambda *x:print(*x,flush=True)
    if a.tiny:
        from transformers import AutoConfig
        cfg=AutoConfig.from_pretrained(path);cfg.num_hidden_layers=2;cfg.hidden_size=64;cfg.intermediate_size=128;cfg.num_attention_heads=4;cfg.num_key_value_heads=2;cfg.head_dim=16;cfg._attn_implementation='sdpa';torch.manual_seed(0);model=AutoModelForCausalLM.from_config(cfg).to(dev).eval()
    else:model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to(dev).eval()
    SW=getattr(model.config,'sliding_window',None);MAXP=model.config.max_position_embeddings;sliding=bool(SW);D=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lg(f'{a.model}: {path}; sliding window {SW}; max positions {MAXP}')
    for seed in [int(x) for x in a.seeds.split(',')]:
        for pair in [int(x) for x in a.pairs.split(',')]:
            fn=out/f'lrf_{a.model}_s{seed}_p{pair}.json'
            if fn.exists() and not a.rerun:lg('exists',fn);continue
            t0=time.monotonic();m=json.load(open(D/f'lr_s{seed}_p{pair}.json'));X=json.load(open(D/f'lr_exr_s{seed}_p{pair}.json'));Z=np.load(D/f'lr_llama3_s{seed}_p{pair}.npz')
            Q=m['queries'];XQ=X['queries'];cands=m['cands'];rows=rows_of(tok,Q,cands);xrows=rows_of(tok,XQ,cands);maxrow=max(len(r[0]) for r in rows+xrows)
            R=dict(model=a.model,snapshot=path,seed=seed,pair=pair,A=m['A'],B=m['B'],queries=Q,exr_queries=XQ,cands=cands,native=dict(sliding_window=SW,max_positions=MAXP),scores={'KVOFF':None,'orig':{},'swap':{}},info={'orig':{},'swap':{}},checks={})
            off=score_full(model,[tok.bos],rows,dev);xoff=score_full(model,[tok.bos],xrows,dev);R['scores']['KVOFF']=np.asarray(off).reshape(len(Q),16).tolist();R['scores']['KVOFF_EXr']=np.asarray(xoff).reshape(len(XQ),16).tolist()
            for v in ('orig','swap'):
                C=chunk_ids(tok,a.model,Z[v][:max(EXP)*CH],L3);lens=[len(c) for c in C];pos=m['positions'][v]['llama3']
                kv=None;done=0;flat=[]
                for e in sorted(int(x) for x in a.exposures.split(',')):
                    t=time.monotonic();new=[t_ for c in C[done:e] for t_ in c];flat+=new;T=len(flat);drop=0
                    if T+maxrow+1>MAXP:
                        drop=T+maxrow+1-MAXP;ctx=[tok.bos]+flat[1+drop:];kv_e=prefill(model,ctx,dev);Te=len(ctx)
                    else:
                        kv=prefill(model,new,dev,kv,start=T-len(new));kv_e=kv;Te=T
                    xi=[j for j,q in enumerate(XQ) if q['e']==e];xr=[xrows[j*16+c] for j in xi for c in range(16)]
                    S=score_cached(model,kv_e,Te,rows+xr,dev,sliding or drop>0);S=np.asarray(S);SQ=S[:len(rows)].reshape(len(Q),16);SX=S[len(rows):].reshape(len(xi),16)
                    # accessible mentions: sentence end of chunk k (llama3 offset from the chunk end, scaled to this model's chunk length)
                    ends={};cum=np.cumsum(lens[:e])
                    for k in range(e):
                        for lab in ('first','second'):
                            pp=pos[k][lab];fromend=(CH-(pp['place'][-1]+1))*lens[k]/CH;ends.setdefault(pp['person'],[]).append((k,(T-(cum[k]-fromend))))
                    vis=lambda d:(d<=T-1-drop) and (SW is None or d+maxrow<=SW)
                    def ann(q,chunk):
                        L=ends.get(q['person'],[]);return dict(accessible_mentions=int(sum(bool(vis(d)) for _,d in L)),mentions_in_prefix=int(len(L)),source_visible=(None if chunk is None else bool(any(bool(vis(d)) for k,d in L if k==chunk))))
                    R['scores'][v][str(e)]={'KVON':SQ.tolist(),'EXr':SX.tolist(),'exr_index':xi}
                    R['info'][v][str(e)]=dict(context_tokens=Te,dropped_head_tokens=drop,annotations={'q':[ann(q,q.get('chunk') if q['fmt']=='EX' else None) for q in Q],'exr':[ann(XQ[j],XQ[j]['chunk']) for j in xi]},sec=time.monotonic()-t)
                    if a.check and v=='orig' and e==1:
                        k=list(range(0,len(rows),max(1,len(rows)//16)))[:16];ref=score_full(model,flat,[rows[i] for i in k],dev);d=float(np.max(np.abs(np.asarray(ref)-S[k])));R['checks']['e1 cached (crop) vs full forward, 16 rows (max abs)']=d;lg(f'check e1: cached vs full forward max abs {d:.3g}');assert d<a.tol,d
                    lg(f'{a.model} s{seed} p{pair} {v} e{e}: context {Te} tok (dropped {drop}), {len(rows)+len(xr)} rows, {time.monotonic()-t:.0f}s')
                    done=e
                del kv
            R['timing_s']=time.monotonic()-t0;json.dump(R,open(fn,'w'),default=lambda x:x.item() if hasattr(x,'item') else str(x));lg(f'wrote {fn} {R["timing_s"]:.0f}s')
def selftest():
    import torch
    from transformers import LlamaConfig,MistralConfig,Qwen3Config,AutoModelForCausalLM
    torch.manual_seed(0);g=np.random.default_rng(0)
    for name,cfg in (('llama',LlamaConfig(vocab_size=97,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)),
                     ('qwen',Qwen3Config(vocab_size=97,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=512)),
                     ('mistral',MistralConfig(vocab_size=97,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,sliding_window=24))):
        cfg._attn_implementation='sdpa';m=AutoModelForCausalLM.from_config(cfg).eval();dev=torch.device('cpu');sl=name=='mistral'
        ctx=[1]+list(g.integers(2,97,70));rows=[]
        for _ in range(9):
            n=int(g.integers(4,10));r=list(g.integers(2,97,n));rows.append((r,int(g.integers(1,n)),n))
        kv=prefill(m,ctx[:30],dev,step=11);kv=prefill(m,ctx[30:],dev,kv,start=30,step=13)
        A=np.asarray(score_cached(m,kv,len(ctx),rows,dev,sl));Bf=np.asarray(score_full(m,ctx,rows,dev));A2=np.asarray(score_cached(m,kv,len(ctx),rows,dev,sl))
        d1=float(np.abs(A-Bf).max());d2=float(np.abs(A2-A).max());print(f'{name}: incremental prefill + cached rows vs full forward {d1:.2e}; second pass over the same cache (crop restored it) {d2:.2e}');assert d1<1e-4 and d2<1e-5
        if not sl:
            try:
                kv2=prefill(m,ctx,dev);B2=np.asarray(score_cached(m,kv2,len(ctx),rows,dev,True));assert float(np.abs(B2-Bf).max())<1e-4
            except Exception as ex_:raise
    print('e70_lowrep_frozen selftest ok')
def main():
    if '--selftest' in sys.argv:return selftest()
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--data',default='experiments/exp15_lowrep/data');ap.add_argument('--out',default='experiments/exp17_lowrep_frozen/hf')
    ap.add_argument('--seeds',default='231,232,233,234');ap.add_argument('--pairs',default='0,1,2,3');ap.add_argument('--exposures',default='1,2,4,8,16,32');ap.add_argument('--device',default='cuda');ap.add_argument('--rerun',action='store_true');ap.add_argument('--check',action='store_true');ap.add_argument('--tol',type=float,default=2e-3);ap.add_argument('--tiny',action='store_true')
    run(ap.parse_args())
if __name__=='__main__':main()
