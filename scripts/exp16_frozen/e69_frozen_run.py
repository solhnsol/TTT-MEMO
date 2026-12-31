"""Frozen-weight positive control, HF pretrained models (Llama-3.2-3B, Qwen3-4B-Base, Mistral-7B-v0.1): score every query row of e69_frozen_prep.py in contexts C0 (no context: BOS only), C1 (facts only), C1f (the same facts at the end of a 1024-token filler context, = the E2E C1 condition; the text ends with the separator) and C2 (last 8 chunks of the E2E stream), weights frozen, NO update (Hans 12/31 13:45 + 14:35 KST; GPU; NEW file; implementation thread 12/31).
Context ids = BOS + tokens(context text + stream separator) (Llama-3.2-3B: the stored llama3 ids of C2 exactly); BOS = the model's own (<|begin_of_text|>, <s>), Qwen = <|endoftext|> as the Qwen grid runs. Row = tokens(prefix + candidate) appended after the context (positions continue), score = summed log p of the candidate tokens in fp32 (log_softmax of fp32 logits; the model runs in --dtype, default fp32). Native attention of each model: Llama / Qwen full causal attention over the context; Mistral sliding window 4096 in every layer (config.sliding_window, applied by transformers) = C2 rows see only the last ~4096 context tokens directly (recorded).
Scoring: the context is run ONCE (KV cache), rows are scored in batches over a copy of that cache repeated per row (right padding, 2-D mask); --selftest (CPU, tiny random models of the three families incl. a small sliding window) asserts batched-cached scores = one full forward of context + row, and order invariance.
  python3 e69_frozen_run.py --model llama|qwen|mistral --ds bb,fq --seeds-bb 231,... --seeds-fq 211,... --prep D --out O [--ctx C0,C1,C2] [--batch 8] [--limit-q N] | --selftest"""
import sys,os,json,time,glob,argparse,hashlib,copy
from pathlib import Path
import numpy as np
HUB=Path(os.path.expanduser('~/.cache/huggingface/hub'))
MODELS={'llama':('models--meta-llama--Llama-3.2-3B','<|begin_of_text|>'),'qwen':('models--Qwen--Qwen3-4B-Base','<|endoftext|>'),'mistral':('models--mistralai--Mistral-7B-v0.1','<s>')}
def snap(m):return sorted(glob.glob(str(HUB/MODELS[m][0]/'snapshots/*')))[0]
class Tok:
    def __init__(s,path,bos):
        from tokenizers import Tokenizer
        s.t=Tokenizer.from_file(str(Path(path)/'tokenizer.json'));s.bos=s.t.token_to_id(bos);assert s.bos is not None,bos
    def enc(s,x):return s.t.encode(x,add_special_tokens=False).ids
def rows_for(tok,J):
    """-> rows [(ids, a, b)] query-major (16 per query); joint tokenisation of prefix + candidate, prefix stability checked (else prefix and candidate apart, counted)"""
    rows=[];split=0;lead=[]
    for qi,q in enumerate(J['queries']):
        cands=[c if q.get('lead',' ')==' ' else c.lstrip() for c in J['cands'][q['fact']]];p=tok.enc(q['prefix'])
        for c in cands:
            f=tok.enc(q['prefix']+c)
            if not (f[:len(p)]==p and len(f)>len(p)):f=p+tok.enc(c);split+=1
            rows.append((f,len(p),len(f)))
    return rows,split
def ctx_ids(tok,model,J,name):
    sep=J['contexts']['C1']['separator']
    if name=='C0':return [tok.bos]
    if name=='C1':return [tok.bos]+tok.enc(J['contexts']['C1']['text']+sep)
    if name=='C1f':return list(J['contexts']['C1f']['ids_llama3'])+[] if model=='llama' else [tok.bos]+tok.enc(J['contexts']['C1f']['text'])
    if name=='C2':return [tok.bos]+(list(J['contexts']['C2']['ids_llama3'])+tok.enc(sep) if model=='llama' else tok.enc(J['contexts']['C2']['text']+sep))
    raise KeyError(name)
def score(model,ctx,rows,dev,batch,pad):
    import torch
    with torch.no_grad():
        c=torch.tensor([ctx],device=dev);o=model(input_ids=c,use_cache=True);kv=o.past_key_values;T=len(ctx);res=[None]*len(rows)
        order=sorted(range(len(rows)),key=lambda i:-len(rows[i][0]))
        for g0 in range(0,len(order),batch):
            grp=order[g0:g0+batch];B=len(grp);L=max(len(rows[i][0]) for i in grp)
            ids=torch.full((B,L),pad,dtype=torch.long,device=dev);m=torch.zeros((B,T+L),dtype=torch.long,device=dev);m[:,:T]=1
            for j,i in enumerate(grp):r=rows[i][0];ids[j,:len(r)]=torch.tensor(r,device=dev);m[j,T:T+len(r)]=1
            cache=copy.deepcopy(kv);cache.batch_repeat_interleave(B)
            out=model(input_ids=ids,attention_mask=m,position_ids=(T+torch.arange(L,device=dev))[None].expand(B,L),past_key_values=cache,use_cache=True)
            lp=out.logits.float().log_softmax(-1)
            for j,i in enumerate(grp):
                r,a_,b_=rows[i];t=torch.tensor(r[a_:b_],device=dev);res[i]=float(lp[j,a_-1:b_-1].gather(1,t[:,None]).double().sum())
            del cache,out,lp
        del kv
    return res
def score_full(model,ctx,rows,dev):
    """reference: one forward of context + row per row (no cache)"""
    import torch
    res=[]
    with torch.no_grad():
        for r,a_,b_ in rows:
            x=torch.tensor([ctx+r],device=dev);lp=model(input_ids=x).logits.float().log_softmax(-1)[0];T=len(ctx);t=torch.tensor(r[a_:b_],device=dev);res.append(float(lp[T+a_-1:T+b_-1].gather(1,t[:,None]).double().sum()))
    return res
def run(a):
    import torch
    from transformers import AutoModelForCausalLM
    dev=torch.device(a.device);path=snap(a.model);tok=Tok(path,MODELS[a.model][1]);lg=lambda *x:print(*x,flush=True)
    t0=time.monotonic();model=AutoModelForCausalLM.from_pretrained(path,dtype={'fp32':torch.float32,'bf16':torch.bfloat16}[a.dtype],attn_implementation='sdpa',local_files_only=True).to(dev).eval();lg(f'{a.model}: loaded {path} in {time.monotonic()-t0:.0f}s; sliding_window {getattr(model.config,"sliding_window",None)}; max_position {model.config.max_position_embeddings}')
    pad=tok.bos;out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for ds,ss in (('bb',a.seeds_bb),('fq',a.seeds_fq)):
        if ds not in a.ds.split(','):continue
        for seed in [int(x) for x in ss.split(',') if x]:
            J=json.load(open(Path(a.prep)/f'{ds}_s{seed}.json'));fn=out/f'{a.model}_{ds}_s{seed}.json'
            if a.limit_q:J['queries']=J['queries'][:a.limit_q]
            R=json.load(open(fn)) if fn.exists() and not a.rerun else dict(model=a.model,snapshot=path,dataset=ds,seed=seed,text_sha=J['text_sha'],queries=J['queries'],cand_fact=J['cand_fact'],scores={},contexts={},native=dict(sliding_window=getattr(model.config,'sliding_window',None),max_position=model.config.max_position_embeddings,attention='sdpa'),dtype=a.dtype,args=vars(a))
            rows,split=rows_for(tok,J);R['rows_split_at_boundary']=split;R['row_tokens']=[len(r[0]) for r in rows]
            for cn in a.ctx.split(','):
                if cn in R['scores'] and not a.rerun:continue
                t=time.monotonic();ctx=ctx_ids(tok,a.model,J,cn);assert len(ctx)+max(len(r[0]) for r in rows)<=model.config.max_position_embeddings,(cn,len(ctx))
                sc=np.asarray(score(model,ctx,rows,dev,a.batch,pad)).reshape(len(J['queries']),16)
                sw=getattr(model.config,'sliding_window',None)
                R['scores'][cn]=sc.tolist();R['contexts'][cn]=dict(tokens=len(ctx),sha=hashlib.sha256(np.asarray(ctx,np.int64).tobytes()).hexdigest()[:16],directly_visible_context_tokens=min(len(ctx),sw) if sw else len(ctx),sec=time.monotonic()-t)
                if a.check and cn==a.ctx.split(',')[0]:
                    k=list(range(0,len(rows),max(1,len(rows)//24)))[:24];ref=score_full(model,ctx,[rows[i] for i in k],dev);d=float(np.max(np.abs(np.asarray(ref)-sc.reshape(-1)[k])));R.setdefault('checks',{})[f'{cn}: batched cached vs full forward, {len(k)} rows (max abs)']=d;lg(f'check {cn}: batched cached vs full forward max abs {d:.3g}');assert d<a.tol,d
                json.dump(R,open(fn,'w'));lg(f'{a.model} {ds} s{seed} {cn}: context {len(ctx)} tok, {len(rows)} rows, {time.monotonic()-t:.0f}s')
def selftest():
    import torch,tempfile
    from transformers import LlamaConfig,Qwen3Config,MistralConfig,AutoModelForCausalLM
    torch.manual_seed(0);g=np.random.default_rng(0)
    for name,cfg in (('llama',LlamaConfig(vocab_size=97,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)),
                     ('qwen',Qwen3Config(vocab_size=97,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=512)),
                     ('mistral',MistralConfig(vocab_size=97,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,sliding_window=24))):
        cfg._attn_implementation='sdpa';m=AutoModelForCausalLM.from_config(cfg).eval();dev=torch.device('cpu')
        ctx=[1]+list(g.integers(2,97,60));rows=[]
        for _ in range(11):
            n=int(g.integers(4,12));r=list(g.integers(2,97,n));a_=int(g.integers(1,n));rows.append((r,a_,n))
        A=np.asarray(score(m,ctx,rows,dev,4,0));Bf=np.asarray(score_full(m,ctx,rows,dev));C=np.asarray(score(m,ctx,rows[::-1],dev,3,0))[::-1];D0=np.asarray(score(m,[1],rows,dev,4,0));Df=np.asarray(score_full(m,[1],rows,dev))
        d1=float(np.abs(A-Bf).max());d2=float(np.abs(A-C).max());d3=float(np.abs(D0-Df).max())
        print(f'{name}: batched-cached vs full forward {d1:.2e}; row order {d2:.2e}; C0 (BOS only) {d3:.2e}; context changes scores {float(np.abs(A-D0).max()):.3f}');assert d1<1e-4 and d2<1e-4 and d3<1e-4 and np.abs(A-D0).max()>1e-3
        if name=='mistral':
            # sliding window 24: a row token at context-relative position >= 24 must not depend on the first context tokens
            ctx2=list(ctx);ctx2[1]=(ctx2[1]%95)+2;E_=np.asarray(score(m,ctx2,rows,dev,4,0));print(f'  mistral window 24, 60-token context: changing context token 1 moves row scores by {float(np.abs(E_-A).max()):.2e} (> 0 expected only through deeper layers: 2 layers x 24 < 61)');assert float(np.abs(E_-A).max())<1e-5
    print('e69_frozen_run selftest ok')
def main():
    if '--selftest' in sys.argv:return selftest()
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=list(MODELS));ap.add_argument('--ds',default='bb,fq');ap.add_argument('--seeds-bb',default='231,232,233,234,235,236,237,238');ap.add_argument('--seeds-fq',default='211,212,213,214,215,216,217,218')
    ap.add_argument('--prep',default='experiments/exp16_frozen/prep');ap.add_argument('--out',default='experiments/exp16_frozen/hf');ap.add_argument('--ctx',default='C0,C1,C1f,C2');ap.add_argument('--batch',type=int,default=8);ap.add_argument('--dtype',default='fp32');ap.add_argument('--device',default='cuda')
    ap.add_argument('--limit-q',type=int,default=0);ap.add_argument('--rerun',action='store_true');ap.add_argument('--check',action='store_true');ap.add_argument('--tol',type=float,default=2e-3);a=ap.parse_args();run(a)
if __name__=='__main__':main()
