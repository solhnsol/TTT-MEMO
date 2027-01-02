"""E2-TTT NIAH-environment check, GPU (Hans 2027-01-02 15:35 KST "NIAH 환경 축소판"; NEW file; e63_e2ttt_bind_d.py (load / native / fast_state / Patch / score_rows) imported unchanged; run with /home/solhnsol/workspace/ext/.venv-e2ttt; implementation thread 01/02).
PART A: the e72_niah_gen.py official RULER S-NIAH-1 / S-NIAH-2 samples (512 / 2K / 8K / 16K, 100 each): native forward over the prompt (BOS + input + ' ' + gen_prefix; the model's own SWA 512 + 512-token TTT chunks), then GREEDY decoding token by token from the cache, at most 128 new tokens (max_gen_toks of the task yaml), stop at EOS; metric = the official common_utils string_match_all (postprocess_pred copied verbatim).
PART B: the relation-needle prompts: native forward over the context (needles at depth 50 %); KV ON = the e65_native_fmt_run_c KVK read (a deep copy of the cache continued with the row prefix token by token, every candidate from its own copy of the post-prefix cache); KV OFF = the context's fast weights (w0, w1) patched in and every row (BOS + prefix + ' ' + candidate) scored fresh without cache (e63 read); W0 KV OFF = the checkpoint fast weights (once per pair). Scores = summed log p of the candidate tokens; all 16 candidate scores saved per query.
  python e72_niah_run.py --data D --out O [--parts a,b] [--check] [--limit N]"""
import sys,os,json,time,copy,glob,re,argparse
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'exp13_native_ttt'))
import e63_e2ttt_bind_d as B
def log(*x):print(*x,flush=True)
def postprocess_pred(prediction):
    res=[]
    for predict_str in prediction:
        predict_str=predict_str.strip();np_pattern=re.compile(r"[\x00-\x1f]");predict_str=np_pattern.sub("\n",predict_str).strip();res.append(predict_str)
    return res
def string_match_all(preds,refs):return sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref])/len(ref) for pred,ref in zip(preds,refs)])/len(preds)
@torch.no_grad()
def prefill(m,ids):
    from fla.models.utils import Cache
    x=torch.as_tensor(np.asarray(ids,np.int64),device='cuda')[None];cache=Cache();out=m.model(input_ids=x,past_key_values=cache,use_cache=True)
    return out.past_key_values,torch.log_softmax(m.lm_head(out.last_hidden_state[0,-1]).float(),-1)
@torch.no_grad()
def step(m,tok,cache):
    o=m(input_ids=torch.tensor([[int(tok)]],device='cuda'),past_key_values=cache,use_cache=True);return torch.log_softmax(o.logits[0,-1].float(),-1),o.past_key_values
def part_a(m,tk,D,out,limit):
    A=json.load(open(D/'niah_a.json'));fn=out/'niah_a_results.json';R=json.load(open(fn)) if fn.exists() else {}
    for key,rows in A['tasks'].items():
        if key in R:log('done',key);continue
        t0=time.monotonic();res=[]
        for r in rows[:limit] if limit else rows:
            cache,lp=prefill(m,r['ids']);gen=[]
            for _ in range(128):
                t=int(lp.argmax());
                if t==tk.token_to_id('</s>'):break
                gen.append(t);lp,cache=step(m,t,cache)
            pred=tk.decode(gen,skip_special_tokens=True);sc=string_match_all(postprocess_pred([pred]),[r['outputs']])
            res.append(dict(index=r['index'],outputs=r['outputs'],pred=pred,score=sc,n_tokens=len(r['ids']),n_gen=len(gen)));del cache
        R[key]=dict(acc=float(np.mean([x['score'] for x in res])),n=len(res),sec=time.monotonic()-t0,samples=res);json.dump(R,open(fn,'w'))
        log(f'A {key}: acc {R[key]["acc"]:.3f} (n {len(res)}) {R[key]["sec"]:.0f}s')
def kvk(m,cache,q):
    """KV kept: the cache continued with the row prefix token by token, each candidate from its own copy"""
    out=np.zeros(len(q['cand_ids']));c1=copy.deepcopy(cache);lp=None
    for t in q['prefix_ids']:lp,c1=step(m,t,c1)
    for j,cand in enumerate(q['cand_ids']):
        s=float(lp[cand[0]])
        if len(cand)>1:
            c2=copy.deepcopy(c1)
            for k in range(len(cand)-1):lp2,c2=step(m,cand[k],c2);s+=float(lp2[cand[k+1]])
            del c2
        out[j]=s
    del c1
    return out
def off_rows(Q):
    rows=[];spans=[]
    for q in Q:
        for r in q['off_rows']:rows.append(r);spans.append((len(q['off_prefix_ids']),len(r)))
    return rows,spans
def part_b(m,D,out,check,limit):
    P=json.load(open(D/'niah_b_prompts.json'))['prompts'];L=len(B.ttt_layers(m));fn=out/'niah_b_results.json';R=json.load(open(fn)) if fn.exists() else dict(prompts={},w0={},checks={})
    QS={};done_w0=set(R['w0'])
    for i,p in enumerate(P[:limit] if limit else P):
        key=f"{p['seed']}_{p['pair']}_{p['variant']}_{p['length']}"
        if key in R['prompts']:continue
        qf=D/f"niah_b_q_s{p['seed']}_p{p['pair']}.json";Q=QS.setdefault(qf,json.load(open(qf))['queries']);rows,spans=off_rows(Q)
        pk=f"{p['seed']}_{p['pair']}"
        if pk not in done_w0:
            with B.Patch(m,None):w0=B.score_rows(m,rows,spans)
            R['w0'][pk]=w0.reshape(len(Q),16).tolist();done_w0.add(pk)
        t0=time.monotonic();cache,_=B.native(m,p['ids']);st=B.fast_state(cache,L);pend=st[0]['buf']
        on=np.stack([kvk(m,cache,q) for q in Q])
        with B.Patch(m,st):off=B.score_rows(m,rows,spans).reshape(len(Q),16)
        if check and not R['checks']:
            # KVK decode vs one full forward of context + row (3 rows, bf16)
            d=[]
            for q,j in ((Q[0],0),(Q[1],1),(Q[5],0)):
                ids=list(p['ids'])+q['prefix_ids']+q['cand_ids'][j];x=torch.as_tensor(ids,device='cuda')[None]
                with torch.no_grad():lg=torch.log_softmax(m(input_ids=x).logits[0].float(),-1)
                a0=len(p['ids'])+len(q['prefix_ids']);full=float(sum(lg[a0+k-1,ids[a0+k]] for k in range(len(q['cand_ids'][j]))));d.append(abs(full-on[Q.index(q),j]))
            R['checks']['KVK vs full forward, 3 rows (median, max abs)']=[float(np.median(d)),float(max(d))];log('check KVK vs full forward',R['checks'])
            assert np.median(d)<=0.1 and max(d)<=0.3,d
        R['prompts'][key]=dict(seed=p['seed'],pair=p['pair'],variant=p['variant'],length=p['length'],n_tokens=len(p['ids']),needle_span=p['needle_span'],tokens_after_needle=p['tokens_after_needle'],needle_in_last_512=p['needle_in_last_512'],pending=pend,ttt_updates=len(p['ids'])//512,KVON=on.tolist(),KVOFF=off.tolist(),sec=time.monotonic()-t0)
        del cache,st;json.dump(R,open(fn,'w'));log(f'B {key}: {len(p["ids"])} tok, pending {pend}, needle in window {p["needle_in_last_512"]}, {time.monotonic()-t0:.0f}s')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);ap.add_argument('--parts',default='a,b');ap.add_argument('--check',action='store_true');ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
    from tokenizers import Tokenizer
    m,snap=B.load();tk=Tokenizer.from_file(str(Path(snap)/'tokenizer.json'));D=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);log('model',snap)
    if 'a' in a.parts:part_a(m,tk,D,out,a.limit)
    if 'b' in a.parts:part_b(m,D,out,a.check,a.limit)
if __name__=='__main__':main()
