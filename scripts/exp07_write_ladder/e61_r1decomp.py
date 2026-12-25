"""P0-2 (partial, CPU) answer-NLL decomposition on the STORED R1 reads (Hans 12/26 request P0-2; CPU only; NEW file; implementation thread 12/26; descriptive, no threshold; the decomposition terms are NOT the familiarity / binding measures and are reported next to them).
R1 = the fact-free context (BOS + SQuAD 8192 for E2E / Qwen 'sqs'), the question frame of each read fact, 16 candidate place strings scored as the SUMMED token log-probability (sequence probability of the whole candidate string, the same prefix and weights for all candidates): gold (index 0) + 11 exposed other read places + 4 never-exposed places. Candidate set C = the 12 EXPOSED candidates (gold included; the R1 read stores no other places).
  Answer NLL       = -log p(gold)                    = -s_gold
  Candidate-set NLL = -log sum_{o in C} p(o)        = -logsumexp_C s
  Within-set NLL    = -log p(gold) / sum_C p(o)     = logsumexp_C s - s_gold      (Answer = Set + Within; uniform within-set baseline ln 12 = 2.485)
  plus within-set top-1 (gold is the best of C) and gold rank in C; familiarity (exposed - never exposed change vs W0) and matched binding (gold change minus the mean change of the same place under the other questions that list it) as in the earlier analyses.
Per model, write arm and exposure: seed mean [95 % t-CI] same-sign/n of the absolute values and of the change vs W0. LIMIT: this is the R1 context (no fact sentence in the context, a question frame), not the in-stream answer position of P0-1; C has 12 of the 32 exposed places; the never-exposed 4 are outside C.
  python3 e61_r1decomp.py [--out FILE]"""
import sys,os,json,random,itertools
import numpy as np
from scipy import stats
OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
E='experiments'
E2E=[('E2E 3B Books 128K',f'{E}/exp07_write_ladder/viscross',[231,232,233,234,235,236,237,238]),('E2E 3B Books 8K',f'{E}/exp10_sizes/3b_books_8k/viscross',[231,232,233,234]),('E2E 1B Books 8K',f'{E}/exp10_sizes/1b_books_8k/viscross',[231,232,233,234]),('E2E 3B DCLM 8K',f'{E}/exp10_sizes/3b_dclm_8k/viscross',[231,232,233,234]),('E2E 125M Books 8K',f'{E}/exp10_sizes/125m_books_8k/viscross',[231,232,233,234])]
XM=[('Qwen3-1.7B',f'{E}/exp11_xmodel/qwen3_1p7b',[231,232,233,234]),('Mistral-7B',f'{E}/exp11_xmodel/mistral_7b',[231,232,233,234])]
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:7.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def cands(s):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def decomp(S,W,s):
    """S, W: [16,16] absolute scores of the arm and W0 (rows = read facts, column 0 = gold, 1..11 exposed, 12..15 never exposed)"""
    S=np.asarray(S,float)[:16];W=np.asarray(W,float)[:16];C=S[:,:12];ans=-S[:,0];setn=-lse(C);within=lse(C)-S[:,0];top=(C.argmax(1)==0).astype(float);rank=1+(C[:,1:]>C[:,:1]).sum(1)
    d=S-W;cf=cands(s);mb=np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]);fam=float(np.mean(d[:,1:12].mean(1)-d[:,12:16].mean(1)))
    return dict(answer=ans.mean(),set=setn.mean(),within=within.mean(),top1=top.mean(),rank=rank.mean(),bind=mb,fam=fam)
def report(name,get,arms,SL,EX):
    pr(f'\n################ {name}: seeds {SL}; exposures {EX}; C = 12 exposed candidates (within-set uniform ln12 = 2.485)')
    W0={(s,e):get('W0',s,e) for s in SL for e in EX}
    keys=('answer','set','within','top1','rank','fam','bind')
    for e in EX:
        pr(f'  -- exposure {e}: absolute (seed mean [t-CI]) | change vs W0 for answer / set / within')
        w0d=[decomp(W0[(s,e)],W0[(s,e)],s) for s in SL];pr(f'    W0   answer {st([x["answer"] for x in w0d])} set {st([x["set"] for x in w0d])} within {st([x["within"] for x in w0d])} top1 {np.mean([x["top1"] for x in w0d]):.3f} rank {np.mean([x["rank"] for x in w0d]):.2f}')
        for a in arms:
            ok=[get(a,s,e) is not None for s in SL]
            if not all(ok):continue
            D=[decomp(get(a,s,e),W0[(s,e)],s) for s in SL]
            pr(f'    {a:4s} answer {st([x["answer"] for x in D])} set {st([x["set"] for x in D])} within {st([x["within"] for x in D])} top1 {np.mean([x["top1"] for x in D]):.3f} rank {np.mean([x["rank"] for x in D]):.2f} | d answer {st([x["answer"]-y["answer"] for x,y in zip(D,w0d)])} d set {st([x["set"]-y["set"] for x,y in zip(D,w0d)])} d within {st([x["within"]-y["within"] for x,y in zip(D,w0d)])} | fam {np.mean([x["fam"] for x in D]):.3f} bind {st([x["bind"] for x in D])}')
for name,d,SL in E2E:
    J={}
    for s in SL:
        for f in ('kvmulti','cbo'):
            p=f'{d}/{f}_s{s}.json'
            if os.path.exists(p):J[(f,s)]=json.load(open(p))
    if not all(('kvmulti',s) in J and ('cbo',s) in J for s in SL):pr(f'\n#### {name}: R1 files missing in {d}');continue
    def get(a,s,e,J=J):
        if a=='W0':return J[('kvmulti',s)]['W0_R1']
        src=J[('cbo',s)] if a=='ISO1' else J[('kvmulti',s)];r=src['arms'].get(a,{}).get('reads',{}).get(str(e))
        return None if r is None else np.asarray(src['W0_R1'],float)+np.asarray(r['dS1'],float)
    EX=sorted({int(e) for e in J[('kvmulti',SL[0])]['arms']['NAT']['reads']})
    report(name,get,('NAT','P0s','P1s','ISO1'),SL,[e for e in EX if e in (1,8,16,32,64,128)])
for name,d,SL in XM:
    J={}
    for s in SL:
        for a in ('NAT','POWN','P1s','ISO1'):
            p=f'{d}/e59q_{a}_s{s}.json'
            if os.path.exists(p):J[(a,s)]=json.load(open(p))
        p=f'{d}/cband_W0_s{s}.json'
        if os.path.exists(p):J[('W0',s)]=json.load(open(p))
    if not all(('W0',s) in J for s in SL):pr(f'\n#### {name}: files missing in {d}');continue
    def get(a,s,e,J=J,ctx='sqs'):
        r=J.get((a,s));x=None if r is None else r['reads'].get(str(e))
        return None if x is None else x[ctx]
    EX=sorted({int(e) for e in J[('W0',SL[0])]['reads']})
    report(name+" (R1 'sqs')",get,('NAT','POWN','P1s','ISO1'),SL,EX)
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
