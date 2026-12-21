"""Analysis of jobs 1397 / 1398 'qwen_reopen' (Qwen3-4B re-open contrast RS - RO on U12 / FQA; CPU; NEW file; implementation thread 12/21; descriptive, no threshold).
R1 ('sqs' = BOS + SQuAD 8192, the 1379 main read; 'out' next to it) 16 x 16 at 8 / 16 / 32 / 48 / 64: matched binding per fact = gold change minus the mean change of the same place under the other questions that list it (change = arm - W0, same read; candidates = meta cand_fact), as e59_reopen_analyze.py; top-1; familiarity (exposed - never exposed). MAIN = e64 binding RS - RO, seed-paired: mean [95 % t-CI] same-sign/n, exact sign-flip p; fact-cluster bootstrap (B = 10000, numpy seed 20261216). Reference: E2E x U12 1370 RS - RO e64 = -1.732 [-2.011, -1.453] 8/8.
  python3 e59_qwen_reopen_analyze.py --dir D --seeds 231,... [--out FILE]"""
import sys,os,json,itertools,hashlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SL=[int(x) for x in g('--seeds').split(',')];OUT=g('--out');EX=(8,16,32,48,64);L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def load(arm,s):
    p=f'{D}/e59qg_{arm}_s{s}.json'
    if not os.path.exists(p):return None
    SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest();return json.load(open(p))
Q={(x,s):load(x,s) for x in ('W0','RS','RO') for s in SL};SL=[s for s in SL if all(Q[(x,s)] is not None for x in ('W0','RS','RO'))]
def bindf(S,W0,cf):
    d=np.asarray(S,float)[:16]-np.asarray(W0,float)[:16];return np.asarray([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
def per(arm,e,s,key,rd='sqs'):
    S=np.asarray(Q[(arm,s)]['reads'][str(e)][rd],float);W=np.asarray(Q[('W0',s)]['reads'][str(e)][rd],float);cf=[list(c[:12]) for c in Q[('W0',s)]['meta']['cand_fact']];d=S-W
    if key=='bind':return bindf(S,W,cf)
    if key=='top1':return (S[:16].argmax(1)==0).astype(float)
    return d[:16,1:12].mean(1)-d[:16,12:16].mean(1)
def seedstat(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:7.3f} (n={n})'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*v).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} p={p:.4f}'
def boot(u):
    u=np.asarray(u,float);bs=u[np.random.default_rng(20261216).integers(0,len(u),size=(10000,len(u)))].mean(1);lo,hi=np.percentile(bs,[2.5,97.5]);return f'{u.mean():7.3f} [{lo:6.3f},{hi:6.3f}] ({len(u)} facts)'
for s in SL:assert Q[('RS',s)]['meta']['cand_fact']==Q[('W0',s)]['meta']['cand_fact']==Q[('RO',s)]['meta']['cand_fact'],('candidates differ',s)
pr(f'Qwen3-4B re-open contrast, dir {D}, seeds {SL}. R1 sqs (out in brackets for the MAIN line). E2E x U12 1370 RS - RO e64 = -1.732 [-2.011, -1.453] 8/8.')
pr('steps: '+' | '.join(f'{x} last-8 CE {np.mean([np.mean([st["ce"] for st in Q[(x,s)]["steps"][-8:]]) for s in SL]):.3f}, applied norm {np.mean([st["applied_norm"] for s in SL for st in Q[(x,s)]["steps"]]):.4f}, error {[Q[(x,s)]["error"] for s in SL if Q[(x,s)]["error"]]}' for x in ('RS','RO')))
for key,lab in (('bind','R1 matched binding'),('top1','R1 top-1 (16 candidates)'),('fam','familiarity (exposed - never exposed)')):
    pr(f'\n== {lab}: levels RS | RO and RS - RO (seed-paired)'+(' [MAIN at e64]' if key=='bind' else ''))
    for e in EX:
        rs=[per('RS',e,s,key).mean() for s in SL];ro=[per('RO',e,s,key).mean() for s in SL]
        pr(f'  e{e:2d}: RS {seedstat(rs)} | RO {seedstat(ro)} | RS-RO {seedstat(np.asarray(rs)-np.asarray(ro))}'+(f' || fact bootstrap {boot(np.concatenate([per("RS",e,s,key)-per("RO",e,s,key) for s in SL]))}' if key=='bind' else ''))
pr(f"\n  MAIN e64 RS - RO with the 'out' read (neutral 8192 tail without BOS rule): {seedstat([per('RS',64,s,'bind','out').mean()-per('RO',64,s,'bind','out').mean() for s in SL])}")
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
