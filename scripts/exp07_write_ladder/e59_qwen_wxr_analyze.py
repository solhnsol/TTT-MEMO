"""Qwen3-4B Write x Read reduced 2 x 2 from the STORED reads of jobs 1379 (seeds 231-234, experiments/exp09_qwen_ttt/grid_pod/grid) and 1390 (235-238, experiments/exp09_qwen_ttt/grid) (E59 [S1216-QWENWXR], Hans 12/17 "저장 결과 CPU 분석 먼저"; CPU only, no GPU; NEW file; implementation thread 12/17; descriptive, no threshold).
Inputs per seed: e59qg_{W0,NAT,V2F,V3F,ISO1}_s<seed>.json: extra['clean'] R8c / R8b (16 x 16), extra['pair'] P2 / P2b (176 x 2, pairs = json['pairs']), meta cand_fact, R1 reads['128']['sqs'].
Same column names and W0 handling as E2E 1387 / 1389 / 1391: U12 B = V3F / R8b, O = V2F / R8c; matched binding per fact = gold change minus the mean change of the same place under the other questions that list it (change = arm - W0 read in the SAME context); pair D = own place - partner place over the question's 11 exposed-wrong partners, D(arm) - D(W0) in the same context; C4 {B, O} = (P(O,O) + P(B,B) - P(O,B) - P(B,O)) / 2; C6 = read-O + read-B.
Statistics: seed-level mean [95 % t-CI] same-sign/8, exact sign-flip p (2^8); fact-cluster bootstrap over the 128 (seed, fact) units (resampled with replacement, B = 10000, numpy seed 20261216, percentile CI).
LIMITATION: the Qwen R8c / R8b reads (e59_qwen_grid.py line 185, the 1375 definition) do NOT hide the first context chunk (E2E 1387 uses --hide-first: the question sees chunks 121..127 there, 120..127 here); the pair reads P2 / P2b DO hide it (line 187, same as E2E). Rows are scored one by one in Qwen (no packing offset).
  python3 e59_qwen_wxr_analyze.py [--out FILE]"""
import sys,os,json,random,itertools,hashlib
import numpy as np
from scipy import stats
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));J=lambda *p:os.path.join(ROOT,*p)
SL=list(range(231,239));B=10000;SEED=20261216
a=sys.argv;OUT=a[a.index('--out')+1] if '--out' in a else None;L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def load(arm,s):
    d='experiments/exp09_qwen_ttt/grid_pod/grid' if s<=234 else 'experiments/exp09_qwen_ttt/grid';p=f'{d}/e59qg_{arm}_s{s}.json';SRC[p]=hashlib.md5(open(J(p),'rb').read()).hexdigest();return json.load(open(J(p)))
Q={(arm,s):load(arm,s) for arm in ('W0','NAT','V2F','V3F','ISO1') for s in SL}
def bindf(S,W0,cf):
    d=np.asarray(S,float)[:16]-np.asarray(W0,float)[:16];return np.asarray([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
def pairf(x,y,pairs):
    x=np.asarray(x,float);y=np.asarray(y,float);dd=(x[:,0]-x[:,1])-(y[:,0]-y[:,1]);return np.asarray([dd[[i for i,(f,_,_) in enumerate(pairs) if f==q]].mean() for q in range(16)])
def cf(s):return [list(c[:12]) for c in Q[('V2F',s)]['meta']['cand_fact']]
CLEAN={'R8b':'R8b','R8c':'R8c'};PAIR={'R8b':'P2b','R8c':'P2'}
def qb(arm,ctx,s):return bindf(Q[(arm,s)]['extra']['clean'][CLEAN[ctx]],Q[('W0',s)]['extra']['clean'][CLEAN[ctx]],cf(s))
def qp(arm,ctx,s):return pairf(Q[(arm,s)]['extra']['pair'][PAIR[ctx]],Q[('W0',s)]['extra']['pair'][PAIR[ctx]],Q[(arm,s)]['pairs'])
for s in SL:
    for arm in ('NAT','V2F','V3F'):assert Q[(arm,s)]['pairs']==Q[('W0',s)]['pairs'] and Q[(arm,s)]['meta']['cand_fact']==Q[('V2F',s)]['meta']['cand_fact'],('pairs / candidates differ between arms',arm,s)
    assert [c[:12] for c in Q[('V2F',s)]['meta']['cand_fact']]==[[f]+[x for x in c[1:12]] for f,c in enumerate(Q[('V2F',s)]['meta']['cand_fact'])]
def seedstat(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*v).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} p={p:.4f}'
def factboot(u):
    u=np.asarray(u,float);bs=u[np.random.default_rng(SEED).integers(0,len(u),size=(B,len(u)))].mean(1);lo,hi=np.percentile(bs,[2.5,97.5]);return f'{u.mean():7.3f} [{lo:6.3f},{hi:6.3f}] (128 facts)'
def line(lab,fn):
    per=[fn(s) for s in SL];return f'  {lab:34s} seed {seedstat([p.mean() for p in per])} || fact bootstrap {factboot(np.concatenate(per))}'
E2E={'bind':{('V3F','R8b'):5.766,('V3F','R8c'):5.897,('V2F','R8b'):0.890,('V2F','R8c'):11.509,'read O':10.618,'read B':-0.131,'write@O':5.612,'write@B':4.875,'C6':10.487,'C4':5.243},
     'pair':{('V3F','R8b'):5.810,('V3F','R8c'):1.846,('V2F','R8b'):0.900,('V2F','R8c'):3.774,'read O':2.874,'read B':3.964,'write@O':1.928,'write@B':4.910,'C6':6.838,'C4':3.419}}
pr('Qwen3-4B U12 Write x Read reduced 2 x 2 from the stored reads of jobs 1379 / 1390 (CPU, no GPU). Seeds 231-238. E2E U12 values (job 1387, 8 seeds, wxr_confirm_8seeds.txt) in brackets.')
pr('LIMITATION: Qwen R8c / R8b do not hide the first context chunk (E2E 1387 does); the pair reads hide it in both models.')
for met,fn in (('bind','matched binding'),('pair','pair D - W0')):
    F=qb if met=='bind' else qp
    pr(f'\n== {fn}: 2 x 2 cells (rows write: V3F = B, V2F = O; columns read: R8b = B, R8c = O) + NAT row')
    for arm in ('V3F','V2F','NAT'):
        for ctx in ('R8b','R8c'):pr(line(f'{arm} @ {ctx}',lambda s,arm=arm,ctx=ctx:F(arm,ctx,s))+(f'   [E2E {E2E[met][(arm,ctx)]:.3f}]' if (arm,ctx) in E2E[met] else ''))
    pr(f'  -- direction effects, C6, C4 (U12 names)')
    eff=(('read O: V2F R8c - V2F R8b','read O',lambda s:F('V2F','R8c',s)-F('V2F','R8b',s)),('read B: V3F R8b - V3F R8c','read B',lambda s:F('V3F','R8b',s)-F('V3F','R8c',s)),('write@O: R8c V2F - V3F','write@O',lambda s:F('V2F','R8c',s)-F('V3F','R8c',s)),('write@B: R8b V3F - V2F','write@B',lambda s:F('V3F','R8b',s)-F('V2F','R8b',s)),
         ('C6 interaction','C6',lambda s:F('V2F','R8c',s)-F('V2F','R8b',s)+F('V3F','R8b',s)-F('V3F','R8c',s)),('C4 {B,O}: diagonal - off-diagonal','C4',lambda s:(F('V2F','R8c',s)+F('V3F','R8b',s)-F('V2F','R8b',s)-F('V3F','R8c',s))/2))
    for lab,key,fn_ in eff:pr(line(lab,fn_)+f'   [E2E {E2E[met][key]:.3f}]')
pr('\n== ceiling / overall binding')
for met,F in (('bind',qb),('pair',qp)):
    dg=np.mean([np.mean([F('V3F','R8b',s).mean() for s in SL]),np.mean([F('V2F','R8c',s).mean() for s in SL])]);c4=np.mean([((F('V2F','R8c',s)+F('V3F','R8b',s)-F('V2F','R8b',s)-F('V3F','R8c',s))/2).mean() for s in SL])
    e2=(E2E[met][('V3F','R8b')]+E2E[met][('V2F','R8c')])/2
    pr(f'  {met}: mean own-context diagonal Qwen {dg:.3f} (E2E {e2:.3f}); C4 / diagonal Qwen {c4/dg:.3f} (E2E {E2E[met]["C4"]/e2:.3f}); E2E ratio applied to the Qwen diagonal -> expected C4 {E2E[met]["C4"]/e2*dg:.3f}')
def lv(arm,ctx,s):return np.asarray(Q[(arm,s)]['extra']['clean'][ctx],float)
for arm in ('W0','NAT','V3F','V2F'):
    pr(f'  {arm:4s} '+' | '.join(f'{ctx} top-1 {np.mean([np.mean(lv(arm,ctx,s).argmax(1)==0) for s in SL]):.3f} gold level {np.mean([lv(arm,ctx,s)[:,0].mean() for s in SL]):7.3f}' for ctx in ('R8b','R8c')))
def r1(arm,s):return np.asarray(Q[(arm,s)]['reads']['128']['sqs'],float)
pr('  R1 (sqs) e128 matched binding (arm - W0): '+' | '.join(f'{arm} {seedstat([bindf(r1(arm,s),r1("W0",s) if "reads" in Q[("W0",s)] else None,cf(s)).mean() for s in SL])}' for arm in ('NAT','V2F','V3F','ISO1')))
pr('  R1 (sqs) e128 top-1: '+' | '.join(f'{arm} {np.mean([np.mean(r1(arm,s).argmax(1)==0) for s in SL]):.3f}' for arm in ('W0','NAT','V2F','V3F','ISO1')))
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
