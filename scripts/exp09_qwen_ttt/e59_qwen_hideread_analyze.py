"""Analysis of job 1393 'qwen_hideread' (E59 [S1216-QWENHIDE]; CPU; NEW file; implementation thread 12/17; descriptive, no threshold).
Qwen3-4B U12 Write x Read reduced 2 x 2 with the R8c / R8b reads re-done with the FIRST CONTEXT CHUNK HIDDEN (R8cH / R8bH, as E2E 1387), next to the stored reads without it (1379 / 1390, R8c / R8b) and the E2E 1387 values.
Same column names, W0 handling and statistics as e59_qwen_wxr_analyze.py: B = V3F / R8b, O = V2F / R8c; matched binding = gold change minus the mean change of the same place under the other questions that list it (change = arm - W0 in the SAME read; the hidden reads use the hidden W0 read); pair D - W0 (P2b = R8b, P2 = R8c; the pair reads re-done here); C4 = (P(O,O) + P(B,B) - P(O,B) - P(B,O)) / 2, C6 = read-O + read-B; seed t-CI + exact sign-flip p, fact-cluster bootstrap (B = 10000, seed 20261216).
Also: reproduction (max |re-read - stored| for the plain reads, per arm and seed), hidden - plain per cell (seed-paired), ceiling (diagonal, top-1).
  python3 e59_qwen_hideread_analyze.py [--dir experiments/exp09_qwen_ttt/hideread] [--seeds 231,...] [--out FILE]"""
import sys,os,json,itertools,hashlib
import numpy as np
from scipy import stats
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));J=lambda *p:os.path.join(ROOT,*p)
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp09_qwen_ttt/hideread');SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];OUT=g('--out');B=10000;SEED=20261216;L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def load(arm,s):p=f'{D}/e59qh_{arm}_s{s}.json';SRC[p]=hashlib.md5(open(J(p),'rb').read()).hexdigest();return json.load(open(J(p)))
ARMS=('W0','NAT','V2F','V3F');H={(x,s):load(x,s) for x in ARMS for s in SL}
for s in SL:
    for x in ARMS:assert H[(x,s)]['pairs']==H[('W0',s)]['pairs'] and H[(x,s)]['cand_fact']==H[('W0',s)]['cand_fact'],(x,s)
def cf(s):return [list(c[:12]) for c in H[('W0',s)]['cand_fact']]
def bindf(S,W0,c):
    d=np.asarray(S,float)[:16]-np.asarray(W0,float)[:16];return np.asarray([d[p,0]-np.mean([d[q,c[q].index(p)] for q in range(16) if q!=p and p in c[q][1:12]]) for p in range(16)])
def pairf(x,y,pairs):
    x=np.asarray(x,float);y=np.asarray(y,float);dd=(x[:,0]-x[:,1])-(y[:,0]-y[:,1]);return np.asarray([dd[[i for i,(f,_,_) in enumerate(pairs) if f==q]].mean() for q in range(16)])
RK={'H':{'R8b':'R8bH','R8c':'R8cH'},'P':{'R8b':'R8b','R8c':'R8c'}}
def qb(v):return lambda x,ctx,s:bindf(H[(x,s)]['clean'][RK[v][ctx]],H[('W0',s)]['clean'][RK[v][ctx]],cf(s))
PK={'R8b':'P2b','R8c':'P2'}
def qp(x,ctx,s):return pairf(H[(x,s)]['pair'][PK[ctx]],H[('W0',s)]['pair'][PK[ctx]],H[(x,s)]['pairs'])
def seedstat(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*v).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} p={p:.4f}'
def factboot(u):
    u=np.asarray(u,float);bs=u[np.random.default_rng(SEED).integers(0,len(u),size=(B,len(u)))].mean(1);lo,hi=np.percentile(bs,[2.5,97.5]);return f'{u.mean():7.3f} [{lo:6.3f},{hi:6.3f}] ({len(u)} facts)'
def line(lab,fn):per=[fn(s) for s in SL];return f'  {lab:36s} seed {seedstat([p.mean() for p in per])} || fact bootstrap {factboot(np.concatenate(per))}'
E2E={'bind':{('V3F','R8b'):5.766,('V3F','R8c'):5.897,('V2F','R8b'):0.890,('V2F','R8c'):11.509,'read O':10.618,'read B':-0.131,'write@O':5.612,'write@B':4.875,'C6':10.487,'C4':5.243},
     'pair':{('V3F','R8b'):5.810,('V3F','R8c'):1.846,('V2F','R8b'):0.900,('V2F','R8c'):3.774,'read O':2.874,'read B':3.964,'write@O':1.928,'write@B':4.910,'C6':6.838,'C4':3.419}}
def effs(F):return (('read O: V2F R8c - V2F R8b','read O',lambda s:F('V2F','R8c',s)-F('V2F','R8b',s)),('read B: V3F R8b - V3F R8c','read B',lambda s:F('V3F','R8b',s)-F('V3F','R8c',s)),('write@O: R8c V2F - V3F','write@O',lambda s:F('V2F','R8c',s)-F('V3F','R8c',s)),('write@B: R8b V3F - V2F','write@B',lambda s:F('V3F','R8b',s)-F('V2F','R8b',s)),
    ('C6 interaction','C6',lambda s:F('V2F','R8c',s)-F('V2F','R8b',s)+F('V3F','R8b',s)-F('V3F','R8c',s)),('C4 {B,O}: diagonal - off-diagonal','C4',lambda s:(F('V2F','R8c',s)+F('V3F','R8b',s)-F('V2F','R8b',s)-F('V3F','R8c',s))/2))
pr(f'JOB 1393 qwen_hideread: Qwen3-4B U12 Write x Read reduced 2 x 2 with the first context chunk hidden (R8cH / R8bH). Seeds {SL}. E2E U12 values (job 1387, 8 seeds) in brackets.')
pr('\n== reproduction of the stored reads (same code, plain reads): max |re-read - stored| per arm (over seeds)')
for x in ARMS:pr(f'  {x:4s} '+' | '.join(f'{k} {max(H[(x,s)]["repro_max_abs"][k] for s in SL):.3g}' for k in ('R8c','R8b','P2','P2b'))+'   per seed R8c: '+' '.join(f'{s}:{H[(x,s)]["repro_max_abs"]["R8c"]:.2g}' for s in SL))
pr('  weights: '+'; '.join(f'{x} sha256 checked {sum(H[(x,s)]["state_sha256"] is not None for s in SL)}/{len(SL)}' for x in ('NAT','V2F','V3F')))
for met,lab,F in (('bind','matched binding, FIRST CHUNK HIDDEN (R8cH / R8bH) = MAIN',qb('H')),('bind','matched binding, plain re-read (R8c / R8b, = the stored 1379 / 1390 definition)',qb('P')),('pair','pair D - W0 (re-read; first chunk hidden as stored)',qp)):
    pr(f'\n== {lab}: 2 x 2 cells (rows write V3F = B, V2F = O; columns read R8b = B, R8c = O) + NAT row')
    for x in ('V3F','V2F','NAT'):
        for ctx in ('R8b','R8c'):pr(line(f'{x} @ {ctx}',lambda s,x=x,ctx=ctx:F(x,ctx,s))+(f'   [E2E {E2E[met][(x,ctx)]:.3f}]' if (x,ctx) in E2E[met] else ''))
    pr('  -- direction effects, C6, C4 (U12 names)')
    for l_,key,fn in effs(F):pr(line(l_,fn)+f'   [E2E {E2E[met][key]:.3f}]')
pr('\n== hidden - plain (matched binding, seed-paired): what hiding the first chunk changes')
FH,FP=qb('H'),qb('P')
for x in ('V3F','V2F','NAT'):
    for ctx in ('R8b','R8c'):pr(line(f'{x} @ {ctx}',lambda s,x=x,ctx=ctx:FH(x,ctx,s)-FP(x,ctx,s)))
for l_,key,fn in effs(lambda x,ctx,s:FH(x,ctx,s)-FP(x,ctx,s)):
    if key in ('read B','C4'):pr(line(l_,fn))
pr('\n== ceiling / overall binding')
for lab,F,met in (('bind hidden',FH,'bind'),('bind plain',FP,'bind'),('pair',qp,'pair')):
    dg=np.mean([np.mean([F('V3F','R8b',s).mean() for s in SL]),np.mean([F('V2F','R8c',s).mean() for s in SL])]);c4=np.mean([((F('V2F','R8c',s)+F('V3F','R8b',s)-F('V2F','R8b',s)-F('V3F','R8c',s))/2).mean() for s in SL]);e2=(E2E[met][('V3F','R8b')]+E2E[met][('V2F','R8c')])/2
    pr(f'  {lab:12s}: own-context diagonal Qwen {dg:.3f} (E2E {e2:.3f}); C4 / diagonal Qwen {c4/dg:.3f} (E2E {E2E[met]["C4"]/e2:.3f})')
for x in ARMS:
    pr(f'  {x:4s} top-1 '+' | '.join(f'{k} {np.mean([np.mean(np.asarray(H[(x,s)]["clean"][k]).argmax(1)==0) for s in SL]):.3f}' for k in ('R8bH','R8cH','R8b','R8c')))
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
