"""Follow-up of job 1391 (Hans 12/16 18:56 KST, E59 [S1216-FQCTX-FOLLOW]; CPU only, stored results, no new GPU; NEW file; implementation thread 12/16; descriptive, no threshold).
(1) write x read 2 x 2 of FQA (V3F / V2F x R8b / R8c) per cell, matched binding and pair read D - W0: mean, world-level t-CI (n = 8 worlds), event-level cluster-bootstrap CI (n = 36 events, B = 10000, seed 20261216); extra columns WEB / R1 / X3, extra rows NAT / ISO1 / V2S; absolute top-1, gold level and W0 levels.
(2) C4 on {B, O} and C6 interaction: world-level t-CI + exact sign-flip p, event-level bootstrap CI + sign-flip p (100000 patterns).
(3) the U12 value (job 1387, wxr_confirm_8seeds.txt '{B, O}' line) recomputed HERE with the SAME code as FQA: per fact (U12: per read fact of a seed; FQA: per fact of a world) matched binding = gold change minus the mean change of the same place under the other questions that list it, change = arm - W0 read in the same context; pair D = own place - partner place over the 11 exposed-wrong partners of the question, D(arm) - D(W0) with W0 read in the same context; C4 {B, O} = (P(O,O) + P(B,B) - P(O,B) - P(B,O)) / 2.
(4) direct test of the dataset difference of C4 / C6 (U12 minus FQA): exact permutation of the dataset labels over the 16 units (8 U12 seeds + 8 FQA worlds; C(16, 8) = 12870 splits), Welch t-CI, and a two-sample cluster bootstrap (U12 resampled by seed, FQA resampled by event; and U12 by (seed, fact) with FQA by event). The units differ between the datasets (U12: seeds = independent worlds with their own facts; FQA: worlds sharing 36 events), and the test is about the dataset as a whole (model, world construction, text, fact count and candidate set together), not about one property.
(5) ceiling / floor: own-context diagonal levels, ISO1 upper reference, absolute top-1 and gold level of every cell, C4 divided by the mean own-context level, W0 levels per context.
Dependence: event clustering does not remove the dependence between the facts of one world (they share the stream, the weights and the read context), and worlds and events are crossed (an event occurs in 1-6 worlds, a world holds 16 events); neither the world-level nor the event-level interval accounts for both at once.
  python3 e59_fqctx_follow.py [--out FILE]"""
import sys,os,json,random,itertools,hashlib,math
import numpy as np
from scipy import stats
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));J=lambda *p:os.path.join(ROOT,*p)
WL=list(range(211,219));SL=list(range(231,239));OLD=[231,232,233,234];B=10000;NPERM=100000;SEED=20261216
a=sys.argv;OUT=a[a.index('--out')+1] if '--out' in a else None
L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def load(p):SRC[p]=hashlib.md5(open(J(p),'rb').read()).hexdigest();return json.load(open(J(p)))
def cands(label):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{label}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def bindf(S,W0,cf):
    d=np.asarray(S,float)[:16]-np.asarray(W0,float)[:16];return np.asarray([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
def pairf(x,y,pairs):
    x=np.asarray(x,float);y=np.asarray(y,float);dd=(x[:,0]-x[:,1])-(y[:,0]-y[:,1]);return np.asarray([dd[[i for i,(f,_,_) in enumerate(pairs) if f==q]].mean() for q in range(16)])
def tci(x):
    x=np.asarray(x,float);n=len(x);m=x.mean();h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);return m,m-h,m+h,int(max((x>0).sum(),(x<0).sum())),n
def flip_p(x):
    x=np.asarray(x,float);n=len(x);m=x.mean()
    if n<=16:fl=np.array(list(itertools.product([1,-1],repeat=n)))
    else:fl=np.random.default_rng(SEED).choice([-1.0,1.0],size=(NPERM,n))
    return float((np.abs((fl*x).mean(1))>=abs(m)-1e-12).mean())
def boot(v):
    v=np.asarray(v,float);rng=np.random.default_rng(SEED);bs=v[rng.integers(0,len(v),size=(B,len(v)))].mean(1);return np.percentile(bs,[2.5,97.5])
fmt=lambda t:f'{t[0]:7.3f} [{t[1]:6.3f},{t[2]:6.3f}] {t[3]}/{t[4]}'
# ---------------- FQA (job 1391)
EV={w:[x['event'] for x in load(f'experiments/exp07_write_ladder/fq/worlds_web/e2e/fq_{w-10}_cap3_VAR_w0.json')['facts']] for w in WL};EVS=sorted({e for w in WL for e in EV[w]})
FQ={w:load(f'experiments/exp07_write_ladder/fqctx/fqctx_s{w}.json') for w in WL}
AK={'NAT':'V0F','V2F':'V2F','V3F':'V3F','ISO1':'ISO1','V2S':'V2S'};PCF={'R8c':'P2','R8b':'P2b','X3':'P2x_X3','WEB':None,'R1':None}
def fq_cand(arm,ctx,w):return np.asarray(FQ[w]['arms'][AK[arm]]['cand'][ctx],float) if arm!='W0' else np.asarray(FQ[w]['W0']['cand'][ctx],float)
def fq_bind(arm,ctx,w):return bindf(fq_cand(arm,ctx,w),fq_cand('W0',ctx,w),cands(w))
def fq_pair(arm,ctx,w):
    r=FQ[w];pr_=r['pairs']
    if PCF[ctx] is None:
        S=fq_cand(arm,ctx,w);Z=fq_cand('W0',ctx,w);x=[[S[f,0],S[f,j]] for f,j,_ in pr_];y=[[Z[f,0],Z[f,j]] for f,j,_ in pr_]
    else:x=r['arms'][AK[arm]]['pair'][PCF[ctx]];y=r['W0']['pair'][PCF[ctx]]
    return pairf(x,y,pr_)
def fq_event(fn):return np.asarray([np.mean([fn(w)[EV[w].index(e)] for w in WL if e in EV[w]]) for e in EVS])
def fq_line(lab,fn):
    wl=np.asarray([fn(w).mean() for w in WL]);ev=fq_event(fn);lo,hi=boot(ev);t=tci(wl)
    return f'{lab:34s} world {fmt(t)} p={flip_p(wl):.4f} || event {ev.mean():7.3f} [{lo:6.3f},{hi:6.3f}] {int(max((ev>0).sum(),(ev<0).sum()))}/36 p={flip_p(ev):.5f}',wl,ev
# ---------------- U12 (job 1387 + 1376)
R127={s:load(f'experiments/exp07_write_ladder/wxr/r127/cleanread_s{s}.json') for s in SL}
NT={s:load(f'experiments/exp07_write_ladder/wxr/name/nametest_s{s}.json')['pair'] for s in SL};NP={s:load(f'experiments/exp07_write_ladder/nametest_pod/nametest/nametest_s{s}.json') for s in OLD}
UV={'R8b':'R8b','R8c':'R8c'};UP={'R8b':'P2b','R8c':'P2'}
def u_bind(arm,ctx,s):return bindf(R127[s]['arms'][arm][UV[ctx]],R127[s]['W0'][UV[ctx]],cands(s))
def u_pair(arm,ctx,s):
    v=UP[ctx]
    if s in OLD and arm in ('V2F','V3F'):p=NP[s]['pair'];return pairf(p['arms'][arm][v],p['W0'][v],NP[s]['pairs'])
    return pairf(NT[s]['arms'][arm][v],NT[s]['W0'][v],json.load(open(J(f'experiments/exp07_write_ladder/wxr/name/nametest_s{s}.json')))['pairs'])
def c4(fn,unit):return (fn('V2F','R8c',unit)+fn('V3F','R8b',unit)-fn('V2F','R8b',unit)-fn('V3F','R8c',unit))/2
def c6(fn,unit):return fn('V2F','R8c',unit)-fn('V2F','R8b',unit)+fn('V3F','R8b',unit)-fn('V3F','R8c',unit)
pr('FQA job 1391 follow-up (CPU, stored results only). Worlds 211-218, events 36; U12 seeds 231-238 (job 1387, 231-234 V2F / V3F pair reads from job 1376 with their own W0).')
pr('DEPENDENCE: event clustering does not remove the dependence between facts of one world (same stream, weights and read context); worlds and events are crossed (an event in 1-6 worlds, 16 events per world). Neither interval below accounts for both at once.')
# (1)
pr('\n== (1) FQA write x read 2 x 2 (rows write: V3F = B, V2F = O; columns read: R8b = B, R8c = O) + extra rows / columns. Each cell: world mean [t-CI] same-sign/8 || event mean [cluster bootstrap 95 % CI] same-sign/36')
for met,fn in (('matched binding',fq_bind),('pair D - W0',fq_pair)):
    pr(f'  -- {met}')
    for arm in ('V3F','V2F','NAT','ISO1','V2S'):
        for ctx in ('R8b','R8c','WEB','R1','X3'):
            s_,_,_=fq_line(f'{arm} @ {ctx}',lambda w,arm=arm,ctx=ctx:fn(arm,ctx,w));pr('    '+s_)
pr('  -- absolute top-1 (16 candidates, chance 0.0625) and gold level (summed log p), world means; W0 row = the baseline read in the same context')
for arm in ('W0','V3F','V2F','NAT','ISO1','V2S'):
    pr(f'    {arm:4s} '+' | '.join(f'{ctx} top1 {np.mean([np.mean(fq_cand(arm,ctx,w).argmax(1)==0) for w in WL]):.3f} gold {np.mean([fq_cand(arm,ctx,w)[:,0].mean() for w in WL]):7.3f}' for ctx in ('R8b','R8c','WEB','R1','X3')))
# (2)
pr('\n== (2) FQA C4 {B, O} and C6 interaction: world level (t-CI, exact sign-flip p over 8 worlds) || event level (bootstrap CI, sign-flip p 100000 patterns)')
FQW={};FQE={}
for met,fn in (('bind',fq_bind),('pair',fq_pair)):
    for nm,cf in (('C4',c4),('C6',c6)):
        s_,wl,ev=fq_line(f'{nm} {met}',lambda w,cf=cf,fn=fn:cf(fn,w));pr('  '+s_);FQW[(nm,met)]=wl;FQE[(nm,met)]=ev
# (3)
pr('\n== (3) same formula check. Code: U12 reported value = e59_wxr_confirm.py line 106 (C4 {B,O} = (PB(B,B)+PB(O,O))/2 - (PB(B,O)+PB(O,B))/2, PB = P(arm, ctx) of line 88-93: D(arm) - D(W0), D = own - partner over the 176 pairs of the seed, W0 read in the same context; pair rows from e59_nametest.py pairs_of = 11 exposed-wrong partners per question; 231-234 V2F / V3F with the 1376 W0 (lines 72-80)); FQA reported value = e59_fqctx_analyze.py lines 38-46 (pdiff: same D, W0 read in the same context, pairs = e59_nametest.pairs_of on the FQ items) and line 62 (same C4 formula); e59_fq_eventclust.py lines 79-94 (per fact, same formula). Matched binding: e59_wxr_analyze.py line 24-26 parts() and e59_fqctx_analyze.py line 31-33 parts(), identical expressions. Candidates: both items2 (gold + 11 exposed read-fact golds seeded random.Random("kvpos2|<seed>|<fact>") + 4 never-exposed). Hiding: both hide the first context chunk (1387 --hide-first, nametest FIRST; e59_fqctx FIRST) and the question / partner sentences in P2, all fact sentences in P2b.')
pr('  differences that remain (not formula): U12 chunks hold 32 fact sentences (16 read + 16 extra facts never asked), FQA chunks 16 (all read facts) -> P2 hides f and g and shows 30 (U12) vs 14 (FQA) other fact sentences; the U12 R8c / P2 context comes from the 1387 lab run for 235-238 and the 1376 RunPod run for 231-234 V2F / V3F.')
UW={}
for met,fn in (('bind',u_bind),('pair',u_pair)):
    for nm,cf in (('C4',c4),('C6',c6)):
        per=[cf(fn,s) for s in SL];v=np.asarray([p.mean() for p in per]);UW[(nm,met)]=(v,np.concatenate(per));t=tci(v)
        pr(f'  U12 {nm} {met} recomputed with the FQA per-fact code: {fmt(t)} p={flip_p(v):.4f}' + (f'  (reported 3.419 for C4 pair, 5.243 for C4 bind, 6.838 C6 pair, 10.487 C6 bind)' if nm=='C4' and met=='pair' else ''))
# (4)
pr('\n== (4) dataset difference U12 - FQA (whole-dataset test: model the same, but world construction, text, facts per chunk, candidate sets and units differ)')
for key in (('C4','pair'),('C4','bind'),('C6','pair'),('C6','bind')):
    u,uf=UW[key];f=FQW[key];fe=FQE[key];d=u.mean()-f.mean()
    allv=np.concatenate([u,f]);cnt=0;tot=0
    for idx in itertools.combinations(range(16),8):
        m=np.zeros(16,bool);m[list(idx)]=True;tot+=1;cnt+=abs(allv[m].mean()-allv[~m].mean())>=abs(d)-1e-12
    se=math.sqrt(u.var(ddof=1)/8+f.var(ddof=1)/8);dfw=se**4/((u.var(ddof=1)/8)**2/7+(f.var(ddof=1)/8)**2/7);h=stats.t.ppf(.975,dfw)*se
    rng=np.random.default_rng(SEED);b1=u[rng.integers(0,8,size=(B,8))].mean(1)-fe[rng.integers(0,36,size=(B,36))].mean(1)
    rng=np.random.default_rng(SEED);b2=uf[rng.integers(0,len(uf),size=(B,len(uf)))].mean(1)-fe[rng.integers(0,36,size=(B,36))].mean(1)
    pr(f'  {key[0]} {key[1]}: U12 {u.mean():.3f} (8 seeds) - FQA {f.mean():.3f} (8 worlds; events {fe.mean():.3f}) = {d:.3f} | label permutation p={cnt/tot:.5f} ({tot} splits) | Welch {d:.3f} [{d-h:.3f},{d+h:.3f}] df {dfw:.1f} | bootstrap seeds x events [{np.percentile(b1,2.5):.3f},{np.percentile(b1,97.5):.3f}] | bootstrap U12 (seed,fact) x FQA events [{np.percentile(b2,2.5):.3f},{np.percentile(b2,97.5):.3f}]')
# (5)
pr('\n== (5) ceiling / floor checks')
for met,fu,ff in (('bind',u_bind,fq_bind),('pair',u_pair,fq_pair)):
    ud=[np.mean([fu('V3F','R8b',s).mean() for s in SL]),np.mean([fu('V2F','R8c',s).mean() for s in SL])];fd=[np.mean([ff('V3F','R8b',w).mean() for w in WL]),np.mean([ff('V2F','R8c',w).mean() for w in WL])]
    uo=[np.mean([fu('V2F','R8b',s).mean() for s in SL]),np.mean([fu('V3F','R8c',s).mean() for s in SL])];fo=[np.mean([ff('V2F','R8b',w).mean() for w in WL]),np.mean([ff('V3F','R8c',w).mean() for w in WL])]
    pr(f'  {met}: own-context diagonal (V3F@R8b, V2F@R8c) U12 {ud[0]:.3f}, {ud[1]:.3f} | FQA {fd[0]:.3f}, {fd[1]:.3f}; off-diagonal (V2F@R8b, V3F@R8c) U12 {uo[0]:.3f}, {uo[1]:.3f} | FQA {fo[0]:.3f}, {fo[1]:.3f}; C4 / mean diagonal U12 {UW[("C4",met)][0].mean()/np.mean(ud):.3f} | FQA {FQW[("C4",met)].mean()/np.mean(fd):.3f}')
pr(f'  ISO1 reference (FQA, same contexts, matched binding): '+' | '.join(f'{c} {np.mean([fq_bind("ISO1",c,w).mean() for w in WL]):.3f}' for c in ('R8b','R8c','WEB','R1','X3'))+'; pair: '+' | '.join(f'{c} {np.mean([fq_pair("ISO1",c,w).mean() for w in WL]):.3f}' for c in ('R8b','R8c','WEB','R1','X3')))
pr('  absolute top-1 / gold level / W0: U12 '+' | '.join(f'{arm}@{c} top1 {np.mean([np.mean(np.asarray(R127[s]["arms"][arm][c]).argmax(1)==0) for s in SL]):.3f} gold {np.mean([np.asarray(R127[s]["arms"][arm][c])[:,0].mean() for s in SL]):.3f}' for arm in ('V3F','V2F') for c in ('R8b','R8c'))+' | W0 '+' | '.join(f'{c} top1 {np.mean([np.mean(np.asarray(R127[s]["W0"][c]).argmax(1)==0) for s in SL]):.3f} gold {np.mean([np.asarray(R127[s]["W0"][c])[:,0].mean() for s in SL]):.3f}' for c in ('R8b','R8c')))
pr('  absolute top-1 / gold level / W0: FQA '+' | '.join(f'{arm}@{c} top1 {np.mean([np.mean(fq_cand(arm,c,w).argmax(1)==0) for w in WL]):.3f} gold {np.mean([fq_cand(arm,c,w)[:,0].mean() for w in WL]):.3f}' for arm in ('V3F','V2F') for c in ('R8b','R8c'))+' | W0 '+' | '.join(f'{c} top1 {np.mean([np.mean(fq_cand("W0",c,w).argmax(1)==0) for w in WL]):.3f} gold {np.mean([fq_cand("W0",c,w)[:,0].mean() for w in WL]):.3f}' for c in ('R8b','R8c')))
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
