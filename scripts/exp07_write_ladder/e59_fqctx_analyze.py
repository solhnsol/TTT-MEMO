"""Analysis of job 1391 'fqctx' (FQA context dependence, E59 [S1216-FQACTX-OK]; CPU; NEW file; implementation thread 12/16; descriptive, no threshold).
Worlds 211..218 paired: mean [95% t-CI] same-sign/n | exact sign-flip permutation two-sided p over the 8 worlds (2^8 sign patterns) | leave-one-world-out range | SD (the 12/07 [T2040] world-level report; the 8 worlds share events, so they are not independent samples).
Rows (write cells): V0F (= NAT), V2F, V3F, V2S, ISO1. Columns (read contexts): WEB (web text never written), R1 (BOS + SQuAD), R8c (written chunks, own fact hidden), R8b (written chunks, every fact sentence hidden), X3 (written chunks, only the answer tokens kept).
Metrics: matched binding (main; arm - W0 read the same way; gold change minus the same place's change under the other questions that list it), absolute top-1 (16 candidates, chance 0.0625), gold / exposed wrong / never exposed change, gold level; pair read D(arm) - D(W0) (D = own place - partner place over the 16 x 11 pairs; P2 = R8c layout, P2b = every fact sentence hidden, P2x_X3 = X3; WEB / R1 from the 16-candidate scores).
Same column names as U12 (jobs 1387 / 1389): U12 B (background only) = V3F / R8b, U12 O (Original) = V2F / R8c. The O-B 2 x 2 gives C6 (read O, read B, write@O, write@B, interaction) and C4 restricted to {B, O}, next to the U12 8-seed values.
  python3 e59_fqctx_analyze.py [--dir experiments/exp07_write_ladder/fqctx] [--worlds 211,...,218]"""
import sys,os,json,random,itertools,numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D=g('--dir',os.path.join(ROOT,'experiments/exp07_write_ladder/fqctx'));WL=[int(x) for x in g('--worlds','211,212,213,214,215,216,217,218').split(',')]
GRID=os.path.join(ROOT,'experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e');V2S=os.path.join(ROOT,'experiments/exp07_write_ladder/fq_e2e_v2s')
ARMS=('V0F','V2F','V3F','V2S','ISO1');CTX=('WEB','R1','R8c','R8b','X3');PC={'WEB':'WEB','R1':'R1','R8c':'P2','R8b':'P2b','X3':'P2x_X3'}
U12={'C6 bind':(10.618,-0.131,5.612,4.875,10.487),'C6 pair':(2.874,3.964,1.928,4.910,6.838),'C4BO bind':5.243,'C4BO pair':3.419}      # job 1387, seeds 231-238 (wxr_summary_8seeds.txt, wxr_confirm_8seeds.txt)
def stat(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)];n=len(x)
    if n<2:return f'{x.mean() if n else float("nan"):7.3f} (n={n})'
    m=x.mean();h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);s=int(max((x>0).sum(),(x<0).sum()))
    flips=np.array(list(itertools.product([1,-1],repeat=n)));pm=np.abs((flips*x).mean(1));p=float((pm>=abs(m)-1e-12).mean())
    loo=[np.delete(x,i).mean() for i in range(n)]
    return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {s}/{n} p={p:.4f} loo[{min(loo):.3f},{max(loo):.3f}] sd {x.std(ddof=1):.3f}'
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)];n=len(x)
    if n<2:return f'{x.mean() if n else float("nan"):7.3f}'
    m=x.mean();h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{n}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def parts(S,W0,seed):
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cf=cands(seed);ctl=np.mean([np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)])
    return dict(bind=d[:,0].mean()-ctl,top1=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),lvgold=S[:,0].mean())
R={w:json.load(open(f'{D}/fqctx_s{w}.json')) for w in WL if os.path.exists(f'{D}/fqctx_s{w}.json')}
print(f'JOB 1391 fqctx: worlds {sorted(R)} of {WL}; arms per world '+' '.join(f'{w}:{len(R[w]["arms"])}' for w in sorted(R))+'\n')
def val(arm,ctx,key):
    return np.asarray([parts(R[w]['arms'][arm]['cand'][ctx],R[w]['W0']['cand'][ctx],w)[key] if w in R and arm in R[w]['arms'] else np.nan for w in WL])
def pdiff(arm,ctx,what='D'):
    out=[]
    for w in WL:
        if w not in R or arm not in R[w]['arms']:out.append(np.nan);continue
        if ctx in ('WEB','R1'):
            S=np.asarray(R[w]['arms'][arm]['cand'][ctx]);Z=np.asarray(R[w]['W0']['cand'][ctx]);pr=R[w]['pairs']
            x=np.asarray([[S[f,0],S[f,j]] for f,j,gg in pr]);y=np.asarray([[Z[f,0],Z[f,j]] for f,j,gg in pr])
        else:x=np.asarray(R[w]['arms'][arm]['pair'][PC[ctx]]);y=np.asarray(R[w]['W0']['pair'][PC[ctx]])
        dx=x[:,0]-x[:,1];dy=y[:,0]-y[:,1];out.append({'D':dx.mean()-dy.mean(),'acc':(dx>0).mean(),'own':x[:,0].mean(),'par':x[:,1].mean(),'w0own':y[:,0].mean(),'w0par':y[:,1].mean()}[what])
    return np.asarray(out,float)
for key,lab in (('bind','MATCHED BINDING (main)'),('top1','absolute top-1 (chance 0.0625)'),('gold','gold change'),('wrong','exposed wrong change'),('unexp','never-exposed change'),('lvgold','gold level')):
    print(f'== {lab}: rows = write cell, columns = '+' | '.join(CTX))
    for arm in ARMS:print(f'  {arm:4s} '+' | '.join(f'{c} {tci(val(arm,c,key))}' for c in CTX))
    if key=='lvgold':print('  W0   '+' | '.join(f'{c} {tci([np.asarray(R[w]["W0"]["cand"][c])[:,0].mean() for w in R])}' for c in CTX))
    print()
print('== PAIR READ D(arm) - D(W0): rows = write cell, columns = '+' | '.join(f'{c}({PC[c]})' for c in CTX))
for arm in ARMS:print(f'  {arm:4s} '+' | '.join(f'{c} {tci(pdiff(arm,c))}' for c in CTX))
print('  pair accuracy (share D_arm > 0, chance 0.5):')
for arm in ARMS:print(f'  {arm:4s} '+' | '.join(f'{c} {tci(pdiff(arm,c,"acc"))}' for c in CTX))
print('\n== ORIGINAL-type context R8c (other facts visible, 11 exposed wrong candidates in the window): pair read absolute and vs W0, per cell: own place arm / W0 / change | partner place arm / W0 / change')
for arm in ARMS:print(f'  {arm:4s} own {tci(pdiff(arm,"R8c","own"))} / {tci(pdiff(arm,"R8c","w0own"))} / {tci(pdiff(arm,"R8c","own")-pdiff(arm,"R8c","w0own"))} | partner {tci(pdiff(arm,"R8c","par"))} / {tci(pdiff(arm,"R8c","w0par"))} / {tci(pdiff(arm,"R8c","par")-pdiff(arm,"R8c","w0par"))}')
print('\n== U12 NAMES: B = V3F / R8b, O = V2F / R8c. World-level stats: mean [t-CI] sign | exact sign-flip p | leave-one-out | SD')
for met,fn in (('bind',lambda arm,c:val(arm,c,'bind')),('pair',lambda arm,c:pdiff(arm,c)),('top1',lambda arm,c:val(arm,c,'top1'))):
    B=lambda w_,r_:fn({'B':'V3F','O':'V2F'}[w_],{'B':'R8b','O':'R8c'}[r_])
    eff=(('read O: B(O,O)-B(O,B)',B('O','O')-B('O','B')),('read B: B(B,B)-B(B,O)',B('B','B')-B('B','O')),('write@O: B(O,O)-B(B,O)',B('O','O')-B('B','O')),('write@B: B(B,B)-B(O,B)',B('B','B')-B('O','B')),('C6 interaction',B('O','O')-B('O','B')+B('B','B')-B('B','O')),('C4 {B,O}: diagonal - off-diagonal',(B('O','O')+B('B','B'))/2-(B('O','B')+B('B','O'))/2))
    print(f'  -- {met}'+('' if met=='top1' else f'   (U12 8 seeds: C6 {U12["C6 "+met]}, C4 {{B,O}} {U12["C4BO "+met]})'))
    for nm,x in eff:print(f'    {nm:38s} {stat(x)}')
print('\n== other contrasts (matched binding | pair D - W0), world-level stats')
for lab,(x1,x2) in {'entity information V2F: R8c - X3':(('V2F','R8c'),('V2F','X3')),'entity information V2F: X3 - R8b':(('V2F','X3'),('V2F','R8b')),'V3F: R8b - WEB (written background vs web text)':(('V3F','R8b'),('V3F','WEB')),'V3F: R8b - R1':(('V3F','R8b'),('V3F','R1')),'V2F: R8c - R1':(('V2F','R8c'),('V2F','R1'))}.items():
    print(f'  {lab:50s} bind {stat(val(*x1,"bind")-val(*x2,"bind"))}\n  {"":50s} pair {stat(pdiff(*x1)-pdiff(*x2))}')
for c in CTX:
    print(f'  ISO1 - NAT @ {c:4s}: bind {stat(val("ISO1",c,"bind")-val("V0F",c,"bind"))}');print(f'  V3F - V2F  @ {c:4s}: bind {stat(val("V3F",c,"bind")-val("V2F",c,"bind"))}')
print('\n== reproduction: R1 re-read here vs the stored e128 R1 of the write runs (max abs over 16 x 16; top-1 equal?)')
for w in sorted(R):
    out={}
    try:
        gj=json.load(open(f'{GRID}/grid_s{w}.json'));cj=json.load(open(f'{GRID}/cbo_s{w}.json'));vj=json.load(open(f'{V2S}/grid_s{w}.json'))
        out['W0']=round(float(np.abs(np.asarray(R[w]['W0']['cand']['R1'])-np.asarray(gj['W0_R1'])).max()),4)
        for arm,src in (('V0F',gj),('V2F',gj),('V3F',gj),('ISO1',cj),('V2S',vj)):
            if arm in R[w]['arms']:st=np.asarray(src['W0_R1'])+np.asarray(src['arms'][arm]['reads']['128']['dS1']);new=np.asarray(R[w]['arms'][arm]['cand']['R1']);out[arm]=(round(float(np.abs(new-st).max()),4),bool(((new.argmax(1)==0)==(st.argmax(1)==0)).all()))
    except Exception as e:out['error']=repr(e)
    print(f'  world {w}: {out}')
