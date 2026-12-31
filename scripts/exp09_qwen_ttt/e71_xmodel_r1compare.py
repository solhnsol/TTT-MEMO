"""R1 reproduction at the level of conclusions, new retrain (e71_xmodel_fmt.py) vs the stored cross-model run (Hans 12/31 22:44 KST "권장대로": the per-score 0.05 check becomes a non-blocking report (every per-score difference reported by e71_xmodel_fmt.py --compare); here the R1 matched binding of every arm and arm - NAT are compared side by side over the 4 seeds; CPU; NEW file; implementation thread 12/31; descriptive).
R1 = the stock R1 read of each run (e59q_<arm>_s<seed>.json reads[e][ctx]; contexts sqs (the main R1 read) and out), W0 = the run's own cband_W0_s<seed>.json; candidates = the kvpos2 layout (own gold + 11 seeded other read facts, 4 never exposed; = items2); matched binding W0-corrected as e64 / e62 perfact; familiarity; top-1 among the 12 exposed.
  python3 e71_xmodel_r1compare.py --new D --stored D [--seeds 231,232,233,234] [--reads 128,64] [--out FILE]"""
import sys,json,random
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
NEW=g('--new');OLD=g('--stored');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];READS=g('--reads','128,64,32,16').split(',');OUT=g('--out');L=[]
ARMS=['NAT','POWN','P1s','ISO1']
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def cands12(s):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(S,W,cf):
    S=np.asarray(S,float)[:16];W=np.asarray(W,float)[:16];d=S-W
    bind=float(np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
    return dict(bind=bind,fam=float((d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean()),top1=float((S[:,:12].argmax(1)==0).mean()))
def load(D,arm,s):
    try:return json.load(open(f'{D}/e59q_{arm}_s{s}.json'))['reads'],json.load(open(f'{D}/cband_W0_s{s}.json'))['reads']
    except FileNotFoundError:return None,None
pr(f'R1 conclusions, new retrain ({NEW}) vs stored run ({OLD}); seeds {SEEDS}; matched binding W0-corrected (each run with its own W0), per seed and seed-paired; the per-score differences are reported by e71_xmodel_fmt.py --compare (non-blocking, Hans 12/31).')
for ctx in ('sqs','out'):
    for e in READS:
        pr(f'\n-- context {ctx}, read point e{e}')
        V={}
        for arm in ARMS:
            for tag,D in (('new',NEW),('old',OLD)):
                for s in SEEDS:
                    R,W=load(D,arm,s)
                    if R is None or e not in R or ctx not in R[e]:continue
                    V[(arm,tag,s)]=meas(R[e][ctx],W[e][ctx],cands12(s))
        for arm in ARMS:
            ss=[s for s in SEEDS if (arm,'new',s) in V and (arm,'old',s) in V]
            if not ss:continue
            for k in ('bind','top1'):
                nv=[V[(arm,'new',s)][k] for s in ss];ov=[V[(arm,'old',s)][k] for s in ss]
                pr(f'  {arm:5s} {k:5s}: new {ci(nv)} | stored {ci(ov)} | new - stored {ci([x-y for x,y in zip(nv,ov)])} | per seed '+' '.join(f'{s}:{x:+.3f}/{y:+.3f}' for s,x,y in zip(ss,nv,ov)))
        for arm in ARMS[1:]:
            ss=[s for s in SEEDS if all((x,t,s) in V for x in (arm,'NAT') for t in ('new','old'))]
            if not ss:continue
            dn=[V[(arm,'new',s)]['bind']-V[('NAT','new',s)]['bind'] for s in ss];do=[V[(arm,'old',s)]['bind']-V[('NAT','old',s)]['bind'] for s in ss]
            pr(f'  {arm}-NAT binding: new {ci(dn)} | stored {ci(do)} | difference {ci([x-y for x,y in zip(dn,do)])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
