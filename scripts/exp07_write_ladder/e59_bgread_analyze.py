"""Analysis of job 1368 'bgread' (K1; CPU; new file; implementation thread 11/29; descriptive, no threshold). Per read context (SQ8, OT8, SA8, SQ1, SA1, NONE) and arm (P0s, P1s, P1d, L2, L2b, L2c, ISO1; 128-exposure final weights): matched binding / top-1 / familiarity of (arm - W0) with the same context; the six neighbour differences of the ladder per context, seed-paired; and the context effect of each neighbour difference (context minus SQ8).
  python e59_bgread_analyze.py --dir BGREAD_DIR"""
import sys,json,glob,random,numpy as np
from scipy import stats
D=sys.argv[sys.argv.index('--dir')+1];R={int(f.split('_s')[-1].split('.')[0]):json.load(open(f)) for f in sorted(glob.glob(D+'/bgread_s*.json'))};SEEDS=sorted(R)
ARMS=('P0s','P1s','P1d','L2','L2b','L2c','ISO1');CTX=('SQ8','OT8','SA8','SQ1','SA1','NONE');PAIRS=[('P1s','P0s'),('P1d','P1s'),('L2','P1d'),('L2b','L2'),('L2c','L2b'),('ISO1','L2c')]
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f}'
    m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def _cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(S,W0,seed):
    S=np.asarray(S,float);W0=np.asarray(W0,float);dS=S-W0;cf=_cands(seed);mb=[]
    for f in range(16):
        oth=[dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]];mb.append(dS[f,0]-np.mean(oth))
    return dict(bind=float(np.mean(mb)),acc=float(np.mean(S.argmax(1)==0)),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))))
col=lambda arm,c,key:np.array([meas(R[s]['arms'][arm][c],R[s]['W0'][c],s)[key] if arm in R[s]['arms'] else np.nan for s in SEEDS])
print(f'1368 bgread: seeds {SEEDS}; SQ8 vs saved R1 max abs per arm: {max(max(R[s]["checks"].values()) for s in SEEDS):.4f}; forbidden-name hits {[R[s]["forbid_hits"] for s in SEEDS][:1]}')
for key,nm in (('bind','matched binding'),('acc','top-1 accuracy'),('fam','familiarity')):
    print(f'== {nm}: levels per context')
    for c in CTX:print(f'  {c:4s}: '+' | '.join(f'{a} {tci(col(a,c,key))}' for a in ARMS))
    print(f'== {nm}: neighbour differences per context (seed-paired)')
    for c in CTX:print(f'  {c:4s}: '+' | '.join(f'{x}-{y} {tci(col(x,c,key)-col(y,c,key))}' for x,y in PAIRS))
    if key=='bind':
        print('== matched binding: context effect on each neighbour difference (context - SQ8)')
        for c in CTX[1:]:print(f'  {c:4s}: '+' | '.join(f'{x}-{y} {tci((col(x,c,key)-col(y,c,key))-(col(x,"SQ8",key)-col(y,"SQ8",key)))}' for x,y in PAIRS))
