"""Score parts of the 1375 clean reads (CPU; new file; implementation thread 12/04; descriptive): per arm and variant the change (arm - W0) of the gold candidate, the 11 exposed wrong candidates (places of other read facts), the 4 never-exposed candidates, and the control (own place under other questions); plus the W0 levels. python e59_cleanread_parts.py DIR [seeds]"""
import sys,json,os,random,numpy as np
from scipy import stats
D=sys.argv[1];SEEDS=[int(x) for x in (sys.argv[2] if len(sys.argv)>2 else '231,232,233,234').split(',')]
def tci(x):
    x=np.asarray(x,float);m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
R={s:json.load(open(f'{D}/cleanread_s{s}.json')) for s in SEEDS};ARMS=[a for a in ('V3F','V2F','X2F','X3F','X4F','X5F','V4F','V1F') if all(a in R[s]['arms'] for s in SEEDS)]
def w0(s,arm,v):W=R[s]['W0'];return np.asarray(W[v] if v in W else W[f'{v}_{arm[:2]}'],float)
def parts(s,arm,v):
    S=np.asarray(R[s]['arms'][arm][v],float);W=w0(s,arm,v);d=S-W;cf=cands(s);ctl=np.mean([np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)])
    return dict(gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),ctl=ctl,bind=d[:,0].mean()-ctl,gw=(d[:,0]-d[:,1:12].mean(1)).mean(),acc=np.mean(S.argmax(1)==0),w0gold=W[:,0].mean(),w0wrong=W[:,1:12].mean(),w0unexp=W[:,12:16].mean(),lvgold=S[:,0].mean(),lvwrong=S[:,1:12].mean(),lvunexp=S[:,12:16].mean())
print('seeds',SEEDS,'arms',ARMS,'context chunks',R[SEEDS[0]]['ctx_chunks'])
print('== W0 score levels (summed log p of the candidate), mean over questions and seeds: gold | exposed wrong | never exposed | top-1')
for v in ('R8c','R8b'):
    W=[np.asarray(R[s]['W0'][v],float) for s in SEEDS];print(f'  {v}: {np.mean([x[:,0].mean() for x in W]):8.3f} | {np.mean([x[:,1:12].mean() for x in W]):8.3f} | {np.mean([x[:,12:16].mean() for x in W]):8.3f} | {np.mean([np.mean(x.argmax(1)==0) for x in W]):.3f}')
for kd in ('X2','X3','X4','X5'):
    if all(f'R8x_{kd}' in R[s]['W0'] for s in SEEDS):
        W=[np.asarray(R[s]['W0'][f'R8x_{kd}'],float) for s in SEEDS];print(f'  R8x context {kd}: {np.mean([x[:,0].mean() for x in W]):8.3f} | {np.mean([x[:,1:12].mean() for x in W]):8.3f} | {np.mean([x[:,12:16].mean() for x in W]):8.3f} | {np.mean([np.mean(x.argmax(1)==0) for x in W]):.3f}')
LAB=dict(gold='gold change (arm - W0)',wrong='exposed wrong change (mean of 11)',unexp='never-exposed change (mean of 4)',ctl='control change (own place under other questions)',bind='matched binding = gold - control',gw='gold - exposed wrong',acc='top-1 accuracy (level)',lvgold='gold LEVEL',lvwrong='exposed wrong LEVEL',lvunexp='never-exposed LEVEL')
for key in LAB:
    print(f'== {LAB[key]}')
    for arm in ARMS:
        vs=[v for v in ('R8c','R8b','R8x') if all(v in R[s]['arms'][arm] for s in SEEDS)];X={v:np.array([parts(s,arm,v)[key] for s in SEEDS]) for v in vs}
        print(f'  {arm}: '+' | '.join(f'{v} {tci(X[v])}' for v in vs)+(f' || R8c-R8b {tci(X["R8c"]-X["R8b"])}' if key in ('gold','wrong','unexp','bind','gw') else ''))
    if key in ('gold','wrong','unexp','bind','gw'):
        print(f'   differences to V3F (seed-paired):')
        for arm in ARMS[1:]:print(f'  {arm}-V3F: '+' | '.join(f'{v} {tci(np.array([parts(s,arm,v)[key]-parts(s,"V3F",v)[key] for s in SEEDS]))}' for v in ('R8c','R8b')))
