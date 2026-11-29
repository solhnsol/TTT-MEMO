"""Analysis of job 1370 'reopen' (K3; CPU; new file; implementation thread 11/29; descriptive, no threshold). Arms on the L2b condition, 64 chunks, seeds 231-238: L2b (re-run, check against 1366 L2b e64), RS = own earlier sentences re-opened, RO = one other read fact's earlier sentence per chunk, RD = one extra-fact (decoy: not in any candidate list) sentence per chunk. R1 matched binding / top-1 / familiarity at 8..64; MAIN = e64 binding RS-L2b, RO-L2b, RD-L2b and RO-RD, seed-paired; in-window reads R8 / R8m / R8a at 64 (context 56..63) from win8/.
  python e59_reopen_analyze.py --dir REOPEN_DIR --l2b128 LADDER128_DIR"""
import sys,json,glob,random,os,numpy as np
from scipy import stats
a=sys.argv;g=lambda k:a[a.index(k)+1];D=g('--dir');LB=g('--l2b128')
SEEDS=sorted(int(f.split('_s')[-1].split('.')[0]) for f in glob.glob(D+'/kvmulti_s*.json'));R={s:json.load(open(f'{D}/kvmulti_s{s}.json')) for s in SEEDS};ARMS=('L2b','RS','RO','RD')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f}'
    m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def _cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(dS,W0,seed):
    dS=np.asarray(dS,float);W0=np.asarray(W0,float);cf=_cands(seed);mb=[]
    for f in range(16):
        oth=[dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]];mb.append(dS[f,0]-np.mean(oth))
    S=W0+dS;return dict(bind=float(np.mean(mb)),acc=float(np.mean(S.argmax(1)==0)),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))))
def col(arm,e,key):return np.array([meas(R[s]['arms'][arm]['reads'][str(e)]['dS1'],R[s]['W0_R1'],s)[key] if arm in R[s]['arms'] and str(e) in R[s]['arms'][arm]['reads'] else np.nan for s in SEEDS])
chk=[]
for s in SEEDS:
    p=f'{LB}/kvmulti_s{s}.json'
    if os.path.exists(p):
        b=json.load(open(p));chk.append(float(np.abs(np.asarray(b['arms']['L2b']['reads']['64']['dS1'])-np.asarray(R[s]['arms']['L2b']['reads']['64']['dS1'])).max()))
print(f'1370 reopen: seeds {SEEDS}; L2b e64 re-run vs 1366 L2b e64 max abs dS1 per seed {[round(x,4) for x in chk]}')
for key,nm in (('bind','R1 matched binding'),('acc','R1 top-1 accuracy'),('fam','familiarity')):
    print(f'== {nm}: levels');[print(f'  e{e:2d}: '+' | '.join(f'{x} {tci(col(x,e,key))}' for x in ARMS)) for e in (8,16,32,48,64)]
    print(f'== {nm}: differences (seed-paired)'+(' [MAIN at e64]' if key=='bind' else ''));[print(f'  e{e:2d}: '+' | '.join(f'{x}-{y} {tci(col(x,e,key)-col(y,e,key))}' for x,y in (('RS','L2b'),('RO','L2b'),('RD','L2b'),('RO','RD'),('RS','RO')))) for e in (8,16,32,48,64)]
W={s:json.load(open(f'{D}/win8/win8_s{s}.json')) for s in SEEDS if os.path.exists(f'{D}/win8/win8_s{s}.json')}
if W:
    print('== in-window reads at 64 (context 56..63), matched binding of (arm - W0): R8 | R8m | R8a')
    for x in ARMS:print(f'  {x:3s}: '+' | '.join(tci([meas(np.asarray(W[s]['arms'][x][v])-np.asarray(W[s]['W0'][v]),W[s]['W0'][v],s)['bind'] for s in W if x in W[s]['arms']]) for v in ('R8','R8m','R8a')))
