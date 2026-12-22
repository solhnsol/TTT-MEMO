"""CPU summary of job 1327 'dens' (exposure density, E2E synthetic world, seeds 241-244; coordinator 12/22 KST, Hans: read / CPU only; NEW file; implementation thread 12/22; descriptive, no threshold). Main metric of the job header: out-of-window margin (gold - best other candidate) after the last exposure, minus W0, fact items only; arms NAT vs MASK1024; conditions n1p1..n1p16 (repeat gap ~ mean_gap_tokens), n2p1; u = unmatched steps, m = step-matched (background chunks before, 256 steps). Per seed mean over fact items; seed mean [95 % t-CI] same-sign/4.
  python3 e59_dens_summary.py [--out FILE]"""
import sys,json,glob,os,numpy as np
from scipy import stats
D='experiments/exp07_write_ladder/dens';OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:7.3f} (n={n})'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def marg(S,kind,gi):
    S=np.asarray(S,float);out=[]
    for i,(k,g) in enumerate(zip(kind,gi)):
        if k!='fact':continue
        o=np.delete(S[i],g);out.append(S[i,g]-o.max())
    return np.asarray(out)
R={}
for f in sorted(glob.glob(D+'/DENS_*_s*.json')):
    d=json.load(open(f));m=marg(d['read']['out'],d['meta']['kind'],d['meta']['gi'])-marg(d['W0']['out'],d['meta']['kind'],d['meta']['gi']);R[(d['cond'],'m' if d['matched'] else 'u',d['arm'],d['seed'])]=dict(dm=float(m.mean()),gap=d['mean_gap_tokens'],steps=d['n_steps'],nf=int(len(m)))
conds=sorted({k[0] for k in R},key=lambda c:(c[:2],int(c.split('p')[1])));seeds=sorted({k[3] for k in R})
pr(f'JOB 1327 dens: {len(R)} result files, seeds {seeds}; out-of-window margin change vs W0 (fact items), mean over items per seed, then seeds.')
for mu in ('u','m'):
    pr(f'\n== {"UNMATCHED steps" if mu=="u" else "STEP-MATCHED (256 steps)"}')
    for c in conds:
        ks=[(c,mu,a,s) for a in ('NAT','MASK1024') for s in seeds]
        if not all(k in R for k in ks):pr(f'  {c}: missing');continue
        nat=[R[(c,mu,'NAT',s)]['dm'] for s in seeds];msk=[R[(c,mu,'MASK1024',s)]['dm'] for s in seeds];g=R[(c,mu,'NAT',seeds[0])]
        pr(f'  {c:6s} gap {g["gap"]:7.0f} tok, steps {g["steps"]:3d}, facts {g["nf"]}: NAT {st(nat)} | MASK1024 {st(msk)} | MASK-NAT {st(np.asarray(msk)-np.asarray(nat))}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
