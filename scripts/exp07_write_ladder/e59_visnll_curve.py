"""Context dependence over exposures from the stored job 1348 kvmulti diag (coordinator 12/22 KST, Hans: read / CPU only; NEW file; implementation thread 12/22; descriptive, no threshold).
Operational measure D(e) = place NLL with the own earlier mentions HIDDEN (C0 keep) - VISIBLE (SAMEVIS keep), same chunk, same weights right before the write, other facts' earlier sentences hidden in both; e = k + 1 = exposures of every read fact before that write is ... the weights before the write of chunk k have seen k chunks = k exposures per read fact (the diag chunk k = 7, 15, ..., 127 -> 7, 15, ..., 127 earlier exposures).
Per seed and point: mean over the 16 read facts of the place NLL (sum over the place tokens), all sentences and name-first / place-first separately; seed mean [95 % t-CI] same-sign/8, median over seeds; also visible and hidden levels. Rows are written to visnll_rows_1348.json for reuse.
  python3 e59_visnll_curve.py [--out FILE]"""
import sys,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import numpy as np
from scipy import stats
D=ROOT/'experiments/exp07_write_ladder';SL=list(range(231,239));OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} med {np.median(v):7.3f}'
import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP
U.install();tk=LP.tk_load();ROWS=[]
for s in SL:
    enc,w,tf=R55.build(SP.synth_args(s,U.CELL),s,read_apps={16,32,64,128},arms=['NAT']);ids=np.asarray(R55.streams(w,enc)['A'][0]);ap,miss,tot=LP.answer_positions(w,tk,len(ids)//1024);assert miss==0
    kv=json.load(open(D/f'kvmulti/kvmulti_s{s}.json'))['arms']
    for arm,vk,hk in (('P0s','nll_own','nll_other'),('P1s','nll_other','nll_own')):
        for key,dg in kv[arm]['diag'].items():
            k=int(key)-1;pos={}
            for d in ap[k]:
                if d['fact']<16:
                    for j,t in enumerate(d['place']):pos[t-1]=d
            assert sorted(pos)==list(dg['idx'])
            acc={}
            for i,a,b in zip(dg['idx'],dg[vk],dg[hk]):d=pos[i];x=acc.setdefault(d['fact'],[0.0,0.0,d['order'],0]);x[0]+=a;x[1]+=b;x[3]+=1
            for f,(a,b,o,n) in acc.items():ROWS.append(dict(seed=s,arm=arm,k=k,fact=f,order=o,ntok=n,vis=a,hid=b))
    pr(f'seed {s}: rows {len(ROWS)}')
json.dump(ROWS,open(D/'visnll/visnll_rows_1348.json','w'))
def sv(arm,k,order,f):
    return np.asarray([np.mean([f(r) for r in ROWS if r['seed']==s and r['arm']==arm and r['k']==k and (order=='all' or r['order']==order)]) for s in SL])
KS=sorted({r['k'] for r in ROWS})
for order in ('all','name_first','place_first'):
    pr(f'\n== sentences: {order}. Place NLL (sum over place tokens): D = hidden - visible, and the levels; per diag point (k = earlier exposures)')
    for arm in ('P0s','P1s'):
        pr(f'  -- weights {arm}')
        for k in KS:pr(f'    k {k:3d}: D {st(sv(arm,k,order,lambda r:r["hid"]-r["vis"]))} | visible {np.mean(sv(arm,k,order,lambda r:r["vis"])):6.3f} hidden {np.mean(sv(arm,k,order,lambda r:r["hid"])):6.3f}')
    pr(f'  -- P0s D - P1s D per point (seed-paired)')
    for k in KS:pr(f'    k {k:3d}: {st(sv("P0s",k,order,lambda r:r["hid"]-r["vis"])-sv("P1s",k,order,lambda r:r["hid"]-r["vis"]))}')
pr('\nshare name_first: '+' '.join(f'{s}:{np.mean([r["order"]=="name_first" for r in ROWS if r["seed"]==s]):.2f}' for s in SL))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
