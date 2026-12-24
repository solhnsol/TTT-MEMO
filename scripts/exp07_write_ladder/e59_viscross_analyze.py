"""Analysis of job 1399 'viscross' (write condition x read visibility; CPU; NEW file; implementation thread 12/24; descriptive, no threshold).
Unit: place NLL of a read fact = SUM over its place tokens (U12: 2 tokens; 3 for a few sentence-initial places), at read point k (weights right before the update of chunk k = k earlier exposures per read fact). Per seed: mean over the 16 read facts and the read points of a bin; then over seeds mean [95 % t-CI] same-sign/n, exact sign-flip p, median over the seed values. Sentences: all / name_first (the name precedes the place: the relation can be used) / place_first.
Write: W0 (= NOTTT), NAT, P0s, P1s, ISO1. Read keeps: ORIG (nothing hidden), OWN (own earlier mentions hidden), OTHER (other facts' earlier sentences hidden), ALL (every earlier fact sentence hidden).
Context dependence: D_own = OWN - ORIG (main), D_own|other = ALL - OTHER (= the 1348 measure), D_other = OTHER - ORIG. Frequency-only baselines: U32 = ln 32, Urem = ln(32 - rank) (each place once per chunk).
Checks: ORIG (masked path) vs the unmasked reader; P0s / P1s reader vs the in-run diag; the unmasked online NLL vs the stored job 1384 run (--ref-1384).
  python3 e59_viscross_analyze.py --dir D [--seeds 231,...] [--ref-1384 experiments/exp07_write_ladder/onlinenll] [--out FILE]"""
import sys,os,json,math,itertools,hashlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp07_write_ladder/viscross');SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];REF=g('--ref-1384','experiments/exp07_write_ladder/onlinenll');OUT=g('--out');L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WR=('NOTTT','NAT','P0s','P1s','ISO1');KEEPS=('ORIG','OWN','OTHER','ALL');NAME={'NOTTT':'W0'}
J={}
for s in SL:
    for w in WR:
        p=f'{D}/viscross_{w}_s{s}.json'
        if os.path.exists(p):J[(w,s)]=json.load(open(p));SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest()
WR=tuple(w for w in WR if all((w,s) in J for s in SL));pr(f'JOB 1399 viscross: seeds {SL}; write conditions present for every seed: {[NAME.get(w,w) for w in WR]}')
def facts(w,s,k):
    """per read fact at point k: dict keep -> place NLL sum, order, rank, n_first"""
    r=J[(w,s)];tb=r['tables'][str(k)];rd=r['reads'][str(k)];out={}
    for i,t in enumerate(tb):
        f=out.setdefault(t['fact'],dict(order=t['order'],rank=t['rank'],n_first=t['n_first'],**{kp:0.0 for kp in KEEPS}))
        for kp in KEEPS:f[kp]+=rd[kp]['place'][i]
    return list(out.values())
KS=J[(WR[0],SL[0])]['read_points'];BINS=[('all points',KS),('k 7-31',[k for k in KS if k<32]),('k 39-63',[k for k in KS if 32<=k<64]),('k 71-95',[k for k in KS if 64<=k<96]),('k 103-127',[k for k in KS if k>=96])]
def sv(w,ks,order,fn):return np.asarray([np.mean([fn(f) for k in ks for f in facts(w,s,k) if order=='all' or f['order']==order]) for s in SL])
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*v).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} p={p:.4f} med {np.median(v):7.3f}'
MEAS={'D_own = OWN - ORIG':lambda f:f['OWN']-f['ORIG'],'D_own|other = ALL - OTHER':lambda f:f['ALL']-f['OTHER'],'D_other = OTHER - ORIG':lambda f:f['OTHER']-f['ORIG']}
for order in ('all','name_first','place_first'):
    pr(f'\n######## sentences: {order}')
    pr(f'== place NLL levels (sum over place tokens), all read points; baselines U32 {math.log(32):.3f} | Urem {np.mean(sv(WR[0],KS,order,lambda f:math.log(32-f["rank"]))):.3f}')
    for w in WR:
        pr(f'  {NAME.get(w,w):4s} '+' | '.join(f'{kp} {np.mean(sv(w,KS,order,lambda f,kp=kp:f[kp])):6.3f}' for kp in KEEPS))
        for kp in KEEPS:pr(f'       {kp:5s} {st(sv(w,KS,order,lambda f,kp=kp:f[kp]))} | - Urem {st(sv(w,KS,order,lambda f,kp=kp:f[kp]-math.log(32-f["rank"])))}')
    for mn,fn in MEAS.items():
        pr(f'== {mn} by exposure bin (seed mean [t-CI] same-sign p, median)')
        for w in WR:
            for bl,ks in BINS:pr(f'  {NAME.get(w,w):4s} {bl:10s} {st(sv(w,ks,order,fn))}')
    pr('== D_own = OWN - ORIG: write contrasts, seed-paired, all points and the last bin')
    for x,y in (('P0s','P1s'),('P0s','NAT'),('NAT','P1s'),('ISO1','NAT'),('ISO1','P1s'),('NAT','NOTTT'),('P1s','NOTTT')):
        if x in WR and y in WR:
            fn=MEAS['D_own = OWN - ORIG'];pr(f'  {NAME.get(x,x)} - {NAME.get(y,y)}: all {st(sv(x,KS,order,fn)-sv(y,KS,order,fn))} | k>=103 {st(sv(x,BINS[-1][1],order,fn)-sv(y,BINS[-1][1],order,fn))}')
pr('\n== D_own = OWN - ORIG per read point (all sentences / name_first), seed means')
for w in WR:pr(f'  {NAME.get(w,w):4s} all  '+' '.join(f'{np.mean(sv(w,[k],"all",MEAS["D_own = OWN - ORIG"])):6.2f}' for k in KS))
for w in WR:pr(f'  {NAME.get(w,w):4s} name '+' '.join(f'{np.mean(sv(w,[k],"name_first",MEAS["D_own = OWN - ORIG"])):6.2f}' for k in KS))
pr('  read points k: '+' '.join(f'{k:6d}' for k in KS))
pr('\n== checks')
for w in WR:
    c1=max(J[(w,s)]['check_orig_vs_unmasked_reader_place_max_abs'] for s in SL);c2=[J[(w,s)].get('check_vs_inrun_diag_max_abs') for s in SL]
    rep=[]
    for s in SL:
        p=f'{D}/onlinenll_{w}_s{s}.npz';q=f'{REF}/onlinenll_{w}_s{s}.npz'
        if os.path.exists(p) and os.path.exists(q):
            x=np.load(p);y=np.load(q);v=x['valid']&y['valid'];rep.append(float(np.abs(x['nll'][v]-y['nll'][v]).max()))
    pr(f'  {NAME.get(w,w):4s} ORIG masked path vs unmasked reader (place tokens) max abs {c1:.4f} | reader vs in-run diag max abs {c2 if any(x is not None for x in c2) else "n/a"} | unmasked online NLL vs job 1384 max abs per seed {[round(x,4) for x in rep] if rep else "n/a"}')
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
