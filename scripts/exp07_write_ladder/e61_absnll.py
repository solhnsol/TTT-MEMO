"""P0-1 absolute answer-NLL analysis over the 7 checkpoints from STORED results (Hans 12/26 KST request "Context Dependence와 Binding의 분리" P0-1; CPU only; NEW file; implementation thread 12/26; descriptive, no threshold).
Sources (read points k = 7, 15, ..., 127: weights right BEFORE the update of chunk k; k earlier exposures per read fact; place NLL = SUM over the place tokens of each of the 16 read facts):
  E2E (job 1399b 3B Books 128K, 8 seeds; jobs 1400a / 1400c / 1401 3B Books 8K, 1B Books 8K, 3B DCLM 8K, 125M Books 8K, 4 seeds): viscross_<arm>_s<seed>.json, write W0 (NOTTT) / NAT / P0s / P1s / ISO1, read keeps ORIG / OWN / OTHER / ALL.
  Qwen3-1.7B (job 1402b) and Mistral-7B (job 1403b), 4 seeds: xmodel_<arm>_s<seed>.json, write W0 (W0S) / NAT / POWN / P1s / ISO1, read keeps ORIG / OWN.
Per model: absolute NLL per write x read; change vs W0 (ORIG, OWN); change vs NAT of every masked / ISO1 arm (ORIG, OWN) and the decomposition of the D_own change vs NAT: dD = dOWN - dORIG = (OWN improvement: -dOWN) - ... reported as  dD_own(arm - NAT) = [OWN(arm) - OWN(NAT)] - [ORIG(arm) - ORIG(NAT)];  D_own = OWN - ORIG. Bins: all points, early (k 7-31), late (k 103-127). Sentences: name_first (MAIN: the name precedes the place, the relation can be used), all, place_first. Per-read-point curves of ORIG / OWN (name_first). Seed mean [95 % t-CI] same-sign/n, median over the seed means; seed-paired differences.
  python3 e61_absnll.py [--out FILE]"""
import sys,os,json,glob,itertools,hashlib
import numpy as np
from scipy import stats
OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
E='experiments'
MODELS=[('E2E 3B Books 128K',f'{E}/exp07_write_ladder/viscross','viscross',[231,232,233,234,235,236,237,238]),('E2E 3B Books 8K',f'{E}/exp10_sizes/3b_books_8k/viscross','viscross',[231,232,233,234]),
        ('E2E 1B Books 8K',f'{E}/exp10_sizes/1b_books_8k/viscross','viscross',[231,232,233,234]),('E2E 3B DCLM 8K',f'{E}/exp10_sizes/3b_dclm_8k/viscross','viscross',[231,232,233,234]),
        ('E2E 125M Books 8K',f'{E}/exp10_sizes/125m_books_8k/viscross','viscross',[231,232,233,234]),('Qwen3-1.7B',f'{E}/exp11_xmodel/qwen3_1p7b','xmodel',[231,232,233,234]),('Mistral-7B',f'{E}/exp11_xmodel/mistral_7b','xmodel',[231,232,233,234])]
ARMS={'viscross':{'W0':'NOTTT','NAT':'NAT','P0s':'P0s','P1s':'P1s','ISO1':'ISO1'},'xmodel':{'W0':'W0S','NAT':'NAT','POWN':'POWN','P1s':'P1s','ISO1':'ISO1'}}
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} med {np.median(v):7.3f}'
def load(d,kind,arm,s):
    p=f'{d}/{kind}_{arm}_s{s}.json'
    if not os.path.exists(p):return None
    SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest();return json.load(open(p))
def facts(r,k,keeps):
    tb=r['tables'][str(k)];rd=r['reads'][str(k)];out={}
    for i,t in enumerate(tb):
        f=out.setdefault(t['fact'],dict(order=t['order'],**{kp:0.0 for kp in keeps}))
        for kp in keeps:f[kp]+=rd[kp]['place'][i]
    return list(out.values())
SUMMARY=[]
for name,d,kind,SL in MODELS:
    keeps=('ORIG','OWN','OTHER','ALL') if kind=='viscross' else ('ORIG','OWN');A=ARMS[kind];R={}
    for a,f in A.items():
        for s in SL:
            r=load(d,kind,f,s)
            if r is not None:R[(a,s)]=r
    arms=[a for a in A if all((a,s) in R for s in SL)]
    if not arms:pr(f'\n#### {name}: no stored results in {d}');continue
    KS=R[(arms[0],SL[0])]['read_points'];BINS=[('all',KS),('early k7-31',[k for k in KS if k<32]),('late k103-127',[k for k in KS if k>=96])]
    def sv(a,ks,order,fn):return np.asarray([np.mean([fn(x) for k in ks for x in facts(R[(a,s)],k,keeps) if order=='all' or x['order']==order]) for s in SL])
    pr(f'\n################ {name} ({d}; seeds {SL}; write {arms}; read {list(keeps)}; read points {KS[0]}..{KS[-1]})')
    for order in ('name_first','all','place_first'):
        pr(f'\n==== sentences: {order}' + ('  [MAIN]' if order=='name_first' else ''))
        for bl,ks in BINS:
            pr(f'  -- {bl}: absolute place NLL (sum over place tokens)')
            for a in arms:pr(f'    {a:4s} '+' | '.join(f'{kp} {np.mean(sv(a,ks,order,lambda x,kp=kp:x[kp])):7.3f}' for kp in keeps)+f' | D_own {st(sv(a,ks,order,lambda x:x["OWN"]-x["ORIG"]))}')
            pr(f'  -- {bl}: change vs W0 (arm - W0, seed-paired)')
            for a in arms:
                if a=='W0':continue
                pr(f'    {a:4s} dORIG {st(sv(a,ks,order,lambda x:x["ORIG"])-sv("W0",ks,order,lambda x:x["ORIG"]))} | dOWN {st(sv(a,ks,order,lambda x:x["OWN"])-sv("W0",ks,order,lambda x:x["OWN"]))}')
            pr(f'  -- {bl}: change vs NAT and the D_own decomposition: dD_own = dOWN - dORIG (dOWN < 0: better without the own mentions; dORIG > 0: worse with them)')
            for a in arms:
                if a in ('W0','NAT'):continue
                dO=sv(a,ks,order,lambda x:x["OWN"])-sv("NAT",ks,order,lambda x:x["OWN"]);dR=sv(a,ks,order,lambda x:x["ORIG"])-sv("NAT",ks,order,lambda x:x["ORIG"])
                pr(f'    {a:4s} dOWN {st(dO)} | dORIG {st(dR)} | dD_own {st(dO-dR)}')
                if order=='name_first' and bl=='late k103-127':SUMMARY.append((name,a,np.mean(sv(a,ks,order,lambda x:x["ORIG"])),np.mean(sv(a,ks,order,lambda x:x["OWN"])),np.mean(dO),np.mean(dR),np.mean(dO-dR)))
            if order=='name_first' and bl=='late k103-127':
                for a in ('W0','NAT'):SUMMARY.append((name,a,np.mean(sv(a,ks,order,lambda x:x["ORIG"])),np.mean(sv(a,ks,order,lambda x:x["OWN"])),None,None,None))
    pr(f'\n  -- per read point (name_first, seed means): ORIG / OWN')
    for a in arms:
        pr(f'    {a:4s} ORIG '+' '.join(f'{np.mean(sv(a,[k],"name_first",lambda x:x["ORIG"])):6.2f}' for k in KS))
        pr(f'    {a:4s} OWN  '+' '.join(f'{np.mean(sv(a,[k],"name_first",lambda x:x["OWN"])):6.2f}' for k in KS))
    pr('    k         '+' '.join(f'{k:6d}' for k in KS))
pr('\n################ cross-model summary: name_first sentences, late bin (k 103-127): absolute ORIG / OWN; change vs NAT: dOWN | dORIG | dD_own (seed means)')
for name,a,o,w,dO,dR,dD in SUMMARY:pr(f'  {name:20s} {a:4s} ORIG {o:7.3f} OWN {w:7.3f}'+('' if dO is None else f' | vs NAT dOWN {dO:+7.3f} dORIG {dR:+7.3f} dD_own {dD:+7.3f}'))
pr('\n== sources: %d files (md5 list in the json sidecar)'%len(SRC))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n');json.dump(SRC,open(OUT+'.sources.json','w'),indent=0)
