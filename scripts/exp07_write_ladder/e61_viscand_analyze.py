"""Analysis of job 1404 'viscand' (E2E 3B Books 128K, 8 seeds; STREAM answer-NLL decomposition over the 32 exposed places + POWN; CPU; NEW file; implementation thread 12/26; descriptive, no threshold).
THIS IS THE STREAM 32-CANDIDATE DECOMPOSITION (in-stream answer position, the chunk as prefix, keeps ORIG / OWN), NOT the R1 12-candidate decomposition of e61_r1decomp.py.
Per read fact at the candidate read points: log p(o) for the 32 places o (sequence probability of the whole place string, the same prefix and weights):
  Answer NLL = -log p(gold); Candidate-set NLL = -log sum_C p(o); Within-set NLL = Answer - Candidate-set = -log p(gold) / sum_C p(o); within-set top-1 (gold = argmax over C) and gold rank in C; uniform within-set baselines ln 32 = 3.466 and ln(32 - rank) (places not yet used in the chunk).
Write arms W0 (NOTTT) / NAT / POWN / P0s / P1s / ISO1; keeps ORIG / OWN; sentences name_first (MAIN) / all / place_first; read points; per seed the mean over facts, then seeds: mean [95 % t-CI] same-sign/n, median; changes vs W0 and vs NAT (seed-paired); the NAT Answer improvement vs W0 split into its Set and Within parts; the 2 x 2 NAT / POWN / P0s / P1s on D_own (from the place NLL of all read points: OWN - ORIG) with the interaction (POWN - NAT) - (P1s - P0s).
  python3 e61_viscand_analyze.py --dir D [--seeds 231,...] [--out FILE]"""
import sys,os,json,math,itertools,hashlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp12_decomp/viscand');SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];OUT=g('--out');L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WR=('NOTTT','NAT','POWN','P0s','P1s','ISO1');NM={'NOTTT':'W0'};J={}
for s in SL:
    for w in WR:
        p=f'{D}/viscand_{w}_s{s}.json'
        if os.path.exists(p):J[(w,s)]=json.load(open(p));SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest()
WR=tuple(w for w in WR if all((w,s) in J for s in SL));pr(f'JOB 1404 viscand: seeds {SL}; write arms {[NM.get(w,w) for w in WR]}. STREAM 32-candidate decomposition (not the R1 12-candidate one).')
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} med {np.median(v):7.3f}'
def lse(x):m=max(x);return m+math.log(sum(math.exp(y-m) for y in x))
def rows(w,s,k,kp):
    r=J[(w,s)];ct=r['cand_tables'][str(k)];lp=r['cand'][str(k)][kp]['logp'];out=[]
    for e,l in zip(ct,lp):
        if not e['fits']:continue
        gl=l[e['gold']];S=lse(l);out.append(dict(order=e['order'],answer=-gl,set=-S,within=S-gl,top1=float(int(np.argmax(l))==e['gold']),rank=1+sum(x>gl for x in l),urem=math.log(32-e['rank'])))
    return out
KC=J[(WR[0],SL[0])]['cand_points'];chk=max(J[(w,s)]['cand_check_max'] for w in WR for s in SL);pr(f'candidate read points {KC}; gold candidate log p vs keep-read place NLL: max abs {chk:.2e} over all arms and seeds')
def sv(w,ks,kp,order,key):return np.asarray([np.mean([x[key] for k in ks for x in rows(w,s,k,kp) if order=='all' or x['order']==order]) for s in SL])
for order in ('name_first','all','place_first'):
    pr(f'\n######## sentences: {order}'+('  [MAIN]' if order=='name_first' else '')+f'; uniform within-set ln32 = {math.log(32):.3f}, Urem = {np.mean(sv(WR[0],KC,"ORIG",order,"urem")):.3f}')
    for kp in ('ORIG','OWN'):
        for k in KC+['last2']:
            ks=KC[-2:] if k=='last2' else [k]
            pr(f'  == keep {kp}, read point {"k "+str(k) if k!="last2" else "last two ("+",".join(map(str,KC[-2:]))+")"}: absolute Answer | Set | Within | top-1 | rank')
            for w in WR:pr(f'    {NM.get(w,w):4s} answer {st(sv(w,ks,kp,order,"answer"))} | set {st(sv(w,ks,kp,order,"set"))} | within {st(sv(w,ks,kp,order,"within"))} | top1 {np.mean(sv(w,ks,kp,order,"top1")):.3f} | rank {np.mean(sv(w,ks,kp,order,"rank")):5.2f}')
            if k=='last2':
                pr(f'  -- keep {kp}, last two points: change vs W0 (answer / set / within) and vs NAT')
                for w in WR:
                    if w=='NOTTT':continue
                    da,ds,dw=[sv(w,ks,kp,order,q)-sv('NOTTT',ks,kp,order,q) for q in ('answer','set','within')]
                    line=f'    {NM.get(w,w):4s} vs W0: d answer {st(da)} | d set {st(ds)} | d within {st(dw)}'
                    if w!='NAT':na,ns,nw=[sv(w,ks,kp,order,q)-sv('NAT',ks,kp,order,q) for q in ('answer','set','within')];line+=f' || vs NAT: d answer {np.mean(na):+.3f} d set {np.mean(ns):+.3f} d within {np.mean(nw):+.3f}'
                    pr(line)
                da,ds,dw=[sv('NAT',ks,kp,order,q)-sv('NOTTT',ks,kp,order,q) for q in ('answer','set','within')]
                pr(f'  -- NAT answer improvement vs W0 split (keep {kp}): set share {np.mean(ds)/np.mean(da):.3f}, within share {np.mean(dw)/np.mean(da):.3f} (d answer {np.mean(da):+.3f} = d set {np.mean(ds):+.3f} + d within {np.mean(dw):+.3f})')
# 2 x 2 on D_own from the place NLL (all read points)
def facts(w,s,k):
    r=J[(w,s)];tb=r['tables'][str(k)];rd=r['reads'][str(k)];out={}
    for i,t in enumerate(tb):
        f=out.setdefault(t['fact'],dict(order=t['order'],ORIG=0.0,OWN=0.0))
        for kp in ('ORIG','OWN'):f[kp]+=rd[kp]['place'][i]
    return list(out.values())
KS=J[(WR[0],SL[0])]['read_points']
if all(x in WR for x in ('NAT','POWN','P0s','P1s')):
    for order in ('name_first','all'):
        for bl,ks in (('all points',KS),('late k103-127',[k for k in KS if k>=96])):
            d={w:np.asarray([np.mean([x['OWN']-x['ORIG'] for k in ks for x in facts(w,s,k) if order=='all' or x['order']==order]) for s in SL]) for w in ('NAT','POWN','P0s','P1s')}
            pr(f'\n== 2 x 2 D_own (place NLL OWN - ORIG), {order}, {bl}: NAT {np.mean(d["NAT"]):.3f} POWN {np.mean(d["POWN"]):.3f} P0s {np.mean(d["P0s"]):.3f} P1s {np.mean(d["P1s"]):.3f}')
            pr(f'   own access removed (POWN - NAT) {st(d["POWN"]-d["NAT"])} | with others hidden (P1s - P0s) {st(d["P1s"]-d["P0s"])} | interaction (POWN - NAT) - (P1s - P0s) {st((d["POWN"]-d["NAT"])-(d["P1s"]-d["P0s"]))}')
            pr(f'   others removed (P0s - NAT) {st(d["P0s"]-d["NAT"])} | with own hidden (P1s - POWN) {st(d["P1s"]-d["POWN"])}')
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
