"""Analysis of the cross-model minimal visibility runs (e60_xmodel.py; jobs 1402+; CPU; NEW file; implementation thread 12/25; descriptive, no threshold).
Write: W0S (no update), NAT, POWN (own earlier mentions hidden while writing), P1s (all earlier fact sentences hidden), ISO1. Reads at every 8th chunk with the weights right before the update: ORIG (nothing hidden) / OWN (own earlier mentions hidden); D_own = OWN - ORIG, place NLL summed over the place tokens of each of the 16 read facts; all / name_first / place_first sentences; frequency baselines U32 = ln 32 and Urem = ln(32 - rank). R1 memory reads ('sqs' main, 'out'): matched binding (arm - W0, gold change minus the mean change of the same place under the other questions that list it), familiarity (exposed - never exposed), top-1, gold rank, at the --reads exposures. Online NLL (unmasked reader, all chunks): mean per exposure bin.
Per seed then seeds: mean [95 % t-CI] same-sign/n, exact sign-flip p, median.
  python3 e60_xmodel_analyze.py --dir D --seeds 231,... [--out FILE]"""
import sys,os,json,math,itertools,hashlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SL=[int(x) for x in g('--seeds').split(',')];OUT=g('--out');L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WR=('W0S','NAT','POWN','P1s','ISO1');X={};Q={}
for s in SL:
    for w in WR:
        p=f'{D}/xmodel_{w}_s{s}.json';q=f'{D}/e59q_{w}_s{s}.json'
        if os.path.exists(p):X[(w,s)]=json.load(open(p));SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest()
        if os.path.exists(q):Q[(w,s)]=json.load(open(q))
    p=f'{D}/cband_W0_s{s}.json'
    if os.path.exists(p):Q[('W0',s)]=json.load(open(p))
WR=tuple(w for w in WR if all((w,s) in X for s in SL));pr(f'xmodel analysis {D}: seeds {SL}; write arms present for every seed: {list(WR)}; model {X[(WR[0],SL[0])]["model_id"]} window chunks {X[(WR[0],SL[0])]["window_chunks"]}')
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*v).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} p={p:.4f} med {np.median(v):7.3f}'
def facts(w,s,k):
    r=X[(w,s)];tb=r['tables'][str(k)];rd=r['reads'][str(k)];out={}
    for i,t in enumerate(tb):
        f=out.setdefault(t['fact'],dict(order=t['order'],rank=t['rank'],ORIG=0.0,OWN=0.0))
        for kp in ('ORIG','OWN'):f[kp]+=rd[kp]['place'][i]
    return list(out.values())
KS=X[(WR[0],SL[0])]['read_points'];BINS=[('all points',KS),('k 7-31',[k for k in KS if k<32]),('k 39-63',[k for k in KS if 32<=k<64]),('k 71-95',[k for k in KS if 64<=k<96]),('k 103-127',[k for k in KS if k>=96])]
BINS=[b for b in BINS if b[1]]
def sv(w,ks,order,fn):return np.asarray([np.mean([fn(f) for k in ks for f in facts(w,s,k) if order=='all' or f['order']==order]) for s in SL])
for order in ('all','name_first','place_first'):
    pr(f'\n######## sentences: {order}; baselines U32 {math.log(32):.3f} | Urem {np.mean(sv(WR[0],KS,order,lambda f:math.log(32-f["rank"]))):.3f}')
    pr('== place NLL levels (all read points): ORIG | OWN')
    for w in WR:pr(f'  {w:4s} ORIG {st(sv(w,KS,order,lambda f:f["ORIG"]))} | OWN {st(sv(w,KS,order,lambda f:f["OWN"]))}')
    pr('== D_own = OWN - ORIG by exposure bin')
    for w in WR:
        for bl,ks in BINS:pr(f'  {w:4s} {bl:10s} {st(sv(w,ks,order,lambda f:f["OWN"]-f["ORIG"]))}')
    pr('== D_own write contrasts (seed-paired): all points | last bin')
    for x,y in (('NAT','P1s'),('POWN','P1s'),('NAT','POWN'),('ISO1','NAT'),('NAT','W0S'),('P1s','W0S')):
        if x in WR and y in WR:fn=lambda f:f['OWN']-f['ORIG'];pr(f'  {x} - {y}: {st(sv(x,KS,order,fn)-sv(y,KS,order,fn))} | {st(sv(x,BINS[-1][1],order,fn)-sv(y,BINS[-1][1],order,fn))}')
pr('\n== D_own per read point (all sentences), seed means');[pr(f'  {w:4s} '+' '.join(f'{np.mean(sv(w,[k],"all",lambda f:f["OWN"]-f["ORIG"])):6.2f}' for k in KS)) for w in WR];pr('  k     '+' '.join(f'{k:6d}' for k in KS))
# R1 memory reads
def cands(s):return [list(c[:12]) for c in Q[('W0',s)]['meta'].get('cand_fact',[])] if 'cand_fact' in Q[('W0',s)]['meta'] else None
def r1(w,s,e,ctx):return np.asarray(Q[(w,s)]['reads'][str(e)][ctx],float)[:16]
def kvc(s):
    import random
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(w,s,e,ctx):
    S=r1(w,s,e,ctx);W=r1('W0',s,e,ctx);d=S-W;cf=kvc(s);gi=np.asarray(Q[(w,s)]['meta']['gold_idx'][:16])
    mb=np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
    fam=float(np.mean(d[:,1:12].mean(1)-d[:,12:16].mean(1)));top=float(np.mean(S.argmax(1)==gi));rank=float(np.mean([1+(S[i]>S[i,gi[i]]).sum() for i in range(16)]))
    return dict(bind=mb,fam=fam,top1=top,rank=rank)
EX=sorted({int(e) for s in SL for w in WR if (w,s) in Q for e in Q[(w,s)]['reads']},key=int)
if ('W0',SL[0]) in Q and all(Q[('W0',s)]['meta']['gold_idx'][:16]==[0]*16 for s in SL):
    for ctx in ('sqs','out'):
        pr(f'\n== R1 memory reads ({ctx}): matched binding | familiarity | top-1 | gold rank, per exposure')
        for w in WR:
            if w=='W0S':continue
            for e in EX:
                if all((w,s) in Q and str(e) in Q[(w,s)]['reads'] and ctx in Q[(w,s)]['reads'][str(e)] for s in SL):
                    M=[meas(w,s,e,ctx) for s in SL];pr(f'  {w:4s} e{e:3d}: bind {st([m["bind"] for m in M])} | fam {np.mean([m["fam"] for m in M]):6.3f} | top-1 {np.mean([m["top1"] for m in M]):.3f} | rank {np.mean([m["rank"] for m in M]):5.2f}')
pr('\n== online NLL (unmasked reader, all tokens) by chunk bin')
for w in WR:
    v=[];ok=True
    for s in SL:
        p=f'{D}/xmodel_onlinenll_{w}_s{s}.npz'
        if not os.path.exists(p):ok=False;break
        z=np.load(p);v.append([float(z['nll'][a_:b_][z['valid'][a_:b_]].mean()) for a_,b_ in ((0,8),(8,32),(32,64),(64,96),(96,128)) if b_<=z['nll'].shape[0]])
    if ok:pr(f'  {w:4s} chunks 0-7 / 8-31 / 32-63 / 64-95 / 96-127: '+' / '.join(f'{x:.4f}' for x in np.mean(np.asarray(v),0)))
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
