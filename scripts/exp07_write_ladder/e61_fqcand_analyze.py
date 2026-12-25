"""Analysis of job 1406 'fqcand' (E2E 3B Books 128K on the FictionalQA web-v2 worlds 211-218; the job-1404 measurement through e61_fqcand.py; CPU; NEW file = e61_viscand_analyze.py (unchanged) generalised to the world's candidate count + the R1 12-candidate decomposition; implementation thread 12/26; descriptive, no threshold).
PART A = STREAM decomposition over the 16 FQ answers (all exposed in every chunk; in-stream answer position, the chunk as prefix, keeps ORIG / OWN): Answer = -log p(gold); Candidate-set = -log sum_C p; Within-set = Answer - Candidate-set; top-1 / rank in C; uniform ln 16 = 2.773 and ln(16 - rank). Positions whose candidates could not be encoded consistently (fits = False) are left out (count printed). All FQ sentences are name_first.
PART B = R1 12-candidate decomposition (BOS + SQuAD 8192 + the dataset question; 12 exposed answers + 4 never-exposed control answers; C = the 12 exposed), from the kvmulti / cbo files the same runs write: absolute and vs W0, familiarity (exposed - never exposed change vs W0), matched binding.
PART C = the 2 x 2 NAT / POWN / P0s / P1s on D_own (place NLL OWN - ORIG).
  python3 e61_fqcand_analyze.py --dir D [--seeds 211,...] [--out FILE]"""
import sys,os,json,math,itertools,hashlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp12_decomp/fqcand');SL=[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')];OUT=g('--out');L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WR=('NOTTT','NAT','POWN','P0s','P1s','ISO1');NM={'NOTTT':'W0'};J={}
for s in SL:
    for w in WR:
        p=f'{D}/viscand_{w}_s{s}.json'
        if os.path.exists(p):J[(w,s)]=json.load(open(p));SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest()
WR=tuple(w for w in WR if all((w,s) in J for s in SL));NC=len(J[(WR[0],SL[0])]['cand'][str(J[(WR[0],SL[0])]['cand_points'][0])]['ORIG']['logp'][0]);pr(f'JOB 1406 fqcand (FictionalQA): seeds {SL}; write arms {[NM.get(w,w) for w in WR]}. PART A = STREAM {NC}-candidate decomposition (not the R1 12-candidate one, PART B).')
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} med {np.median(v):7.3f}'
def lse(x):m=max(x);return m+math.log(sum(math.exp(y-m) for y in x))
def rows(w,s,k,kp):
    r=J[(w,s)];ct=r['cand_tables'][str(k)];lp=r['cand'][str(k)][kp]['logp'];out=[]
    for e,l in zip(ct,lp):
        if not e['fits']:continue
        gl=l[e['gold']];S=lse(l);out.append(dict(order=e['order'],answer=-gl,set=-S,within=S-gl,top1=float(int(np.argmax(l))==e['gold']),rank=1+sum(x>gl for x in l),urem=math.log(len(l)-e['rank'])))
    return out
KC=J[(WR[0],SL[0])]['cand_points'];chk=max(J[(w,s)]['cand_check_max'] for w in WR for s in SL);nfit=sum(e['fits'] for w in WR for s in SL for k in KC for e in J[(w,s)]['cand_tables'][str(k)]);ntot=sum(1 for w in WR for s in SL for k in KC for e in J[(w,s)]['cand_tables'][str(k)]);pr(f'candidate positions used {nfit}/{ntot}');pr(f'candidate read points {KC}; gold candidate log p vs keep-read place NLL: max abs {chk:.2e} over all arms and seeds')
def sv(w,ks,kp,order,key):return np.asarray([np.mean([x[key] for k in ks for x in rows(w,s,k,kp) if order=='all' or x['order']==order]) for s in SL])
for order in ('name_first',):
    pr(f'\n######## sentences: {order}'+('  [MAIN]' if order=='name_first' else '')+f'; uniform within-set ln{NC} = {math.log(NC):.3f}, Urem = {np.mean(sv(WR[0],KC,"ORIG",order,"urem")):.3f}')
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
    for order in ('name_first',):
        for bl,ks in (('all points',KS),('late k103-127',[k for k in KS if k>=96])):
            d={w:np.asarray([np.mean([x['OWN']-x['ORIG'] for k in ks for x in facts(w,s,k) if order=='all' or x['order']==order]) for s in SL]) for w in ('NAT','POWN','P0s','P1s')}
            pr(f'\n== 2 x 2 D_own (place NLL OWN - ORIG), {order}, {bl}: NAT {np.mean(d["NAT"]):.3f} POWN {np.mean(d["POWN"]):.3f} P0s {np.mean(d["P0s"]):.3f} P1s {np.mean(d["P1s"]):.3f}')
            pr(f'   own access removed (POWN - NAT) {st(d["POWN"]-d["NAT"])} | with others hidden (P1s - P0s) {st(d["P1s"]-d["P0s"])} | interaction (POWN - NAT) - (P1s - P0s) {st((d["POWN"]-d["NAT"])-(d["P1s"]-d["P0s"]))}')
            pr(f'   others removed (P0s - NAT) {st(d["P0s"]-d["NAT"])} | with own hidden (P1s - POWN) {st(d["P1s"]-d["POWN"])}')
import random
def cands12(s):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def lse2(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def decomp(S,W,s):
    S=np.asarray(S,float)[:16];W=np.asarray(W,float)[:16];C=S[:,:12];d=S-W;cf=cands12(s)
    mb=np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
    return dict(answer=float((-S[:,0]).mean()),set=float((-lse2(C)).mean()),within=float((lse2(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),fam=float(np.mean(d[:,1:12].mean(1)-d[:,12:16].mean(1))),bind=float(mb))
KJ={};CJ={}
for s in SL:
    p=f'{D}/kvmulti_s{s}.json';q=f'{D}/cbo_s{s}.json'
    if os.path.exists(p):KJ[s]=json.load(open(p));SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest()
    if os.path.exists(q):CJ[s]=json.load(open(q));SRC[q]=hashlib.md5(open(q,'rb').read()).hexdigest()
if len(KJ)==len(SL):
    pr(f'\n######## PART B: R1 12-candidate decomposition (C = 12 exposed answers, within-set uniform ln12 = {math.log(12):.3f}); fam = exposed - never exposed change vs W0; bind = matched binding')
    def r1get(a,s,e):
        if a=='W0':return KJ[s]['W0_R1']
        src=CJ.get(s) if a=='ISO1' else KJ[s]
        if src is None:return None
        r=src['arms'].get(a,{}).get('reads',{}).get(str(e));return None if r is None else np.asarray(src['W0_R1'],float)+np.asarray(r['dS1'],float)
    EX=sorted({int(e) for e in KJ[SL[0]]['arms']['NAT']['reads']})
    for e in EX:
        w0d=[decomp(r1get('W0',s,e),r1get('W0',s,e),s) for s in SL];pr(f'  -- exposure {e}');pr(f'    W0   answer {st([x["answer"] for x in w0d])} | set {st([x["set"] for x in w0d])} | within {st([x["within"] for x in w0d])} | top1 {np.mean([x["top1"] for x in w0d]):.3f}')
        for a in ('NAT','POWN','P0s','P1s','ISO1'):
            if any(r1get(a,s,e) is None for s in SL):continue
            X=[decomp(r1get(a,s,e),r1get('W0',s,e),s) for s in SL]
            pr(f'    {a:4s} answer {st([x["answer"] for x in X])} | set {st([x["set"] for x in X])} | within {st([x["within"] for x in X])} | top1 {np.mean([x["top1"] for x in X]):.3f} | d within vs W0 {st([x["within"]-y["within"] for x,y in zip(X,w0d)])} | fam {st([x["fam"] for x in X])} | bind {st([x["bind"] for x in X])}')
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
