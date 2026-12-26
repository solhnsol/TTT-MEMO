"""[b: jobs 1406b / 1407b, Hans 12/26 KST approval with changes: (1) W768 and W1024 = validation conditions named before the results from the 1293 exploration, PRIMARY ENDPOINT = the e128 out-of-window (R1) matched binding improvement over NAT (seed-paired B<W> - NAT), one-sided paired t-test (H1: improvement > 0) for each, Holm correction over the two tests (alpha 0.05), exact sign-flip p (2^n) reported next to it; the other widths exploratory; (3) in-window: absolute top-1 / rank with CI and the change vs W0; (4) D_own name_first and all sentences, ORIG / OWN absolute; (5) no DCLM, no stream 32-candidate decomposition. NEW file = e61_wsweep_analyze.py (unchanged) + these]
Analysis of job 1406 'wsweep' (update-window sweep, E2E 3B Books 128K x BindBench U12, seeds 231-238; Hans 12/26 KST; CPU; NEW file; implementation thread 12/26; descriptive, no threshold).
Arms: W0 (no update; online reads from job 1404 viscand_NOTTT, same code and stream), B64 / B256 / B512 / B768 / B1024 / B2048 / B4096 (band ALLQ<W> in the update forward only) and NAT (= W 8192). VALIDATION conditions named before the results: W768 and W1024 (from the 1293 exploration); the other widths are EXPLORATORY.
Per arm: seed mean [95 % t-CI] same-sign/n of the absolute value, and the seed-paired difference arm - NAT [95 % t-CI].
  1 online NLL on the common original stream (weights right before each update; all tokens / answer tokens of all facts / answer tokens of the 16 read facts / fact sentences / background; all 128 chunks and chunks 64-127);
  2 R1 out-of-window (BOS + SQuAD 8192 + question; C = 12 exposed candidates, within uniform ln12 = 2.485): Answer / Candidate-set / Within-set NLL, top-1, rank, familiarity (exposed - never exposed change vs W0) and matched binding vs W0, at every stored exposure;
  3 in-window read R8f at exposure 128 (context chunks 120-127, the first context chunk hidden from the question rows = 7 visible chunks; e61_win8first.py): the same measures vs W0 R8f;
  4 D_own = OWN - ORIG place NLL (sum over the place tokens of a fact) with ORIG and OWN absolute, all read points and late (k >= 103), all sentences and name_first;
  5 DCLM damage (prequential NLL on 16 streams x 8 DCLM documents, every stream from W0, K0 = 0; 1283d / 1294 protocol): band - NATS per stream, mean [one-sided 95 % upper bound];
  6 access ratios (e61_wsweep_access.py output, if present).
  python3 e61_wsweep_analyze.py --dir D [--seeds 231,...] [--w0-dir experiments/exp12_decomp/viscand] [--out FILE]"""
import sys,os,json,math,random,pathlib,hashlib
import numpy as np
from scipy import stats
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
ACC=g('--access');D=pathlib.Path(g('--dir','experiments/exp12_decomp/wsweep'));SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];W0D=pathlib.Path(g('--w0-dir','experiments/exp12_decomp/viscand'));OUT=g('--out');L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WS=(64,256,512,768,1024,2048,4096);ARMS=tuple(f'B{w}' for w in WS)+('NAT',);LAB={**{f'B{w}':f'W{w}' for w in WS},'NAT':'NAT(8192)','NOTTT':'W0'};VAL={'B768','B1024'}
def st(v,one=False):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    se=v.std(ddof=1)/np.sqrt(n)
    if one:return f'{m:+8.4f} [upper {m+stats.t.ppf(.95,n-1)*se:+.4f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
    h=stats.t.ppf(.975,n-1)*se;return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def find(pat):
    for sub in sorted(D.glob('g*'))+[D]:
        p=sub/pat
        if p.exists():return p
    return None
def jl(p):
    SRC[str(p)]=hashlib.md5(open(p,'rb').read()).hexdigest();return json.load(open(p))
VC={};NZ={};KV={}
for s in SL:
    for arm in ARMS:
        p=find(f'viscand_{arm}_s{s}.json');q=find(f'onlinenll_{arm}_s{s}.npz')
        if p:VC[(arm,s)]=jl(p);NZ[(arm,s)]=np.load(q)
    for p in sorted(D.glob(f'g*/kvmulti_s{s}.json')):
        j=jl(p)
        for arm,r in j['arms'].items():KV[(arm,s)]=(j['W0_R1'],r)
    p=W0D/f'viscand_NOTTT_s{s}.json'
    if p.exists():VC[('NOTTT',s)]=jl(p);NZ[('NOTTT',s)]=np.load(W0D/f'onlinenll_NOTTT_s{s}.npz')
AR=tuple(x for x in ('NOTTT',)+ARMS if all((x,s) in VC for s in SL))
pr(f'JOB 1406b/1407b wsweep: seeds {SL}; arms with all seeds {[LAB[x] for x in AR]}; validation (named before the results): W768, W1024; others exploratory')
def vs_nat(f,arm):
    if arm=='NAT' or 'NAT' not in AR:return ''
    return ' || - NAT '+st([f(arm,s)-f('NAT',s) for s in SL])
# 1 online NLL
import e59_onlinenll as ON
CM={}
for s in SL:
    w,ids,sha,ap=ON.world(s);CM[s]=ON.class_masks(w['chunks'],ap,128)
for lo,lab in ((64,'chunks 64-127 [MAIN bin]'),(0,'all 128 chunks')):
    pr(f'\n== 1 online NLL on the common original stream ({lab}; mean per token)')
    for c in ('all','ans','ans_read','fact','bg'):
        pr(f'  -- tokens: {c}')
        def f(arm,s,c=c,lo=lo):
            z=NZ[(arm,s)];m=CM[s][c][lo:]&z['valid'][lo:].astype(bool);return float(z['nll'][lo:][m].mean())
        for arm in AR:pr(f'    {LAB[arm]:10s}{"*" if arm in VAL else " "} {st([f(arm,s) for s in SL])}'+vs_nat(f,arm))
# 2 R1
def cands12(s):
    out=[]
    for f_ in range(16):
        r=random.Random(f"kvpos2|{s}|{f_}");oth=[h for h in range(16) if h!=f_];r.shuffle(oth);out.append([f_]+oth[:11])
    return out
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def decomp(S,W,s):
    S=np.asarray(S,float)[:16];W=np.asarray(W,float)[:16];C=S[:,:12];d=S-W;cf=cands12(s)
    mb=np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
    return dict(answer=float((-S[:,0]).mean()),set=float((-lse(C)).mean()),within=float((lse(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()),fam=float(np.mean(d[:,1:12].mean(1)-d[:,12:16].mean(1))),bind=float(mb))
RA=tuple(x for x in ARMS if all((x,s) in KV for s in SL))
def block(title,get,arms):
    pr(title)
    w0=[decomp(get('W0',s),get('W0',s),s) for s in SL];pr(f'    W0          answer {st([x["answer"] for x in w0])} | set {st([x["set"] for x in w0])} | within {st([x["within"] for x in w0])} | top1 {np.mean([x["top1"] for x in w0]):.3f} rank {np.mean([x["rank"] for x in w0]):.2f}')
    X={arm:[decomp(get(arm,s),get('W0',s),s) for s in SL] for arm in arms}
    for arm in arms:
        x=X[arm];pr(f'    {LAB[arm]:10s}{"*" if arm in VAL else " "} answer {st([y["answer"] for y in x])} | set {st([y["set"] for y in x])} | within {st([y["within"] for y in x])} | top1 {st([y["top1"] for y in x])} | rank {st([y["rank"] for y in x])} | fam {st([y["fam"] for y in x])} | bind {st([y["bind"] for y in x])}')
    pr('    change vs W0 (seed-paired): within | top1 | rank')
    for arm in arms:
        x=X[arm];pr(f'    {LAB[arm]:10s}{"*" if arm in VAL else " "} d within {st([y["within"]-z["within"] for y,z in zip(x,w0)])} | d top1 {st([y["top1"]-z["top1"] for y,z in zip(x,w0)])} | d rank {st([y["rank"]-z["rank"] for y,z in zip(x,w0)])}')
    if 'NAT' in X:
        pr('    paired arm - NAT: within | top1 | fam | bind')
        for arm in arms:
            if arm=='NAT':continue
            x,n=X[arm],X['NAT'];pr(f'    {LAB[arm]:10s}{"*" if arm in VAL else " "} d within {st([y["within"]-z["within"] for y,z in zip(x,n)])} | d top1 {st([y["top1"]-z["top1"] for y,z in zip(x,n)])} | d fam {st([y["fam"]-z["fam"] for y,z in zip(x,n)])} | d bind {st([y["bind"]-z["bind"] for y,z in zip(x,n)])}')
    return X
if RA:
    EX=sorted({int(e) for e in KV[(RA[0],SL[0])][1]['reads']})
    for e in EX:
        def get(arm,s,e=e):
            if arm=='W0':return KV[(RA[0],s)][0]
            W0,r=KV[(arm,s)];return np.asarray(W0,float)+np.asarray(r['reads'][str(e)]['dS1'],float)
        XR=block(f'\n== 2 R1 out-of-window, exposure {e} (C = 12 exposed; * = validation condition)',get,RA)
        if e==max(EX):PRIM=XR
# PRIMARY ENDPOINT
if RA and 'PRIM' in dir() and all(x in PRIM for x in ('NAT','B768','B1024')):
    import itertools
    pr(f'\n== PRIMARY ENDPOINT (named before the results): e{max(EX)} out-of-window matched binding, B<W> - NAT, W768 and W1024; one-sided paired t (H1 > 0), Holm over the two tests, alpha 0.05')
    P={}
    for arm in ('B768','B1024'):
        d=np.asarray([y['bind']-z['bind'] for y,z in zip(PRIM[arm],PRIM['NAT'])]);n=len(d);t=d.mean()/(d.std(ddof=1)/np.sqrt(n));p=float(stats.t.sf(t,n-1))
        fl=[np.mean(d*np.asarray(sg)) for sg in itertools.product((1,-1),repeat=n)];pe=float(np.mean([x>=d.mean()-1e-12 for x in fl]));P[arm]=(d,t,p,pe)
    order=sorted(P,key=lambda k:P[k][2]);adj={};run=0.0
    for i,k in enumerate(order):run=max(run,min(1.0,(len(order)-i)*P[k][2]));adj[k]=run
    for arm in ('B768','B1024'):
        d,t,p,pe=P[arm];pr(f'    {LAB[arm]}: d bind {st(d)} | t({len(d)-1}) {t:.3f} | one-sided p {p:.4g} | Holm-adjusted p {adj[arm]:.4g} -> {"REJECT H0 (improvement)" if adj[arm]<0.05 else "not rejected"} | exact sign-flip one-sided p {pe:.4g}')
# 3 in-window
W8={s:jl(D/'win8'/f'win8f_s{s}.json') for s in SL if (D/'win8'/f'win8f_s{s}.json').exists()}
if len(W8)==len(SL):
    IA=tuple(x for x in ARMS if all(x in W8[s]['arms'] for s in SL))
    for v in ('R8f','R8mf'):
        block(f'\n== 3 in-window read {v} at exposure 128 (context chunks 120-127, first context chunk hidden from the questions; vs W0 {v})',lambda arm,s,v=v:W8[s]['W0'][v] if arm=='W0' else W8[s]['arms'][arm][v],IA)
# 4 D_own
def facts(arm,s,k):
    r=VC[(arm,s)];tb=r['tables'][str(k)];rd=r['reads'][str(k)];out={}
    for i,t in enumerate(tb):
        f_=out.setdefault(t['fact'],dict(order=t['order'],ORIG=0.0,OWN=0.0))
        for kp in ('ORIG','OWN'):f_[kp]+=rd[kp]['place'][i]
    return list(out.values())
KS=VC[(AR[0],SL[0])]['read_points']
for order in ('all','name_first'):
    for bl,ks in (('all read points',KS),('late k >= 103',[k for k in KS if k>=96])):
        pr(f'\n== 4 D_own (place NLL per fact, OWN - ORIG), sentences {order}, {bl}'+(' [MAIN bin]' if bl.startswith('late') else ''))
        def fx(arm,s,key,ks=ks,order=order):return float(np.mean([x['OWN']-x['ORIG'] if key=='D' else x[key] for k in ks for x in facts(arm,s,k) if order=='all' or x['order']==order]))
        for arm in AR:pr(f'    {LAB[arm]:10s}{"*" if arm in VAL else " "} ORIG {st([fx(arm,s,"ORIG") for s in SL])} | OWN {st([fx(arm,s,"OWN") for s in SL])} | D_own {st([fx(arm,s,"D") for s in SL])}'+vs_nat(lambda a_,s_:fx(a_,s_,'D'),arm))
# 6 access
for nm in ([ACC] if ACC else []):
    p=pathlib.Path(nm)
    if p.exists():pr(f'\n== 6 access ratios ({nm})');[pr('  '+x) for x in open(p).read().splitlines() if x.startswith('  ') and not x.startswith('  seed')]
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
