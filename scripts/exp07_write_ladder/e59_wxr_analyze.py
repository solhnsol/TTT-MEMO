"""Analysis of job 1387 'wxr' = P0 #4 Write x Read 4 x 4 (E59 [S1214-WXR-OK]; CPU; NEW file; implementation thread 12/15; descriptive, no threshold). Seeds paired, mean [95% t-CI] and same-sign count.
Symbols: write condition / read context  B = V3F / R8b (background only), N = X2F / R8x_X2 (narrative frames, fixed nouns), L = XLF / R8x_XL (fixed ledger frames, the same nouns), O = V2F / R8c (the Original: the real other-fact sentences).  B(w, r) = matched binding (e59_frameread_analyze definition: gold change minus the same place's change under the other questions that list it, arm - W0) of the weights written under w read in context r.
Reported: the 4 x 4 table (matched binding and absolute top-1) at k = 127 (chunks 120..127) and k = 63 (56..63, recency control); per pair {a, b} (C1 N-L, C2 N-B, C3 L-B, C5 O-N, C6 O-B, C7 O-L): read-direction match effects B(a,a) - B(a,b) and B(b,b) - B(b,a), write-direction B(a,a) - B(b,a) and B(b,b) - B(a,b), interaction = the sum of the two read-direction effects; C4 = diagonal mean - off-diagonal mean (overall, per write condition, per read context); controls: nouns B(N,X2) - B(N,XN), B(L,XL) - B(L,XK); frame instance B(L,XL) - B(L,XF); entity information B(O,R8c) - B(O,X3), B(O,X3) - B(O,R8b); per cell gold change / exposed wrong change / never-exposed change (the competition of the visible wrong places in R8c / X3, Hans 12/14); pair reads (P2 real context, P2b background only, P2x the arm's own altered context): D = score(own place) - score(partner place) of arm - W0 and pair accuracy; reproduction of the stored 1377 reads (max abs, W0 included).
  python3 e59_wxr_analyze.py --dir experiments/exp07_write_ladder/wxr [--seeds 231,...,238] [--prev experiments/exp07_write_ladder/frameread_pod/frameread] [--pair-prev experiments/exp07_write_ladder/nametest_pod/nametest]"""
import sys,json,os,random,numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp07_write_ladder/wxr');SEEDS=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];PV=g('--prev','experiments/exp07_write_ladder/frameread_pod/frameread');PP=g('--pair-prev','experiments/exp07_write_ladder/nametest_pod/nametest')
W={'B':'V3F','N':'X2F','L':'XLF','O':'V2F'};C={'B':'R8b','N':'R8x_X2','L':'R8x_XL','O':'R8c'};SYM='BNLO'
PAIRS=(('C1','N','L'),('C2','N','B'),('C3','L','B'),('C5','O','N'),('C6','O','B'),('C7','O','L'))
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def load(sub):return {s:json.load(open(f'{D}/{sub}/cleanread_s{s}.json')) for s in SEEDS if os.path.exists(f'{D}/{sub}/cleanread_s{s}.json')}
def parts(R,s,arm,v):
    S=np.asarray(R[s]['arms'][arm][v],float);Wz=np.asarray(R[s]['W0'][v],float);d=S-Wz;cf=cands(s);ctl=np.mean([np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)])
    return dict(bind=d[:,0].mean()-ctl,top1=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),lvgold=S[:,0].mean(),lvwrong=S[:,1:12].mean(),lvunexp=S[:,12:16].mean())
def val(R,arm,v,key):
    return np.array([parts(R,s,arm,v)[key] if s in R and arm in R[s]['arms'] and v in R[s]['arms'][arm] and v in R[s]['W0'] else np.nan for s in SEEDS])
def table(R,name):
    print(f'== {name}: seeds {sorted(R)}')
    for key,lab in (('bind','matched binding'),('top1','absolute top-1 (chance 0.0625)')):
        print(f'  {lab}: rows = write condition, columns = read context '+' | '.join(f'{x}={C[x]}' for x in SYM))
        for w in SYM:print(f'    {w}={W[w]:4s} '+' | '.join(tci(val(R,W[w],C[r],key)) for r in SYM))
        Wz=[np.mean([np.mean(np.asarray(R[s]['W0'][C[r]],float).argmax(1)==0) for s in R]) if all(C[r] in R[s]['W0'] for s in R) else float('nan') for r in SYM]
        if key=='top1':print('    W0       '+' | '.join(f'{x:.3f}' for x in Wz))
    B=lambda w,r:val(R,W[w],C[r],'bind')
    print('  match effects (matched binding): pair | read a: B(a,a)-B(a,b) | read b: B(b,b)-B(b,a) | write@a: B(a,a)-B(b,a) | write@b: B(b,b)-B(a,b) | interaction')
    for nm,x,y in PAIRS:
        print(f'    {nm} {x}-{y}: {tci(B(x,x)-B(x,y))} | {tci(B(y,y)-B(y,x))} | {tci(B(x,x)-B(y,x))} | {tci(B(y,y)-B(x,y))} | {tci(B(x,x)-B(x,y)+B(y,y)-B(y,x))}')
    M=np.array([[B(w,r) for r in SYM] for w in SYM]);dg=np.mean([M[i,i] for i in range(4)],0);off=np.mean([M[i,j] for i in range(4) for j in range(4) if i!=j],0)
    print(f'    C4 diagonal - off-diagonal: {tci(dg-off)}; per write condition: '+' | '.join(f'{w} {tci(M[i,i]-np.mean([M[i,j] for j in range(4) if j!=i],0))}' for i,w in enumerate(SYM))+'; per read context: '+' | '.join(f'{r} {tci(M[j,j]-np.mean([M[i,j] for i in range(4) if i!=j],0))}' for j,r in enumerate(SYM)))
    return M
R127=load('r127');R63=load('r63')
if R127:
    table(R127,'k = 127 (context chunks 120..127)')
    b=lambda w,v:val(R127,W[w],v,'bind')
    print('  controls (matched binding): nouns B(N,X2)-B(N,XN)',tci(b('N','R8x_X2')-b('N','R8x_XN')),'| B(L,XL)-B(L,XK)',tci(b('L','R8x_XL')-b('L','R8x_XK')),'| frame instance B(L,XL)-B(L,XF)',tci(b('L','R8x_XL')-b('L','R8x_XF')),'| entity information B(O,R8c)-B(O,X3)',tci(b('O','R8c')-b('O','R8x_X3')),'B(O,X3)-B(O,R8b)',tci(b('O','R8x_X3')-b('O','R8b')))
    print('  per cell: CHANGE (arm - W0) gold | exposed wrong | never exposed  ||  LEVEL of the arm (summed log p) gold | exposed wrong | never exposed, every write condition x context')
    V=[v for v in ('R8b','R8x_X2','R8x_XN','R8x_XF','R8x_XM','R8x_XL','R8x_XK','R8x_X3','R8c') if any(v in R127[s]['W0'] for s in R127)]
    for w in SYM:
        for v in V:print(f'    {W[w]:4s} @ {v:7s}: '+' | '.join(tci(val(R127,W[w],v,k)) for k in ('gold','wrong','unexp'))+'  ||  '+' | '.join(tci(val(R127,W[w],v,k)) for k in ('lvgold','lvwrong','lvunexp')))
    print('  W0 LEVEL per context: gold | exposed wrong | never exposed (summed log p; mean over questions and seeds)')
    for v in V:print(f'    {v:7s}: '+' | '.join(f'{np.mean([np.asarray(R127[s]["W0"][v],float)[:,sl].mean() for s in R127]):8.3f}' for sl in (slice(0,1),slice(1,12),slice(12,16))))
if R63:table(R63,'k = 63 (context chunks 56..63, recency control)')
if R127 and PV:
    print('== reproduction of the stored 1377 reads (max abs over the 16 x 16 raw scores)')
    for s in sorted(R127):
        f=f'{PV}/cleanread_s{s}.json'
        if not os.path.exists(f):continue
        o=json.load(open(f));out={}
        for arm in ('W0','V3F','X2F'):
            A=R127[s]['W0'] if arm=='W0' else R127[s]['arms'].get(arm,{});Bq=o['W0'] if arm=='W0' else o['arms'].get(arm,{})
            for v in ('R8c','R8b','R8x_X2','R8x_XN','R8x_XF','R8x_XM'):
                if v in A and v in Bq:out[f'{arm}|{v}']=round(float(np.abs(np.asarray(A[v],float)-np.asarray(Bq[v],float)).max()),4)
        print(f'  seed {s}: {out}')
def pairs_of():
    """per seed: {arm: {variant: [n, 2]}} and W0 {variant: [n, 2]}; the new reads, completed by the stored 1376 reads for V2F / V3F / X2F of the seeds where they were not re-read"""
    P={}
    for s in SEEDS:
        f=f'{D}/name/nametest_s{s}.json'
        if not os.path.exists(f):continue
        r=json.load(open(f))['pair'];arms=dict(r['arms']);W0=dict(r['W0'] or {});src={x:'new' for x in arms}
        q=f'{PP}/nametest_s{s}.json'
        if os.path.exists(q):
            o=json.load(open(q))['pair']
            for x in ('V2F','V3F','X2F'):
                if x not in arms and x in o['arms']:arms[x]=o['arms'][x];src[x]='1376'
            for k,v_ in (o['W0'] or {}).items():W0.setdefault(k+'@1376',v_)
        P[s]=dict(arms=arms,W0=W0,src=src)
    return P
P=pairs_of()
if P:
    print('== pair read (two facts hidden): D = score(own place) - score(partner place), arm - W0, and pair accuracy (share D_arm > 0); P2 real clean context, P2b background only, P2x own altered context')
    def w0(s,x,v):
        Wd=P[s]['W0'];src=P[s]['src'].get(x)
        k=(v if v!='P2x' else f'P2x_{x[:2]}');return Wd.get(k+'@1376') if src=='1376' else Wd.get(k)
    for x in ('V2F','V3F','X2F','XLF'):
        for v in ('P2','P2b','P2x'):
            dd=[];acc=[]
            for s in SEEDS:
                if s not in P or x not in P[s]['arms'] or v not in P[s]['arms'][x] or w0(s,x,v) is None:dd.append(np.nan);acc.append(np.nan);continue
                A=np.asarray(P[s]['arms'][x][v],float);Wz=np.asarray(w0(s,x,v),float);dA=A[:,0]-A[:,1];dW=Wz[:,0]-Wz[:,1];dd.append((dA-dW).mean());acc.append(float((dA>0).mean()))
            lv=[];lw=[]
            for s in SEEDS:
                if s not in P or x not in P[s]['arms'] or v not in P[s]['arms'][x] or w0(s,x,v) is None:lv.append([np.nan,np.nan]);lw.append([np.nan,np.nan]);continue
                A=np.asarray(P[s]['arms'][x][v],float);Wz=np.asarray(w0(s,x,v),float);lv.append([A[:,0].mean(),A[:,1].mean()]);lw.append([Wz[:,0].mean(),Wz[:,1].mean()])
            lv=np.asarray(lv);lw=np.asarray(lw)
            if not all(np.isnan(dd)):print(f'  {x:4s} {v:4s}: D arm - W0 {tci(dd)} | pair accuracy {tci(acc)} || LEVEL arm own / partner {tci(lv[:,0])} / {tci(lv[:,1])} | W0 own / partner {tci(lw[:,0])} / {tci(lw[:,1])} | source {[P[s]["src"].get(x) for s in SEEDS if s in P]}')

    # pair reads as a 4 x 4 (write condition x context): B = P2b, O = P2 (real context), N / L = the X2 / XL pair context (P2x of the arm whose own kind it is, or P2x_<kind> if a later read stores it for other arms); missing combinations stay empty
    KIND={'N':'X2','L':'XL'}
    def pval(s,w,r,acc=False):
        x=W[w]
        if s not in P or x not in P[s]['arms']:return np.nan
        arm=P[s]['arms'][x]
        if r=='B':v='P2b'
        elif r=='O':v='P2'
        else:
            kd=KIND[r];v='P2x' if (x[:2]==kd and 'P2x' in arm) else (f'P2x_{kd}' if f'P2x_{kd}' in arm else None)
        if v is None or v not in arm:return np.nan
        wk=v if v not in ('P2x',) else f'P2x_{x[:2]}'
        Wd=P[s]['W0'];src=P[s]['src'].get(x);Wv=Wd.get(wk+'@1376') if src=='1376' else Wd.get(wk)
        if Wv is None:return np.nan
        A=np.asarray(arm[v],float);Wz=np.asarray(Wv,float);dA=A[:,0]-A[:,1]
        return float((dA>0).mean()) if acc else float((dA-(Wz[:,0]-Wz[:,1])).mean())
    PM=lambda w,r:np.array([pval(s,w,r) for s in SEEDS])
    print('== pair read 4 x 4 (D arm - W0; rows = write condition, columns = context B=P2b | N=P2x(X2) | L=P2x(XL) | O=P2; empty = not read)')
    for w in SYM:print(f'    {w}={W[w]:4s} '+' | '.join(tci(PM(w,r)) if not np.all(np.isnan(PM(w,r))) else '      -' for r in SYM))
    print('  pair-read match effects: pair | read a: P(a,a)-P(a,b) | read b: P(b,b)-P(b,a) | write@a: P(a,a)-P(b,a) | write@b: P(b,b)-P(a,b) | interaction (empty if a cell is missing)')
    f_=lambda x:tci(x) if not np.all(np.isnan(x)) else '      -'
    for nm,x,y in PAIRS:
        print(f'    {nm} {x}-{y}: {f_(PM(x,x)-PM(x,y))} | {f_(PM(y,y)-PM(y,x))} | {f_(PM(x,x)-PM(y,x))} | {f_(PM(y,y)-PM(x,y))} | {f_(PM(x,x)-PM(x,y)+PM(y,y)-PM(y,x))}')
    if R127:
        print('  side by side per cell (k = 127): matched binding || pair read D arm - W0 | pair accuracy')
        for w in SYM:
            for r in SYM:print(f'    {W[w]:4s} @ {r}: {tci(val(R127,W[w],C[r],"bind"))} || {f_(PM(w,r))} | {f_(np.array([pval(s,w,r,True) for s in SEEDS]))}')
