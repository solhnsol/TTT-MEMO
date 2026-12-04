"""Summary of job 1376 'nametest' (E59 [S0404-NAMETEST]; CPU; new file; implementation thread 12/04; descriptive, no threshold).
PAIR read: per arm and variant (P2 real clean context, P2x the arm's own altered context, P2b clean background only; in every variant the sentences of the asked fact and of the partner are hidden) the difference D = score(place of the asked fact) - score(place of the partner), mean over the 16 x 11 pairs; chance = 0. Reported: D of the arm, D of W0, arm - W0, share of pairs with D > 0; seeds: mean, 95% t interval, majority sign.
COLLISION read (natural context, the asked fact's own mentions carry another place h): per arm and variant (C0 nothing replaced, CU h = never-exposed candidate, CE h = another read fact's place) the change (arm - W0) of the original place and of the context place h, the original place against the other exposed wrong candidates, and the top-1 shares (original place / context place).
  python e59_nametest_analyze.py --dir DIR [--seeds 231,232,233,234]"""
import sys,json,os,numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')]
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
R={s:json.load(open(f'{D}/nametest_s{s}.json')) for s in SEEDS if os.path.exists(f'{D}/nametest_s{s}.json')};S_=sorted(R)
ORD=('NAT','V1F','V3F','V2F','X2F','X3F','X4F','X5F','V4F')
def order(keys):return [k for k in ORD if k in keys]+sorted(k for k in keys if k not in ORD)
PA=order({arm for s in S_ for arm in R[s]['pair']['arms']});CA=order({arm for s in S_ for arm in R[s]['col']['arms']})
print(f'1376 nametest: seeds {S_}; pair arms {PA}; collision arms {CA}')
def w0p(s,arm,v):
    W=R[s]['pair']['W0'];return W.get(v) if v in W else W.get(f'{v}_{arm[:2]}')
def pv(arm,v,fn):
    out=[]
    for s in SEEDS:
        r=R.get(s,{}).get('pair',{}).get('arms',{}).get(arm,{})
        if v not in r or w0p(s,arm,v) is None:out.append(np.nan);continue
        A=np.asarray(r[v],float);W=np.asarray(w0p(s,arm,v),float);out.append(fn(A[:,0]-A[:,1],W[:,0]-W[:,1],A,W))
    return np.array(out)
F_D=lambda d,w,A,W:d.mean()
F_REL=lambda d,w,A,W:(d-w).mean()
F_SH=lambda d,w,A,W:(d>0).mean()
if PA:
    for nm,fn in (('D = correct place - partner place, arm (chance 0)',F_D),('D of W0 in the same read',lambda d,w,A,W:w.mean()),('D arm - D W0',F_REL),('share of pairs with D > 0 (chance 0.5)',F_SH),('correct place: arm - W0',lambda d,w,A,W:(A[:,0]-W[:,0]).mean()),('partner place: arm - W0',lambda d,w,A,W:(A[:,1]-W[:,1]).mean())):
        print(f'== PAIR read: {nm}')
        for arm in PA:print(f'  {arm}: '+' | '.join(f'{v} {tci(pv(arm,v,fn))}' for v in ('P2','P2x','P2b') if not np.isnan(pv(arm,v,fn)).all()))
    own=lambda arm:'P2b' if arm in ('V3F','V4F') else ('P2x' if arm[:2] in ('X2','X3','X4','X5') else 'P2')
    print("== PAIR read in each arm's OWN write view (V2F / V1F: P2, V3F / V4F: P2b, X arms: P2x): D arm | D arm - D W0 | share D > 0")
    for arm in PA:
        v=own(arm);print(f'  {arm} [{v}]: {tci(pv(arm,v,F_D))} | {tci(pv(arm,v,F_REL))} | {tci(pv(arm,v,F_SH))}')
    if 'V3F' in PA:
        print('   own-view D, arm - V3F (seed-paired):')
        for arm in PA:
            if arm!='V3F':print(f'  {arm}-V3F: {tci(pv(arm,own(arm),F_D)-pv("V3F","P2b",F_D))}')
if PA:
    # name swap inside the same hidden pair: [S_f(P_f) - S_f(P_g)] - [S_g(P_f) - S_g(P_g)] for the unordered pairs {f, g} that were read both ways (same context, same two facts hidden, only the asked name differs); 0 when the answer does not follow the name
    def swap(arm,v,rel):
        out=[]
        for s in SEEDS:
            r=R.get(s,{}).get('pair',{}).get('arms',{}).get(arm,{})
            if v not in r or w0p(s,arm,v) is None:out.append(np.nan);continue
            P=[tuple(x) for x in R[s]['pairs']];ix={(f,g_):i for i,(f,j,g_) in enumerate(P)};A=np.asarray(r[v],float);W=np.asarray(w0p(s,arm,v),float);vals=[]
            for (f,g_),i in ix.items():
                if f<g_ and (g_,f) in ix:
                    k=ix[(g_,f)];d=(A[i,0]-A[i,1])+(A[k,0]-A[k,1]);w=(W[i,0]-W[i,1])+(W[k,0]-W[k,1]);vals.append(d-w if rel else d)
            out.append(np.mean(vals) if vals else np.nan)
        return np.array(out)
    npair=[sum(1 for (f,j,g_) in R[s]['pairs'] if f<g_ and any(f2==g_ and g2==f for f2,j2,g2 in R[s]['pairs'])) for s in S_]
    print(f'== PAIR read, NAME SWAP inside the same hidden pair (pairs read both ways per seed: {npair}): [S_f(P_f) - S_f(P_g)] - [S_g(P_f) - S_g(P_g)], arm | arm - W0')
    for arm in PA:print(f'  {arm}: '+' | '.join(f'{v} {tci(swap(arm,v,False))} / {tci(swap(arm,v,True))}' for v in ('P2','P2x','P2b') if not np.isnan(swap(arm,v,False)).all()))
    print("   own write view:")
    for arm in PA:print(f'  {arm} [{own(arm)}]: {tci(swap(arm,own(arm),False))} / {tci(swap(arm,own(arm),True))}')
if any(R[s]['col'].get('W0') for s in S_):
    def cv(arm,v,fn):
        out=[]
        for s in SEEDS:
            c=R.get(s,{}).get('col',{})
            if not c or not c.get('W0'):out.append(np.nan);continue
            W=np.asarray(c['W0'][v],float);A=W if arm=='W0' else (np.asarray(c['arms'][arm][v],float) if arm in c['arms'] else None)
            out.append(np.nan if A is None else fn(A,W,c['ctx_index'][v]))
        return np.array(out)
    oth=lambda j:[i for i in range(1,12) if i!=j]
    ROWS=(('original place: arm - W0',lambda A,W,j:(A[:,0]-W[:,0]).mean(),False),('context place h: arm - W0 (C0: h = the original place)',lambda A,W,j:(A[:,j]-W[:,j]).mean(),False),('other exposed wrong: arm - W0',lambda A,W,j:(A[:,oth(j)]-W[:,oth(j)]).mean(),False),('(original place - other exposed wrong), arm - W0',lambda A,W,j:((A[:,0]-A[:,oth(j)].mean(1))-(W[:,0]-W[:,oth(j)].mean(1))).mean(),False),('LEVEL original place - context place h',lambda A,W,j:(A[:,0]-A[:,j]).mean(),True),('top-1 = original place (share of questions)',lambda A,W,j:(A.argmax(1)==0).mean(),True),('top-1 = context place h',lambda A,W,j:(A.argmax(1)==j).mean(),True))
    for nm,fn,with_w0 in ROWS:
        print(f'== COLLISION read: {nm}')
        for arm in (['W0'] if with_w0 else [])+CA:print(f'  {arm}: '+' | '.join(f'{v} {tci(cv(arm,v,fn))}' for v in ('C0','CU','CE')))
