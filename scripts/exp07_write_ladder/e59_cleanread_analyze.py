"""Summary of job 1375 'cleanread' (E59 [H0304-FORMINFO-READ]; CPU; new file; implementation thread 12/04; descriptive, no threshold). Per arm and read variant (R8c = clean 8-chunk context, own fact hidden; R8b = clean background only; R8x = the arm's own altered context, own fact hidden): matched binding and top-1 accuracy of the (arm - W0) scores, definitions of e59_ladder128_analyze.py, mean over seeds with a 95% t interval; seed-paired differences to the reference arm (default V3F) and R8c - R8b within the arm. Works on any file of the win8 format (--prefix win8 --variants R8,R8m,R8a).
  python e59_cleanread_analyze.py --dir DIR [--ref V3F] [--seeds 231,232,233,234] [--prefix cleanread] [--variants R8c,R8b,R8x]"""
import sys,json,os,random
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');REF=g('--ref','V3F');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];PX=g('--prefix','cleanread');VARS=g('--variants','R8c,R8b,R8x').split(',')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(S,W0,seed):
    S=np.asarray(S,float);W0=np.asarray(W0,float);dS=S-W0;cf=cands(seed);ctl=[np.mean([dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(bind=dS[:,0].mean()-np.mean(ctl),acc=float(np.mean(S.argmax(1)==0)),gold=dS[:,0].mean(),wrong=dS[:,1:12].mean())
R={s:json.load(open(f'{D}/{PX}_s{s}.json')) for s in SEEDS if os.path.exists(f'{D}/{PX}_s{s}.json')};ARMS=[]
for s in R:
    for arm in R[s]['arms']:
        if arm not in ARMS:ARMS.append(arm)
def w0(s,arm,v):
    W=R[s]['W0'];return W.get(v) if v in W else W.get(f'{v}_{arm[:2]}')
def val(arm,v,key):
    out=[]
    for s in SEEDS:
        r=R.get(s,{}).get('arms',{}).get(arm,{})
        out.append(meas(r[v],w0(s,arm,v),s)[key] if v in r and w0(s,arm,v) is not None else np.nan)
    return np.array(out)
print(f'{PX}: seeds {sorted(R)}; arms {ARMS}; reference {REF}; W0 top-1 accuracy: '+' | '.join(f'{v} {np.mean([np.mean(np.asarray(R[s]["W0"][v]).argmax(1)==0) for s in R]):.3f}' for v in VARS if all(v in R[s]['W0'] for s in R)))
for key,nm in (('bind','matched binding of (arm - W0)'),('acc','top-1 accuracy (16 candidates)'),('gold','gold score change'),('wrong','exposed wrong score change')):
    print(f'== {nm}: levels per variant')
    for arm in ARMS:print(f'  {arm}: '+' | '.join(f'{v} {tci(val(arm,v,key))}' for v in VARS if not np.isnan(val(arm,v,key)).all()))
    if REF in ARMS:
        print(f'== {nm}: arm - {REF} (seed-paired)')
        for arm in ARMS:
            if arm!=REF:print(f'  {arm}: '+' | '.join(f'{v} {tci(val(arm,v,key)-val(REF,v if not np.isnan(val(REF,v,key)).all() else VARS[0],key))}' for v in VARS if not np.isnan(val(arm,v,key)).all()))
    if len(VARS)>1:
        print(f'== {nm}: {VARS[0]} - {VARS[1]} within the arm (seed-paired)')
        for arm in ARMS:print(f'  {arm}: {tci(val(arm,VARS[0],key)-val(arm,VARS[1],key))}')
