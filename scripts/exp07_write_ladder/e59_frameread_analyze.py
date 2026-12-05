"""Summary of job 1377 'frameread' (E59 [S0504-FRAMEREAD]; CPU; new file; implementation thread 12/05; descriptive, no threshold). Saved weights read with e59_cleanread.py --hide-first in a clean 8-chunk context (own fact hidden) whose other-fact sentences are: X2 = the nouns and frames X2F saw while writing, XN = new nouns / same frames, XF = same nouns / new frames, XM = new nouns / new frames; baselines R8b (clean background only) and R8c (the real sentences). Per arm and context: matched binding of (arm - W0), gold / exposed wrong / never-exposed change, top-1, W0 levels; for every arm the 2 x 2 contrasts: nouns = (X2 + XF - XN - XM) / 2, frames = (X2 + XN - XF - XM) / 2, interaction = X2 - XN - XF + XM, and each context minus R8b. Reproduction: R8x_X2_raw (no --hide-first) of X2F against the stored 1375 read (--prev DIR).
  python e59_frameread_analyze.py --dir DIR [--prev CLEANREAD_1375_DIR] [--seeds 231,232,233,234]"""
import sys,json,os,random,numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');PV=g('--prev');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')]
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
R={s:json.load(open(f'{D}/cleanread_s{s}.json')) for s in SEEDS if os.path.exists(f'{D}/cleanread_s{s}.json')};S_=sorted(R)
ARMS=[x for x in ('X2F','V3F','X5F','V2F','X3F','X4F') if any(x in R[s]['arms'] for s in S_)];CTX=[v for v in ('R8b','R8x_X2','R8x_XN','R8x_XF','R8x_XM','R8c','R8x_X2_raw') if all(v in R[s]['W0'] for s in S_)]
def parts(s,arm,v):
    S=np.asarray(R[s]['arms'][arm][v],float);W=np.asarray(R[s]['W0'][v],float);d=S-W;cf=cands(s);ctl=np.mean([np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)])
    return dict(bind=d[:,0].mean()-ctl,gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),acc=float(np.mean(S.argmax(1)==0)),lvgold=S[:,0].mean(),lvwrong=S[:,1:12].mean())
def val(arm,v,key):return np.array([parts(s,arm,v)[key] if s in R and arm in R[s]['arms'] and v in R[s]['arms'][arm] else np.nan for s in SEEDS])
print(f'1377 frameread: seeds {S_}; arms {ARMS}; contexts {CTX}; hide-first {[R[s].get("hide_first") for s in S_]}')
print('== W0 levels per context (summed log p; mean over questions and seeds): gold | exposed wrong | never exposed | top-1')
for v in CTX:
    W=[np.asarray(R[s]['W0'][v],float) for s in S_];print(f'  {v:11s}: {np.mean([x[:,0].mean() for x in W]):8.3f} | {np.mean([x[:,1:12].mean() for x in W]):8.3f} | {np.mean([x[:,12:16].mean() for x in W]):8.3f} | {np.mean([np.mean(x.argmax(1)==0) for x in W]):.3f}')
LAB=dict(bind='matched binding of (arm - W0)',acc='top-1 accuracy (level)',gold='gold change (arm - W0)',wrong='exposed wrong change (arm - W0)',unexp='never-exposed change (arm - W0)',lvgold='gold LEVEL',lvwrong='exposed wrong LEVEL')
for key in LAB:
    print(f'== {LAB[key]}')
    for arm in ARMS:print(f'  {arm}: '+' | '.join(f'{v} {tci(val(arm,v,key))}' for v in CTX))
    if key in ('bind','acc','gold','wrong') and all(v in CTX for v in ('R8x_X2','R8x_XN','R8x_XF','R8x_XM','R8b')):
        print(f'   2 x 2 on {LAB[key]} (seed-paired): nouns (same - new) | frames (same - new) | interaction | each context - R8b: X2, XN, XF, XM')
        for arm in ARMS:
            X2,XN,XF,XM,B=[val(arm,v,key) for v in ('R8x_X2','R8x_XN','R8x_XF','R8x_XM','R8b')]
            print(f'  {arm}: {tci((X2+XF-XN-XM)/2)} | {tci((X2+XN-XF-XM)/2)} | {tci(X2-XN-XF+XM)} || {tci(X2-B)} | {tci(XN-B)} | {tci(XF-B)} | {tci(XM-B)}')
if PV:
    d=[]
    for s in S_:
        p=f'{PV}/cleanread_s{s}.json'
        if os.path.exists(p) and 'X2F' in R[s]['arms'] and 'R8x_X2_raw' in R[s]['arms']['X2F']:
            o=json.load(open(p));d.append((s,float(np.abs(np.asarray(R[s]['arms']['X2F']['R8x_X2_raw'])-np.asarray(o['arms']['X2F']['R8x'])).max()),float(np.abs(np.asarray(R[s]['W0']['R8x_X2_raw'])-np.asarray(o['W0']['R8x_X2'])).max())))
    print('== reproduction of the 1375 read (no hide-first): max abs difference of the 16 x 16 scores, X2F R8x | W0, per seed:',d)
