"""Analysis of job 1374 'forminfo' (E59 [S0303-FORMINFO-R1]; CPU; new file; implementation thread 12/03; descriptive, no threshold). Cells: X0 = V3F (other facts hidden), X1 = V2F (other facts seen, real sentences), X2 = X2F (form only), X3 = X3F (information only), X4 = X4F (places replaced by fake places without token overlap). V2F / V3F are taken from --dir when re-run there (with the answer-token loss), else from --grid (job 1373).
MAIN (fixed before the results): R1 matched binding at 128 exposures, seed-paired: X2-X0 (form share), X3-X0 (information share), X4-X1 (first-token share), X1-X0 (total). Also X2-X1, X3-X1, the same at every read point, score parts (gold / control / exposed wrong / never exposed), top-1, familiarity, and the loss just before each write: all fact-sentence tokens and the place tokens (first / second; all facts, place-after-name sentences, read facts), per block of chunks.
  python e59_forminfo_analyze.py --dir FORMINFO_DIR --grid GRID_DIR [--seeds 231,232,233,234]"""
import sys,json,os,random
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');GR=g('--grid');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')]
NAME={'X0':'V3F','X1':'V2F','X2':'X2F','X3':'X3F','X4':'X4F','X5':'X5F'};XS=list(NAME)
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def parts(dS,W0,seed):
    dS=np.asarray(dS,float);W0=np.asarray(W0,float);cf=cands(seed);ctl=[np.mean([dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)];S=W0+dS
    return dict(bind=dS[:,0].mean()-np.mean(ctl),acc=float(np.mean(S.argmax(1)==0)),gold=dS[:,0].mean(),ctl=np.mean(ctl),wrong=dS[:,1:12].mean(),unexp=dS[:,12:16].mean(),fam=(dS[:,1:12].mean(1)-dS[:,12:16].mean(1)).mean())
def load(p):return json.load(open(p)) if p and os.path.exists(p) else None
C={};SRC={}
for x in XS:
    for s in SEEDS:
        r=load(f'{D}/grid_s{s}.json');src='dir'
        if not (r and NAME[x] in r['arms']) and g('--dir2'):r=load(f"{g('--dir2')}/grid_s{s}.json");src='dir2'
        if not (r and NAME[x] in r['arms']):r=load(f'{GR}/grid_s{s}.json') if GR else None;src='grid(1373)'
        C[(x,s)]=(r['arms'].get(NAME[x]),r['W0_R1']) if r else (None,None);SRC[(x,s)]=src if C[(x,s)][0] else '-'
HAVE=[x for x in XS if any(C[(x,s)][0] for s in SEEDS)]
print(f'1374 forminfo: seeds {SEEDS}; cells: '+' '.join(f'{x}={NAME[x]}:{sum(C[(x,s)][0] is not None for s in SEEDS)}[{",".join(sorted({SRC[(x,s)] for s in SEEDS}))}]' for x in XS)+'; diverged: '+(' '.join(f'{x}/{s}' for x in HAVE for s in SEEDS if (C[(x,s)][0] or {}).get('diverged')) or 'none'))
ES=sorted({int(e) for (x,s),(r,_) in C.items() if r for e in r.get('reads',{})})
def col(x,e,key):
    out=[]
    for s in SEEDS:
        r,W0=C[(x,s)];d=(r or {}).get('reads',{}).get(str(e));out.append(parts(d['dS1'],W0,s)[key] if d else np.nan)
    return np.array(out)
PAIRS=[p for p in (('X2','X0'),('X3','X0'),('X4','X1'),('X1','X0'),('X2','X1'),('X3','X1'),('X5','X0'),('X5','X1'),('X2','X5'),('X3','X5'),('X4','X5')) if p[0] in HAVE and p[1] in HAVE]
LAB=dict(bind='R1 matched binding',acc='R1 top-1 accuracy',gold='gold dS',ctl='control dS (own place under other questions)',wrong='exposed wrong dS',unexp='never-exposed dS',fam='familiarity')
for key in ('bind','acc','gold','ctl','wrong','unexp','fam'):
    print(f'== {LAB[key]}: levels')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{x} {tci(col(x,e,key))}' for x in HAVE))
    print(f'== {LAB[key]}: differences (seed-paired)'+(' [MAIN at e128: X2-X0 form, X3-X0 information, X4-X1 first token, X1-X0 total]' if key=='bind' else ''))
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{x}-{y} {tci(col(x,e,key)-col(y,e,key))}' for x,y in PAIRS))
B=[(0,1),(1,8),(8,16),(16,32),(32,64),(64,96),(96,128)]
KEYS=(('ce_fact','all fact-sentence tokens, write stream'),('ce_p1','place token 1, all facts, write stream'),('ce_p2','place token 2, all facts, write stream'),('ce_p1_after','place token 1, place after the name, write stream'),('ce_p2_after','place token 2, place after the name, write stream'),('ce_p1_read','place token 1, read facts, write stream'),('ce_p1_after_nat','place token 1, place after the name, NATURAL forward of the same weights'),('ce_fact_nat','all fact-sentence tokens, NATURAL forward of the same weights'))
for key,nm in KEYS:
    hv=[x for x in HAVE if any(C[(x,s)][0] and key in C[(x,s)][0]['steps'][0] for s in SEEDS)]
    if not hv:continue
    print(f'== loss just before the write: {nm} (mean over the chunks of the block, then seeds)')
    def blk(x,a_,b_):return np.array([np.mean([st.get(key,np.nan) for st in C[(x,s)][0]['steps'][a_:b_]]) if C[(x,s)][0] and key in C[(x,s)][0]['steps'][0] else np.nan for s in SEEDS])
    for a_,b_ in B:
        if all(not C[(x,s)][0] or len(C[(x,s)][0]['steps'])<=a_ for x in hv for s in SEEDS):continue
        print(f'  {a_:3d}-{b_-1:3d}: '+' | '.join(f'{x} {np.nanmean(blk(x,a_,b_)):6.3f}' for x in hv)+'   || '+' | '.join(f'{x}-{y} {tci(blk(x,a_,b_)-blk(y,a_,b_))}' for x,y in PAIRS if x in hv and y in hv))
print('== write diagnostics per block (mean over seeds): clip coefficient / fact-part gradient norm')
for a_,b_ in B:
    o=[]
    for x in HAVE:
        v=[(np.mean([st['coef'] for st in C[(x,s)][0]['steps'][a_:b_]]),np.mean([st.get('gnorm_fact_part',np.nan) for st in C[(x,s)][0]['steps'][a_:b_]])) for s in SEEDS if C[(x,s)][0] and len(C[(x,s)][0]['steps'])>a_]
        if v:o.append(f'{x} {np.mean([q[0] for q in v]):.3f} / {np.mean([q[1] for q in v]):.3f}')
    if o:print(f'  {a_:3d}-{b_-1:3d}: '+' | '.join(o))
