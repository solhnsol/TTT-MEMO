"""Analysis of job 1373 'grid' (E59 [S0212-GRID] + R1..R3; CPU; new file; implementation thread 12/02; descriptive, no threshold). Cells V<level><loss> of e59_grid.py (grid_s<seed>.json), V0F = NAT of job 1371 (kvmulti_s<seed>.json, arm NAT). Measures per read point, same definitions as e59_ladder128_analyze.py: R1 (neutral 8192-token tail) matched binding, top-1 accuracy over the 16 candidates, mean rank of the gold candidate (1 = best), familiarity (exposed wrong - never exposed).
MAIN (fixed before the results): R1 matched binding at 128 exposures, seed-paired: the four neighbour differences of column F (V1F-V0F, V2F-V1F, V3F-V2F, V4F-V3F) and F - S at V0, V2, V4. Reported with the mean, a 95% t interval and the number of seeds with the majority sign. Reference points outside the grid: L2c, ISO1 (1366).
Also: the same at the other read points, the 8-chunk window reads (R8 / R8m / R8a) and the generation eval (hint 0 / 1) when their files are given, per-chunk write diagnostics (clip coefficient, gradient-norm parts).
  python e59_grid_analyze.py --dir GRID_DIR --nat NAT_DIR [--win GRID_WIN8 --nat-win NAT_WIN8] [--gen GRID_GENEVAL --nat-gen NAT_GENEVAL] [--ref LADDER128_DIR --iso REDO1_ISO1] [--seeds 231,232,233,234]"""
import sys,json,os,random
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');ND=g('--nat');WD=g('--win');NWD=g('--nat-win');GD_=g('--gen');NGD=g('--nat-gen');RF=g('--ref');IS=g('--iso')
SEEDS=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')]
LEV=('V0','V1','V2','V3','V4');CELLS=[v+l for l in 'FS' for v in LEV];REF=('L2c','ISO1')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def _cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(dS,W0,seed):
    dS=np.asarray(dS,float);W0=np.asarray(W0,float);cf=_cands(seed);mb=[]
    for f in range(16):
        oth=[dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]];mb.append(dS[f,0]-np.mean(oth))
    S=W0+dS;return dict(bind=float(np.mean(mb)),acc=float(np.mean(S.argmax(1)==0)),rank=float(np.mean(1+(S[:,1:]>S[:,:1]).sum(1))),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))))
def load(p):return json.load(open(p)) if p and os.path.exists(p) else None
def src(cell,s):
    if cell=='V0F':
        r=load(f'{D}/grid_s{s}.json')
        if r and 'V0F' in r['arms'] and not ND:return r['arms']['V0F'],r['W0_R1']
        r=load(f'{ND}/kvmulti_s{s}.json') if ND else None;return (r['arms'].get('NAT'),r['W0_R1']) if r else (None,None)
    if cell=='L2c':r=load(f'{RF}/kvmulti_s{s}.json') if RF else None;return (r['arms'].get('L2c'),r['W0_R1']) if r else (None,None)
    if cell=='ISO1':
        r=(load(f'{IS}/cbo_s{s}.json') if IS else None) or (load(f'{RF}/iso1/cbo_s{s}.json') if RF else None);return (r['arms'].get('ISO1'),r['W0_R1']) if r else (None,None)
    r=load(f'{D}/grid_s{s}.json');return (r['arms'].get(cell),r['W0_R1']) if r else (None,None)
C={(c,s):src(c,s) for c in CELLS+list(REF) for s in SEEDS}
HAVE=[c for c in CELLS+list(REF) if any(C[(c,s)][0] is not None for s in SEEDS)]
def col(cell,e,key):
    out=[]
    for s in SEEDS:
        r,W0=C[(cell,s)];d=(r or {}).get('reads',{}).get(str(e));out.append(meas(d['dS1'],W0,s)[key] if d else np.nan)
    return np.array(out)
ES=sorted({int(e) for (c,s),(r,_) in C.items() if r for e in r.get('reads',{})})
NB=[('V1F','V0F'),('V2F','V1F'),('V3F','V2F'),('V4F','V3F')];FS=[(v+'F',v+'S') for v in LEV];SN=[('V1S','V0S'),('V2S','V1S'),('V3S','V2S'),('V4S','V3S'),('V2S','V0S'),('V4S','V2S')]
pairs=lambda P:[(x,y) for x,y in P if x in HAVE and y in HAVE]
print(f'1373 grid: seeds {SEEDS}; cells present per seed: '+' '.join(f'{c}:{sum(C[(c,s)][0] is not None for s in SEEDS)}' for c in HAVE))
print('  V0F = NAT (1371)'+('' if ND else ' [taken from the grid file]')+'; diverged flags: '+(' '.join(f'{c}/{s}' for c in HAVE for s in SEEDS if (C[(c,s)][0] or {}).get('diverged')) or 'none'))
for key,nm in (('bind','R1 matched binding'),('acc','R1 top-1 accuracy'),('rank','R1 mean rank of the gold candidate (of 16)'),('fam','familiarity')):
    print(f'== {nm}: levels')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{c} {tci(col(c,e,key))}' for c in HAVE))
    main=' [MAIN at e128]' if key=='bind' else ''
    print(f'== {nm}: column F neighbour differences (seed-paired){main}')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{x}-{y} {tci(col(x,e,key)-col(y,e,key))}' for x,y in pairs(NB)))
    print(f'== {nm}: F - S at the same visibility level (seed-paired){main}')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{x}-{y} {tci(col(x,e,key)-col(y,e,key))}' for x,y in pairs(FS)))
    print(f'== {nm}: column S differences (seed-paired)')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{x}-{y} {tci(col(x,e,key)-col(y,e,key))}' for x,y in pairs(SN)))
print('== write diagnostics (mean over chunks, then over seeds): clip coefficient | pre-clip gradient norm | fact-row part | natural-loss part | update norm | fact-row CE in the write stream, last 8 chunks')
for c in HAVE:
    if c in REF:continue
    def stat(fn):
        v=[]
        for s in SEEDS:
            r=C[(c,s)][0]
            if r:
                x=fn(r['steps']);v.append(np.nan if x is None else x)
        return tci(v) if v else 'n/a'
    mean=lambda k:(lambda st:(np.mean([x[k] for x in st]) if all(x.get(k) is not None for x in st) else None))
    print(f'  {c}: '+' | '.join([stat(mean('coef')),stat(mean('gnorm')),stat(mean('gnorm_fact_part')),stat(mean('gnorm_nat_part')),stat(mean('update_norm')),stat(lambda st:(np.mean([x['ce_fact'] for x in st[-8:]]) if 'ce_fact' in st[-1] else None))]))
if WD:
    print('== in-window reads (8-chunk context 120..127), matched binding of (arm - W0) scores: R8 | R8m | R8a')
    W={s:load(f'{WD}/win8_s{s}.json') for s in SEEDS};W={s:v for s,v in W.items() if v}
    for s in list(W):
        n=load(f'{NWD}/win8_s{s}.json') if NWD else None
        if n and 'NAT' in n['arms']:W[s]['arms']['V0F']=n['arms']['NAT']
    for c in CELLS:
        if not any(c in W[s]['arms'] for s in W):continue
        print(f'  {c}: '+' | '.join(tci([meas(np.asarray(W[s]['arms'][c][v])-np.asarray(W[s]['W0'][v]),W[s]['W0'][v],s)['bind'] if c in W[s]['arms'] else np.nan for s in W]) for v in ('R8','R8m','R8a')))
if GD_:
    R={s:load(f'{GD_}/geneval_s{s}.json') for s in SEEDS};R={s:v for s,v in R.items() if v}
    for s in list(R):
        n=load(f'{NGD}/geneval_s{s}.json') if NGD else None
        if n and 'NAT' in n['arms']:R[s]['arms']['V0F']=n['arms']['NAT']
    if R:
        arms=['W0']+[c for c in CELLS if any(c in R[s]['arms'] for s in R)]
        def val(arm,s,h,k):
            r=R[s]['W0'] if arm=='W0' else R[s]['arms'].get(arm);d=(r or {}).get(str(h));return d['rates'][k] if d and d['rates'] else np.nan
        for h in (0,1):
            print(f'== generation eval, hint {h} (greedy, exact match of the gold place): correct | other read fact | binding = correct - other')
            for arm in arms:print(f'  {arm}: '+' | '.join(tci([val(arm,s,h,k) for s in R]) for k in ('correct','other_read','binding')))
            print('  correct, column F neighbour differences: '+' | '.join(f'{x}-{y} {tci([val(x,s,h,"correct")-val(y,s,h,"correct") for s in R])}' for x,y in NB if x in arms and y in arms))
            print('  correct, F - S: '+' | '.join(f'{x}-{y} {tci([val(x,s,h,"correct")-val(y,s,h,"correct") for s in R])}' for x,y in FS if x in arms and y in arms))
