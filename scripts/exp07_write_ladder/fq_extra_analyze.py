"""FQA (jobs 1380 E2E / 1381 Qwen) analysis pieces that the U12 analyzers cannot do on the FQA files (CPU; NEW file; queue thread 12/07; descriptive, no threshold).
Why: the FQA runs did not read W0 for the clean reread, the pair read, the intro background-TTT read (time cut 12/06), so the (arm - W0) analyzers of jobs 1375 / 1376 / 1378 stop with a missing baseline. This file computes what does not need that W0: arm-only quantities (top-1, pair difference D, share D>0), the intro reads against the plain W0 ctx / ctxS (the bracket of e59_intro_analyze), R1 seed-paired differences, the collision read against its stored W0, and the original-paper 4-way MCQ summary.
  python fq_extra_analyze.py --e2e DIR_of_fq_e2e [--seeds 211,...,218] > out.txt"""
import sys,json,os,random
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--e2e');SEEDS=[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')]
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
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cf=cands(seed);ctl=[np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(bind=d[:,0].mean()-np.mean(ctl),acc=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),fam=(d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean())
L=lambda p:json.load(open(p)) if os.path.exists(p) else None
print(f'FQA extra analysis: seeds {SEEDS}')
# ---- A. R1 seed-paired differences (grid cells + ISO1)
G={s:L(f'{D}/grid_s{s}.json') for s in SEEDS};C={s:L(f'{D}/cbo_s{s}.json') for s in SEEDS}
def r1(cell,e,key):
    out=[]
    for s in SEEDS:
        src=G[s] if cell!='ISO1' else C[s]
        r=(src or {}).get('arms',{}).get(cell,{}).get('reads',{}).get(str(e))
        out.append(meas(np.asarray(src['W0_R1'])+np.asarray(r['dS1']),src['W0_R1'],s)[key] if r else np.nan)
    return np.array(out)
ES=sorted({int(e) for s in SEEDS for e in (G[s] or {}).get('arms',{}).get('V0F',{}).get('reads',{})})
PAIRS=[('ISO1','V0F'),('V2F','V0F'),('V3F','V0F'),('V3F','V2F'),('ISO1','V2F'),('ISO1','V3F')]
for key,nm in (('bind','R1 matched binding'),('acc','R1 top-1 accuracy')):
    print(f'== {nm}: seed-paired differences')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{x}-{y} {tci(r1(x,e,key)-r1(y,e,key))}' for x,y in PAIRS))
# ---- B. intro reads
print('== intro reads (arm vs the PLAIN W0 ctx / ctxS baseline; W0 after background TTT was not read in FQA): matched binding | top-1')
I={(arm,s):L(f'{D}/intro/intro_{arm}_s{s}.json') for arm in ('NAT','ISO1') for s in SEEDS}
BASE={'ctx':'ctx','bg':'ctx','bg0':'ctx','ctxS':'ctxS'}
def iv(arm,e,rd,key):
    out=[]
    for s in SEEDS:
        r=I[(arm,s)];x=(r or {}).get('reads',{}).get(str(e),{}).get(rd);out.append(meas(x,r['W0'][BASE[rd]],s)[key] if x is not None else np.nan)
    return np.array(out)
PT=sorted({int(e) for v in I.values() if v for e in v['reads']})
for key in ('bind','acc','gold','wrong'):
    print(f'  -- {key}')
    for e in PT:print(f'  e{e:3d}: '+' | '.join(f'{arm} {rd} {tci(iv(arm,e,rd,key))}' for arm in ('NAT','ISO1') for rd in ('ctx','bg','ctxS') )+(f' | NAT bg0 {tci(iv("NAT",e,"bg0",key))}' if e==max(PT) else ''))
    print('  ISO1 - NAT: '+' | '.join(f'e{e} {rd} {tci(iv("ISO1",e,rd,key)-iv("NAT",e,rd,key))}' for e in (PT[0],PT[len(PT)//2],max(PT)) for rd in ('ctx','bg')))
# ---- C. clean reread (no W0): top-1 and R8c-R8b
Cl={s:L(f'{D}/clean/cleanread_s{s}.json') for s in SEEDS}
def acc(S):return float(np.mean(np.asarray(S,float).argmax(1)==0))
print('== clean reread (W0 not read in FQA): top-1 accuracy of the arm scores, 16 candidates (12 exposed + 4 never exposed)')
for arm in ('V2F','V3F'):
    for v in ('R8c','R8b'):print(f'  {arm} {v}: {tci([acc(Cl[s]["arms"][arm][v]) for s in SEEDS if Cl[s]])}')
    print(f'  {arm} R8c - R8b: {tci([acc(Cl[s]["arms"][arm]["R8c"])-acc(Cl[s]["arms"][arm]["R8b"]) for s in SEEDS if Cl[s]])}')
for v in ('R8c','R8b'):print(f'  V2F - V3F {v}: {tci([acc(Cl[s]["arms"]["V2F"][v])-acc(Cl[s]["arms"]["V3F"][v]) for s in SEEDS if Cl[s]])}')
# ---- D. name pair read: D = score(asked place) - score(partner), mean over pairs; share D>0; no W0
N={s:L(f'{D}/name/nametest_s{s}.json') for s in SEEDS}
print('== pair read (no W0): D = score(correct place) - score(partner place), mean over the 176 pairs; chance 0 / share 0.5')
for arm in ('V0F','V2F','V3F'):
    for v in ('P2','P2b'):
        d=[np.mean((np.asarray(N[s]['pair']['arms'][arm][v],float)[:,0]-np.asarray(N[s]['pair']['arms'][arm][v],float)[:,1])) for s in SEEDS if N[s]]
        sh=[np.mean((np.asarray(N[s]['pair']['arms'][arm][v],float)[:,0]-np.asarray(N[s]['pair']['arms'][arm][v],float)[:,1])>0) for s in SEEDS if N[s]]
        print(f'  {arm} {v}: D {tci(d)} | share D>0 {tci(np.asarray(sh)-0.5)} (shown minus 0.5; mean share {np.mean(sh):.3f})')
for v in ('P2','P2b'):
    f=lambda arm:[np.mean((np.asarray(N[s]['pair']['arms'][arm][v],float)[:,0]-np.asarray(N[s]['pair']['arms'][arm][v],float)[:,1])) for s in SEEDS if N[s]]
    print(f'  V3F - V2F {v}: {tci(np.asarray(f("V3F"))-np.asarray(f("V2F")))} | V2F - V0F {tci(np.asarray(f("V2F"))-np.asarray(f("V0F")))} | V3F - V0F {tci(np.asarray(f("V3F"))-np.asarray(f("V0F")))}')
# ---- E. collision read of V0F (NAT) against stored W0
print('== collision read of V0F (natural context, own mentions carry another place); change vs W0')
for cv in ('C0','CU','CE'):
    gold=[];gap=[];top=[]
    for s in SEEDS:
        c=N[s]['col'] if N[s] else None
        if not c:continue
        A=np.asarray(c['arms']['V0F'][cv],float);W=np.asarray(c['W0'][cv],float);d=A-W
        gold.append(d[:,0].mean());gap.append((d[:,0]-d[:,1:12].mean(1)).mean());top.append(float(np.mean(A.argmax(1)==0)))
    print(f'  {cv}: original place change {tci(gold)} | original - other exposed wrong change {tci(gap)} | top-1 = original place {np.mean(top):.3f}')
# ---- F. original-paper MCQ (4-way)
M={s:L(f'{D}/mcq/fq_mcq_s{s}.json') for s in SEEDS}
print('== original-paper 4-way MCQ (accuracy of the 16 read facts: acc / acc_norm; plain framing and SQ8 framing)')
arms=['W0','V0F','V2F','V3F','ISO1']
for fr in ('plain','sq8'):
    print(f'  -- {fr}')
    for arm in arms:
        print(f'  {arm}: acc {tci([M[s]["summary"][arm][fr]["acc"] for s in SEEDS if M[s]])} | acc_norm {tci([M[s]["summary"][arm][fr]["acc_norm"] for s in SEEDS if M[s]])} | acc_all {tci([M[s]["summary"][arm][fr]["acc_all"] for s in SEEDS if M[s]])}')
    for x,y in (('ISO1','V0F'),('V2F','V0F'),('V3F','V0F'),('V3F','V2F'),('ISO1','W0'),('V0F','W0')):
        print(f'  {x}-{y}: acc {tci([M[s]["summary"][x][fr]["acc"]-M[s]["summary"][y][fr]["acc"] for s in SEEDS if M[s]])}')
# ---- G. generation eval (cls per read item: correct / other_read / unexposed / extra / other), arms incl. NATbg / NATbg0 / ISO1bg
Gv={s:L(f'{D}/gen/geneval_s{s}.json') for s in SEEDS}
print('== generation eval (greedy exact match of the gold place), rates over the 16 read items; mean over seeds [95% CI] same-sign; hint = gold tokens given')
GA=[x for x in ('V0F','V2F','V3F','ISO1','NATbg','NATbg0','ISO1bg') if any(Gv[s] and x in Gv[s]['arms'] for s in SEEDS)]
def rate(arm,h,c):
    out=[]
    for s in SEEDS:
        r=(Gv[s] or {}).get('arms',{}).get(arm,{}).get(str(h))
        out.append(float(np.mean([v==c for v in r['cls'].values()])) if r else np.nan)
    return np.array(out)
for h in (0,1,2):
    print(f'  -- hint {h}')
    for arm in GA:
        c=rate(arm,h,'correct');o=rate(arm,h,'other_read')
        print(f'  {arm}: correct {tci(c)} | other_read {tci(o)} | binding(correct-other_read) {tci(c-o)}')
    for x,y in (('ISO1','V0F'),('V2F','V0F'),('V3F','V0F'),('V3F','V2F'),('ISO1bg','NATbg')):
        if x in GA and y in GA:print(f'  {x}-{y} correct: {tci(rate(x,h,"correct")-rate(y,h,"correct"))}')
