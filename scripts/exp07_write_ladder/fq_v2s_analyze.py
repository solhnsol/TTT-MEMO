"""FQA V2S (job 1382, E2E) next to the 1380 cells (CPU only; NEW file; queue thread 12/07; descriptive, no threshold; main metric unchanged = R1 matched binding).
V2S = U12 1373 definition (level V2, loss S = fact-sentence rows only). Seeds 211..218 (same worlds as 1380); every difference is seed-paired: mean [95% t CI] same-sign count.
  python fq_v2s_analyze.py --v2s DIR_fq_e2e_v2s --e2e DIR_fq_e2e [--seeds 211,...]"""
import sys,json,os,random
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
V=g('--v2s');E=g('--e2e');SEEDS=[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')]
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
L=lambda p:json.load(open(p)) if os.path.exists(p) else None
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(S,W0,seed):
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cf=cands(seed);ctl=[np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(bind=d[:,0].mean()-np.mean(ctl),acc=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean())
G={s:L(f'{E}/grid_s{s}.json') for s in SEEDS};C={s:L(f'{E}/cbo_s{s}.json') for s in SEEDS};GV={s:L(f'{V}/grid_s{s}.json') for s in SEEDS}
def r1(arm,e,key):
    out=[]
    for s in SEEDS:
        src,cell={'NAT':(G[s],'V0F'),'V2F':(G[s],'V2F'),'V3F':(G[s],'V3F'),'ISO1':(C[s],'ISO1'),'V2S':(GV[s],'V2S')}[arm]
        r=(src or {}).get('arms',{}).get(cell,{}).get('reads',{}).get(str(e))
        out.append(meas(np.asarray(src['W0_R1'])+np.asarray(r['dS1']),src['W0_R1'],s)[key] if r else np.nan)
    return np.array(out)
ES=sorted({int(e) for s in SEEDS for e in (GV[s] or {}).get('arms',{}).get('V2S',{}).get('reads',{})})
print(f'FQA V2S (job 1382) vs 1380 cells, seeds {SEEDS}; diverged V2S: '+(' '.join(str(s) for s in SEEDS if GV[s] and GV[s]['arms']['V2S']['diverged']) or 'none'))
# W0_R1 of the V2S run equals the 1380 W0_R1?
print('W0_R1 identical between 1382 and 1380 grid files:',all(np.allclose(GV[s]['W0_R1'],G[s]['W0_R1'],atol=1e-3) for s in SEEDS if GV[s] and G[s]),'(max abs diff %.2e)'%max(np.abs(np.asarray(GV[s]['W0_R1'])-np.asarray(G[s]['W0_R1'])).max() for s in SEEDS if GV[s] and G[s]))
PAIRS=[('V2S','NAT'),('V2S','V2F'),('V2S','V3F'),('ISO1','V2S'),('ISO1','V2F'),('ISO1','V3F'),('V3F','V2F')]
for key,nm in (('bind','R1 matched binding'),('acc','R1 top-1 accuracy'),('gold','R1 gold change'),('wrong','R1 exposed wrong change')):
    print(f'== {nm}: levels (mean over seeds [CI]) and seed-paired differences')
    for e in ES:
        print(f'  e{e:3d} levels: '+' | '.join(f'{x} {tci(r1(x,e,key))}' for x in ('NAT','V2F','V3F','V2S','ISO1')))
        print(f'       diffs : '+' | '.join(f'{x}-{y} {tci(r1(x,e,key)-r1(y,e,key))}' for x,y in PAIRS))
b=r1('V2S',max(ES),'bind');i=r1('ISO1',max(ES),'bind');n=r1('NAT',max(ES),'bind');f2=r1('V2F',max(ES),'bind');f3=r1('V3F',max(ES),'bind')
print(f'== closure of the ISO1-NAT gap at e{max(ES)} (ratio of the means): V2F {np.mean(f2-n)/np.mean(i-n):.3f} | V3F {np.mean(f3-n)/np.mean(i-n):.3f} | V2S {np.mean(b-n)/np.mean(i-n):.3f}')
# MCQ
M={s:L(f'{E}/mcq/fq_mcq_s{s}.json') for s in SEEDS};MV={s:L(f'{V}/mcq/fq_mcq_s{s}.json') for s in SEEDS}
print('== original-paper 4-way MCQ acc (16 read facts); V2S from 1382, others from 1380')
for fr in ('plain','sq8'):
    print(f'  -- {fr}')
    lv={'W0':lambda s:M[s]['summary']['W0'][fr]['acc']}
    for arm in ('V0F','V2F','V3F','ISO1'):lv[arm]=(lambda arm:lambda s:M[s]['summary'][arm][fr]['acc'])(arm)
    lv['V2S']=lambda s:MV[s]['summary']['V2S'][fr]['acc']
    for arm,fn in lv.items():print(f'  {arm}: acc {tci([fn(s) for s in SEEDS if M[s] and MV[s]])}')
    for x,y in (('V2S','V0F'),('V2S','V2F'),('V2S','V3F'),('ISO1','V2S')):print(f'  {x}-{y}: acc {tci([lv[x](s)-lv[y](s) for s in SEEDS if M[s] and MV[s]])}')
    wv=[MV[s]['summary']['W0'][fr]['acc'] for s in SEEDS if MV[s]];ww=[M[s]['summary']['W0'][fr]['acc'] for s in SEEDS if M[s]]
    print(f'  W0 acc in 1382 vs 1380 (same weights): max abs diff {np.max(np.abs(np.array(wv)-np.array(ww))):.4f}')
# clean reread
Cl={s:L(f'{E}/clean/cleanread_s{s}.json') for s in SEEDS};CV={s:L(f'{V}/clean/cleanread_s{s}.json') for s in SEEDS}
acc=lambda S:float(np.mean(np.asarray(S,float).argmax(1)==0))
print('== clean reread top-1 (16 candidates), no W0 baseline')
for v in ('R8c','R8b'):
    f=lambda arm,s:acc((CV[s] if arm=='V2S' else Cl[s])['arms'][arm][v])
    print(f'  {v}: '+' | '.join(f'{x} {tci([f(x,s) for s in SEEDS])}' for x in ('V2F','V3F','V2S'))+' | V2S-V2F '+tci([f('V2S',s)-f('V2F',s) for s in SEEDS])+' | V2S-V3F '+tci([f('V2S',s)-f('V3F',s) for s in SEEDS]))
print('  R8c - R8b: '+' | '.join(f'{x} {tci([acc((CV[s] if x=="V2S" else Cl[s])["arms"][x]["R8c"])-acc((CV[s] if x=="V2S" else Cl[s])["arms"][x]["R8b"]) for s in SEEDS])}' for x in ('V2F','V3F','V2S')))
# pair
N={s:L(f'{E}/name/nametest_s{s}.json') for s in SEEDS};NV={s:L(f'{V}/name/nametest_s{s}.json') for s in SEEDS}
def Dp(arm,v):
    out=[]
    for s in SEEDS:
        A=np.asarray((NV[s] if arm=='V2S' else N[s])['pair']['arms'][arm][v],float);out.append((A[:,0]-A[:,1]).mean())
    return np.array(out)
print('== pair read D = score(correct place) - score(partner place), mean over 176 pairs (no W0)')
for v in ('P2','P2b'):
    print(f'  {v}: '+' | '.join(f'{x} {tci(Dp(x,v))}' for x in ('V0F','V2F','V3F','V2S'))+' | V2S-V2F '+tci(Dp('V2S',v)-Dp('V2F',v))+' | V2S-V3F '+tci(Dp('V2S',v)-Dp('V3F',v)))
# gen eval
Gg={s:L(f'{E}/gen/geneval_s{s}.json') for s in SEEDS};GgV={s:L(f'{V}/gen/geneval_s{s}.json') for s in SEEDS}
def rate(arm,h,c):
    out=[]
    for s in SEEDS:
        r=((GgV[s] if arm=='V2S' else Gg[s]) or {}).get('arms',{}).get(arm,{}).get(str(h))
        out.append(float(np.mean([v==c for v in r['cls'].values()])) if r else np.nan)
    return np.array(out)
print('== generation eval: greedy exact match rates over 16 read items (hint = gold tokens given)')
for h in (0,1,2):
    print(f'  -- hint {h}')
    for arm in ('V0F','V2F','V3F','ISO1','V2S'):
        c=rate(arm,h,'correct');o=rate(arm,h,'other_read');print(f'  {arm}: correct {tci(c)} | other_read {tci(o)} | correct-other_read {tci(c-o)}')
    for x,y in (('V2S','V2F'),('V2S','V3F'),('ISO1','V2S')):print(f'  {x}-{y} correct: {tci(rate(x,h,"correct")-rate(y,h,"correct"))}')
