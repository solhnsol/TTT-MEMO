"""Analysis of job 1384 'onlinenll' (Run 1, E59 [S1214-P0RUN1-OK]; CPU; NEW file; implementation thread 12/14; descriptive, no threshold). Seeds paired, mean [95% t-CI] and same-sign count over seeds.
MEMORY (R1, after the update of exposure e; e0 = W0): matched binding (gold dS minus the same place's dS under the other questions that list it), familiarity (mean dS of the 11 exposed wrong candidates minus the 4 never-exposed), top-1 over the 16 candidates and mean gold rank (1 = best) on the raw scores W0 + dS; the definitions of e59_ladder128_analyze.py. Conditions NAT / P0s / P1s / ISO1, differences ISO1-NAT, P0s-NAT, P1s-P0s.
ONLINE NLL (before the update of chunk k = after k exposures, original stream, unmasked reader): token-weighted mean per class (all / fact sentences / answer = place tokens / background; read facts separately) over chunk ranges 0 (W0 for all), 1-3, 4-7, 8-31, 32-127, 1-127; conditions minus NOTTT and minus NAT.
  python3 e59_onlinenll_analyze.py --dir experiments/exp07_write_ladder/onlinenll [--seeds 231,232,233,234]"""
import sys,json,random,os,numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;D=g('--dir','experiments/exp07_write_ladder/onlinenll');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')]
EXPO=[0,1,2,4,8,16,32,64,96,128];ARMS=('NAT','P0s','P1s','ISO1');NLLARMS=('NOTTT','NAT','P0s','P1s','ISO1')
RANGES=(('k0',0,1),('k1-3',1,4),('k4-7',4,8),('k8-31',8,32),('k32-127',32,128),('k1-127',1,128))
CLS=('all','fact','fact_read','ans','ans_read','bg')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):8.3f}'
    m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(dS,W0,seed):
    dS=np.asarray(dS,float);W0=np.asarray(W0,float);cf=cands(seed);mb=[]
    for f in range(16):
        oth=[dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]];mb.append(dS[f,0]-np.mean(oth))
    S=W0+dS;rank=(S>S[:,[0]]).sum(1)+1
    return dict(bind=float(np.mean(mb)),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))),top1=float(np.mean(S.argmax(1)==0)),rank=float(rank.mean()))
def load(arm,s):
    fn=f'{D}/cbo_s{s}.json' if arm=='ISO1' else f'{D}/kvmulti_s{s}.json';j=json.load(open(fn));return j['arms'][arm],np.asarray(j['W0_R1'])
MEM={}
for arm in ARMS:
    for s in SEEDS:
        r,W0=load(arm,s);MEM[(arm,s,0)]=meas(np.zeros_like(W0),W0,s)
        for e in EXPO[1:]:MEM[(arm,s,e)]=meas(r['reads'][str(e)]['dS1'],W0,s)
print(f'JOB 1384 onlinenll, seeds {SEEDS}: mean [95% t-CI] same-sign/n\n')
for key,name in (('bind','matched binding'),('fam','familiarity (exposed - unexposed)'),('top1','top-1 (16 candidates)'),('rank','gold rank (1 = best)')):
    print(f'== MEMORY: {name}');print('  e    '+''.join(f'{x:>32s}' for x in ARMS+('ISO1-NAT','P0s-NAT','P1s-P0s')))
    for e in EXPO:
        v={x:np.asarray([MEM[(x,s,e)][key] for s in SEEDS]) for x in ARMS};cols=[tci(v[x]) for x in ARMS]+[tci(v['ISO1']-v['NAT']),tci(v['P0s']-v['NAT']),tci(v['P1s']-v['P0s'])]
        print(f'  {e:<5d}'+''.join(f'{c:>32s}' for c in cols))
    print()
NL={}
for arm in NLLARMS:
    for s in SEEDS:
        z=np.load(f'{D}/onlinenll_{arm}_s{s}.npz');M=np.load(f'{D}/onlinenll_classes_s{s}.npz');NL[(arm,s)]=(z['nll'].astype(float),z['valid'],M)
def nll_mean(arm,s,c,k0,k1):
    nll,v,M=NL[(arm,s)];m=(M[c]&v)[k0:k1];return float(np.where(m,nll[k0:k1],0).sum()/max(m.sum(),1))
for c in CLS:
    print(f'== ONLINE NLL ({c}), token-weighted, before the update of chunk k (k exposures so far)')
    print('  range    '+''.join(f'{x:>30s}' for x in NLLARMS))
    for nm,k0,k1 in RANGES:print(f'  {nm:<9s}'+''.join(f'{tci([nll_mean(x,s,c,k0,k1) for s in SEEDS]):>30s}' for x in NLLARMS))
    print('  differences: '+', '.join(['X-NOTTT for X in NAT P0s P1s ISO1','ISO1-NAT','P0s-NAT','P1s-P0s']))
    for nm,k0,k1 in RANGES[1:]:
        f=lambda x:np.asarray([nll_mean(x,s,c,k0,k1) for s in SEEDS]);cols=[tci(f(x)-f('NOTTT')) for x in ('NAT','P0s','P1s','ISO1')]+[tci(f('ISO1')-f('NAT')),tci(f('P0s')-f('NAT')),tci(f('P1s')-f('P0s'))]
        print(f'  {nm:<9s}'+''.join(f'{x:>30s}' for x in cols))
    print()
print('== ONLINE NLL per early chunk (all tokens): k = 0..8, minus NOTTT')
for k in range(9):
    f=lambda x:np.asarray([nll_mean(x,s,'all',k,k+1) for s in SEEDS]);print(f'  k{k:<3d} NOTTT {tci(f("NOTTT"))} | '+' | '.join(f'{x}-NOTTT {tci(f(x)-f("NOTTT"))}' for x in ('NAT','P0s','P1s','ISO1')))
print('\n== ONLINE NLL per early chunk (answer tokens): k = 0..8, minus NOTTT')
for k in range(9):
    f=lambda x:np.asarray([nll_mean(x,s,'ans',k,k+1) for s in SEEDS]);print(f'  k{k:<3d} NOTTT {tci(f("NOTTT"))} | '+' | '.join(f'{x}-NOTTT {tci(f(x)-f("NOTTT"))}' for x in ('NAT','P0s','P1s','ISO1')))
