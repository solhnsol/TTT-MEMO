"""Analysis of job 1392 'maskctrl' (random-mask control, E59 [S1216-MASKCTRL]; CPU; NEW file; implementation thread 12/16; descriptive, no threshold).
Main: R1 matched binding (arm - W0; gold change minus the same place's change under the other questions that list it) at exposures 8 / 16 / 32 / 64 / 96 / 128, seed-paired over 231-238: P1s - P0s (the effect to explain; P0s / P1s = the stored job 1348 runs experiments/exp07_write_ladder/kvmulti, reused after the seed-231 reproduction), RBS - P0s and RBT - P0s (the same amount of random background blocking), P1s - RBS, P1s - RBT, RBS - RBT, and the share (R - P0s) / (P1s - P0s) of the seed means. Also top-1 (16 candidates) and familiarity (exposed - never exposed). Mean [95 % t-CI] same-sign/n, exact sign-flip p over the seeds.
  python3 e59_maskctrl_analyze.py --dir experiments/exp07_write_ladder/maskctrl [--ref experiments/exp07_write_ladder/kvmulti] [--seeds 231,...]
  python3 e59_maskctrl_analyze.py --repro NEW_JSON --ref-json REF_JSON [--tol-ds 0.05] [--tol-w0 0.001]      reproduction check (exit 1 on mismatch): W0_R1, R1 dS at every shared exposure for P0s and P1s; step gnorm / CE reported"""
import sys,os,json,random,itertools
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
if '--repro' in a:
    N=json.load(open(g('--repro')));Rf=json.load(open(g('--ref-json')));tds=float(g('--tol-ds','0.05'));tw=float(g('--tol-w0','0.001'));ok=True
    w0=float(np.abs(np.asarray(N['W0_R1'])-np.asarray(Rf['W0_R1'])).max());ok&=w0<=tw;out={'W0_R1_max_abs':w0}
    for arm in ('P0s','P1s'):
        A=N['arms'][arm];B=Rf['arms'][arm];sh=sorted(set(A['reads'])&set(B['reads']),key=int)
        ds={e:float(np.abs(np.asarray(A['reads'][e]['dS1'])-np.asarray(B['reads'][e]['dS1'])).max()) for e in sh};ok&=all(v<=tds for v in ds.values()) and len(sh)>0
        st=list(zip(A['steps'],B['steps']));gr=max(abs(x['gnorm']-y['gnorm'])/max(abs(y['gnorm']),1e-12) for x,y in st);ce=max(abs(x['ce']-y['ce']) for x,y in st)
        out[arm]=dict(shared_exposures=sh,dS_max_abs=ds,steps_compared=len(st),gnorm_rel_max=gr,ce_abs_max=ce)
    print('MASKCTRL REPRO','OK' if ok else 'MISMATCH',json.dumps(out));sys.exit(0 if ok else 1)
D=g('--dir','experiments/exp07_write_ladder/maskctrl');REF=g('--ref','experiments/exp07_write_ladder/kvmulti');SEEDS=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];EX=[8,16,32,64,96,128]
def meas(dS,W0,seed):
    dS=np.asarray(dS,float);S=np.asarray(W0,float)+dS;cf=cands(seed);mb=[dS[f,0]-np.mean([dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(bind=float(np.mean(mb)),top1=float(np.mean(S.argmax(1)==0)),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))))
V={}
for s in SEEDS:
    r=json.load(open(f'{REF}/kvmulti_s{s}.json'));n=json.load(open(f'{D}/kvmulti_s{s}.json')) if os.path.exists(f'{D}/kvmulti_s{s}.json') else None
    if n is not None:assert np.allclose(n['W0_R1'],r['W0_R1'],atol=1e-3),('W0 differs between the new and the stored run',s)
    for arm,src in (('P0s',r),('P1s',r),('RBS',n),('RBT',n)):
        if src is None or arm not in src['arms']:continue
        for e in EX:V[(arm,s,e)]=meas(src['arms'][arm]['reads'][str(e)]['dS1'],src['W0_R1'],s)
def vec(arm,e,key):return np.asarray([V[(arm,s,e)][key] if (arm,s,e) in V else np.nan for s in SEEDS])
def st_(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)];n=len(x)
    if n<2:return f'{x.mean() if n else float("nan"):7.3f} (n={n})'
    m=x.mean();h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*x).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{n} p={p:.4f}'
print(f'JOB 1392 maskctrl: seeds {SEEDS}; new arms present per seed: '+' '.join(f'{s}:{sum((x,s,128) in V for x in ("RBS","RBT"))}' for s in SEEDS)+'\n')
for key,lab in (('bind','R1 matched binding (MAIN)'),('top1','top-1 (16 candidates)'),('fam','familiarity (exposed - never exposed)')):
    print(f'== {lab}: levels P0s | P1s | RBS | RBT')
    for e in EX:print(f'  e{e:<4d}'+' | '.join(f'{x} {st_(vec(x,e,key))}' for x in ('P0s','P1s','RBS','RBT')))
    print(f'  differences (seed-paired)')
    for e in EX:
        d=lambda x,y:vec(x,e,key)-vec(y,e,key)
        print(f'  e{e:<4d} P1s-P0s {st_(d("P1s","P0s"))} | RBS-P0s {st_(d("RBS","P0s"))} | RBT-P0s {st_(d("RBT","P0s"))} | P1s-RBS {st_(d("P1s","RBS"))} | P1s-RBT {st_(d("P1s","RBT"))} | RBS-RBT {st_(d("RBS","RBT"))}')
    if key=='bind':
        for e in EX:
            b=np.nanmean(vec('P1s',e,key)-vec('P0s',e,key))
            print(f'  e{e:<4d} share of the P1s - P0s effect reproduced by random blocking (ratio of seed means): RBS {np.nanmean(vec("RBS",e,key)-vec("P0s",e,key))/b:.3f} | RBT {np.nanmean(vec("RBT",e,key)-vec("P0s",e,key))/b:.3f}')
    print()
