"""Training (P0s / P1s) x evaluation (own earlier mentions VISIBLE = SAMEVIS keep / HIDDEN = C0 keep) 2 x 2 of the answer (place) token NLL with the weights right BEFORE a write, from STORED results only (coordinator 12/22 KST, Hans: read / CPU only, no GPU; NEW file; implementation thread 12/22; descriptive, no threshold).
Sources: (A) job 1348 kvmulti diag (e59_kvmulti.py ws: every 8th chunk k = 7, 15, ..., 127, weights before the write of chunk k, the arm's own carried suffix state, natural window K,V; the SAME chunk forward under the own keep and the other keep: P0s own = SAMEVIS, P1s own = C0; NLL of the 2 place tokens of each of the 16 read facts), seeds 231-238.
(B) job 1358b xstep place_nll_Wt (weights W_t after t chunks of the C0 (= P1s) / SAMEVIS (= P0s) stream, t = 32 / 64 / 96, chunks t..t+7; W0 at t = 0, chunks 0..7; NLL of the place tokens of the 16 read facts under the C0 keep and the SAMEVIS keep), seeds 231-238.
Per seed: mean over chunks x facts x place tokens; then over seeds mean [95 % t-CI] same-direction count, median.
  python3 e59_visnll_2x2.py [--out FILE]"""
import sys,json,itertools,numpy as np
from scipy import stats
D='experiments/exp07_write_ladder';SL=list(range(231,239));OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'mean {m:8.4f} [{m-h:8.4f},{m+h:8.4f}] same-sign {int(max((v>0).sum(),(v<0).sum()))}/{n} median {np.median(v):8.4f}'
def table(cells,title):
    pr(f'\n== {title}');[pr(f'  {k:28s} {st(v)}') for k,v in cells.items()]
    c=cells;d={'P0s: hidden - visible':c['P0s / hidden']-c['P0s / visible'],'P1s: hidden - visible':c['P1s / hidden']-c['P1s / visible'],'visible: P0s - P1s':c['P0s / visible']-c['P1s / visible'],'hidden: P0s - P1s':c['P0s / hidden']-c['P1s / hidden'],
       'interaction (P0s gap - P1s gap)':(c['P0s / hidden']-c['P0s / visible'])-(c['P1s / hidden']-c['P1s / visible'])}
    pr('  -- differences (seed-paired; gap = hidden - visible = what seeing the own earlier mentions lowers the NLL)');[pr(f'  {k:34s} {st(v)}') for k,v in d.items()]
# (A) 1348 diag
A={};AL={}
for s in SL:
    r=json.load(open(f'{D}/kvmulti/kvmulti_s{s}.json'))['arms']
    for arm,vis_key,hid_key in (('P0s','nll_own','nll_other'),('P1s','nll_other','nll_own')):
        dg=r[arm]['diag'];assert dg['8']['cond_own']==('SAMEVIS' if arm=='P0s' else 'C0')
        for sub,ks in (('all',sorted(dg,key=int)),('k>=32',[k for k in dg if int(k)>=32])):
            A.setdefault((sub,arm,'visible'),[]).append(np.mean([np.mean(dg[k][vis_key]) for k in ks]));A.setdefault((sub,arm,'hidden'),[]).append(np.mean([np.mean(dg[k][hid_key]) for k in ks]))
pr('Answer (place) token NLL, weights right before the write, own earlier mentions visible (SAMEVIS keep) vs hidden (C0 keep); same stream, same chunk, same weights, same carried state per training arm; only the keep differs.')
pr('(A) job 1348 kvmulti diag, every 8th chunk (k+1 = 8..128, 16 points), 16 read facts x 2 place tokens, seeds 231-238 (experiments/exp07_write_ladder/kvmulti/kvmulti_s*.json)')
for sub in ('all','k>=32'):table({f'{a} / {v}':np.asarray(A[(sub,a,v)]) for a in ('P0s','P1s') for v in ('visible','hidden')},f'(A) 1348 diag, chunks {sub}')
# (B) 1358b place_nll_Wt
B={}
for s in SL:
    S=json.load(open(f'{D}/xstep/xstep_s{s}.json'))['states']
    for st_,arm in (('SAMEVIS','P0s'),('C0','P1s'),('W0','W0')):
        for t,rec in S[st_].items():
            for e in rec['chunks']:
                for keep,v in (('SAMEVIS','visible'),('C0','hidden')):
                    B.setdefault((s,arm,v,int(t)),[]).append(np.mean([np.mean(x) for x in e['place_nll_Wt'][keep].values()]))
cells={f'{a} / {v}':np.asarray([np.mean([np.mean(B[(s,a,v,t)]) for t in (32,64,96)]) for s in SL]) for a in ('P0s','P1s') for v in ('visible','hidden')}
pr('\n(B) job 1358b xstep place_nll_Wt: weights W_t (t chunks of the P0s = SAMEVIS / P1s = C0 stream), chunks t..t+7, mean over t = 32 / 64 / 96 (24 chunks), 16 read facts; seeds 231-238 (experiments/exp07_write_ladder/xstep/xstep_s*.json)')
table(cells,'(B) 1358b W_t, mean over t = 32 / 64 / 96')
for t in (32,64,96):table({f'{a} / {v}':np.asarray([np.mean(B[(s,a,v,t)]) for s in SL]) for a in ('P0s','P1s') for v in ('visible','hidden')},f'(B) 1358b t = {t}')
w0={v:np.asarray([np.mean(B[(s,'W0',v,0)]) for s in SL]) for v in ('visible','hidden')}
pr('\n== W0 (1358b t = 0: chunks 0..7, the window holds only 0-7 earlier chunks, NOT comparable in exposure to t = 32..96)');[pr(f'  W0 / {v:7s}             {st(w0[v])}') for v in w0];pr(f'  W0: hidden - visible             {st(w0["hidden"]-w0["visible"])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
