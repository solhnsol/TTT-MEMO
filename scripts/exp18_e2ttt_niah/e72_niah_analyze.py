"""E2-TTT NIAH-environment check, analysis (CPU; NEW file; implementation thread 01/02; descriptive).
A: official RULER S-NIAH-1 / -2 accuracy per length (string_match_all; mean [95 % Wilson interval], n samples).
B: relation needles; per length (needle inside the last 512 tokens only at 512), format (EX = the needle sentence prefix, PN, R1) and read (KVON, KVOFF, W0 = checkpoint fast weights, KV OFF):
   top-1 between the 2 exposed places (chance 0.5), rank of the gold among 16 (chance 8.5), matched binding (absolute; for person X with gold g: S[q_X, g] - S[q_other, g]), place-swap effect (orig minus swap preference), paired KVON - KVOFF and KVOFF - W0; unit = pair (n 16), seeds n 4.
  python3 e72_niah_analyze.py --res DIR --data DIR [--out FILE]"""
import sys,json,collections,math
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
RES=g('--res');DATA=g('--data');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def wilson(k,n):
    if n==0:return '-'
    p=k/n;z=1.96;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return f'{p:.3f} [{c-h:.3f},{c+h:.3f}] n {n}'
try:
    A=json.load(open(f'{RES}/niah_a_results.json'))
    pr('== A: official RULER S-NIAH (E2-TTT MLP 1.3B, greedy, string_match_all; 100 samples per length, the first 100 of the official generator)')
    for k in sorted(A,key=lambda x:(x.rsplit('_',1)[0],int(x.rsplit('_',1)[1]))):
        s=[x['score'] for x in A[k]['samples']];pr(f'  {k}: accuracy {wilson(sum(s),len(s))} | prompt tokens mean {np.mean([x["n_tokens"] for x in A[k]["samples"]]):.0f}')
except FileNotFoundError:pr('== A: no results')
try:R=json.load(open(f'{RES}/niah_b_results.json'))
except FileNotFoundError:pr('== B: no results');R=None
if R:
    pr('\n== B: relation needles in the S-NIAH-1 environment (2 same-occupation person-place sentences at depth 50 %, orig + place swap); unit = pair (n 16)')
    Q={};P=collections.defaultdict(dict)
    for k,v in R['prompts'].items():P[(v['seed'],v['pair'],v['length'])][v['variant']]=v
    for (s,p,Ln),vv in P.items():Q[(s,p)]=json.load(open(f'{DATA}/niah_b_q_s{s}_p{p}.json'))
    lengths=sorted({k[2] for k in P})
    for Ln in lengths:
        ex=[v for (s,p,l),vv in P.items() if l==Ln for v in vv.values()]
        pr(f'\n-- length {Ln}: prompts {len(ex)}, tokens mean {np.mean([v["n_tokens"] for v in ex]):.0f}, needle inside the last 512 tokens {sum(v["needle_in_last_512"] for v in ex)}/{len(ex)}, tokens after the needle mean {np.mean([v["tokens_after_needle"] for v in ex]):.0f}, TTT updates mean {np.mean([v["ttt_updates"] for v in ex]):.1f}, pending mean {np.mean([v["pending"] for v in ex]):.0f}')
        for fm in ('EX','PN','R1'):
            V=collections.defaultdict(list)
            for (s,p,l),vv in P.items():
                if l!=Ln or 'orig' not in vv or 'swap' not in vv:continue
                q=Q[(s,p)];qs=q['queries'];A_=q['A'];idx=[i for i,x in enumerate(qs) if x['fmt']==fm]
                per=[qs[i]['person'] for i in idx]
                def meas(S,v):
                    S=np.asarray(S)[idx];G=[(0 if x==A_ else 1) if v=='orig' else (1 if x==A_ else 0) for x in per]
                    ia=[k for k,x in enumerate(per) if x==A_];ib=[k for k,x in enumerate(per) if x!=A_];b=[]
                    for x_,y_ in [(x_,y_) for x_ in ia for y_ in ib]:
                        for u,w in ((x_,y_),(y_,x_)):b.append(S[u,G[u]]-S[w,G[u]])
                    return dict(top1=float(np.mean([S[k,G[k]]>S[k,1-G[k]] for k in range(len(G))])),rank=float(np.mean([1+(S[k]>S[k,G[k]]).sum() for k in range(len(G))])),bind=float(np.mean(b))),S
                res={}
                for rd in ('KVON','KVOFF'):
                    mo,So=meas(vv['orig'][rd],'orig');_,Ss=meas(vv['swap'][rd],'swap')
                    sw=[]
                    for k,x in enumerate(per):own=0 if x==A_ else 1;sw.append((So[k,own]-So[k,1-own])-(Ss[k,own]-Ss[k,1-own]))
                    mo['swap']=float(np.mean(sw));res[rd]=mo
                mw,_=meas(R['w0'][f'{s}_{p}'],'orig');res['W0']=mw
                for rd in res:
                    for kk,vl in res[rd].items():V[f'{rd}_{kk}'].append(vl)
                V['d_top1'].append(res['KVON']['top1']-res['KVOFF']['top1']);V['d_bind'].append(res['KVON']['bind']-res['KVOFF']['bind']);V['off_w0_bind'].append(res['KVOFF']['bind']-res['W0']['bind'])
            if not V:continue
            pr(f'   {fm}: KVON top-1 {ci(V["KVON_top1"])} rank {np.mean(V["KVON_rank"]):.2f} bind {ci(V["KVON_bind"])} swap {ci(V["KVON_swap"])}')
            pr(f'       KVOFF top-1 {ci(V["KVOFF_top1"])} rank {np.mean(V["KVOFF_rank"]):.2f} bind {ci(V["KVOFF_bind"])} swap {ci(V["KVOFF_swap"])} | W0 top-1 {np.mean(V["W0_top1"]):.3f} bind {np.mean(V["W0_bind"]):.3f}')
            pr(f'       KVON-KVOFF: top-1 {ci(V["d_top1"])} bind {ci(V["d_bind"])} | KVOFF-W0 bind {ci(V["off_w0_bind"])}')
    if R.get('checks'):pr('\nchecks:',R['checks'])
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
