"""Analysis of the Table 1 neutral-context re-read (e75_lowrep_e2ttt_neutral.py, e75b_lowrep_e2e_neutral.py; CPU; NEW file; implementation thread 01/02; descriptive).
Per model (E2-TTT, TTT-E2E), read (NEU = neutral context before the row: E2-TTT ~488 SQuAD tokens in the 512 window, E2E the 8192 SQuAD context H with the first 1024 hidden; OFF = row alone = the stored KV OFF, reproduced), exposure e (1, 8, 32) and format (EXs = early Exact prefixes already shown (chunk < e), EXr = the 2 Recent Exact queries of e, PN, R1):
  pair accuracy top-1 = gold above the other exposed place (chance 0.5); matched binding (W0-corrected with the W0 read of the SAME read condition; for person X with gold g: d[q_X, g] - d[q_other, g]); familiarity = mean d over the 2 exposed places - mean d over the 14 never-exposed; swap effect (orig minus swap, W0 cancels) - definitions of e67_lowrep_analyze.py.
Unit = pair (n 16): mean [95 % t-CI] same-sign/n; NEU - OFF paired. Also the W0 absolute top-1 per read.
  python3 e75c_lowrep_neutral_analyze.py --dir D [--out FILE]"""
import sys,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;D=g('--dir','experiments/exp15_lowrep/neutral');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def gold(q,A,v):own=0 if q['person']==A else 1;return own if v=='orig' else 1-own
def meas(S,W,Q,idx,A,v):
    S=np.asarray(S);W=np.asarray(W);d=S-W;P={}
    for i in idx:P.setdefault(Q[i]['person'],[]).append(i)
    if len(P)<2:return None
    ia=P.get(A,[]);ib=[i for k,x in P.items() if k!=A for i in x];pairs=list(zip(ia,ib)) if len(ia)==len(ib) else [(x,y) for x in ia for y in ib];b=[]
    for i,j in pairs:
        for x,y in ((i,j),(j,i)):gx=gold(Q[x],A,v);b.append(d[x,gx]-d[y,gx])
    top=[float(S[i,gold(Q[i],A,v)]>S[i,1-gold(Q[i],A,v)]) for i in idx];fam=[d[i,:2].mean()-d[i,2:].mean() for i in idx]
    return dict(top1=np.mean(top),bind=np.mean(b),fam=np.mean(fam))
def swap(So,Ss,Q,idx,A):
    So=np.asarray(So);Ss=np.asarray(Ss);return float(np.mean([(So[i,0 if Q[i]['person']==A else 1]-So[i,1 if Q[i]['person']==A else 0])-(Ss[i,0 if Q[i]['person']==A else 1]-Ss[i,1 if Q[i]['person']==A else 0]) for i in idx]))
pr('Table 1 re-read with a neutral context (NEU) vs the row alone (OFF = stored KV OFF, reproduced); low-repetition 2-fact streams, 16 pairs; top-1 = pair accuracy (chance 0.5)')
for M,RD0 in (('e2ttt','IMM0'),('e2e','OFF')):
    R={}
    for f in sorted(glob.glob(f'{D}/neu_lr_{M}_s*_p*.json')):J=json.load(open(f));R[(J['seed'],J['pair'])]=J
    if not R:pr(f'\n#### {M}: no output');continue
    J0=next(iter(R.values()));pr(f'\n################ {M}: {len(R)} pairs; checks (max over pairs): '+'; '.join(f'{k.split(" e")[0] if False else k}: {max(J["checks"].get(k,0) for J in R.values()):.3g}' for k in sorted(J0['checks']) if 'e1' in k or 'W0' in k)+f' | all checks max {max(max(J["checks"].values()) for J in R.values()):.3g}')
    W0k=lambda J,e:J['scores']['W0'] if M=='e2ttt' else J['scores']['W0']
    for e in sorted({int(k.split('_e')[1]) for k in J0['scores'] if k.startswith('orig_e')}):
        pr(f'\n-- e{e}')
        for fm in ('EXs','EXr','PN','R1'):
            V=collections.defaultdict(list)
            for J in R.values():
                Q=J['queries'];A=J['A']
                for rd,rk in (('NEU','NEU'),('OFF',RD0)):
                    if fm=='EXr':
                        XQ=J['exr_queries'];xi=J['scores'][f'orig_e{e}']['exr_index'];Qs=[XQ[j] for j in xi];idx=list(range(len(xi)))
                        W=(J['scores']['W0'][rk]['EXr'] if M=='e2ttt' else None)
                        if M=='e2ttt':W=np.asarray(W)[xi] if len(W)!=len(xi) else W
                        else:W=J['scores'][f'W0_exr_e{e}'][rk]['EXr']
                        So=J['scores'][f'orig_e{e}'][rk]['EXr'];Ss=J['scores'][f'swap_e{e}'][rk]['EXr']
                    else:
                        Qs=Q;idx=[i for i,q in enumerate(Q) if (q['fmt']=='EX' and q['chunk']<e if fm=='EXs' else q['fmt']==fm)]
                        W=J['scores']['W0'][rk]['Q'];So=J['scores'][f'orig_e{e}'][rk]['Q'];Ss=J['scores'][f'swap_e{e}'][rk]['Q']
                    if not idx:continue
                    mo=meas(So,W,Qs,idx,A,'orig');ms=meas(Ss,W,Qs,idx,A,'swap')
                    if mo is None:continue
                    for k in mo:V[f'{rd}_{k}'].append((mo[k]+ms[k])/2)
                    V[f'{rd}_swap'].append(swap(So,Ss,Qs,idx,A));V[f'{rd}_W0top1'].append(meas(W,W,Qs,idx,A,'orig')['top1'])
                if V['NEU_top1'] and V['OFF_top1'] and len(V['NEU_top1'])==len(V['OFF_top1']):
                    for k in ('top1','bind','fam','swap'):V[f'd_{k}'].append(V[f'NEU_{k}'][-1]-V[f'OFF_{k}'][-1])
            if not V:continue
            for rd in ('NEU','OFF'):pr(f'  {fm:3s} {rd}: top1 {ci(V[rd+"_top1"])} | bind {ci(V[rd+"_bind"])} | fam {ci(V[rd+"_fam"])} | swap {ci(V[rd+"_swap"])} | W0 top1 {np.mean(V[rd+"_W0top1"]):.3f}')
            pr(f'  {fm:3s} NEU-OFF: top1 {ci(V["d_top1"])} | bind {ci(V["d_bind"])} | fam {ci(V["d_fam"])} | swap {ci(V["d_swap"])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
