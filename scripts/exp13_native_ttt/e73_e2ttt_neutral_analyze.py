"""Analysis of e73_e2ttt_neutral.py (CPU; NEW file; implementation thread 01/02; descriptive).
Per exposure e and format (R1 all frames, R1 own frame, EX, PN) and read (NEU = frozen state + neutral SWA window, IMM0 = frozen state, rows alone): per fact p the queries of p averaged; matched binding W0-corrected (d = S - W0 of the same read type: NEU vs W0_NEU, IMM0 vs W0_IMM0) and absolute; familiarity (exposed 11 vs never 4, vs W0); top-1 and rank among the 12 exposed; units = seeds (n 4), mean [95 % t-CI] same-sign/4; NEU - IMM0 paired.
  python3 e73_e2ttt_neutral_analyze.py --dir D [--out FILE]"""
import sys,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray(v,float);n=len(v)
    if n<2:return f'{v.mean():.3f} (n {n})'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{v.mean():.3f} [{v.mean()-h:.3f},{v.mean()+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def bind(M,cf):return float(np.mean([M[p,0]-np.mean([M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
def meas(S,W,cf,idx):
    Sb=np.stack([S[ix].mean(0) for ix in idx]);Wb=np.stack([W[ix].mean(0) for ix in idx]);d=Sb-Wb;rows=[i for ix in idx for i in ix]
    return dict(bind=bind(d,cf),bind_abs=bind(Sb,cf),fam=float((d[:,1:12].mean(1)-d[:,12:].mean(1)).mean()),top1=float(np.mean([S[i,:12].argmax()==0 for i in rows])),rank=float(np.mean([1+(S[i,1:12]>S[i,0]).sum() for i in rows])))
R={};[R.__setitem__(json.load(open(f))['seed'],json.load(open(f))) for f in sorted(glob.glob(f'{D}/neu_e2ttt_s*.json'))]
pr(f'E2-TTT BindBench, frozen exposure state (1423c saved states) read with a NEUTRAL context in the SWA window (NEU; ~480 SQuAD tokens, no fact in the window, no update) vs rows alone (IMM0); seeds {sorted(R)}; W0 = checkpoint fast weights read the same way. Top-1 among 12 exposed (chance 0.083).')
J0=next(iter(R.values()));pr('neutral tokens per seed:',{s:J['neutral_tokens'] for s,J in R.items()},'| pending stream tokens not in the state:',J0['states'].get('e1',{}).get('pending'),'(e1),',J0['states'].get('e128',{}).get('pending'),'(e >= 2)')
FM={'R1':lambda q:q['fmt']=='R1','R1own':lambda q:q['fmt']=='R1' and q['own'],'EX':lambda q:q['fmt']=='EX','PN':lambda q:q['fmt']=='PN'}
for fm,pred in FM.items():
    pr(f'\n-- {fm}')
    for st in ['W0']+[f'e{e}' for e in (1,2,4,8,16,32,64,128)]:
        V=collections.defaultdict(list)
        for s,J in R.items():
            Q=J['queries'];cf=J['cand_fact'];idx=[[i for i,q in enumerate(Q) if q['fact']==p and pred(q)] for p in range(16)]
            if any(not x for x in idx):continue
            for rd in ('NEU','IMM0'):
                S=np.asarray(J['scores'][f'{st}_{rd}']);W=np.asarray(J['scores'][f'W0_{rd}']);m=meas(S,W,cf,idx)
                for k,v in m.items():V[f'{rd}_{k}'].append(v)
            V['d_bind'].append(V['NEU_bind'][-1]-V['IMM0_bind'][-1]);V['d_top1'].append(V['NEU_top1'][-1]-V['IMM0_top1'][-1])
        if not V:continue
        pr(f'   {st:5s} NEU: bind {ci(V["NEU_bind"])} abs {np.mean(V["NEU_bind_abs"]):.3f} fam {np.mean(V["NEU_fam"]):.3f} top1 {ci(V["NEU_top1"])} rank {np.mean(V["NEU_rank"]):.2f} | IMM0: bind {ci(V["IMM0_bind"])} top1 {np.mean(V["IMM0_top1"]):.3f} | NEU-IMM0 bind {ci(V["d_bind"])} top1 {ci(V["d_top1"])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
