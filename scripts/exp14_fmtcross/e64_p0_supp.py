"""Supplement to the E2E format-cross summary (Hans / coordinator 12/30 KST: R1 per question frame; CPU; NEW file, e64_fmtcross_analyze.py unchanged): per arm / context the 3 R1 frames SEPARATELY (16 x 16 matrix per frame: matched binding W0-corrected and absolute, familiarity, answer / set / within NLL, top-1, rank; W0 values), frame differences and ISO1 - NAT per frame (seed-paired), and the EX per-query split counts.
  python3 e64_p0_supp.py --dir D [--sets base] [--out FILE]"""
import sys,os,json,collections
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','exp13_native_ttt'))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');ST=g('--sets','base');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
sys.argv=[sys.argv[0],'--dir','/nonexistent','--models','none']
import importlib.util
spec=importlib.util.spec_from_file_location('A',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','exp13_native_ttt','e65_native_fmt_analyze.py'))
QF=['q0 grew up','q1 called home','q2 birthplace']
R={s:json.load(open(f'{D}/fmtcross_{ST}_s{s}.json')) for s in range(231,239) if os.path.exists(f'{D}/fmtcross_{ST}_s{s}.json')}
from scipy import stats
def ci(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:7.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def perfact(S,W,cf):
    S=np.asarray(S,float);W=np.asarray(W,float);C=S[:,:12];d=S-W
    def bind(M):return float(np.mean([M[p,0]-np.mean([M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
    return dict(bind=bind(d),bind_abs=bind(S),fam=float((d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean()),answer=float((-S[:,0]).mean()),set=float((-lse(C)).mean()),within=float((lse(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()))
V=collections.defaultdict(dict)
for s,J in R.items():
    qs=J['queries'];cf=[list(x) for x in J['cand_fact']]
    for arm,sc in J['scores'].items():
        for ctx,M in sc.items():
            M=np.asarray(M);W=np.asarray(J['scores']['W0'][ctx])
            for fi in range(3):
                rows=[i for f in range(16) for i,q in enumerate(qs) if q['fmt']=='R1' and q['frame']==fi and q['fact']==f]
                V[(arm,ctx,fi)][s]=(perfact(M[rows],W[rows],cf),perfact(W[rows],W[rows],cf))
pr(f'R1 by question frame (E2E e128, seeds {sorted(R)}; q0 "Nobody could say exactly where X had grown up, though most guessed the town of" (grew up: never stated in training), q1 "If you asked anyone which place X called home, they would name the village of" (home: trained "who lived in" ~4 / fact), q2 "The registry listed the birthplace of X as the settlement of" (birthplace: trained "a native of" ~5 / fact); each frame read for all 16 facts)')
K=['bind','bind_abs','fam','answer','set','within','top1','rank']
for ctx in ('H','N'):
    pr(f'\n-- context {ctx}')
    for fi in range(3):
        for arm in ('W0','NAT','ISO1'):
            d=V.get((arm,ctx,fi),{})
            if not d:continue
            ks=['bind_abs','answer','set','within','top1','rank'] if arm=='W0' else K
            pr(f'  {QF[fi]:15s} {arm:5s}: '+' | '.join(f'{k} {ci([d[s][0][k] for s in d])}' for k in ks)+('' if arm=='W0' else ' | dtop1 vs W0 '+ci([d[s][0]['top1']-d[s][1]['top1'] for s in d])+' | dwithin vs W0 '+ci([d[s][0]['within']-d[s][1]['within'] for s in d])))
    for arm in ('NAT','ISO1'):
        for x,y in ((1,0),(2,0),(2,1)):
            A=V[(arm,ctx,x)];B=V[(arm,ctx,y)];pr(f'  {arm} {QF[x][:2]}-{QF[y][:2]}: binding {ci([A[s][0]["bind"]-B[s][0]["bind"] for s in A])} | top-1 {ci([A[s][0]["top1"]-B[s][0]["top1"] for s in A])}')
    for fi in range(3):
        A=V[('ISO1',ctx,fi)];B=V[('NAT',ctx,fi)];pr(f'  ISO1-NAT {QF[fi]}: binding {ci([A[s][0]["bind"]-B[s][0]["bind"] for s in A])} | familiarity {ci([A[s][0]["fam"]-B[s][0]["fam"] for s in A])} | top-1 {ci([A[s][0]["top1"]-B[s][0]["top1"] for s in A])}')
c=collections.Counter()
for J in R.values():
    for q in J['queries']:
        if q['fmt']=='EX':c[('occ' if q['occ_before'] else 'noocc')]+=1;c['d1-2' if q['dist_name']<=2 else 'd3-5' if q['dist_name']<=5 else 'd6+']+=1
pr('\nEX per-query split sizes over all seeds (of '+str(sum(1 for J in R.values() for q in J['queries'] if q['fmt']=='EX'))+' EX queries): '+', '.join(f'{k} {v}' for k,v in sorted(c.items())))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
