"""Confirmation of the job 1387 Write x Read 4 x 4 numbers from the server originals with INDEPENDENT code (Hans 12/15 20:05 KST "Original이 포함된 교차 효과와 대각–비대각 차이는 쌍 읽기 기준으로도 산출해 줘. 서버 원본 대조 후 수치를 확정하자"; CPU; NEW file, e59_wxr_analyze.py not imported; implementation thread 12/15; descriptive).
Recomputes from the raw jsons (md5 printed): the 4 x 4 matched binding and absolute top-1 (k = 127 / 63), the match effects C1..C7 and C4, the controls, the per-cell decomposition of the O column, the pair reads (levels, D, D - W0, pair accuracy), and compares every number of the 12/15 report (wxr_summary_8seeds.txt values as sent) with the recomputed value.
PAIR-READ version of C4 and C5..C7 (Hans): P(w, r) = pair read D(arm) - D(W0) of write condition w in context r (B = P2b, N = P2x_X2, L = P2x_XL, O = P2). Job 1387 has the N column only for X2F and the L column only for XLF; the other 6 cells come from job 1389 (e59_genread.py pair reads, every arm) when its files exist (--wxr3). Until then: the fully available O-B 2 x 2 (C6, and C4 restricted to {B, O}), and the available directions of C5 / C7.
  python3 e59_wxr_confirm.py [--wxr experiments/exp07_write_ladder/wxr] [--wxr3 experiments/exp07_write_ladder/wxr3] [--prev-pair experiments/exp07_write_ladder/nametest_pod/nametest] [--out FILE]"""
import sys,os,json,random,hashlib,pathlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
ROOT=pathlib.Path(__file__).resolve().parents[2];E=ROOT/'experiments/exp07_write_ladder'
DW=pathlib.Path(g('--wxr',str(E/'wxr')));D3=pathlib.Path(g('--wxr3',str(E/'wxr3')));PP=pathlib.Path(g('--prev-pair',str(E/'nametest_pod/nametest')));OUT=g('--out')
SEEDS=list(range(231,239));OLD=[231,232,233,234];L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def md5(p):return hashlib.md5(open(p,'rb').read()).hexdigest()
def ci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)];n=len(x)
    if n<2:return (float(x.mean()) if n else np.nan,np.nan,np.nan,n,n)
    m=x.mean();h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);return (m,m-h,m+h,int(max((x>0).sum(),(x<0).sum())),n)
def f(x):m,lo,hi,s,n=ci(x);return f'{m:.3f} [{lo:.3f}, {hi:.3f}] {s}/{n}'
CMP=[]
def check(label,rec,x,tol=None):
    m=ci(x)[0];s=str(rec);tol=tol if tol is not None else 0.5*10**-(len(s.split('.')[1]) if '.' in s else 0)+1e-9;ok=abs(m-rec)<=tol;CMP.append(ok);pr(f'  {label}: reported {rec} | recomputed {f(x)} | {"same" if ok else "DIFFERENT"}')
def cand_lists(seed):
    out=[]
    for q in range(16):
        r=random.Random(f"kvpos2|{seed}|{q}");o=[h for h in range(16) if h!=q];r.shuffle(o);out.append([q]+o[:11])
    return out
def metrics(S,W0,seed):
    """matched binding: per place p, gold change of question p minus the mean change of p where p is an exposed wrong candidate of another question; averaged over p"""
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cl=cand_lists(seed);vals=[]
    for p in range(16):
        other=[d[q,cl[q].index(p)] for q in range(16) if q!=p and p in cl[q][1:12]];vals.append(d[p,0]-np.mean(other))
    return dict(bind=float(np.mean(vals)),top1=float((S.argmax(1)==0).mean()),gold=float(d[:,0].mean()),wrong=float(d[:,1:12].mean()),unexp=float(d[:,12:].mean()),lvg=float(S[:,0].mean()),lvw=float(S[:,1:12].mean()))
SRC={}
def load(p):SRC[str(p)]=md5(p);return json.load(open(p))
R={k:{s:load(DW/k/f'cleanread_s{s}.json') for s in SEEDS} for k in ('r127','r63')}
ARM={'B':'V3F','N':'X2F','L':'XLF','O':'V2F'};CX={'B':'R8b','N':'R8x_X2','L':'R8x_XL','O':'R8c'};SY='BNLO'
def M(k,w,r,key):return np.asarray([metrics(R[k][s]['arms'][ARM[w]][CX[r]],R[k][s]['W0'][CX[r]],s)[key] for s in SEEDS])
def Mv(k,arm,v,key):return np.asarray([metrics(R[k][s]['arms'][arm][v],R[k][s]['W0'][v],s)[key] for s in SEEDS])
PAIRS=(('C1','N','L'),('C2','N','B'),('C3','L','B'),('C5','O','N'),('C6','O','B'),('C7','O','L'))
def effects(B):
    """read a: B(a,a)-B(a,b); read b: B(b,b)-B(b,a); write@a: B(a,a)-B(b,a); write@b: B(b,b)-B(a,b); interaction = read a + read b"""
    return {c:(B(x,x)-B(x,y),B(y,y)-B(y,x),B(x,x)-B(y,x),B(y,y)-B(x,y),B(x,x)-B(x,y)+B(y,y)-B(y,x)) for c,x,y in PAIRS}
pr('Job 1387 confirmation from the originals (independent code). Sources (md5):')
pr('== matched binding 4 x 4, k = 127, against the 12/15 report')
REP127={('B','B'):5.766,('B','N'):2.904,('B','L'):2.578,('B','O'):5.897,('N','B'):1.563,('N','N'):5.567,('N','L'):2.114,('N','O'):5.301,('L','B'):2.952,('L','N'):4.472,('L','L'):5.957,('L','O'):5.061,('O','B'):0.890,('O','N'):1.587,('O','L'):0.949,('O','O'):11.509}
for (w,r),v in REP127.items():check(f'bind {w}={ARM[w]} @ {r}',v,M('r127',w,r,'bind'))
TOP={('B','B'):0.922,('N','N'):0.930,('L','L'):0.875,('O','O'):0.844,('B','O'):0.305,('N','O'):0.188,('L','O'):0.148}
pr('== absolute top-1, k = 127');[check(f'top-1 {w} @ {r}',v,M('r127',w,r,'top1')) for (w,r),v in TOP.items()]
B127=lambda x,y:M('r127',x,y,'bind');EF=effects(B127)
pr('== match effects k = 127 (read a | read b | write@a | write@b | interaction)')
REPEF={'C1':(3.453,1.485,1.096,3.843,4.939),'C2':(4.005,2.862,2.663,4.203,6.866),'C3':(3.005,3.188,3.379,2.814,6.193),'C5':(9.921,0.266,6.207,3.980,10.187),'C6':(10.618,-0.131,5.612,4.875,10.487),'C7':(10.560,0.895,6.447,5.008,11.455)}
for c,rec in REPEF.items():
    for nm,rv,x in zip(('read a','read b','write@a','write@b','interaction'),rec,EF[c]):check(f'{c} {nm}',rv,x)
dg=np.mean([B127(x,x) for x in SY],0);od=np.mean([B127(x,y) for x in SY for y in SY if x!=y],0);check('C4 diagonal - off-diagonal',4.177,dg-od)
pr('== controls k = 127')
check('nouns B(N,X2)-B(N,XN)',0.127,Mv('r127','X2F','R8x_X2','bind')-Mv('r127','X2F','R8x_XN','bind'));check('nouns B(L,XL)-B(L,XK)',0.137,Mv('r127','XLF','R8x_XL','bind')-Mv('r127','XLF','R8x_XK','bind'))
check('frame instance B(L,XL)-B(L,XF)',-0.030,Mv('r127','XLF','R8x_XL','bind')-Mv('r127','XLF','R8x_XF','bind'));check('entity B(O,R8c)-B(O,X3)',5.584,Mv('r127','V2F','R8c','bind')-Mv('r127','V2F','R8x_X3','bind'));check('entity B(O,X3)-B(O,R8b)',5.034,Mv('r127','V2F','R8x_X3','bind')-Mv('r127','V2F','R8b','bind'))
pr('== recency k = 63')
for (w,r),v in {('B','B'):5.631,('N','N'):5.590,('L','L'):5.956,('O','O'):11.435}.items():check(f'bind k63 {w} @ {r}',v,M('r63',w,r,'bind'))
B63=lambda x,y:M('r63',x,y,'bind');check('C4 k63',4.218,np.mean([B63(x,x) for x in SY],0)-np.mean([B63(x,y) for x in SY for y in SY if x!=y],0))
E63=effects(B63);check('C1 interaction k63',5.023,E63['C1'][4]);check('C2 interaction k63',6.952,E63['C2'][4]);check('C3 interaction k63',6.195,E63['C3'][4])
pr('== O column decomposition (gold | exposed wrong | never exposed change)')
for arm,rec in (('V2F',(12.528,1.026,-6.456)),('V3F',(10.109,4.189,-0.861)),('X2F',(9.620,4.321,-1.640)),('XLF',(9.419,4.335,-1.641))):
    for k_,rv in zip(('gold','wrong','unexp'),rec):check(f'{arm}@R8c {k_}',rv,Mv('r127',arm,'R8c',k_))
check('V3F@R8b gold',16.246,Mv('r127','V3F','R8b','gold'));check('V3F@R8b wrong',10.436,Mv('r127','V3F','R8b','wrong'));check('V3F@R8b unexp',-1.144,Mv('r127','V3F','R8b','unexp'))
check('W0 R8c gold level',-13.555,np.asarray([np.asarray(R['r127'][s]['W0']['R8c'])[:,0].mean() for s in SEEDS]));check('W0 R8c wrong level',-8.799,np.asarray([np.asarray(R['r127'][s]['W0']['R8c'])[:,1:12].mean() for s in SEEDS]))
# ---- pair reads
NT={s:load(DW/'name'/f'nametest_s{s}.json')['pair'] for s in SEEDS};NP={s:load(PP/f'nametest_s{s}.json')['pair'] for s in OLD}
G3={s:load(D3/f'genread_s{s}.json') for s in SEEDS if (D3/f'genread_s{s}.json').exists()}
def pair(arm,ctx,s):
    """(arm scores [176,2], W0 scores [176,2]) for context ctx in P2 | P2b | P2x_X2 | P2x_XL; 231-234 V2F / V3F / X2F P2 / P2b from job 1376 with its own W0"""
    if ctx in ('P2','P2b'):
        if s in OLD and arm in ('V2F','V3F','X2F'):return np.asarray(NP[s]['arms'][arm][ctx]),np.asarray(NP[s]['W0'][ctx])
        return np.asarray(NT[s]['arms'][arm][ctx]),np.asarray(NT[s]['W0'][ctx])
    kd=ctx.split('_')[1];own={'X2':'X2F','XL':'XLF'}[kd]
    if s in G3 and arm in G3[s]['arms']:return np.asarray(G3[s]['arms'][arm]['pair'][ctx]),np.asarray(G3[s]['W0']['pair'][ctx])
    if arm==own:
        if s in OLD and arm=='X2F':return np.asarray(NP[s]['arms'][arm]['P2x']),np.asarray(NP[s]['W0']['P2x_X2'])
        return np.asarray(NT[s]['arms'][arm]['P2x']),np.asarray(NT[s]['W0'][ctx])
    return None,None
def P(arm,ctx,what='D'):
    out=[]
    for s in SEEDS:
        x,y=pair(arm,ctx,s)
        if x is None:out.append(np.nan);continue
        dx=x[:,0]-x[:,1];dy=y[:,0]-y[:,1]
        out.append({'D':dx.mean()-dy.mean(),'Darm':dx.mean(),'DW0':dy.mean(),'acc':(dx>0).mean(),'own':x[:,0].mean(),'par':x[:,1].mean(),'w0own':y[:,0].mean(),'w0par':y[:,1].mean()}[what])
    return np.asarray(out,float)
PC={'B':'P2b','N':'P2x_X2','L':'P2x_XL','O':'P2'}
pr('== pair reads against the 12/15 report (D arm - W0 | pair accuracy | own / partner level)')
for arm,ctx,rec in (('V2F','P2',(3.774,0.868,-1.146,-4.912)),('V3F','P2',(1.846,0.818,-3.408,-5.245)),('X2F','P2',(1.859,0.792,-3.929,-5.779)),('XLF','P2',(1.796,0.793,-4.116,-5.903)),('V3F','P2b',(5.810,0.991,-0.691,-6.447)),('X2F','P2b',(1.564,0.757,None,None)),('XLF','P2b',(2.974,0.910,None,None)),('V2F','P2b',(0.900,0.619,None,None)),('X2F','P2x_X2',(5.472,0.991,None,None)),('XLF','P2x_XL',(5.977,0.982,None,None))):
    for nm,rv,w in zip(('D-W0','accuracy','own level','partner level'),rec,('D','acc','own','par')):
        if rv is not None:check(f'{arm} {ctx} {nm}',rv,P(arm,ctx,w))
check('W0 P2 own level',-13.589,P('V2F','P2','w0own'));check('W0 P2 partner level',-13.580,P('V2F','P2','w0par'))
pr('== ORIGINAL context pair read, absolute and change vs W0 (Hans condition 2), per write condition: D arm | D W0 | D arm - W0 | own place arm / W0 / change | partner place arm / W0 / change')
for x in SY:
    arm=ARM[x];pr(f'  {x}={arm}: D arm {f(P(arm,"P2","Darm"))} | D W0 {f(P(arm,"P2","DW0"))} | D-W0 {f(P(arm,"P2"))} | own {f(P(arm,"P2","own"))} / {f(P(arm,"P2","w0own"))} / {f(P(arm,"P2","own")-P(arm,"P2","w0own"))} | partner {f(P(arm,"P2","par"))} / {f(P(arm,"P2","w0par"))} / {f(P(arm,"P2","par")-P(arm,"P2","w0par"))}')
pr(f'== PAIR-READ 4 x 4 (D arm - W0; rows write, columns context B=P2b | N=P2x_X2 | L=P2x_XL | O=P2); job 1389 pair files present for seeds {sorted(G3)}')
PB=lambda x,y:P(ARM[x],PC[y])
for x in SY:pr(f'  {x}={ARM[x]} '+' | '.join(f'{y} {f(PB(x,y))}' for y in SY))
full=all(not np.isnan(PB(x,y)).all() for x in SY for y in SY)
pr('== PAIR-READ match effects (read a | read b | write@a | write@b | interaction); a direction that needs a missing cell is "-"')
PE=effects(PB)
for c,x,y in PAIRS:pr(f'  {c} {x}-{y}: '+' | '.join('-' if np.isnan(v).all() else f(v) for v in PE[c]))
pr('  side by side with the matched binding (interaction): '+' | '.join(f'{c} bind {ci(EF[c][4])[0]:.3f} / pair {"-" if np.isnan(PE[c][4]).all() else f"{ci(PE[c][4])[0]:.3f}"}' for c,_,_ in PAIRS))
pr('  C4 restricted to {B, O} (all 4 cells read for every arm): diagonal - off-diagonal, pair read '+f((PB('B','B')+PB('O','O'))/2-(PB('B','O')+PB('O','B'))/2)+' | matched binding '+f((B127('B','B')+B127('O','O'))/2-(B127('B','O')+B127('O','B'))/2))
if full:
    dgp=np.mean([PB(x,x) for x in SY],0);odp=np.mean([PB(x,y) for x in SY for y in SY if x!=y],0);pr('  C4 full 4 x 4, pair read: '+f(dgp-odp)+' | matched binding '+f(dg-od))
    pr('  C4 per write condition (pair): '+' | '.join(f'{x} {f(PB(x,x)-np.mean([PB(x,y) for y in SY if y!=x],0))}' for x in SY)+' || per context: '+' | '.join(f'{y} {f(PB(y,y)-np.mean([PB(x,y) for x in SY if x!=y],0))}' for y in SY))
else:pr('  C4 full 4 x 4 (pair read): needs the N / L pair cells of job 1389 (V3F, XLF, V2F in N; V3F, X2F, V2F in L)')
pr(f'== SUMMARY: {sum(CMP)} of {len(CMP)} reported numbers reproduced from the originals; DIFFERENT: {len(CMP)-sum(CMP)}')
pr('== sources');[pr(f'  {k} md5 {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
