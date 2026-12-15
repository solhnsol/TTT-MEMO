"""Confirmation of the job 1389 generalisation-read numbers (genread_summary.txt) from the originals with independent code (CPU; NEW file; implementation thread 12/16; descriptive). Recomputes matched binding and top-1 of every write condition x context (16 x 16 scores of wxr3/genread_s*.json, arm - W0 read the same way) and the XLF / X2F / V2F ladders, parses the same cells from genread_summary.txt and prints recorded | recomputed | same.
  python3 e59_genread_confirm.py [--dir experiments/exp07_write_ladder/wxr3] [--out FILE]"""
import sys,json,random,re,hashlib,pathlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
ROOT=pathlib.Path(__file__).resolve().parents[2];D=pathlib.Path(g('--dir',str(ROOT/'experiments/exp07_write_ladder/wxr3')));OUT=g('--out');SEEDS=range(231,239);L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(x):x=np.asarray(x,float);m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return m,m-h,m+h,int(max((x>0).sum(),(x<0).sum()))
def fm(x):m,lo,hi,s=ci(x);return f'{m:.3f} [{lo:.3f}, {hi:.3f}] {s}/8'
def cl(seed):
    out=[]
    for q in range(16):
        r=random.Random(f"kvpos2|{seed}|{q}");o=[h for h in range(16) if h!=q];r.shuffle(o);out.append([q]+o[:11])
    return out
def bind(S,W,seed):
    d=np.asarray(S,float)-np.asarray(W,float);c=cl(seed);return float(np.mean([d[p,0]-np.mean([d[q,c[q].index(p)] for q in range(16) if q!=p and p in c[q][1:12]]) for p in range(16)]))
J={};SRC={}
for s in SEEDS:p=D/f'genread_s{s}.json';SRC[p.name]=hashlib.md5(open(p,'rb').read()).hexdigest();J[s]=json.load(open(p))
GN=('G1B','G1N','G1L','G1O','G2N','G2O','G2La','G2Lb');ARMS=(('B','V3F'),('N','X2F'),('L','XLF'),('O','V2F'))
V={}
for _,arm in ARMS:
    for c in GN:
        V[(arm,c,'bind')]=np.asarray([bind(J[s]['arms'][arm]['gen'][c],J[s]['W0']['gen'][c],s) for s in SEEDS])
        V[(arm,c,'top1')]=np.asarray([float((np.asarray(J[s]['arms'][arm]['gen'][c]).argmax(1)==0).mean()) for s in SEEDS])
txt=open(D/'genread_summary.txt').read();ok=[]
for key,title in (('bind','matched binding'),('top1','absolute top-1')):
    block=txt.split(f'== GENERALISATION READ, {title}')[1].split('\n\n')[0]
    pr(f'== {title}: summary | recomputed (mean over 8 seeds)')
    for sym,arm in ARMS:
        row=[l for l in block.split('\n') if l.strip().startswith(f'{sym}={arm}')][0];nums=[float(x) for x in re.findall(r'(-?\d+\.\d+) \[',row)]
        for c,r in zip(GN,nums):
            m=float(V[(arm,c,key)].mean());o=abs(m-r)<=0.0005+1e-9;ok.append(o);pr(f'  {arm} @ {c}: {r:.3f} | {fm(V[(arm,c,key)])} | {"same" if o else "DIFFERENT"}')
pr('== contrasts (bind | top-1), seed-paired')
for lab,(x,y) in {'XLF G1L - G2La (seen bank -> new arrangement of seen pieces)':(('XLF','G1L'),('XLF','G2La')),'XLF G2La - G2Lb (seen pieces -> new words)':(('XLF','G2La'),('XLF','G2Lb')),'XLF G1L - G2Lb':(('XLF','G1L'),('XLF','G2Lb')),'X2F G1N - G2N (seen frames -> new frames)':(('X2F','G1N'),('X2F','G2N')),'V2F G1O - G2O':(('V2F','G1O'),('V2F','G2O'))}.items():
    pr(f'  {lab}: bind {fm(V[x+("bind",)]-V[y+("bind",)])} | top-1 {fm(V[x+("top1",)]-V[y+("top1",)])}')
for arm in ('V3F','X2F','V2F','XLF'):pr(f'  list control {arm} G2Lb - G2La: bind {fm(V[(arm,"G2Lb","bind")]-V[(arm,"G2La","bind")])} | top-1 {fm(V[(arm,"G2Lb","top1")]-V[(arm,"G2La","top1")])}')
pr('  XLF G2La - G2Lb minus the mean of the same difference for V3F / X2F / V2F (list effect removed): bind '+fm((V[('XLF','G2La','bind')]-V[('XLF','G2Lb','bind')])-np.mean([V[(x,'G2La','bind')]-V[(x,'G2Lb','bind')] for x in ('V3F','X2F','V2F')],0)))
pr(f'== SUMMARY: {sum(ok)} of {len(ok)} summary cells reproduced');pr('== sources');[pr(f'  {k} md5 {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
