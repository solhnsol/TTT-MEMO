"""POWN - P0s contrasts from the stored job 1404b files (CPU only; NEW file; queue thread 12/28 on the coordinator's request; descriptive, no threshold; reads stored files only).
(a) online NLL on the common original stream, chunks 64-127, tokens all / ans (answer tokens of all facts) / ans_read: per seed, all 6 arms; POWN - P0s seed-paired; P0s and POWN change vs W0.
(b) R1 e128 (12 candidates, same definition as e61_wsweep_analyze_b.py decomp): absolute fam / within / answer / set / top1 / rank / bind for POWN and P0s, POWN - P0s seed-paired.
(c) STREAM 32-candidate decomposition (rows() of e61_viscand_analyze.py): POWN - P0s seed-paired, sentences name_first / all, read points last two (63,127) / all four (7,31,63,127), keeps ORIG / OWN, answer / set / within / top1 / rank.
  python3 e61_pown_p0s_cpu.py [--dir experiments/exp12_decomp/viscand] [--out FILE]"""
import sys,os,json,math,random,pathlib
import numpy as np
from scipy import stats
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=pathlib.Path(g('--dir',str(ROOT/'experiments/exp12_decomp/viscand')));OUT=g('--out');SL=list(range(231,239));L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n)
    return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
WR=('NOTTT','NAT','POWN','P0s','P1s','ISO1');NM={'NOTTT':'W0'}
J={(w,s):json.load(open(D/f'viscand_{w}_s{s}.json')) for w in WR for s in SL}
# (a) online NLL
import e59_onlinenll as ON
CM={s:ON.class_masks(ON.world(s)[0]['chunks'],ON.world(s)[3],128) for s in SL}
NZ={(w,s):np.load(D/f'onlinenll_{w}_s{s}.npz') for w in WR for s in SL}
def onl(w,s,c,lo=64):
    z=NZ[(w,s)];m=CM[s][c][lo:]&z['valid'][lo:].astype(bool);return float(z['nll'][lo:][m].mean())
for c,lab in (('all','all tokens'),('ans','answer tokens of all facts'),('ans_read','answer tokens of the 16 read facts')):
    pr(f'\n== (a) online NLL on the common original stream, chunks 64-127, tokens: {lab} (mean per token; weights right before each update)')
    V={w:np.array([onl(w,s,c) for s in SL]) for w in WR}
    for w in WR:pr(f'  {NM.get(w,w):5s} {st(V[w])} | per seed {" ".join(f"{x:.4f}" for x in V[w])}')
    pr(f'  POWN - P0s (seed-paired) {st(V["POWN"]-V["P0s"])} | per seed {" ".join(f"{x:+.4f}" for x in V["POWN"]-V["P0s"])}')
    pr(f'  P0s - W0   {st(V["P0s"]-V["NOTTT"])}')
    pr(f'  POWN - W0  {st(V["POWN"]-V["NOTTT"])}')
# (b) R1 e128
def cands12(s):
    out=[]
    for f_ in range(16):
        r=random.Random(f"kvpos2|{s}|{f_}");oth=[h for h in range(16) if h!=f_];r.shuffle(oth);out.append([f_]+oth[:11])
    return out
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def decomp(S,W,s):
    S=np.asarray(S,float)[:16];W=np.asarray(W,float)[:16];C=S[:,:12];d=S-W;cf=cands12(s)
    mb=np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
    return dict(answer=float((-S[:,0]).mean()),set=float((-lse(C)).mean()),within=float((lse(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()),fam=float(np.mean(d[:,1:12].mean(1)-d[:,12:16].mean(1))),bind=float(mb))
KV={s:json.load(open(D/f'kvmulti_s{s}.json')) for s in SL}
def r1(arm,s):
    k=KV[s];W0=np.asarray(k['W0_R1'],float);return decomp(W0+np.asarray(k['arms'][arm]['reads']['128']['dS1'],float),W0,s)
pr('\n== (b) R1 e128 out-of-window (BOS + SQuAD 8192 + question, 12 exposed candidates; kvmulti_s*.json arms.<arm>.reads["128"].dS1 + W0_R1; same decomp as e61_wsweep_analyze_b.py)')
X={arm:[r1(arm,s) for s in SL] for arm in ('NAT','P0s','POWN','P1s')}
W0x=[decomp(KV[s]['W0_R1'],KV[s]['W0_R1'],s) for s in SL]
for q in ('fam','within','answer','set','top1','rank','bind'):
    v={arm:np.array([x[q] for x in X[arm]]) for arm in X}
    pr(f'  {q:7s} NAT {st(v["NAT"])} | P0s {st(v["P0s"])} | POWN {st(v["POWN"])} | P1s {st(v["P1s"])} || POWN - P0s {st(v["POWN"]-v["P0s"])} | per seed {" ".join(f"{x:+.3f}" for x in v["POWN"]-v["P0s"])}'+(f' || W0 {st([x[q] for x in W0x])}' if q in ('within','answer','set','top1','rank') else ''))
# (c) stream 32-candidate decomposition
def lse1(x):m=max(x);return m+math.log(sum(math.exp(y-m) for y in x))
def rows(w,s,k,kp):
    r=J[(w,s)];ct=r['cand_tables'][str(k)];lp=r['cand'][str(k)][kp]['logp'];out=[]
    for e,l in zip(ct,lp):
        if not e['fits']:continue
        gl=l[e['gold']];S=lse1(l);out.append(dict(order=e['order'],answer=-gl,set=-S,within=S-gl,top1=float(int(np.argmax(l))==e['gold']),rank=1+sum(x>gl for x in l)))
    return out
KC=J[('POWN',231)]['cand_points']
def sv(w,ks,kp,order,key):return np.asarray([np.mean([x[key] for k in ks for x in rows(w,s,k,kp) if order=='all' or x['order']==order]) for s in SL])
pr(f'\n== (c) STREAM 32-candidate decomposition (NOT the R1 12-candidate one), candidate read points {KC}: POWN - P0s seed-paired, mean [95 % t-CI] same-sign/n (absolute POWN | P0s beside it)')
for order in ('name_first','all'):
    for kp in ('ORIG','OWN'):
        for lab,ks in (('late (last two points 63,127)',KC[-2:]),('all four points',KC)):
            pr(f'  -- sentences {order}, keep {kp}, {lab}')
            for q in ('answer','set','within','top1','rank'):
                p=sv('POWN',ks,kp,order,q);o=sv('P0s',ks,kp,order,q)
                pr(f'     {q:6s} POWN - P0s {st(p-o)} | POWN {p.mean():7.3f} | P0s {o.mean():7.3f}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
