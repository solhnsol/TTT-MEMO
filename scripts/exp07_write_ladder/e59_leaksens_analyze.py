"""Analysis of job 1394 'leaksens' (indirect-leak sensitivity, P1 #13, E59 [S1216-MASKCTRL] part B; CPU; NEW file; implementation thread 12/17; descriptive, no threshold).
Per seed, weights (W0 / P0s e128 / P1s e128), measured chunk (16 / 48 / 80 / 112) and mask (NAT / P0s / P1s): per fact sentence of the chunk (32 facts)
  dNLL    = place NLL (counterfactual window) - place NLL (real window)        > 0: the real earlier mentions help the answer
  dMargin = first-token margin gold - fake (real) - the same (counterfactual)   > 0: the earlier mentions push the gold place over the fake one
fact mean -> seed value; mean [95 % t-CI] same-sign/n, exact sign-flip p over the seeds. Also P1s / P0s and P1s / NAT ratios of the seed means, the 16 read facts alone, place-first vs name-first sentences, background NLL change (scale), and the noise floor of the smoke (real stream run from chunk k-8 vs the full run) when present.
  python3 e59_leaksens_analyze.py --dir experiments/exp07_write_ladder/leaksens [--seeds 231,...] [--out FILE]"""
import sys,os,json,itertools,hashlib
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp07_write_ladder/leaksens');SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
R={};SRC={}
for s in SL:
    p=f'{D}/leaksens_s{s}.json'
    if os.path.exists(p):R[s]=json.load(open(p));SRC[p]=hashlib.md5(open(p,'rb').read()).hexdigest()
SL=[s for s in SL if s in R];KS=R[SL[0]]['chunks'];WS=[x for x in ('W0','P0s','P1s') if all(x in R[s]['weights'] for s in SL)];MS=('NAT','P0s','P1s')
def st_(x):
    x=np.asarray(x,float);n=len(x);m=x.mean()
    if n<2:return f'{m:8.4f} (n={n})'
    h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*x).mean(1))>=abs(m)-1e-12).mean())
    return f'{m:8.4f} [{m-h:8.4f},{m+h:8.4f}] {int(max((x>0).sum(),(x<0).sum()))}/{n} p={p:.4f}'
def per_fact(s,wn,k,ms,key,tag='cf'):
    x=R[s]['weights'][wn];a_=np.asarray(x['real'][str(k)][ms][key],float);b_=np.asarray(x[tag][str(k)][ms][key],float)
    return b_-a_ if key=='place_nll' else a_-b_
def sel(s,k,which):
    tb=R[s]['tables'][str(k)];ext=set(R[s].get('extended_facts',[]))
    if which=='all':return np.ones(len(tb),bool)
    if which=='read16':return np.asarray([r['fact']<16 for r in tb])
    if which=='name_first':return np.asarray([r['order']=='name_first' for r in tb])
    if which=='place_first':return np.asarray([r['order']=='place_first' for r in tb])
    if which=='no_ext':return np.asarray([r['fact'] not in ext for r in tb])
def seedv(wn,ks,ms,key,which='all'):return [np.mean(np.concatenate([per_fact(s,wn,k,ms,key)[sel(s,k,which)] for k in ks])) for s in SL]
pr(f'JOB 1394 leaksens: indirect-leak sensitivity (forward only). Seeds {SL}; weights {WS}; measured chunks {KS}; masks NAT (all visible) / P0s (own earlier mentions visible) / P1s (every earlier fact sentence hidden). Counterfactual = X4 fake places in the 8 window chunks only.')
pr('Extended fake places (seed 237 rule): '+'; '.join(f'{s}: facts {R[s]["extended_facts"]}' for s in SL if R[s].get('extended_facts')))
for key,lab in (('place_nll','dNLL of the place tokens (cf - real; > 0 = real earlier mentions help)'),('margin','dMargin gold - fake first token (real - cf; > 0 = earlier mentions favour the gold place)')):
    pr(f'\n== {lab}: all 32 facts, mean over the 4 measured chunks')
    for wn in WS:
        v={ms:seedv(wn,KS,ms,key) for ms in MS};pr(f'  weights {wn:3s} '+' | '.join(f'{ms} {st_(v[ms])}' for ms in MS))
        pr(f'      ratio of seed means P1s / P0s {np.mean(v["P1s"])/np.mean(v["P0s"]):.4f}, P1s / NAT {np.mean(v["P1s"])/np.mean(v["NAT"]):.4f}; paired P0s - P1s {st_(np.asarray(v["P0s"])-np.asarray(v["P1s"]))}')
    pr(f'  -- per measured chunk (P1s mask; NAT / P0s in brackets)')
    for wn in WS:
        for k in KS:pr(f'  {wn:3s} chunk {k:3d}: P1s {st_(seedv(wn,[k],"P1s",key))}   [NAT {np.mean(seedv(wn,[k],"NAT",key)):.4f}, P0s {np.mean(seedv(wn,[k],"P0s",key)):.4f}]')
    pr(f'  -- subsets (P1s mask; P0s in brackets)')
    for wn in WS:
        for which in ('read16','name_first','place_first','no_ext'):pr(f'  {wn:3s} {which:11s}: P1s {st_(seedv(wn,KS,"P1s",key,which))}   [P0s {np.mean(seedv(wn,KS,"P0s",key,which)):.4f}]')
pr('\n== scale: background NLL change (cf - real, mean over non-fact target positions) and fact-sentence NLL change')
for wn in WS:
    for ms in MS:
        bg=[np.mean([R[s]['weights'][wn]['cf'][str(k)][ms]['bg_nll']-R[s]['weights'][wn]['real'][str(k)][ms]['bg_nll'] for k in KS]) for s in SL];fa=[np.mean([R[s]['weights'][wn]['cf'][str(k)][ms]['fact_nll']-R[s]['weights'][wn]['real'][str(k)][ms]['fact_nll'] for k in KS]) for s in SL]
        pr(f'  {wn:3s} {ms:3s}: background {st_(bg)} | fact sentences {st_(fa)}')
pr('\n== levels (real window): place NLL per fact, mean over chunks and seeds; hidden key count at chunk 112 (seed '+str(SL[0])+')')
for wn in WS:pr(f'  {wn:3s} '+' | '.join(f'{ms} {np.mean([np.mean(R[s]["weights"][wn]["real"][str(k)][ms]["place_nll"]) for s in SL for k in KS]):.3f}' for ms in MS)+'   hidden '+' '.join(f'{ms}:{R[SL[0]]["weights"][wn]["real"][str(KS[-1])][ms]["n_hidden"]}' for ms in MS))
nz=[(s,wn) for s in SL for wn in WS if R[s]['weights'][wn].get('noise')]
if nz:
    pr('\n== noise floor (real stream run from chunk k-8 = the counterfactual code path vs the full real run): max |dNLL| per mask')
    for s,wn in nz:
        x=R[s]['weights'][wn];pr(f'  seed {s} {wn}: '+' | '.join(f"{ms} {max(np.abs(np.asarray(x['noise'][k][ms]['place_nll'])-np.asarray(x['real'][k][ms]['place_nll'])).max() for k in x['noise']):.2e}" for ms in MS))
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
