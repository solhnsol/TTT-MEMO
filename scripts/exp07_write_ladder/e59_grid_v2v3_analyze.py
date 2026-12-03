"""1373 follow-up step 1 (E59 [S0303-OTHERFACTMIN] 1; CPU; new file; 12/03; descriptive): V2F vs V3F score parts, write-time fact-token loss, write diagnostics. python e59_grid_v2v3_analyze.py (paths inside)"""
import json,random,numpy as np
from scipy import stats
D='experiments/exp07_write_ladder/grid_pod/grid';N='experiments/exp07_write_ladder/nat_pod';SEEDS=[231,232,233,234]
def tci(x):
    x=np.asarray(x,float);m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
R={s:json.load(open(f'{D}/grid_s{s}.json')) for s in SEEDS}
for s in SEEDS:R[s]['arms']['V0F']=json.load(open(f'{N}/kvmulti_s{s}.json'))['arms']['NAT']
def parts(dS,seed):
    dS=np.asarray(dS,float);cf=cands(seed);ctl=[]
    for f in range(16):ctl.append(np.mean([dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]))
    return dict(gold=dS[:,0].mean(),ctl=np.mean(ctl),wrong=dS[:,1:12].mean(),wrongmax=dS[:,1:12].max(1).mean(),unexp=dS[:,12:16].mean(),bind=dS[:,0].mean()-np.mean(ctl),fam=(dS[:,1:12].mean(1)-dS[:,12:16].mean(1)).mean(),margin=(dS[:,0]-dS[:,1:12].mean(1)).mean())
CE=['V0F','V1F','V2F','V3F','V4F','V0S','V2S','V4S'];ES=[8,16,32,64,96,128]
lab=dict(gold='gold dS (own question, own place)',ctl='control dS (own place under OTHER questions)',wrong='exposed wrong dS (mean of 11)',unexp='never-exposed dS (mean of 4)',bind='matched binding = gold - control',fam='familiarity = exposed wrong - never exposed',margin='gold - mean exposed wrong')
for key in ('gold','ctl','wrong','unexp','bind','fam','margin'):
    print(f'== {lab[key]}: mean over 4 seeds')
    print('        '+' '.join(f'{c:>8s}' for c in CE)+'   | V3F-V2F (paired, 95% t, sign)')
    for e in ES:
        v={c:np.array([parts(R[s]['arms'][c]['reads'][str(e)]['dS1'],s)[key] for s in SEEDS]) for c in CE}
        print(f'  e{e:3d}: '+' '.join(f'{v[c].mean():8.3f}' for c in CE)+'   | '+tci(v['V3F']-v['V2F']))
print('== fact-token loss just before the write of each chunk (write stream, mean over the 32 fact sentences tokens), mean over the chunks of the block, then seeds')
B=[(0,1),(1,8),(8,16),(16,32),(32,64),(64,96),(96,128)]
print('   chunks  '+' '.join(f'{c:>8s}' for c in CE)+'   | V2F-V3F (paired)')
for a,b in B:
    v={c:np.array([np.mean([x['ce_fact'] if 'ce_fact' in x else np.nan for x in R[s]['arms'][c]['steps'][a:b]]) for s in SEEDS]) for c in CE}
    print(f'  {a:3d}-{b-1:3d}: '+' '.join(f'{v[c].mean():8.3f}' for c in CE)+'   | '+tci(v['V2F']-v['V3F']))
print('== the same chunks, fact-token loss in the NATURAL forward of the same weights (ce_fact_nat; F cells only): how well the weights of each cell predict the fact tokens when everything is visible')
for a,b in B:
    v={c:np.array([np.mean([x.get('ce_fact_nat',np.nan) if x.get('ce_fact_nat') is not None else np.nan for x in R[s]['arms'][c]['steps'][a:b]]) for s in SEEDS]) for c in ('V1F','V2F','V3F','V4F')}
    print(f'  {a:3d}-{b-1:3d}: '+' '.join(f'{c} {v[c].mean():7.3f}' for c in v)+'   | V2F-V3F '+tci(v['V2F']-v['V3F']))
print('== write diagnostics per block: clip coefficient | pre-clip |g| | fact part |g| | natural part |g|   (V2F / V3F)')
for a,b in B:
    o=[]
    for c in ('V2F','V3F'):
        o.append(c+' '+' '.join(f'{np.mean([np.mean([x[k] for x in R[s]["arms"][c]["steps"][a:b]]) for s in SEEDS]):6.3f}' for k in ('coef','gnorm','gnorm_fact_part','gnorm_nat_part')))
    print(f'  {a:3d}-{b-1:3d}: '+'  /  '.join(o))
print('== per seed at e128: V2F and V3F gold / control / exposed wrong / never exposed / binding / familiarity')
for s in SEEDS:
    for c in ('V2F','V3F'):
        p=parts(R[s]['arms'][c]['reads']['128']['dS1'],s);print(f'  {s} {c}: '+' '.join(f'{k} {p[k]:7.3f}' for k in ('gold','ctl','wrong','unexp','bind','fam')))
