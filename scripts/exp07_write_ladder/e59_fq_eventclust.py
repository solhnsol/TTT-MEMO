"""FQA event-overlap correction (P0 #7, E59 [S1216-FQEVENT] + [S1216-FQEVENT-OK], Hans 12/16 18:45 KST "군집 부트스트랩+순열, 5개 비교"; CPU only, stored results; NEW file; implementation thread 12/16; descriptive, no threshold).
Metric: R1 matched binding at exposure 128 PER FACT (the per-fact term of the world-level definition used so far: gold change of question f minus the mean change of f's place where it is an exposed wrong candidate of another question; arm - W0). The world-level value = mean over the 16 facts (reproduces the stored / recorded world values).
Unit: the 36 EVENTS of the read facts of worlds 211..218 (facts[i]['event'] of the world file, fact id i). Event value of a comparison A - B = mean over the worlds in which the event is a read fact of (bind_A - bind_B) of that fact.
Statistics fixed BEFORE the results (12/16): event cluster bootstrap = resample the 36 events with replacement, mean of the event values, B = 10000 resamples, percentile 95 % CI; event sign-flip permutation = flip the sign of every event value independently, two-sided p = share of |mean| >= |observed mean|, 100000 random flip patterns (2^36 cannot be enumerated); one numpy Generator seeded 20261216 per comparison (reset for every comparison, so each line is reproducible alone). Next to it the world-level values as reported so far: mean over the 8 worlds, t-CI, same-sign count, exact sign-flip p (2^8 patterns), leave-one-world-out range.
Comparisons: ISO1 - NAT, V3F - V2F, V2F - NAT, V2S - V2F, ISO1 - V2S. E2E: jobs 1380 (V0F = NAT, V2F, V3F: fq_e2e_pod/fq_e2e/grid_s<w>.json; ISO1: cbo_s<w>.json) and 1382 (V2S: fq_e2e_v2s/grid_s<w>.json), R1 = W0_R1 + dS1 at '128'. Qwen: job 1381 (exp09_qwen_ttt/fq_qwen_pod/fq_qwen/e59qg_<arm>_s<w>.json, context 'sqs' = the 1379 main R1, W0 file e59qg_W0_s<w>.json; no V2S). Job 1391 (FQA context dependence) is added with --fqctx DIR when it is done (same unit and statistics per read context).
  python3 e59_fq_eventclust.py [--out FILE] [--fqctx experiments/exp07_write_ladder/fqctx]"""
import sys,os,json,random,itertools,hashlib,collections
import numpy as np
from scipy import stats
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));J=lambda *p:os.path.join(ROOT,*p)
WL=list(range(211,219));B=10000;NPERM=100000;SEED=20261216
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;OUT=g('--out');FQCTX=g('--fqctx')
L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def load(p):p=J(p);SRC[os.path.relpath(p,ROOT)]=hashlib.md5(open(p,'rb').read()).hexdigest();return json.load(open(p))
EV={w:[x['event'] for x in load(f'experiments/exp07_write_ladder/fq/worlds_web/e2e/fq_{w-10}_cap3_VAR_w0.json')['facts']] for w in WL}
def cands(label):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{label}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def perfact(d,cf):
    d=np.asarray(d,float)[:16];return np.asarray([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
def e2e_bind():
    out={}
    for w in WL:
        gj=load(f'experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/grid_s{w}.json');cj=load(f'experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/cbo_s{w}.json');vj=load(f'experiments/exp07_write_ladder/fq_e2e_v2s/grid_s{w}.json');cf=cands(w)
        out[('NAT',w)]=perfact(gj['arms']['V0F']['reads']['128']['dS1'],cf)
        for arm,src in (('V2F',gj),('V3F',gj),('ISO1',cj),('V2S',vj)):out[(arm,w)]=perfact(src['arms'][arm]['reads']['128']['dS1'],cf)
    return out
def qwen_bind():
    out={};D='experiments/exp09_qwen_ttt/fq_qwen_pod/fq_qwen'
    for w in WL:
        W0=np.asarray(load(f'{D}/e59qg_W0_s{w}.json')['reads']['128']['sqs'],float)
        for arm in ('NAT','V2F','V3F','ISO1'):
            r=load(f'{D}/e59qg_{arm}_s{w}.json');cf=r['meta']['cand_fact'];assert [c[:12] for c in cf]==cands(w),'Qwen candidate lists differ from the kvpos2 rule'
            out[(arm,w)]=perfact(np.asarray(r['reads']['128']['sqs'],float)-W0,cf)
    return out
def world_stats(x):
    x=np.asarray(x,float);n=len(x);m=x.mean();h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);s=int(max((x>0).sum(),(x<0).sum()))
    fl=np.array(list(itertools.product([1,-1],repeat=n)));p=float((np.abs((fl*x).mean(1))>=abs(m)-1e-12).mean());loo=[np.delete(x,i).mean() for i in range(n)]
    return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {s}/{n} p={p:.4f} loo[{min(loo):.3f},{max(loo):.3f}]'
def event_stats(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();rng=np.random.default_rng(SEED)
    bs=v[rng.integers(0,n,size=(B,n))].mean(1);lo,hi=np.percentile(bs,[2.5,97.5])
    fl=rng.choice([-1.0,1.0],size=(NPERM,n));p=float((np.abs((fl*v).mean(1))>=abs(m)-1e-12).mean());s=int(max((v>0).sum(),(v<0).sum()))
    return m,lo,hi,s,n,p
def report(name,BD,comps):
    pr(f'\n== {name}: R1 matched binding e128. Columns: WORLD level (n = 8 worlds: mean [t-CI] same-sign p(exact sign flip) leave-one-out) || EVENT level (n = 36 events: mean [cluster-bootstrap 95 % CI, B = {B}] same-sign/n p(sign flip, {NPERM} random patterns), seed {SEED})')
    pr('  levels per arm (world mean / event mean): '+' | '.join(f'{arm} {np.mean([BD[(arm,w)].mean() for w in WL]):.3f} / {np.mean([np.mean([BD[(arm,w)][EV[w].index(e)] for w in WL if e in EV[w]]) for e in sorted({e for w in WL for e in EV[w]})]):.3f}' for arm in sorted({k[0] for k in BD})))
    evs=sorted({e for w in WL for e in EV[w]});detail={}
    for A,Bm in comps:
        if (A,WL[0]) not in BD or (Bm,WL[0]) not in BD:continue
        wl=[(BD[(A,w)]-BD[(Bm,w)]).mean() for w in WL]
        ev=[np.mean([BD[(A,w)][EV[w].index(e)]-BD[(Bm,w)][EV[w].index(e)] for w in WL if e in EV[w]]) for e in evs]
        m,lo,hi,s,n,p=event_stats(ev);detail[f'{A}-{Bm}']=ev
        pr(f'  {A+" - "+Bm:12s} WORLD {world_stats(wl)} || EVENT {m:7.3f} [{lo:6.3f},{hi:6.3f}] {s}/{n} p={p:.5f}')
    nw=[sum(e in EV[w] for w in WL) for e in evs]
    pr('  event values (worlds per event in brackets): event | '+' | '.join(detail))
    for i,e in enumerate(evs):pr(f'    {e} [{nw[i]}] | '+' | '.join(f'{detail[k][i]:7.3f}' for k in detail))
    pr('  event values by worlds per event (mean of the comparison over the events with that count): '+'; '.join(f'{k}: '+', '.join(f'{c} {np.mean([detail[k][i] for i in range(len(evs)) if nw[i]==c]):.3f}' for c in sorted(set(nw))) for k in detail))
_E={e for w in WL for e in EV[w]};pr(f'FQA event-cluster analysis, worlds {WL}; events {len(_E)}; worlds per event -> number of events {dict(sorted(collections.Counter(sum(e in EV[w] for w in WL) for e in _E).items()))}')
COMPS=(('ISO1','NAT'),('V3F','V2F'),('V2F','NAT'),('V2S','V2F'),('ISO1','V2S'))
report('E2E (jobs 1380 / 1382)',e2e_bind(),COMPS)
report('Qwen3-4B (job 1381, R1 context sqs; no V2S)',qwen_bind(),COMPS)
if FQCTX:
    pr('\n== job 1391 (fqctx): same unit and statistics per read context')
    R={w:load(f'{FQCTX}/fqctx_s{w}.json') for w in WL if os.path.exists(J(FQCTX,f'fqctx_s{w}.json'))}
    if len(R)==len(WL):
        for ctx in ('WEB','R1','R8c','R8b','X3'):
            BD={}
            for w in WL:
                for arm,key in (('NAT','V0F'),('V2F','V2F'),('V3F','V3F'),('ISO1','ISO1'),('V2S','V2S')):
                    BD[(arm,w)]=perfact(np.asarray(R[w]['arms'][key]['cand'][ctx],float)-np.asarray(R[w]['W0']['cand'][ctx],float),cands(w))
            report(f'1391 context {ctx}',BD,COMPS)
        # context-comparison columns of e59_fqctx_analyze.py (U12 names B = V3F / R8b, O = V2F / R8c; other contrasts), per fact, then the same event / world statistics
        PC={'WEB':None,'R1':None,'R8c':'P2','R8b':'P2b','X3':'P2x_X3'};AK={'NAT':'V0F','V2F':'V2F','V3F':'V3F','ISO1':'ISO1','V2S':'V2S'}
        def fb(arm,ctx,w):return perfact(np.asarray(R[w]['arms'][AK[arm]]['cand'][ctx],float)-np.asarray(R[w]['W0']['cand'][ctx],float),cands(w))
        def fp(arm,ctx,w):
            r=R[w];pr_=r['pairs']
            if PC[ctx] is None:
                S=np.asarray(r['arms'][AK[arm]]['cand'][ctx]);Z=np.asarray(r['W0']['cand'][ctx]);x=np.asarray([[S[f_,0],S[f_,j]] for f_,j,_ in pr_]);y=np.asarray([[Z[f_,0],Z[f_,j]] for f_,j,_ in pr_])
            else:x=np.asarray(r['arms'][AK[arm]]['pair'][PC[ctx]]);y=np.asarray(r['W0']['pair'][PC[ctx]])
            dd=(x[:,0]-x[:,1])-(y[:,0]-y[:,1]);return np.asarray([dd[[i for i,(f_,_,_) in enumerate(pr_) if f_==q]].mean() for q in range(16)])
        evs=sorted({e for w in WL for e in EV[w]})
        def both(lab,fn):
            wl=[fn(w).mean() for w in WL];ev=[np.mean([fn(w)[EV[w].index(e)] for w in WL if e in EV[w]]) for e in evs];m,lo,hi,s_,n_,p=event_stats(ev)
            pr(f'  {lab:46s} WORLD {world_stats(wl)} || EVENT {m:7.3f} [{lo:6.3f},{hi:6.3f}] {s_}/{n_} p={p:.5f}')
        for met,F in (('matched binding',fb),('pair D - W0',fp)):
            pr(f'\n== 1391 context-comparison columns, {met} (U12 names B = V3F / R8b, O = V2F / R8c)')
            X=lambda a_,c_:(lambda w:F(a_,c_,w))
            both('read O: B(O,O)-B(O,B)',lambda w:F('V2F','R8c',w)-F('V2F','R8b',w));both('read B: B(B,B)-B(B,O)',lambda w:F('V3F','R8b',w)-F('V3F','R8c',w))
            both('write@O: B(O,O)-B(B,O)',lambda w:F('V2F','R8c',w)-F('V3F','R8c',w));both('write@B: B(B,B)-B(O,B)',lambda w:F('V3F','R8b',w)-F('V2F','R8b',w))
            both('C6 interaction',lambda w:F('V2F','R8c',w)-F('V2F','R8b',w)+F('V3F','R8b',w)-F('V3F','R8c',w));both('C4 {B,O}: diagonal - off-diagonal',lambda w:(F('V2F','R8c',w)+F('V3F','R8b',w)-F('V2F','R8b',w)-F('V3F','R8c',w))/2)
            both('entity information V2F: R8c - X3',lambda w:F('V2F','R8c',w)-F('V2F','X3',w));both('entity information V2F: X3 - R8b',lambda w:F('V2F','X3',w)-F('V2F','R8b',w))
            both('V3F: R8b - WEB',lambda w:F('V3F','R8b',w)-F('V3F','WEB',w));both('V3F: R8b - R1',lambda w:F('V3F','R8b',w)-F('V3F','R1',w));both('V2F: R8c - R1',lambda w:F('V2F','R8c',w)-F('V2F','R1',w))
    else:pr(f'  fqctx files present for {sorted(R)} only: skipped')
pr('\n== sources (md5)');[pr(f'  {k} {v}') for k,v in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
