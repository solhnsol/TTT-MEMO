"""FQA factor analysis: what separates FQA from U12 in the R1 matched binding ladder (CPU only; NEW file; queue thread 12/07; Hans 12/07 'server CPU analysis'; descriptive, main metric unchanged).
First hypothesis: the 16 candidates of a question mix answer kinds (who / where / what), so the margin contains 'guess the kind'. Kind = wh-word of the dataset question (who -> P, where -> L, what/which/whose -> T). Variants of the matched binding at e128 (R1 'sqs' for Qwen, W0_R1 + dS1 for E2E):
  all   = the analyzer's definition (control = the same fact seen as a wrong candidate of any other question)
  same  = control only from questions of the SAME kind as the fact (distractor of the same kind)
  diff  = control only from questions of ANOTHER kind
  (all three on the facts that have both a same-kind and a different-kind control, so the facts are identical)
  within= d[q,gold] - mean d[q, wrong candidates of the same kind] (no control; change vs W0)
Also: per-fact gap distribution (ISO1 - V2F / V3F), kind mix, candidate token counts, W0 familiarity of the gold.
  python fq_kind_analyze.py [--e2e DIR] [--qwen DIR] [--e 128]"""
import sys,json,os,random
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df);spear=lambda x,y:stats.spearmanr(x,y)[0]
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
    spear=lambda x,y:np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1]
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
ROOT='/home/solhnsol/workspace/TTT-MEMO/experiments/'
E2E=g('--e2e',ROOT+'exp07_write_ladder/fq_e2e_pod/fq_e2e');QW=g('--qwen',ROOT+'exp09_qwen_ttt/fq_qwen_pod/fq_qwen');EX=str(g('--e','128'))
SEEDS=list(range(211,219));WD=ROOT+'exp07_write_ladder/fq/worlds_web/e2e/'
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
L=lambda p:json.load(open(p)) if os.path.exists(p) else None
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def kind(q):
    w=q.replace('Question:','').strip().split()[0].lower();return 'P' if w=='who' else 'L' if w=='where' else 'T'
WORLD={s:L(WD+f'fq_{s-10}_cap3_VAR_w0.json') for s in SEEDS}
KIND={s:[kind(f['question']) for f in WORLD[s]['facts'][:16]] for s in SEEDS}
GOLD={s:[f['gold'] for f in WORLD[s]['facts'][:16]] for s in SEEDS}
def variants(d,cf,kd):
    out={k:np.full(16,np.nan) for k in ('all','same','diff','within','gold')}
    for f in range(16):
        qs=[q for q in range(16) if q!=f and f in cf[q][1:12]]
        ctl=lambda sel:[d[q,cf[q].index(f)] for q in sel]
        sm=[q for q in qs if kd[q]==kd[f]];df=[q for q in qs if kd[q]!=kd[f]]
        out['gold'][f]=d[f,0]
        if qs:out['all'][f]=d[f,0]-np.mean(ctl(qs))
        if sm:out['same'][f]=d[f,0]-np.mean(ctl(sm))
        if df:out['diff'][f]=d[f,0]-np.mean(ctl(df))
        sw=[j for j in range(1,12) if kd[cf[f][j]]==kd[f]]
        if sw:out['within'][f]=d[f,0]-np.mean([d[f,j] for j in sw])
    return out
def load(model):
    S={};W={}
    for s in SEEDS:
        if model=='E2E':
            gr=L(f'{E2E}/grid_s{s}.json');cb=L(f'{E2E}/cbo_s{s}.json')
            W[s]=np.asarray(gr['W0_R1'],float)
            for arm,src,key in (('NAT',gr,'V0F'),('V2F',gr,'V2F'),('V3F',gr,'V3F'),('ISO1',cb,'ISO1')):
                S.setdefault(arm,{})[s]=np.asarray(src['W0_R1'],float)+np.asarray(src['arms'][key]['reads'][EX]['dS1'],float)
        else:
            w=L(f'{QW}/e59qg_W0_s{s}.json');W[s]=np.asarray(w['reads'][EX]['sqs'],float)[:16]
            for arm in ('NAT','V2F','V3F','ISO1'):
                S.setdefault(arm,{})[s]=np.asarray(L(f'{QW}/e59qg_{arm}_s{s}.json')['reads'][EX]['sqs'],float)[:16]
    return S,W
print(f'FQA factor analysis, e{EX}; kind = wh-word of the question: who (P) / where (L) / what-which-whose (T)')
print('kind mix per world (P/L/T):',' '.join(f'{s}:{KIND[s].count("P")}/{KIND[s].count("L")}/{KIND[s].count("T")}' for s in SEEDS))
nt=set()
for s in SEEDS:
    r=L(f'{QW}/e59qg_NAT_s{s}.json');nt|={x for row in r['meta']['n_tok'] for x in row}
print('candidate token counts (Qwen n_tok, all items):',sorted(nt),'| E2E: 3 tokens (fq_e2e selftest asserts the set {3})')
frac=[]
for s in SEEDS:
    cf=cands(s);frac+=[np.mean([KIND[s][c]==KIND[s][q] for c in cf[q][1:12]]) for q in range(16)]
print(f'share of the 11 exposed wrong candidates with the SAME kind as the gold: mean {np.mean(frac):.3f}')
for model in ('E2E','Qwen'):
    S,W=load(model)
    print(f'\n######## {model} ########')
    V={arm:{s:variants(S[arm][s]-W[s],cands(s),KIND[s]) for s in SEEDS} for arm in S}
    ok={s:~np.isnan(V['ISO1'][s]['same'])&~np.isnan(V['ISO1'][s]['diff'])&~np.isnan(V['ISO1'][s]['all']) for s in SEEDS}
    print('facts with a same-kind AND a different-kind control (used for all/same/diff): '+' '.join(f'{s}:{ok[s].sum()}' for s in SEEDS)+' (of 16)')
    def seedval(arm,var):
        out=[]
        for s in SEEDS:
            x=V[arm][s][var].copy();m=ok[s] if var in('all','same','diff') else ~np.isnan(x);x=x[m];out.append(np.mean(x) if len(x) else np.nan)
        return np.array(out)
    for var,nm in (('all','all controls (analyzer definition, on these facts)'),('same','same-kind controls only'),('diff','different-kind controls only'),('within','within-question: gold change - same-kind exposed wrong change (no control)')):
        print(f'== matched binding / margin, variant: {nm}')
        print('  levels: '+' | '.join(f'{arm} {tci(seedval(arm,var))}' for arm in ('NAT','V2F','V3F','ISO1')))
        print('  diffs : '+' | '.join(f'{x}-{y} {tci(seedval(x,var)-seedval(y,var))}' for x,y in (('ISO1','NAT'),('V2F','NAT'),('V3F','NAT'),('V3F','V2F'),('ISO1','V2F'),('ISO1','V3F'))))
    for y in ('V2F','V3F'):
        for var in ('all','same','diff','within'):
            m=np.nanmean(seedval('ISO1',var)-seedval(y,var));base=np.nanmean(seedval('ISO1',var)-seedval('NAT',var))
            print(f'  gap ISO1-{y} / gap ISO1-NAT ({var}): {m/base:.3f}')
    print('== top-1 among {gold + same-kind exposed wrong} (secondary; level)')
    def acc_same(arm):
        o=[]
        for s in SEEDS:
            cf=cands(s);r=[]
            for q in range(16):
                idx=[0]+[j for j in range(1,12) if KIND[s][cf[q][j]]==KIND[s][q]]
                if len(idx)>1:r.append(float(np.argmax(S[arm][s][q][idx])==0))
            o.append(np.mean(r))
        return np.array(o)
    print('  '+' | '.join(f'{arm} {tci(acc_same(arm))}' for arm in ('NAT','V2F','V3F','ISO1')))
    print('== per-fact gap distribution (variant all; pooled (seed,fact) units with a control)')
    for y in ('V2F','V3F'):
        gp=[];kd=[];wg=[];wm=[];ln=[]
        for s in SEEDS:
            v=V['ISO1'][s]['all']-V[y][s]['all'];W0=W[s]
            for f in range(16):
                if np.isnan(v[f]):continue
                gp.append(v[f]);kd.append(KIND[s][f]);wg.append(W0[f,0]);wm.append(W0[f,0]-W0[f,1:12].max());ln.append(len(GOLD[s][f]))
        gp=np.array(gp);kd=np.array(kd);o=np.sort(gp)[::-1];tot=gp.sum()
        print(f'  ISO1-{y}: n={len(gp)} mean {gp.mean():.3f} median {np.median(gp):.3f} share>0 {np.mean(gp>0):.2f} | top10% units carry {o[:max(1,len(o)//10)].sum()/tot:.2f} of the total gap, top25% {o[:len(o)//4].sum()/tot:.2f} | by kind: '+' '.join(f'{k}: n={np.sum(kd==k)} mean {gp[kd==k].mean():.3f}' for k in 'PLT'))
        print(f'      Spearman(gap, W0 gold score) {spear(gp,wg):.3f} | (gap, W0 gold - best wrong) {spear(gp,wm):.3f} | (gap, gold string length) {spear(gp,ln):.3f}')
    print('== by kind of the fact (variant all, mean over units): binding level')
    for k in 'PLT':
        row=[]
        for arm in ('NAT','V2F','V3F','ISO1'):
            vals=[V[arm][s]['all'][f] for s in SEEDS for f in range(16) if KIND[s][f]==k and not np.isnan(V[arm][s]['all'][f])]
            row.append(f'{arm} {np.mean(vals):.3f} (n={len(vals)})')
        print(f'  kind {k}: '+' | '.join(row))
