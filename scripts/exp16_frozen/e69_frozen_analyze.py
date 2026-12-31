"""Frozen-weight positive control analysis (Hans 12/31 13:45 + 14:35 KST; CPU; NEW file; implementation thread 12/31; descriptive).
Inputs: e69_frozen_run.py outputs (<model>_<ds>_s<seed>.json; E2E W0 outputs in the same format). Per model, dataset, format (BindBench: R1 all frames + R1 per frame 0/1/2, EX, PN, PO; FQA: R1, EXid (identifiable Exact), EXall, PA) and context (C0 no context, C1 facts only, C1f facts only at the end of a 1024-token filler context (the E2E C1 condition), C2 last window):
  per fact p the score vectors of the fact's queries in the format are averaged (rows of the fact), then matched binding(M) = M[p, gold] - mean over the facts q that carry p as an exposed wrong candidate of M[q, p's slot] (cand_fact of the file), absolute (M = S) and context effect (M = S - S_C0 of the same model and query; E2E: S_C0e, the no-context read with the same row geometry as C1f / C2; E2E C0 = the 1420 N read with 48 filler tokens, shown for reference); familiarity vs C0 = mean d over the 11 exposed wrong - mean d over the 4 never exposed; top-1 and rank (1..12) among the 12 exposed candidates per row, averaged over the fact's rows.
Units: world (n 8 per dataset); paired context effects C1 - C0, C2 - C0 per world: mean [95 % t-CI] same-sign/n. Splits: EX rows whose source sentence is / is not inside the C2 window (and inside C1); the C2 annotation of every query (fact sentences in the window, gold string in the window, tokens since the latest sentence) summarised.
  python3 e69_frozen_analyze.py --dir D[,D2] [--models llama,qwen,mistral,e2e] [--out FILE]"""
import sys,os,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
DIRS=g('--dir').split(',');MODELS=g('--models','e2e,llama,qwen,mistral').split(',');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def bind(M,cf):
    v=[]
    for p in range(16):
        if not np.isfinite(M[p,0]):continue
        o=[M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12] and np.isfinite(M[q,0])]
        if o:v.append(M[p,0]-np.mean(o))
    return float(np.mean(v)) if v else np.nan
def fmts(ds):
    if ds=='bb':return {'R1':lambda q:q['fmt']=='R1','R1f0':lambda q:q['fmt']=='R1' and q['frame']==0,'R1f1':lambda q:q['fmt']=='R1' and q['frame']==1,'R1f2':lambda q:q['fmt']=='R1' and q['frame']==2,'EX':lambda q:q['fmt']=='EX','EX_srcInC2':lambda q:q['fmt']=='EX' and q['ann']['c2_exact_source_in_window'],'EX_srcNotInC2':lambda q:q['fmt']=='EX' and not q['ann']['c2_exact_source_in_window'],'PN':lambda q:q['fmt']=='PN','PO':lambda q:q['fmt']=='PO'}
    return {'R1':lambda q:q['fmt']=='R1','EXid':lambda q:q['fmt']=='EX' and q['ident'],'EXall':lambda q:q['fmt']=='EX','EX_srcInC2':lambda q:q['fmt']=='EX' and q['ann']['c2_exact_source_in_window'],'EX_srcNotInC2':lambda q:q['fmt']=='EX' and not q['ann']['c2_exact_source_in_window'],'PA':lambda q:q['fmt']=='PA'}
def meas(J,fm_pred,cn,base):
    qs=J['queries'];cf=J['cand_fact'];S=np.asarray(J['scores'][cn],float);Z=np.asarray(J['scores'][base],float)
    idx=[[i for i,q in enumerate(qs) if q['fact']==p and fm_pred(q)] for p in range(16)]
    if sum(map(len,idx))==0:return None
    Sb=np.full((16,16),np.nan);Db=np.full((16,16),np.nan)
    for p in range(16):
        if idx[p]:Sb[p]=S[idx[p]].mean(0);Db[p]=(S[idx[p]]-Z[idx[p]]).mean(0)
    rows=[i for p in range(16) for i in idx[p]]
    t1=np.mean([float(S[i,:12].argmax()==0) for i in rows]);rk=np.mean([1+(S[i,1:12]>S[i,0]).sum() for i in rows]);fam=np.nanmean([Db[p,1:12].mean()-Db[p,12:].mean() for p in range(16) if idx[p]])
    return dict(bind_abs=bind(Sb,cf),bind_vsC0=bind(Db,cf),top1=t1,rank=rk,fam_vsC0=fam,n_rows=len(rows))
R=collections.defaultdict(dict)
for d_ in DIRS:
    for f in sorted(glob.glob(f'{d_}/*_s*.json')):
        J=json.load(open(f))
        if 'scores' in J and 'model' in J and J['model'] in MODELS:R[(J['model'],J['dataset'])][J['seed']]=J
pr('Frozen-weight positive control (no update): contexts C0 = no context (BOS only; E2E baseline C0e), C1 = facts only (one training sentence of each of the 16 read facts, random order; HF only), C1f = the same at the end of a 1024-token filler context (all models), C2 = last 8 chunks of the E2E stream (each model its native attention; Mistral sliding window 4096); same text, facts and candidates for every model of a world; units = worlds (n 8 per dataset); top-1 / rank among the 12 exposed candidates (chance top-1 1/12, rank 6.5); binding absolute and vs C0 of the same model.')
for (m,ds),D in sorted(R.items()):
    J0=next(iter(D.values()));pr(f'\n################ {m} x {"BindBench" if ds=="bb" else "FictionalQA"}: worlds {sorted(D)}; context tokens '+', '.join(f'{c} {np.mean([J["contexts"][c]["tokens"] for J in D.values() if c in J.get("contexts",{})]):.0f}' for c in ('C0','C0e','C1','C1f','C2') if all(c in J.get('contexts',{}) for J in D.values()))+f'; native {J0.get("native")}')
    A=[q['ann'] for J in D.values() for q in J['queries']];ex=[q['ann'] for J in D.values() for q in J['queries'] if q['fmt']=='EX']
    pr(f'  C2 window content: queries whose fact has a sentence in the window {sum(x["c2_fact_sentences"]>0 for x in A)}/{len(A)} (sentences per fact mean {np.mean([x["c2_fact_sentences"] for x in A]):.1f}); gold string in the window {sum(x["c2_gold_in_window"] for x in A)}/{len(A)}; tokens from the window end to the latest sentence of the fact mean {np.mean([x["c2_tokens_since_latest"] for x in A if x["c2_tokens_since_latest"] is not None]):.0f}; Exact source sentence in C2 {sum(bool(x["c2_exact_source_in_window"]) for x in ex)}/{len(ex)}, in C1 {sum(bool(x["c1_is_exact_source"]) for x in ex)}/{len(ex)}')
    for fm,pred in fmts(ds).items():
        CT=('C0','C0e','C1f','C2') if m=='e2e' else ('C0','C1','C1f','C2');BASE='C0e' if m=='e2e' else 'C0'
        V={c:[meas(J,pred,c,BASE) if c in J['scores'] and BASE in J['scores'] else None for J in D.values()] for c in CT}
        if all(x is None for x in V[BASE]):continue
        pr(f'  -- {fm} (rows per world {np.mean([x["n_rows"] for x in V[BASE] if x]):.0f}; baseline {BASE})')
        for c in CT:
            v=[x for x in V[c] if x]
            if not v:continue
            pr(f'     {c}: bind abs {ci([x["bind_abs"] for x in v])} | top-1 {ci([x["top1"] for x in v])} | rank {ci([x["rank"] for x in v])}'+(f' | bind vs {BASE} {ci([x["bind_vsC0"] for x in v])} | fam vs {BASE} {ci([x["fam_vsC0"] for x in v])}' if c!=BASE else ''))
        for c in [x for x in CT if x not in ('C0','C0e')]:
            pairs=[(x,y) for x,y in zip(V[c],V[BASE]) if x and y]
            if pairs:pr(f'     {c}-{BASE} paired: top-1 {ci([x["top1"]-y["top1"] for x,y in pairs])} | rank {ci([x["rank"]-y["rank"] for x,y in pairs])} | bind abs {ci([x["bind_abs"]-y["bind_abs"] for x,y in pairs])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
