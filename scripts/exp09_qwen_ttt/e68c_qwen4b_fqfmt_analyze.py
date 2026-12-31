"""Qwen3-4B FQA format cross analysis = e66_fqfmt_analyze.py COPIED (NEW file, 12/31 implementation thread; Hans 12/31 13:26 KST) with the inputs of e68c_qwen4b_fqfmt.py (qwen4b_fqfmt_s<world>.json, context out = BOS + 8192-token SQuAD tail, the stored Qwen R1 context, NOT the E2E context H; scores[arm]['out']); measures, units and contrasts unchanged. Header lines below are the E2E original.
Analysis of the FQA evaluation-format sensitivity (job 1426 'fqfmt', e66_fqfmt.py; Hans 12/29 22:28 + 23:00 KST; CPU; NEW file; EXPLORATORY evaluation-format analysis, the stored R1 results and the pre-specified verdicts are untouched).
Formats: R1 (stored dataset question), EXid (Exact, rows whose prefix alone identifies the relation: ident True), EXall (all 4 Exact rows per fact), PA (Paraphrase, 4 of 5 per relation). Per fact p and format the rows of that fact are averaged: d = S - W0 of the SAME query (W0 scored in every format), matched Binding(p) = d[p, gold] - mean over the other facts q that carry p as an exposed wrong candidate of d[q, candidate p] (same definition as e64 / the stored R1 analysis), familiarity = mean d over the 11 exposed wrong - mean d over the 4 never exposed, top-1 / rank over the 12 exposed candidates, answer NLL = -S[gold]; facts without a row of a format (EXid: facts with no identifiable prefix) drop out of that format.
UNITS (all three are printed for every number; mean [95 % t-CI] same-sign/units):
  world = seed (n 8, primary: the worlds share events, so facts are not independent) | event = the 36 distinct events, facts of the same event pooled over worlds (cluster sensitivity) | w/o 215,216 = world units without worlds 215 and 216 (n 6).
Contrasts are computed per fact first (format A - format B, arm - NAT, interaction (arm - NAT)[format] - (arm - NAT)[R1]) and then aggregated.
  python3 e66_fqfmt_analyze.py --dir D [--seeds 211,...] [--out FILE] | --selftest"""
import sys,json,os,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '   -   '
    m=v.mean()
    if n<2:return f'{m:7.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
FMT={'R1':lambda q:q['fmt']=='R1','EXid':lambda q:q['fmt']=='EX' and q['ident'],'EXall':lambda q:q['fmt']=='EX','PA':lambda q:q['fmt']=='PA'}
MEAS=['bind','bind_abs','fam','top1','rank','answer','within','d_within']
def perfact(Sb,Wb,cf):
    """Sb, Wb: (16 facts, 16 candidates) per-fact mean scores (NaN rows = no query); returns per-fact measures (NaN where undefined)"""
    D=Sb-Wb;out={k:np.full(16,np.nan) for k in MEAS}
    for p in range(16):
        if np.isnan(D[p]).any():continue
        qs=[q for q in range(16) if q!=p and p in cf[q][1:12] and not np.isnan(D[q]).any()]
        if not qs:continue
        out['bind'][p]=D[p,0]-np.mean([D[q,cf[q].index(p)] for q in qs]);out['bind_abs'][p]=Sb[p,0]-np.mean([Sb[q,cf[q].index(p)] for q in qs])
        out['fam'][p]=D[p,1:12].mean()-D[p,12:16].mean();out['answer'][p]=-Sb[p,0];out['within'][p]=lse(Sb[p,:12])-Sb[p,0];out['d_within'][p]=out['within'][p]-(lse(Wb[p,:12])-Wb[p,0])
    return out
def load(D,seeds):
    R={}
    for s in seeds:
        p=f'{D}/qwen4b_fqfmt_s{s}.json'
        if os.path.exists(p):
            J=json.load(open(p));J['scores']={k:(v['out'] if isinstance(v,dict) else v) for k,v in J['scores'].items()}
            for k,v in J.get('sources',{}).items():
                if isinstance(v,dict) and 'r1own_vs_stored_out_maxabs' in v:v['r1orig_vs_stored_dS1_maxabs']=v['r1own_vs_stored_out_maxabs']
            R[s]=J
    return R
def build(R):
    """V[(arm,fmt)] = dict measure -> (n_seeds,16) arrays; top1 / rank are returned as per-fact mean over the rows of the fact (and W0 value in top1_W0 / rank_W0)"""
    V={};EV={};seeds=sorted(R)
    for si,s in enumerate(seeds):
        J=R[s];qs=J['queries'];cf=J['cand_fact'];EV[s]=[None]*16
        for q in qs:EV[s][q['fact']]=q['event']
        W=np.asarray(J['scores']['W0'],float)
        for arm,sc in J['scores'].items():
            S=np.asarray(sc,float)
            for fm,pred in FMT.items():
                idx=[[i for i,q in enumerate(qs) if q['fact']==p and pred(q)] for p in range(16)]
                Sb=np.full((16,16),np.nan);Wb=np.full((16,16),np.nan)
                for p in range(16):
                    if idx[p]:Sb[p]=S[idx[p]].mean(0);Wb[p]=W[idx[p]].mean(0)
                m=perfact(Sb,Wb,cf);m['top1']=np.array([np.mean([float(S[i][:12].argmax()==0) for i in idx[p]]) if idx[p] else np.nan for p in range(16)]);m['top1_W0']=np.array([np.mean([float(W[i][:12].argmax()==0) for i in idx[p]]) if idx[p] else np.nan for p in range(16)])
                m['rank']=np.array([np.mean([1+(S[i][1:12]>S[i][0]).sum() for i in idx[p]]) if idx[p] else np.nan for p in range(16)]);m['rank_W0']=np.array([np.mean([1+(W[i][1:12]>W[i][0]).sum() for i in idx[p]]) if idx[p] else np.nan for p in range(16)]);m['d_rank']=m['rank']-m['rank_W0']
                m['d_top1']=m['top1']-m['top1_W0'];m['n_rows']=np.array([len(idx[p]) for p in range(16)],float)
                d=V.setdefault((arm,fm),{});[d.setdefault(k,np.full((len(seeds),16),np.nan)).__setitem__(si,v) for k,v in m.items()]
    return V,EV,seeds
def units(X,seeds,EV,mode):
    """X (n_seeds,16) per-fact values -> list of unit values"""
    if mode=='world':return [np.nanmean(X[i]) if np.isfinite(X[i]).any() else np.nan for i in range(len(seeds))]
    if mode=='noXX':return [np.nanmean(X[i]) if np.isfinite(X[i]).any() else np.nan for i,s in enumerate(seeds) if s not in (215,216)]
    ev=collections.defaultdict(list)
    for i,s in enumerate(seeds):
        for p in range(16):
            if np.isfinite(X[i,p]):ev[EV[s][p]].append(X[i,p])
    return [float(np.mean(v)) for v in ev.values()]
MODES=[('world','world n'),('event','event n'),('noXX','w/o 215,216 n')]
def line(X,seeds,EV):return ' | '.join(f'{lab} {ci(units(X,seeds,EV,m))}' for m,lab in MODES)
def main(D,seeds,out):
    R=load(D,seeds)
    if not R:pr('no output');return
    V,EV,seeds=build(R);ARMS=sorted({a_ for a_,_ in V},key=lambda x:(x!='W0',x));ORD=['W0','NAT','ISO1','B768','B1024','B64','B256','B512','B2048','B4096','POWN','RANDM','OTHM','V2S','V2F'];ARMS=[x for x in ORD if x in ARMS]
    pr(f'Qwen3-4B FQA evaluation-format cross, saved final fast weights (job 1381), worlds {seeds}; context out (BOS + 8192-token SQuAD tail = the stored Qwen R1 context, full attention); 16 read facts x 16 candidates (12 exposed + 4 never) in every format; W0 scored per format. EXPLORATORY: the stored R1 results / pre-specified verdicts are unchanged.')
    miss=sorted({(s,arm) for s,J in R.items() for arm,v in J.get('sources',{}).items() if v=='missing'});pr('missing weights:',miss) if miss else None
    rep=[(s,arm,v['r1orig_vs_stored_dS1_maxabs']) for s,J in R.items() for arm,v in J.get('sources',{}).items() if isinstance(v,dict)]
    if rep:pr(f'stored R1 reproduction (R1 rows vs reads[128][out] of the source json): max abs {max(r[2] for r in rep):.4f} over {len(rep)} (world, arm); worst {max(rep,key=lambda r:r[2])}')
    nrows={fm:int(np.nansum(V[('NAT',fm)]['n_rows'])) if ('NAT',fm) in V else 0 for fm in FMT};nf={fm:int(np.isfinite(V[('NAT',fm)]['bind']).sum()) if ('NAT',fm) in V else 0 for fm in FMT}
    pr('rows per format (all worlds):',nrows,'| facts with a defined matched Binding:',nf)
    pr('\n==== 1. W0 format prior (absolute, no W0 correction): answer NLL, top-1, rank, matched Binding (abs) of the base model per format')
    for fm in FMT:
        d=V.get(('W0',fm))
        if d:pr(f'  {fm:6s}: answer {line(d["answer"],seeds,EV)}\n          top-1 {line(d["top1"],seeds,EV)} | bind_abs {line(d["bind_abs"],seeds,EV)}')
    pr('\n==== 2. Per arm and format: matched Binding (W0-corrected), familiarity, d top-1 vs W0, answer NLL')
    for arm in ARMS[1:]:
        for fm in FMT:
            d=V.get((arm,fm))
            if d:pr(f'  {arm:6s} {fm:6s}: bind {line(d["bind"],seeds,EV)}\n                  fam {line(d["fam"],seeds,EV)} | d top-1 {line(d["d_top1"],seeds,EV)} | rank {line(d["rank"],seeds,EV)}')
    pr('\n==== 3. Paired format differences within an arm (per fact, then aggregated): matched Binding and d top-1 vs W0')
    for arm in ARMS[1:]:
        for x,y in (('EXid','R1'),('EXall','R1'),('PA','R1'),('EXid','PA'),('EXall','PA'),('EXid','EXall')):
            if (arm,x) in V and (arm,y) in V:pr(f'  {arm:6s} {x}-{y}: bind {line(V[(arm,x)]["bind"]-V[(arm,y)]["bind"],seeds,EV)}\n                    d top-1 {line(V[(arm,x)]["d_top1"]-V[(arm,y)]["d_top1"],seeds,EV)}')
    pr('\n==== 4. Arm - NAT per format (improvement over NAT) and interaction (arm - NAT)[format] - (arm - NAT)[R1]')
    for arm in [x for x in ARMS if x not in ('W0','NAT')]:
        for fm in FMT:
            if (arm,fm) in V and ('NAT',fm) in V:
                dd=V[(arm,fm)]['bind']-V[('NAT',fm)]['bind'];s_=f'  {arm:6s}-NAT {fm:6s}: bind {line(dd,seeds,EV)}'
                if fm!='R1' and (arm,'R1') in V:s_+=f'\n                       interaction vs R1 {line(dd-(V[(arm,"R1")]["bind"]-V[("NAT","R1")]["bind"]),seeds,EV)}'
                pr(s_)
    pr('\n==== 5. Leave-one-world-out of the format difference (EXid - R1 and PA - R1 matched Binding, NAT and ISO1): world unit values')
    for arm in ('NAT','ISO1','B768','B1024'):
        for x in ('EXid','PA'):
            if (arm,x) in V and (arm,'R1') in V:
                X=V[(arm,x)]['bind']-V[(arm,'R1')]['bind'];u=units(X,seeds,EV,'world');pr(f'  {arm:5s} {x}-R1: per world '+' '.join(f'{s}:{v:+.2f}' for s,v in zip(seeds,u))+' | LOWO '+' '.join(f'-{s}:{np.nanmean(u[:i]+u[i+1:]):+.2f}' for i,s in enumerate(seeds)))
    pr('\n==== 6. Shared events: facts whose event also occurs in 215 or 216 vs not, per format (NAT, matched Binding, per-fact values pooled over worlds 211-214,217,218; event-level units)')
    ev216={e for s in (215,216) for e in EV.get(s,[])}
    for arm in ('NAT','ISO1'):
        for fm in FMT:
            if (arm,fm) not in V:continue
            X=V[(arm,fm)]['bind'];sh=np.array([[EV[s][p] in ev216 and s not in (215,216) for p in range(16)] for s in seeds]);ns=np.array([[EV[s][p] not in ev216 and s not in (215,216) for p in range(16)] for s in seeds])
            pr(f'  {arm:5s} {fm:6s}: event in 215/216 {ci(units(np.where(sh,X,np.nan),seeds,EV,"event"))} | event not in 215/216 {ci(units(np.where(ns,X,np.nan),seeds,EV,"event"))}')
    priority(V,EV,seeds,R)
    if out:open(out,'w').write('\n'.join(L)+'\n')
def ci2(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n<2:return '   -   '
    m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:+7.3f} [{m-h:+6.3f},{m+h:+6.3f}] +{int((v>0).sum())}/-{int((v<0).sum())} of {n}'
def priority(V,EV,seeds,R):
    """Hans 12/31 priority list. d_* = change vs W0 of the same rows; for every comparison A - B the per-fact difference is aggregated per world / event / w/o 215,216 (direction counts: worlds with + / with -)"""
    FM=[f for f in ('R1','EXid','EXall','PA') if ('NAT',f) in V];MS=[('bind','matched Binding'),('d_top1','d top-1 vs W0'),('d_rank','d rank vs W0 (lower = better)'),('d_within','d Within-set NLL vs W0 (lower = better)')]
    CMP=[('POWN','RANDM'),('POWN','OTHM'),('B768','NAT'),('B1024','NAT')]
    pr('\n==== 7. PRIORITY (Hans 12/31) EXPLORATORY: pre-specified R1 tests and their verdicts are unchanged; this block is an evaluation-format sensitivity analysis. A - B per fact, then world (n 8, primary) / event / w/o 215,216; "+k/-m of n" = units with positive / negative difference')
    for A,B in CMP:
        for fm in FM:
            if (A,fm) not in V or (B,fm) not in V:continue
            pr(f'  {A}-{B} {fm}:')
            for k,lab in MS:
                X=V[(A,fm)][k]-V[(B,fm)][k];pr(f'    {lab:34s} '+' | '.join(f'{l} {ci2(units(X,seeds,EV,m))}' for m,l in MODES))
    pr('\n==== 8. Intervention x format interaction: [(X - NAT)(format) - (X - NAT)(R1)], X = POWN, B768, B1024; format = PA (requested), EXid, EXall')
    for X_ in ('POWN','B768','B1024'):
        for fm in [f for f in ('PA','EXid','EXall') if f in FM]:
            if (X_,fm) not in V or (X_,'R1') not in V:continue
            pr(f'  ({X_}-NAT) x ({fm}-R1):')
            for k,lab in MS:
                Z=(V[(X_,fm)][k]-V[('NAT',fm)][k])-(V[(X_,'R1')][k]-V[('NAT','R1')][k]);pr(f'    {lab:34s} '+' | '.join(f'{l} {ci2(units(Z,seeds,EV,m))}' for m,l in MODES))
    pr('\n==== 9. Same-fact subset: only facts that have rows in R1, EXid and PA (facts without an identifiable Exact prefix dropped from every format); same comparisons, matched Binding / d top-1')
    mask=np.isfinite(V[('NAT','EXid')]['bind'])&np.isfinite(V[('NAT','R1')]['bind'])&np.isfinite(V[('NAT','PA')]['bind']) if all((('NAT',f) in V) for f in ('EXid','R1','PA')) else None
    if mask is not None:
        pr(f'  facts in the subset: {int(mask.sum())}/{mask.size} (per world {[int(x) for x in mask.sum(1)]})')
        for A,B in CMP:
            for fm in ('R1','EXid','PA'):
                if (A,fm) not in V or (B,fm) not in V:continue
                for k,lab in MS[:2]:
                    X=np.where(mask,V[(A,fm)][k]-V[(B,fm)][k],np.nan);pr(f'  {A}-{B} {fm:5s} {lab:16s} '+' | '.join(f'{l} {ci2(units(X,seeds,EV,m))}' for m,l in MODES))
        for X_ in ('POWN','B768','B1024'):
            if (X_,'PA') in V:
                Z=np.where(mask,(V[(X_,'PA')]['bind']-V[('NAT','PA')]['bind'])-(V[(X_,'R1')]['bind']-V[('NAT','R1')]['bind']),np.nan);pr(f'  ({X_}-NAT) x (PA-R1) bind, subset: '+' | '.join(f'{l} {ci2(units(Z,seeds,EV,m))}' for m,l in MODES))
    lexical(R)
def lexical(R):
    """lexical overlap of each format's prefixes with the training sentences (all anchors of the fact in the world)"""
    import re
    WD=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','experiments','exp07_write_ladder','fq','worlds_web','e2e');stop=set('question answer what who which did does the a an of in to is was for and by with on at as that this his her their it from be were are has had name s'.split())
    cw=lambda t:{w for w in re.findall(r"[a-z0-9]+",t.lower())}-stop
    def g4(t):
        w=re.findall(r"[a-z0-9']+",t.lower());return {tuple(w[i:i+4]) for i in range(len(w)-3)}
    acc=collections.defaultdict(lambda:collections.defaultdict(list))
    for s,J in R.items():
        INV={211+i:201+i for i in range(8)};W=json.load(open(f'{WD}/fq_{INV[s]}_cap3_VAR_w0.json'))
        for q in J['queries']:
            fa=W['facts'][q['fact']];an=[a['text'] for a in fa['anchors']];ua=set().union(*[cw(a) for a in an]);ug=set().union(*[g4(a) for a in an]);c=cw(q['prefix'])-cw(fa['gold']);gg=g4(q['prefix'])
            lab=q['fmt'] if q['fmt']!='EX' else ('EXid' if q['ident'] else 'EXnotid')
            acc[lab]['content words of the prefix found in some anchor of the fact (share)'].append(len(c&ua)/max(1,len(c)));acc[lab]['4-grams of the prefix found in some anchor (share)'].append(len(gg&ug)/max(1,len(gg)));acc[lab]['any shared 4-gram (share of queries)'].append(float(len(gg&ug)>0));acc[lab]['prefix content words'].append(len(c))
    pr('\n==== 10. Lexical overlap of the prefixes with the training sentences of the same fact (answer words excluded; mean over queries of all worlds)')
    for lab in ('R1','EXid','EXnotid','PA'):
        if lab in acc:pr(f'  {lab:8s} n {len(next(iter(acc[lab].values()))):4d}: '+' | '.join(f'{k} {np.mean(v):.3f}' for k,v in acc[lab].items()))
def selftest():
    import tempfile,random;rng=np.random.default_rng(0);T=tempfile.mkdtemp();seeds=list(range(211,219))
    for s in seeds:
        cf=[]
        for f in range(16):
            r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);cf.append([f]+oth[:11])
        qs=[]
        for f in range(16):
            qs.append(dict(fact=f,fmt='R1',ident=True,prefix='q',event=f'e{(f+s)%20}'))
            for k in range(4):qs.append(dict(fact=f,fmt='EX',ident=bool(k%2),prefix='q',event=f'e{(f+s)%20}'))
            for k in range(4):qs.append(dict(fact=f,fmt='PA',ident=True,prefix='q',event=f'e{(f+s)%20}'))
        W=rng.normal(-20,2,(len(qs),16));sc={'W0':W.tolist()}
        for arm,b in (('NAT',0.),('ISO1',2.),('POWN',1.),('RANDM',0.),('OTHM',0.),('B768',.5),('B1024',.5)):
            S=W+rng.normal(0,.3,W.shape);S[:,0]+=b;sc[arm]=S.tolist()
        json.dump(dict(seed=s,queries=qs,cand_fact=cf,scores=sc,sources={'NAT':dict(r1orig_vs_stored_dS1_maxabs=0.0)}),open(f'{T}/fqfmt_s{s}.json','w'))
    main(T,seeds,None)
    R=load(T,seeds);V,EV,sd=build(R);assert abs(np.nanmean(V[('ISO1','R1')]['bind'])-2.)<.5 and abs(np.nanmean(V[('NAT','PA')]['bind']))<.5,'synthetic gold shift of 2 must be recovered by ISO1 and ~0 for NAT';print('e66_fqfmt_analyze selftest ok')
if __name__=='__main__':
    if '--selftest' in a:selftest()
    else:main(g('--dir'),[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')],g('--out'))
