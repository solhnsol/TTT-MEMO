"""Analysis of the native-TTT final-exposure format read (e65_native_fmt_run.py; Hans 12/29 KST; CPU; NEW file; implementation thread 12/29; descriptive, every seed reported) and the same-occupation place discrimination also on the E2E cross read (e64_fmtcross output, --e2e).
Per model, read (W0 / IMM / DEL8192 / KVK) and format: a format's frame SLOTS (R1 frames q0 / q1 / q2 also reported separately; EX 4; PO / PN 6 matched frames with relation tags; R1O 3; OCC 2) each give a 16 x 16 matrix; e62 per-fact measures per slot, averaged: matched binding (W0-corrected and absolute), familiarity, answer / candidate-set / within-set NLL over the 12 exposed, top-1, rank. Units = seeds (mean [95 % t-CI] same-sign/seeds).
Contrasts: EX - R1, PO - R1, PN - R1, PO - PN (occupation, frame-matched), R1O - R1 (per frame), IMM - DEL8192, KVK - IMM; PO / PN per relation class; OCC gold advantage for world-unique vs shared occupations; CF name preference d[P_f] - d[P_g]; SAME-OCCUPATION pairs (f, g with the same occupation, g among f's exposed candidates): d[P_f] - d[P_g] in f's queries of every name-bearing format (the occupation cannot separate them, the name must).
  python3 e65_native_fmt_analyze.py --dir D [--models tttlin,tttmlp,e2ttt] [--seeds 231,232,233,234] [--e2e DIR[,DIR2]] [--out FILE]"""
import sys,json,os,random,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');MODELS=g('--models','tttlin,tttmlp,e2ttt').split(',');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];E2E=g('--e2e');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '   -   '
    m=v.mean()
    if n<2:return f'{m:7.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def perfact(S,W,cf):
    S=np.asarray(S,float);W=np.asarray(W,float);C=S[:,:12];d=S-W
    def bind(M):return float(np.mean([M[p,0]-np.mean([M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
    return dict(bind=bind(d),bind_abs=bind(S),fam=float((d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean()),answer=float((-S[:,0]).mean()),set=float((-lse(C)).mean()),within=float((lse(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()))
MEAS=['bind','bind_abs','fam','answer','set','within','top1','rank']
def slots_of(qs):
    sl=collections.defaultdict(dict)
    for i,q in enumerate(qs):
        k=q['fmt']
        if k in ('EX','CF'):idx=sorted(j for j,x in enumerate(qs) if x['fact']==q['fact'] and x['fmt']==k).index(i)
        else:idx=q['frame']
        sl[(k,idx)][q['fact']]=i
        if k in ('R1','R1O'):sl[(f'{k}q{q["frame"]}',0)][q['fact']]=i
        if k in ('PO','PN') and 'rel' in q:sl[(f'{k}:{q["rel"]}',idx)][q['fact']]=i
    return sl
def table(J,reads,base='W0',getW=None):
    """-> {(read, format): per-seed measure dict} for one seed's json"""
    qs=J['queries'];cf=J['cand_fact'];sl=slots_of(qs);out={}
    for rd in reads:
        if rd not in J['scores']:continue
        M=np.asarray(J['scores'][rd]);W=np.asarray(J['scores'][base]) if getW is None else getW(rd)
        by=collections.defaultdict(list)
        for (fm,_),ix in sl.items():
            if len(ix)!=16:continue
            rows=[ix[f] for f in range(16)];by[fm].append((perfact(M[rows],W[rows],cf),perfact(W[rows],W[rows],cf)))
        for fm,lst in by.items():out[(rd,fm)]={**{k:float(np.mean([x[0][k] for x in lst])) for k in MEAS},**{'W0_'+k:float(np.mean([x[1][k] for x in lst])) for k in MEAS}}
    return out
def qvals(J,rd,fmt,fn,base='W0'):
    M=np.asarray(J['scores'][rd]);W=np.asarray(J['scores'][base]);v=[fn(q,M[i],W[i]) for i,q in enumerate(J['queries']) if q['fmt']==fmt];v=[x for x in v if x is not None];return float(np.mean(v)) if v else None
FMTS=['R1','R1q0','R1q1','R1q2','EX','PO','PN','R1O','R1Oq0','R1Oq1','R1Oq2','OCC']
QF=['Nobody could say exactly where {X} had grown up, though most guessed the town of (grew up: no trained statement)','If you asked anyone which place {X} called home, they would name the village of (home: trained "who lived in")','The registry listed the birthplace of {X} as the settlement of (birthplace: trained "a native of")']
pr('Native-TTT final-exposure (e128) evaluation-format read; 16 read facts x the 16 stored R1 candidates (12 exposed + 4 never) in every format; units = seeds. R1 frames: '+' | '.join(f'q{i} = {t}' for i,t in enumerate(QF)))
ALL={}
for M_ in MODELS:
    R={s:json.load(open(f'{D}/fmt_{M_}_s{s}.json')) for s in SEEDS if os.path.exists(f'{D}/fmt_{M_}_s{s}.json')}
    if not R:pr(f'\n#### {M_}: no output');continue
    reads=[r for r in ('IMM','DEL8192','KVK') if r in next(iter(R.values()))['scores']];T={s:table(R[s],reads) for s in R};ALL[M_]=(R,T,reads)
    pr(f'\n################ {M_} (seeds {sorted(R)}; reads {reads}; checks: '+'; '.join(f'{k} {v}' for k,v in next(iter(R.values()))['checks'].items())+')')
    sv=lambda rd,fm,k:{s:T[s][(rd,fm)][k] for s in T if (rd,fm) in T[s]}
    pd=lambda A,B_:[A[s]-B_[s] for s in A if s in B_]
    pr('  == absolute (W0 row = the format prior) and W0-corrected matched binding / familiarity')
    for rd in reads:
        for fm in FMTS:
            if not sv(rd,fm,'bind'):continue
            pr(f'   {rd:7s} {fm:6s} W0: bind_abs {ci(list(sv(rd,fm,"W0_bind_abs").values()))} top1 {ci(list(sv(rd,fm,"W0_top1").values()))} within {ci(list(sv(rd,fm,"W0_within").values()))} || state: bind {ci(list(sv(rd,fm,"bind").values()))} bind_abs {ci(list(sv(rd,fm,"bind_abs").values()))} fam {ci(list(sv(rd,fm,"fam").values()))} answer {ci(list(sv(rd,fm,"answer").values()))} set {ci(list(sv(rd,fm,"set").values()))} within {ci(list(sv(rd,fm,"within").values()))} top1 {ci(list(sv(rd,fm,"top1").values()))} rank {ci(list(sv(rd,fm,"rank").values()))}')
    pr('  == format contrasts (W0-corrected binding; d top-1 = (top1 - W0 top1) difference)')
    for rd in reads:
        for x,y in (('EX','R1'),('PO','R1'),('PN','R1'),('EX','PO'),('PO','PN'),('R1O','R1'),('R1Oq0','R1q0'),('R1Oq1','R1q1'),('R1Oq2','R1q2'),('R1q1','R1q0'),('R1q2','R1q0'),('OCC','PO')):
            if not sv(rd,x,'bind') or not sv(rd,y,'bind'):continue
            t1=lambda fm:{s:T[s][(rd,fm)]['top1']-T[s][(rd,fm)]['W0_top1'] for s in T if (rd,fm) in T[s]}
            pr(f'   {rd:7s} {x}-{y}: binding {ci(pd(sv(rd,x,"bind"),sv(rd,y,"bind")))} | d top-1 {ci(pd(t1(x),t1(y)))}')
    pr('  == PO / PN by trained relation class (W0-corrected binding)')
    for rd in reads:
        for rel in sorted({q.get('rel') for J in R.values() for q in J['queries'] if q.get('rel')}):
            po,pn=sv(rd,f'PO:{rel}','bind'),sv(rd,f'PN:{rel}','bind')
            if po:pr(f'   {rd:7s} {rel:26s}: PO {ci(list(po.values()))} | PN {ci(list(pn.values()))} | PO-PN {ci(pd(po,pn))}')
    pr('  == contexts (W0-corrected binding)')
    for x,y in (('IMM','DEL8192'),('KVK','IMM'),('KVK','DEL8192')):
        if x in reads and y in reads:
            for fm in ('R1','EX','PO','PN','OCC'):pr(f'   {x}-{y} {fm}: {ci(pd(sv(x,fm,"bind"),sv(y,fm,"bind")))}')
    pr('  == per-query: OCC (no name) gold advantage d[gold]-mean d[11 exposed others] by occupation uniqueness among the 32 stream facts; CF name preference d[P_f]-d[P_g] and share f>g')
    for rd in reads:
        adv=lambda q,Mi,Wi:(Mi-Wi)[0]-(Mi-Wi)[1:12].mean()
        u=[qvals(R[s],rd,'OCC',lambda q,Mi,Wi:adv(q,Mi,Wi) if q['n_same_occ_world32']==0 else None) for s in R];sh=[qvals(R[s],rd,'OCC',lambda q,Mi,Wi:adv(q,Mi,Wi) if q['n_same_occ_world32']>0 else None) for s in R]
        cfp=[qvals(R[s],rd,'CF',lambda q,Mi,Wi:(Mi-Wi)[0]-(Mi-Wi)[q['conflict_idx']]) for s in R];cfs=[qvals(R[s],rd,'CF',lambda q,Mi,Wi:float(Mi[0]>Mi[q['conflict_idx']])) for s in R];cfw=[qvals(R[s],rd,'CF',lambda q,Mi,Wi:float(Wi[0]>Wi[q['conflict_idx']])) for s in R]
        pr(f'   {rd:7s} OCC unique {ci(u)} | OCC shared {ci(sh)} | CF name preference vs W0 {ci(cfp)} share f>g {ci(cfs)} (W0 {ci(cfw)})')
    pr('  == SAME-OCCUPATION pairs: d[P_f]-d[P_g] (W0-corrected) and absolute s[P_f]-s[P_g] in f\'s queries; pairs per seed '+', '.join(f'{s}: {len(R[s]["same_occ_pairs"])}' for s in sorted(R)))
    for rd in reads:
        for fm in ('R1','EX','PO','PN','R1O'):
            dv=[];av=[]
            for s,J in R.items():
                M=np.asarray(J['scores'][rd]);W=np.asarray(J['scores']['W0']);x=[];y=[]
                for p in J['same_occ_pairs']:
                    for i,q in enumerate(J['queries']):
                        if q['fmt']==fm and q['fact']==p['fact']:d=M[i]-W[i];x.append(d[0]-d[p['cand_idx']]);y.append(M[i][0]-M[i][p['cand_idx']])
                if x:dv.append(np.mean(x));av.append(np.mean(y))
            if dv:pr(f'   {rd:7s} {fm:4s}: W0-corrected {ci(dv)} | absolute {ci(av)}')
if len(ALL)>1:
    pr('\n################ model comparison (IMM read; W0-corrected matched binding / d top-1 vs W0, mean over seeds)')
    for fm in ('R1q0','R1q1','R1q2','EX','PO','PN','R1O','OCC'):
        pr(f'  {fm:5s}: '+' | '.join(f'{M_} {np.mean([T[s][("IMM",fm)]["bind"] for s in T if ("IMM",fm) in T[s]]):+.3f} / {np.mean([T[s][("IMM",fm)]["top1"]-T[s][("IMM",fm)]["W0_top1"] for s in T if ("IMM",fm) in T[s]]):+.3f}' for M_,(R,T,reads) in ALL.items() if any(("IMM",fm) in T[s] for s in T)))
if E2E:
    pr('\n################ E2E cross read (e64_fmtcross): SAME-OCCUPATION pairs (occupation of all 32 facts stored in the output; g among f\'s exposed candidates)')
    for st in ('base','aux'):
        E={}
        for d_ in E2E.split(','):
            for s in range(231,239):
                p=f'{d_}/fmtcross_{st}_s{s}.json'
                if os.path.exists(p):
                    J=json.load(open(p))
                    if s in E:E[s]['scores'].update({k:v for k,v in J['scores'].items() if k not in E[s]['scores']})
                    else:E[s]=J
        if not E:continue
        for s,J in sorted(E.items()):
            oc=J['occupation'];J['pairs']=[dict(fact=f,other=g_,cand_idx=j) for f in range(16) for j,g_ in enumerate(J['cand_fact'][f][1:12],1) if oc[g_]==oc[f]]
        pr(f'  set {st}: pairs per seed '+', '.join(f'{s}: {len(J["pairs"])}' for s,J in sorted(E.items())))
        arms=sorted({k for J in E.values() for k in J['scores'] if k!='W0'})
        for ctx in ('H','N'):
            for arm in arms:
                for fm in ('R1','EX','PO','PN','R1O'):
                    dv=[];av=[]
                    for s,J in E.items():
                        if arm not in J['scores']:continue
                        M=np.asarray(J['scores'][arm][ctx]);W=np.asarray(J['scores']['W0'][ctx]);x=[];y=[]
                        for p in J['pairs']:
                            for i,q in enumerate(J['queries']):
                                if q['fmt']==fm and q['fact']==p['fact']:d=M[i]-W[i];x.append(d[0]-d[p['cand_idx']]);y.append(M[i][0]-M[i][p['cand_idx']])
                        if x:dv.append(np.mean(x));av.append(np.mean(y))
                    if dv:pr(f'   {ctx} {arm:5s} {fm:4s}: W0-corrected {ci(dv)} | absolute {ci(av)}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
