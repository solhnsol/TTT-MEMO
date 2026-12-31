"""Recent Exact (EXr) analysis of the low-repetition 2-fact streams, side by side with the early Exact (EXs) (Hans 12/31 00:05 KST; CPU; NEW file; implementation thread 12/31; descriptive).
Inputs: E2E = lr_e2e_s*_p*.json of e67_lowrep_e2e_b.py (EXr inside scores[v][e]['EXr'] with its own W0 reads); native = lr_exr_<model>_s*_p*.json of e67_lowrep_native_exr.py (EX and EXr from the same recomputed state; W0 for EXr; EX W0 from the 1424 output in --prev).
Unit = fact pair (n = 16; independent worlds), seed aggregate (n = 4); orig + swap = one paired unit; read points form a curve (never pooled).
Per model, read (E2E / E2-TTT: KVON, KVOFF, KVON - KVOFF; TTT: REC), read point e:
  EXr / EXs: matched binding (W0-corrected, d = S - W0 of the same row; for person X with gold g: d[q_X, g] - d[q_other, g], averaged over persons and frame slots), top-1 between the 2 exposed places (chance 0.5), familiarity (exposed 2 vs never 14), swap effect (orig minus swap preference for the stream pairing);
  per-QUERY split of EXr (and EXs) by the elapsed tokens since the end of the sentence (bins <= 200 / 201-1500 / > 1500) and by the window status of the sentence in the KV ON read (full / partial / none): gold advantage d[gold] - d[other exposed] and top-1 (units = pairs that have such queries).
  python3 e67_lowrep_exr_analyze.py --model e2e|tttlin|tttmlp|e2ttt --dir D [--prev P] [--data DATA] [--out FILE]"""
import sys,os,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
MODEL=g('--model');D=g('--dir');PREV=g('--prev');DATA=g('--data','experiments/exp15_lowrep/data');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
EXP=[1,2,4,8,16,32];TOK={'e2e':'llama3','e2ttt':'e2ttt','tttlin':'tttlin','tttmlp':'tttlin'}[MODEL]
READS=['KVOFF','KVON'] if MODEL in ('e2e','e2ttt') else ['REC']
def load():
    R={}
    pat=f'{D}/lr_e2e_s*_p*.json' if MODEL=='e2e' else f'{D}/lr_exr_{MODEL}_s*_p*.json'
    for f in sorted(glob.glob(pat)):
        J=json.load(open(f));s,p=J['seed'],J['pair'];m=json.load(open(f'{DATA}/lr_s{s}_p{p}.json'));X=json.load(open(f'{DATA}/lr_exr_s{s}_p{p}.json'));P=json.load(open(f'{PREV}/lr_{MODEL}_s{s}_p{p}.json')) if PREV and MODEL!='e2e' else None
        R[(s,p)]=(J,m,X,P)
    return R
def blocks(J,m,X,P,v,e,rd):
    """-> dict fmt -> (S rows, W rows, golds, persons, annotations per row)"""
    A=m['A'];own=lambda X_:0 if X_==A else 1;gold=lambda X_:own(X_) if v=='orig' else 1-own(X_);out={}
    exq=[(i,q) for i,q in enumerate(m['queries']) if q['fmt']=='EX' and q['chunk']<e];ann=J['annotations'][str(e)] if (MODEL!='e2e' and isinstance(J.get('annotations'),dict) and str(e) in J['annotations']) else X['annotations'][TOK][str(e)]
    exann={d['query_index']:d for d in ann['EX']}
    if MODEL=='e2e':
        sc=J['scores'][v][str(e)];S=np.asarray(sc[rd]);W=np.asarray(sc['W0_KVON'] if rd=='KVON' else J['scores']['W0']['KVOFF'])
        out['EXs']=(S[[i for i,_ in exq]],W[[i for i,_ in exq]],[gold(q['person']) for _,q in exq],[q['person'] for _,q in exq],[exann[i] for i,_ in exq])
        xr=sc['EXr'];xs=np.asarray(xr[rd]);xw=np.asarray(xr['W0_KVON'] if rd=='KVON' else xr['W0_KVOFF']);xq=xr['queries']
        xann={d['exr_index']:d for d in ann['EXr']};idx=[j for j,q in enumerate(X['queries']) if q['e']==e]
        out['EXr']=(xs,xw,[gold(q['person']) for q in xq],[q['person'] for q in xq],[xann[j] for j in idx])
    else:
        sc=J['scores'][v][str(e)][rd];exi=[i for i,q in enumerate(m['queries']) if q['fmt']=='EX'];keep=[k for k,i in enumerate(exi) if m['queries'][i]['chunk']<e]
        S=np.asarray(sc['EX'])[keep];W0p=np.asarray(P['scores']['W0'] if MODEL!='e2ttt' else P['scores']['W0'])[[exi[k] for k in keep]]
        out['EXs']=(S,W0p,[gold(m['queries'][exi[k]]['person']) for k in keep],[m['queries'][exi[k]]['person'] for k in keep],[exann[exi[k]] for k in keep])
        xi=sc['exr_index'];xs=np.asarray(sc['EXr']);xw=np.asarray(J['W0'][str(e)]);xann={d['exr_index']:d for d in ann['EXr']}
        out['EXr']=(xs,xw,[gold(X['queries'][j]['person']) for j in xi],[X['queries'][j]['person'] for j in xi],[xann[j] for j in xi])
    return out
def measures(b,A):
    S,W,G,Pn,_=b;d=S-W;ia=[k for k,x in enumerate(Pn) if x==A];ib=[k for k,x in enumerate(Pn) if x!=A]
    if not ia or not ib:return None
    pairs=list(zip(ia,ib)) if len(ia)==len(ib) else [(x,y) for x in ia for y in ib];bind=[]
    for x,y in pairs:
        for u,w in ((x,y),(y,x)):bind.append(d[u,G[u]]-d[w,G[u]])
    return dict(bind=float(np.mean(bind)),top1=float(np.mean([S[k,G[k]]>S[k,1-G[k]] for k in range(len(G))])),fam=float(np.mean([d[k,:2].mean()-d[k,2:].mean() for k in range(len(G))])))
def swap(bo,bs,A):
    So=bo[0];Ss=bs[0];Pn=bo[3];v=[]
    for k,x in enumerate(Pn):
        own=0 if x==A else 1;v.append((So[k,own]-So[k,1-own])-(Ss[k,own]-Ss[k,1-own]))
    return float(np.mean(v))
R=load()
if not R:pr('no output');sys.exit(0)
pr(f'Recent Exact (EXr) vs early Exact (EXs), model {MODEL}, {len(R)} pairs; units = pairs (n = 16), seed aggregate n = 4; reads {READS}'+('; E2E KV ON = the in-window context RECOMPUTED with the weights of the read point (not the online KV carried by the writer)' if MODEL=='e2e' else ''))
pr('NOTE: EXs = the chunk 0-3 sentences already shown (fixed queries: exposure count and elapsed distance grow together, ~1K x e tokens); EXr = the most recent name-first sentence (elapsed 15-3.1K tokens at every read point), so EXs vs EXr at the same e separates recency from exposure only partly (the frames differ).')
for fm in ('EXs','EXr'):
    pr(f'\n-- {fm}')
    for e in EXP:
        for rd in READS:
            P_=collections.defaultdict(list);Sd=collections.defaultdict(lambda:collections.defaultdict(list))
            for (s,p),(J,m,X,Pv) in R.items():
                bo=blocks(J,m,X,Pv,'orig',e,rd)[fm];bs=blocks(J,m,X,Pv,'swap',e,rd)[fm];mo=measures(bo,m['A'])
                if mo is None:continue
                mo['swap']=swap(bo,bs,m['A'])
                el=[x['elapsed'] for x in bo[4] if x.get('elapsed') is not None];mo['elapsed']=float(np.mean(el)) if el else np.nan
                for k,v_ in mo.items():P_[k].append(v_);Sd[k][s].append(v_)
            if not P_:continue
            sv=lambda k:[np.mean(x) for x in Sd[k].values()]
            pr(f'   e{e:<2d} {rd:5s}: bind {ci(P_["bind"])} | top1 {np.mean(P_["top1"]):.3f} (vs 0.5 {ci([x-0.5 for x in P_["top1"]])}) | fam {ci(P_["fam"])} | swap {ci(P_["swap"])} | elapsed mean {np.nanmean(P_["elapsed"]):.0f} || seeds: bind {ci(sv("bind"))} top1-0.5 {ci([x-0.5 for x in sv("top1")])}')
        if len(READS)==2:
            dB=[];dT=[];sB=collections.defaultdict(list)
            for (s,p),(J,m,X,Pv) in R.items():
                on=measures(blocks(J,m,X,Pv,'orig',e,'KVON')[fm],m['A']);off=measures(blocks(J,m,X,Pv,'orig',e,'KVOFF')[fm],m['A'])
                if on is None:continue
                dB.append(on['bind']-off['bind']);dT.append(on['top1']-off['top1']);sB[s].append(dB[-1])
            if dB:pr(f'   e{e:<2d} KVON-KVOFF: dBinding {ci(dB)} | dTop1 {ci(dT)} || seeds dBinding {ci([np.mean(x) for x in sB.values()])}')
pr('\n-- per query: gold advantage d[gold] - d[other exposed] and top-1 by elapsed tokens since the sentence and by window status of the sentence in the KV ON read (units = pairs with such queries; all read points pooled WITHIN a pair for these bins only, reported with the number of queries)')
bins=[('<=200',0,200),('201-1500',201,1500),('>1500 (EXr)',1501,5000),('>5000 (EXs)',5001,10**9)]
for rd in READS:
    for fm in ('EXr','EXs'):
        for lab,lo,hi in bins:
            per=collections.defaultdict(list);nq=0
            for (s,p),(J,m,X,Pv) in R.items():
                for e in EXP:
                    b=blocks(J,m,X,Pv,'orig',e,rd)[fm];S,W,G,Pn,An=b;d=S-W
                    for k in range(len(G)):
                        el=An[k].get('elapsed')
                        if el is None or not (lo<=el<=hi):continue
                        per[(s,p)].append((d[k,G[k]]-d[k,1-G[k]],float(S[k,G[k]]>S[k,1-G[k]])));nq+=1
            if per:pr(f'   {rd:5s} {fm} elapsed {lab:12s}: gold advantage {ci([np.mean([x[0] for x in v]) for v in per.values()])} | top1 {np.mean([np.mean([x[1] for x in v]) for v in per.values()]):.3f} | pairs {len(per)}, queries {nq}')
        if MODEL in ('e2e','e2ttt'):
            for w in ('full','partial','none'):
                per=collections.defaultdict(list);nq=0
                for (s,p),(J,m,X,Pv) in R.items():
                    for e in EXP:
                        S,W,G,Pn,An=blocks(J,m,X,Pv,'orig',e,rd)[fm];d=S-W
                        for k in range(len(G)):
                            if An[k].get('window')!=w:continue
                            per[(s,p)].append((d[k,G[k]]-d[k,1-G[k]],float(S[k,G[k]]>S[k,1-G[k]])));nq+=1
                if per:pr(f'   {rd:5s} {fm} window {w:8s}: gold advantage {ci([np.mean([x[0] for x in v]) for v in per.values()])} | top1 {np.mean([np.mean([x[1] for x in v]) for v in per.values()]):.3f} | pairs {len(per)}, queries {nq}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
