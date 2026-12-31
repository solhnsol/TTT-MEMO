"""Facts Only vs Background + Facts, TTT-Linear / TTT-MLP, paired by fact pair (Hans 12/31 10:06 KST: exposure curves of Recent Exact / Early Exact / Paraphrase (no occupation) / R1, familiarity, top-1, swap effect; paired differences with 95 % CI; cumulative tokens, updates, elapsed tokens; NOT a pure causal effect of removing the background; CPU; NEW file; implementation thread 12/31; descriptive).
Inputs: Facts Only = e67_lowrep_fo_run.py outputs (--fo: lr_<model>_s*_p*.json and lr_exr_<model>_s*_p*.json); Background = 1424 (--bg: lr_<model>_s*_p*.json) and 1425c (--bgexr: lr_exr_<model>_s*_p*.json).
Unit = fact pair (n = 16, the same pairs in both conditions), seed aggregate (n = 4); orig + swap = one paired unit; per read point e (a curve, not pooled).
Per format (EXr, EXs = early Exact already shown, PN, R1) and condition: matched binding (W0-corrected), top-1 between the 2 exposed places (chance 0.5), familiarity, swap effect; the pair-wise difference FO - BG [CI]; interaction background x repetition = the pair-wise difference of the OLS slopes of binding on log2(e) (FO slope - BG slope) [CI].
  python3 e67_lowrep_fo_compare.py --fo D --bg D --bgexr D [--models tttlin,tttmlp] [--exclude tttmlp:233:1] [--out FILE]"""
import sys,os,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
FO=g('--fo');BG=g('--bg');BGX=g('--bgexr');MODELS=g('--models','tttlin,tttmlp').split(',');OUT=g('--out');EXCL={tuple(x.split(':')) for x in g('--exclude','').split(',') if x};L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
EXP=[1,2,4,8,16,32];LE=np.log2(EXP)
def meas(S,W,G,Pn,A):
    S=np.asarray(S);W=np.asarray(W);d=S-W;ia=[k for k,x in enumerate(Pn) if x==A];ib=[k for k,x in enumerate(Pn) if x!=A]
    if not ia or not ib:return None
    pairs=list(zip(ia,ib)) if len(ia)==len(ib) else [(x,y) for x in ia for y in ib];b=[]
    for x,y in pairs:
        for u,w in ((x,y),(y,x)):b.append(d[u,G[u]]-d[w,G[u]])
    return dict(bind=float(np.mean(b)),top1=float(np.mean([S[k,G[k]]>S[k,1-G[k]] for k in range(len(G))])),fam=float(np.mean([d[k,:2].mean()-d[k,2:].mean() for k in range(len(G))])))
def get(J,JX,e,fm,v):
    """-> (S, W, gold, persons) for format fm at read point e, variant v"""
    A=J['A'];Q=J['queries'];gold=lambda X_,vv:(0 if X_==A else 1) if vv=='orig' else (1 if X_==A else 0)
    if fm=='EXr':
        sc=JX['scores'][v][str(e)]['REC'];xi=sc['exr_index'];XQ=JX['exr_queries'];return np.asarray(sc['EXr']),np.asarray(JX['W0'][str(e)]),[gold(XQ[j]['person'],v) for j in xi],[XQ[j]['person'] for j in xi]
    if fm=='EXs':idx=[i for i,q in enumerate(Q) if q['fmt']=='EX' and q['chunk']<e]
    else:idx=[i for i,q in enumerate(Q) if q['fmt']==fm]
    S=np.asarray(J['scores'][v][str(e)]['REC'])[idx];W=np.asarray(J['scores']['W0'])[idx];return S,W,[gold(Q[i]['person'],v) for i in idx],[Q[i]['person'] for i in idx]
def all_meas(J,JX,e,fm):
    So,W,Go,Pn=get(J,JX,e,fm,'orig');Ss,_,Gs,_=get(J,JX,e,fm,'swap');m=meas(So,W,Go,Pn,J['A'])
    if m is None:return None
    A=J['A'];sw=[]
    for k,x in enumerate(Pn):own=0 if x==A else 1;sw.append((So[k,own]-So[k,1-own])-(Ss[k,own]-Ss[k,1-own]))
    m['swap']=float(np.mean(sw));return m
pr('Facts Only (FO) vs Background + Facts (BG), TTT-Linear / TTT-MLP: the same 16 same-occupation pairs, fact sentences, frames and order; FO removes the background and gap sentences (stream ~1/15 as long, ~1/15 of the updates); differences FO - BG are NOT a pure causal effect of the background (length, update count and elapsed tokens change together). Unit = pair (n = 16), seed aggregate n = 4; mean [95 % t-CI] same-sign/n.'+(f' EXCLUDED: {sorted(EXCL)}' if EXCL else ''))
for M in MODELS:
    P={}
    for f in sorted(glob.glob(f'{FO}/lr_{M}_s*_p*.json')):
        J=json.load(open(f));s,p=J['seed'],J['pair']
        if (M,str(s),str(p)) in EXCL:continue
        bx=f'{BGX}/lr_exr_{M}_s{s}_p{p}.json';bb=f'{BG}/lr_{M}_s{s}_p{p}.json';fx=f'{FO}/lr_exr_{M}_s{s}_p{p}.json'
        if os.path.exists(bx) and os.path.exists(bb) and os.path.exists(fx):P[(s,p)]=(J,json.load(open(fx)),json.load(open(bb)),json.load(open(bx)))
    if not P:pr(f'\n#### {M}: no paired output');continue
    J0=next(iter(P.values()));pr(f'\n################ {M}: {len(P)} pairs')
    fo_inf=[(e,np.mean([v[0]['info']['orig'][str(e)]['tokens'] for v in P.values()]),np.mean([v[0]['info']['orig'][str(e)]['updates'] for v in P.values()]),np.mean([v[0]['info']['orig'][str(e)]['pad'] for v in P.values()])) for e in EXP]
    pr('  cumulative tokens / updates (mean over pairs): FO '+'; '.join(f'e{e}: {t:.0f} tok (+{pd:.1f} pad), {u:.0f} upd' for e,t,u,pd in fo_inf)+' | BG: 1024 e tokens, 64 e updates')
    for e in EXP:
        el=lambda key,fm:[np.mean([x['elapsed'] for x in v[1 if key=='fo' else 3]['annotations'][str(e)][fm] if x.get('elapsed') is not None]) for v in P.values()]
        pr(f'  e{e:<2d} elapsed tokens since the sentence (mean over pairs): EXr FO {np.mean(el("fo","EXr")):.0f} / BG {np.mean(el("bg","EXr")):.0f}; EXs FO {np.mean(el("fo","EX")):.0f} / BG {np.mean(el("bg","EX")):.0f}')
    for fm in ('EXr','EXs','PN','R1'):
        pr(f'  -- {fm}')
        slopes=collections.defaultdict(lambda:collections.defaultdict(list))
        for e in EXP:
            V=collections.defaultdict(list);Sd=collections.defaultdict(lambda:collections.defaultdict(list))
            for (s,p),(J,JX,B,BX) in P.items():
                mf=all_meas(J,JX,e,fm);mb=all_meas(B,BX,e,fm)
                if mf is None or mb is None:continue
                for k in ('bind','top1','fam','swap'):V['fo_'+k].append(mf[k]);V['bg_'+k].append(mb[k]);V['d_'+k].append(mf[k]-mb[k]);Sd[k][s].append(mf[k]-mb[k])
                slopes[(s,p)]['fo'].append(mf['bind']);slopes[(s,p)]['bg'].append(mb['bind'])
            if not V:continue
            pr(f'   e{e:<2d} FO: bind {ci(V["fo_bind"])} top1 {np.mean(V["fo_top1"]):.3f} fam {np.mean(V["fo_fam"]):.2f} swap {ci(V["fo_swap"])} | BG: bind {ci(V["bg_bind"])} top1 {np.mean(V["bg_top1"]):.3f} fam {np.mean(V["bg_fam"]):.2f} swap {ci(V["bg_swap"])}')
            pr(f'        FO-BG pairs: bind {ci(V["d_bind"])} | top1 {ci(V["d_top1"])} | fam {ci(V["d_fam"])} | swap {ci(V["d_swap"])} || seeds: bind {ci([np.mean(x) for x in Sd["bind"].values()])} top1 {ci([np.mean(x) for x in Sd["top1"].values()])}')
        sl=[];sf=[];sb=[]
        for k_,d_ in slopes.items():
            if len(d_['fo'])==len(EXP)==len(d_['bg']):bf=np.polyfit(LE,d_['fo'],1)[0];bb_=np.polyfit(LE,d_['bg'],1)[0];sf.append(bf);sb.append(bb_);sl.append(bf-bb_)
        if sl:pr(f'   slope of binding on log2(e): FO {ci(sf)} | BG {ci(sb)} | interaction (FO slope - BG slope) {ci(sl)}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
