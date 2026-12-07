"""Background vs fact-sentence share of the write loss / gradient, U12 (jobs 1373 E2E, 1379 Qwen) vs FQA (jobs 1380 E2E, 1381 Qwen), arms V2F / V3F (CPU only; NEW file; queue thread 12/07; Hans 12/07; descriptive).
Definitions (from e59_grid.py / e59_qwen_grid.py; loss F = token mean over all valid rows n; background rows = valid rows that are not fact-sentence rows, their loss comes from the natural stream; fact rows from the write stream):
  nf = number of fact rows of the chunk; nb = n - nf; n = 1024 (E2E), 1023 (Qwen: last row has no target)
  bgCE      = (all_ce*n - fact_ce_nat*nf) / nb      all_ce = natural-stream CE over all rows (E2E key 'ce', Qwen key 'all_ce')
  factCE    = CE of the fact rows in the write stream (E2E 'ce_fact', Qwen 'fact_ce'); factCEnat = same rows in the natural stream
  loss share of the background = nb*bgCE / (nb*bgCE + nf*factCE)    (the loss that is actually trained on)
  gradient: g_bg = norm of the background part of the gradient ('gnorm_nat_part'), g_fact = fact part ('gnorm_fact_part'), g = norm of their sum ('gnorm' E2E / 'grad_norm' Qwen, before clipping); cos = (g^2 - g_bg^2 - g_fact^2) / (2 g_bg g_fact)
nf: E2E from the stored fact_rows_per_chunk; Qwen FQA from the stored world chunk_sents (checked with the identity nf = n*(ce - all_ce)/(fact_ce - fact_ce_nat)); Qwen U12 has no stored world here, so nf is the identity estimate summed over chunks (flagged 'est').
  python fq_bgshare_analyze.py"""
import sys,json,os
import numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
R='/home/solhnsol/workspace/TTT-MEMO/experiments/'
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):8.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}]'
L=lambda p:json.load(open(p))
CH=1024
def frows(sents):
    m=np.zeros(CH,bool)
    for x in sents:
        a=int(x['start']);b=int(x['end']);m[max(a-1,0):b-1]=True
    return m
SRC=[('E2E U12 (1373)','E2E',[231,232,233,234],R+'exp07_write_ladder/grid_pod/grid/grid_s{s}.json',None),
     ('E2E FQA (1380)','E2E',list(range(211,219)),R+'exp07_write_ladder/fq_e2e_pod/fq_e2e/grid_s{s}.json',None),
     ('Qwen U12 (1379)','Qwen',[231,232,233,234],R+'exp09_qwen_ttt/grid_pod/grid/e59qg_{arm}_s{s}.json',None),
     ('Qwen FQA (1381)','Qwen',list(range(211,219)),R+'exp09_qwen_ttt/fq_qwen_pod/fq_qwen/e59qg_{arm}_s{s}.json',R+'exp07_write_ladder/fq/worlds_web/qwen/fq_{b}_cap3_VAR_w0.json')]
def chunkrows(model,arm,s,path,wpath):
    """-> dict of per-chunk arrays"""
    if model=='E2E':
        g=L(path.format(s=s));st=g['arms'][arm+'F']['steps'];n=1024;nf=np.array(g['fact_rows_per_chunk'],float)
        ce=np.array([e['ce'] for e in st]);cfn=np.array([e['ce_fact_nat'] for e in st]);cf=np.array([e['ce_fact'] for e in st])
        gb=np.array([e['gnorm_nat_part'] for e in st]);gf=np.array([e['gnorm_fact_part'] for e in st]);gt=np.array([e['gnorm'] for e in st]);est=False
    else:
        r=L(path.format(arm=arm+'F',s=s));st=r['steps'];n=1023
        ce=np.array([e['all_ce'] for e in st]);cfn=np.array([e['fact_ce_nat'] for e in st]);cf=np.array([e['fact_ce'] for e in st]);tot=np.array([e['ce'] for e in st])
        gb=np.array([e['gnorm_nat_part'] for e in st]);gf=np.array([e['gnorm_fact_part'] for e in st]);gt=np.array([e['grad_norm'] for e in st])
        ident=n*(tot-ce)/(cf-cfn)
        if wpath:
            w=L(wpath.format(b=s-10));nf=np.array([frows(w['chunk_sents'][k])[:n].sum() for k in range(len(st))],float);est=False
            chk=np.nanmedian(ident/nf)
            tag=f'  [check Qwen FQA {arm} s{s}: identity nf / world nf, median over chunks = {chk:.3f}]'
            if s==211:print(tag)
        else:
            nfs=n*np.sum(tot-ce)/np.sum(cf-cfn);nf=np.full(len(st),nfs);est=True
    nb=n-nf;bg=(ce*n-cfn*nf)/nb;sh=nb*bg/(nb*bg+nf*cf)
    cos=(gt**2-gb**2-gf**2)/(2*gb*gf)
    return dict(nf=nf,nb=nb,tokshare_bg=nb/n,bgCE=bg,factCE=cf,factCEnat=cfn,loss_share_bg=sh,g_bg=gb,g_fact=gf,g=gt,g_share_bg=gb/(gb+gf),g2_share_bg=gb**2/(gb**2+gf**2),cos=cos,est=est)
KEYS=[('nf','fact rows per chunk'),('tokshare_bg','background token share'),('bgCE','background CE (nat)'),('factCE','fact-row CE (write stream)'),('factCEnat','fact-row CE (natural stream)'),('loss_share_bg','background share of the trained loss'),('g_bg','||g_bg||'),('g_fact','||g_fact||'),('g','||g|| (sum)'),('g_share_bg','bg share, norm ratio g_bg/(g_bg+g_fact)'),('g2_share_bg','bg share, squared norms'),('cos','cos(g_bg, g_fact)')]
print('Background vs fact share of the write step; mean over chunks per seed, then mean over seeds [95% t CI]. rows: arm; "late" = chunks 96..127, "all" = 128 chunks.')
OUT={}
for name,model,seeds,path,wpath in SRC:
    for arm in ('V2','V3'):
        D=[chunkrows(model,arm,s,path,wpath) for s in seeds];OUT[(name,arm)]=D
        est=' (nf is an identity ESTIMATE)' if D[0]['est'] else ''
        print(f'\n== {name} {arm}F, seeds {seeds[0]}..{seeds[-1]}{est}')
        for k,nm in KEYS:
            if k=='cos' and not np.isfinite(D[0][k]).any():continue
            a=[np.nanmean(d[k]) for d in D];l=[np.nanmean(d[k][96:]) for d in D]
            print(f'  {nm:46s} all {tci(a)} | late {tci(l)}')
print('\n== side by side (late chunks, mean over seeds): U12 -> FQA')
for model in ('E2E','Qwen'):
    for arm in ('V2','V3'):
        u=OUT[(f'{model} U12 ('+('1373' if model=='E2E' else '1379')+')',arm)];f=OUT[(f'{model} FQA ('+('1380' if model=='E2E' else '1381')+')',arm)]
        row=[]
        for k in ('nf','tokshare_bg','bgCE','factCE','loss_share_bg','g_bg','g_fact','g_share_bg','g2_share_bg'):
            row.append(f'{k} {np.mean([np.nanmean(d[k][96:]) for d in u]):.3f}->{np.mean([np.nanmean(d[k][96:]) for d in f]):.3f}')
        print(f'  {model} {arm}F: '+' | '.join(row))
