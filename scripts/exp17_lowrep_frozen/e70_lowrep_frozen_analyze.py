"""Low-repetition frozen-LLM baseline analysis (Hans 12/31 13:30 + 13:36 KST; CPU; NEW file; implementation thread 12/31; descriptive).
Inputs: e70_lowrep_frozen.py outputs (lrf_<model>_s*_p*.json: KVON per read point, KVOFF once) and the TTT-E2E update-disabled reads of job 1425b (lr_e2e_s*_p*.json: W0_KVON = W0 weights with the in-window context recomputed (last min(e, 8) chunks, first chunk hidden at e >= 8), W0 KVOFF; EXr from the same file).
Per model, format (EXr recent Exact, EXs early Exact already shown (chunk < e), PN, R1) and read point e: top-1 between the 2 exposed places (chance 0.5), rank of the gold among the 16 candidates (1 = best), matched binding ABSOLUTE (frozen weights: KV ON vs KV OFF of the same model replaces the W0 correction), place-swap effect (orig minus swap preference), and the paired KV ON - KV OFF differences; accessible prior mentions of the queried person's fact (HF: annotations of the run; E2E: sentences in the visible window = min(e, 7 if e >= 8)). Unit = fact pair (n 16), seed aggregate n 4; mean [95 % t-CI] same-sign/n.
  python3 e70_lowrep_frozen_analyze.py --hf D --e2e D [--models e2e,llama,qwen,mistral] [--out FILE]"""
import sys,os,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
HF=g('--hf','experiments/exp17_lowrep_frozen/hf');E2E=g('--e2e','experiments/exp15_lowrep/e2e');MODELS=g('--models','e2e,llama,qwen,mistral').split(',');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
EXP=[1,2,4,8,16,32]
def meas(S,G,Pn,A):
    S=np.asarray(S,float);ia=[k for k,x in enumerate(Pn) if x==A];ib=[k for k,x in enumerate(Pn) if x!=A]
    if not ia or not ib:return None
    pairs=list(zip(ia,ib)) if len(ia)==len(ib) else [(x,y) for x in ia for y in ib];b=[]
    for x,y in pairs:
        for u,w in ((x,y),(y,x)):b.append(S[u,G[u]]-S[w,G[u]])
    return dict(bind=float(np.mean(b)),top1=float(np.mean([S[k,G[k]]>S[k,1-G[k]] for k in range(len(G))])),rank=float(np.mean([1+(S[k]>S[k,G[k]]).sum() for k in range(len(G))])))
def blocks(J,v,e,fm,model):
    A=J['A'];gold=lambda X_:(0 if X_==A else 1) if v=='orig' else (1 if X_==A else 0)
    if model=='e2e':
        sc=J['scores'][v][str(e)];Q=J['queries']
        if fm=='EXr':xr=sc['EXr'];XQ=xr['queries'];return np.asarray(xr['W0_KVON']),np.asarray(xr['W0_KVOFF']),[gold(q['person']) for q in XQ],[q['person'] for q in XQ],[min(e,7 if e>=8 else e)]*len(XQ)
        idx=[i for i,q in enumerate(Q) if (q['fmt']=='EX' and q['chunk']<e) if fm=='EXs'] if fm=='EXs' else [i for i,q in enumerate(Q) if q['fmt']==fm]
        return np.asarray(sc['W0_KVON'])[idx],np.asarray(J['scores']['W0']['KVOFF'])[idx],[gold(Q[i]['person']) for i in idx],[Q[i]['person'] for i in idx],[min(e,7 if e>=8 else e)]*len(idx)
    sc=J['scores'][v][str(e)];info=J['info'][v][str(e)]['annotations'];Q=J['queries']
    if fm=='EXr':XQ=[J['exr_queries'][j] for j in sc['exr_index']];return np.asarray(sc['EXr']),np.asarray(J['scores']['KVOFF_EXr'])[sc['exr_index']],[gold(q['person']) for q in XQ],[q['person'] for q in XQ],[x['accessible_mentions'] for x in info['exr']]
    idx=[i for i,q in enumerate(Q) if q['fmt']=='EX' and q['chunk']<e] if fm=='EXs' else [i for i,q in enumerate(Q) if q['fmt']==fm]
    return np.asarray(sc['KVON'])[idx],np.asarray(J['scores']['KVOFF'])[idx],[gold(Q[i]['person']) for i in idx],[Q[i]['person'] for i in idx],[info['q'][i]['accessible_mentions'] for i in idx]
def load(model):
    R={}
    pat=f'{E2E}/lr_e2e_s*_p*.json' if model=='e2e' else f'{HF}/lrf_{model}_s*_p*.json'
    for f in sorted(glob.glob(pat)):J=json.load(open(f));R[(J['seed'],J['pair'])]=J
    return R
pr('Low-repetition 2-fact streams, FROZEN weights (no update): KV ON = the accessible stream context (HF: native attention over the stream prefix; Mistral sliding window 4096; E2E W0: the recomputed in-window context of job 1425b), KV OFF = no stream (BOS + row; E2E: KVOFF of 1425b). Binding is ABSOLUTE (no W0 correction: the weights are the same in both reads); top-1 between the 2 exposed places (chance 0.5); rank of the gold among 16 (chance 8.5). Unit = pair (n 16), seeds n 4.')
for model in MODELS:
    R=load(model)
    if not R:pr(f'\n#### {model}: no output');continue
    J0=next(iter(R.values()));pr(f'\n################ {model}: {len(R)} pairs; native {J0.get("native",J0.get("kv_on_definition","")) if model!="e2e" else "SWA 8192, in-window context recomputed with W0 (1425b)"}')
    if model!='e2e':pr('  context tokens / dropped head tokens per read point (mean over pairs): '+'; '.join(f'e{e} {np.mean([J["info"]["orig"][str(e)]["context_tokens"] for J in R.values()]):.0f}/{np.mean([J["info"]["orig"][str(e)]["dropped_head_tokens"] for J in R.values()]):.0f}' for e in EXP))
    for fm in ('EXr','EXs','PN','R1'):
        pr(f'  -- {fm}')
        for e in EXP:
            V=collections.defaultdict(list);SD=collections.defaultdict(lambda:collections.defaultdict(list))
            for (s,p),J in R.items():
                On,Off,G,Pn,M=blocks(J,'orig',e,fm,model)
                if len(G)==0:continue
                mo=meas(On,G,Pn,J['A']);mf=meas(Off,G,Pn,J['A'])
                if mo is None:continue
                Ons,_,Gs,_,_=blocks(J,'swap',e,fm,model);sw=[]
                for k,x in enumerate(Pn):own=0 if x==J['A'] else 1;sw.append((On[k,own]-On[k,1-own])-(Ons[k,own]-Ons[k,1-own]))
                for kk in ('bind','top1','rank'):V['on_'+kk].append(mo[kk]);V['off_'+kk].append(mf[kk]);V['d_'+kk].append(mo[kk]-mf[kk]);SD[kk][s].append(mo[kk]-mf[kk])
                V['swap'].append(float(np.mean(sw)));V['mentions'].append(float(np.mean(M)))
            if not V:continue
            pr(f'   e{e:<2d} ON: top-1 {np.mean(V["on_top1"]):.3f} rank {np.mean(V["on_rank"]):.2f} bind {ci(V["on_bind"])} swap {ci(V["swap"])} | OFF: top-1 {np.mean(V["off_top1"]):.3f} rank {np.mean(V["off_rank"]):.2f} bind {np.mean(V["off_bind"]):.3f} | accessible mentions {np.mean(V["mentions"]):.2f}')
            pr(f'        ON-OFF pairs: top-1 {ci(V["d_top1"])} | rank {ci(V["d_rank"])} | bind {ci(V["d_bind"])} || seeds top-1 {ci([np.mean(x) for x in SD["top1"].values()])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
