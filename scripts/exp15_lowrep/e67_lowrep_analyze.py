"""Analysis of the low-repetition 2-fact streams (e67_lowrep_native.py / e67_lowrep_e2e.py; Hans 12/30 07:27 KST; CPU; NEW file; implementation thread 12/30; descriptive).
UNIT (fixed before the results, Hans 12/30 07:28 KST rule, checked against the generation: every (seed, pair) is an independently generated world (own rng 'LR|seed|pair', own names, places, occupation, frames, background order) run from its own initial state -> the PAIR is the primary unit, n = 16; seed-level aggregates (mean of the 4 pairs, n = 4) reported alongside; orig and swap stream of a pair = ONE paired unit (the swap effect uses both); exposures are separate rows (a curve), never pooled).
Per model, read (TTT: REC = recurrent state; E2-TTT / E2E: KVOFF, KVON, and KVON - KVOFF), exposure e and format (EX = 4 training prefixes; EXs = only those already shown (chunk < e); PN = 4 same-relation frames without occupation; R1 = 3 question frames, also R1q0 / q1 / q2):
  matched binding (W0-corrected: d = S - W0 of the same row; E2E KV ON uses the W0 read with the same context), for each person X with gold g(X): d[q_X, g(X)] - d[q_other, g(X)], averaged over the 2 persons and the frame slots (also absolute, without W0);
  familiarity = mean d over the 2 exposed places - mean d over the 14 never-exposed; top-1 = gold above the other exposed place (chance 0.5); gold rank among the 16;
  within-set NLL over the 2 exposed and candidate-set NLL (-log of their summed probability);
  swap effect (orig + swap stream) = [S(q_X, P_X) - S(q_X, P_other)] in orig minus the same in swap (> 0 = the answer follows the pairing in the stream), W0 cancels.
Values: mean [95 % t-CI] same-sign/n over pairs (n = 16), and over seeds (n = 4).
  python3 e67_lowrep_analyze.py --dir D [--models tttlin,tttmlp,e2ttt,e2e] [--out FILE]"""
import sys,os,json,glob,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');MODELS=g('--models','tttlin,tttmlp,e2ttt,e2e').split(',');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x):m=np.max(x);return m+np.log(np.exp(x-m).sum())
EXP=[1,2,4,8,16,32]
def fmt_sets(Q,e):
    S={'EX':[i for i,q in enumerate(Q) if q['fmt']=='EX'],'EXs':[i for i,q in enumerate(Q) if q['fmt']=='EX' and q['chunk']<e],'PN':[i for i,q in enumerate(Q) if q['fmt']=='PN'],'R1':[i for i,q in enumerate(Q) if q['fmt']=='R1']}
    for f in range(3):S[f'R1q{f}']=[i for i,q in enumerate(Q) if q['fmt']=='R1' and q['frame']==f]
    return S
def measures(J,v,e,rd,idx):
    Q=J['queries'];A=J['A'];gold=J['gold'][v];S=np.asarray(J['scores'][v][str(e)][rd])
    if J['model']=='e2e':W=np.asarray(J['scores'][v][str(e)]['W0_KVON']) if rd=='KVON' else np.asarray(J['scores']['W0']['KVOFF'])
    else:W=np.asarray(J['scores']['W0'])
    d=S-W;persons={}
    for i in idx:persons.setdefault(Q[i]['person'],[]).append(i)
    if len(persons)<2:return None
    (pa,ia),(pb,ib)=sorted(persons.items(),key=lambda t:t[0]!=A)
    def slot_pairs():
        sa=sorted(ia,key=lambda i:(Q[i]['fmt'],Q[i].get('chunk',Q[i]['frame'])));sb=sorted(ib,key=lambda i:(Q[i]['fmt'],Q[i].get('chunk',Q[i]['frame'])))
        return list(zip(sa,sb)) if len(sa)==len(sb) else [(x,y) for x in sa for y in sb]
    bind=[];babs=[]
    for i,j in slot_pairs():
        for x,y in ((i,j),(j,i)):gx=gold[x];bind.append(d[x,gx]-d[y,gx]);babs.append(S[x,gx]-S[y,gx])
    fam=[];top=[];rank=[];within=[];cset=[]
    for i in idx:
        gi=gold[i];oi=1-gi;fam.append(d[i,:2].mean()-d[i,2:].mean());top.append(float(S[i,gi]>S[i,oi]));rank.append(1+float((S[i]>S[i,gi]).sum()));within.append(lse(S[i,:2])-S[i,gi]);cset.append(-lse(S[i,:2]))
    return dict(bind=np.mean(bind),bind_abs=np.mean(babs),fam=np.mean(fam),top1=np.mean(top),rank=np.mean(rank),within=np.mean(within),cset=np.mean(cset))
def swap_effect(J,e,rd,idx):
    Q=J['queries'];A=J['A'];v=[]
    So=np.asarray(J['scores']['orig'][str(e)][rd]);Ss=np.asarray(J['scores']['swap'][str(e)][rd])
    for i in idx:
        own=0 if Q[i]['person']==A else 1;oth=1-own;v.append((So[i,own]-So[i,oth])-(Ss[i,own]-Ss[i,oth]))
    return float(np.mean(v))
pr('Low-repetition 2-fact streams (same-occupation pairs, 1024-token chunks, both facts once per chunk at the chunk end, natural Books background; reads after exposures 1-32). Primary unit = fact pair (independent world and run; n = 16); seed aggregate n = 4; orig + swap = one paired unit; exposures are a curve.')
for M in MODELS:
    R={}
    for f in sorted(glob.glob(f'{D}/lr_{M}_s*_p*.json')):
        J=json.load(open(f));R[(J['seed'],J['pair'])]=J
    if not R:pr(f'\n#### {M}: no output');continue
    reads=['REC'] if M in ('tttlin','tttmlp') else ['KVOFF','KVON']
    J0=next(iter(R.values()));pr(f'\n################ {M}: {len(R)} pairs (seeds {sorted({k[0] for k in R})}); reads {reads}')
    inf=J0['info']['orig'];pr('  processed tokens / updates per read point: '+'; '.join(f'e{e}: {inf[str(e)]["tokens"]} tokens, {inf[str(e)]["updates"]} updates ({inf[str(e)]["update_unit"]})'+(f', pending {inf[str(e)]["pending"]}, latest mentions {inf[str(e)]["latest_mentions_tokens_before_end"]} tokens before the end' if 'pending' in inf[str(e)] else '')+(f', KV ON context {inf[str(e)]["kv_on_context_chunks"]} chunks (first hidden {inf[str(e)]["first_context_chunk_hidden"]}), mentions visible per fact {inf[str(e)]["mentions_visible_per_fact"]}' if 'kv_on_context_chunks' in inf[str(e)] else '') for e in EXP if str(e) in inf))
    if J0.get('checks'):pr('  checks: '+'; '.join(f'{k} {v}' for k,v in J0['checks'].items()))
    for fm in ('EX','EXs','PN','R1','R1q0','R1q1','R1q2'):
        pr(f'  -- format {fm}')
        for e in EXP:
            if str(e) not in J0['scores']['orig']:continue
            for rd in reads:
                P=collections.defaultdict(list);Sd=collections.defaultdict(lambda:collections.defaultdict(list))
                for (s,p),J in R.items():
                    idx=fmt_sets(J['queries'],e)[fm]
                    mo=measures(J,'orig',e,rd,idx)
                    if mo is None:continue
                    se=swap_effect(J,e,rd,idx);row=dict(mo,swap=se)
                    for k,v in row.items():P[k].append(v);Sd[k][s].append(v)
                if not P:continue
                seedv=lambda k:[np.mean(x) for x in Sd[k].values()]
                pr(f'   e{e:<2d} {rd:5s} pairs: bind {ci(P["bind"])} | bind_abs {ci(P["bind_abs"])} | fam {ci(P["fam"])} | top1 {np.mean(P["top1"]):.3f} (top1-0.5 {ci([x-0.5 for x in P["top1"]])}) | rank {ci(P["rank"])} | within {ci(P["within"])} | cset {ci(P["cset"])} | swap {ci(P["swap"])} || seeds: bind {ci(seedv("bind"))} top1-0.5 {ci([x-0.5 for x in seedv("top1")])} swap {ci(seedv("swap"))}')
            if len(reads)==2:
                dB=[];dT=[];sB=collections.defaultdict(list)
                for (s,p),J in R.items():
                    idx=fmt_sets(J['queries'],e)[fm];on=measures(J,'orig',e,'KVON',idx);off=measures(J,'orig',e,'KVOFF',idx)
                    if on is None:continue
                    dB.append(on['bind']-off['bind']);dT.append(on['top1']-off['top1']);sB[s].append(on['bind']-off['bind'])
                if dB:pr(f'   e{e:<2d} KVON-KVOFF pairs: dBinding {ci(dB)} | dTop1 {ci(dT)} || seeds: dBinding {ci([np.mean(x) for x in sB.values()])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
