"""Analysis of the native-TTT BindBench runs (E2-TTT MLP 1.3B / TTT-Linear 1.3B; jobs 1411-1414; Hans 12/28 KST; CPU; NEW file; implementation thread 12/28; descriptive, no threshold).
Per model, stream (u12 / factonly), read (IMM, DEL512, DEL2048, DEL8192) and exposure: over the 16 read facts of a seed, with C = the 12 exposed candidates (within-set uniform ln12 = 2.485) and the scores S (summed log p over the candidate tokens) and W0 scores (checkpoint fast weights):
  answer = -S[gold]; candidate-set = -logsumexp_C S; within-set = answer - candidate-set; top-1 and rank of the gold in C;
  familiarity = mean change vs W0 of the 11 exposed others - mean change of the 4 never-exposed candidates;
  matched binding = change of the gold - mean change of the same place under the other questions that list it among their exposed others.
Seeds: mean [95 % t-CI] same-sign/n; W0 absolute values; online NLL of the stream (first / last 8 chunks); fast-weight norms; pending (unwritten) tokens per exposure.
  python3 e63_native_analyze.py --model e2ttt|tttlin --dir D --data DATA [--seeds 231,...] [--out FILE]"""
import sys,os,json
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
M=g('--model');D=g('--dir');DATA=g('--data');SL=[int(x) for x in g('--seeds','231,232,233,234').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x):m=x.max(1,keepdims=True);return (m+np.log(np.exp(x-m).sum(1,keepdims=True)))[:,0]
def measures(S,W,items):
    S=np.asarray(S,float);W=np.asarray(W,float);ex=np.asarray(items[0]['cand_exposed']);ne=int(ex.sum());C=S[:,:ne];d=S-W
    ans=-S[:,0];setn=-lse(C);fam=d[:,1:ne].mean(1)-d[:,ne:].mean(1)
    cf=[it['cand_fact'] for it in items];facts=[it['fact'] for it in items];bind=[]
    for p,fp in enumerate(facts):
        oth=[d[q,cf[q].index(fp)] for q in range(len(items)) if q!=p and fp in cf[q][1:ne]];bind.append(d[p,0]-np.mean(oth))
    return dict(answer=ans.mean(),set=setn.mean(),within=(ans-setn).mean(),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()),fam=float(fam.mean()),bind=float(np.mean(bind)))
R={s:json.load(open(f'{D}/{M}_bind_s{s}.json')) for s in SL if os.path.exists(f'{D}/{M}_bind_s{s}.json')};SL=sorted(R);ME={s:json.load(open(f'{DATA}/{M}_s{s}.json')) for s in SL}
pr(f'{M} native-TTT BindBench: seeds {SL}; C = 12 exposed candidates (within uniform ln12 = 2.485); reads with the SWA KV removed (E2-TTT) / the recurrent state kept and lr 0 (TTT-Linear)')
w0=[measures(R[s]['W0'],R[s]['W0'],ME[s]['items']) for s in SL];pr(f'W0 (checkpoint fast weights): answer {ci([x["answer"] for x in w0])} | set {ci([x["set"] for x in w0])} | within {ci([x["within"] for x in w0])} | top1 {np.mean([x["top1"] for x in w0]):.3f} rank {np.mean([x["rank"] for x in w0]):.2f}')
for stream in R[SL[0]]['streams']:
    X={s:R[s]['streams'][stream] for s in SL};EX=R[SL[0]]['expo'];reads=['IMM']+[f'DEL{b}' for b in R[SL[0]]['bg']]
    pr(f'\n######## stream {stream}: online NLL (native forward over the whole stream) mean {ci([X[s]["online_nll"]["mean"] for s in SL])} | chunks 1-8 {ci([np.mean(X[s]["online_nll"]["per_chunk"][:8]) for s in SL])} | chunks 121-128 {ci([np.mean(X[s]["online_nll"]["per_chunk"][-8:]) for s in SL])}')
    for rd in reads:
        pr(f'  == read {rd}: per exposure | answer | set | within | top1 | rank | fam (vs W0) | bind (vs W0)')
        for e in EX:
            if not all(rd in X[s][str(e)] for s in SL):continue
            mm=[measures(X[s][str(e)][rd],R[s]['W0'],ME[s]['items']) for s in SL]
            extra=f' | pending {[X[s][str(e)]["info"]["pending_tokens"] for s in SL]}' if rd=='IMM' else ''
            pr(f'    e{e:<4d} answer {ci([x["answer"] for x in mm])} | set {ci([x["set"] for x in mm])} | within {ci([x["within"] for x in mm])} | top1 {np.mean([x["top1"] for x in mm]):.3f} | rank {np.mean([x["rank"] for x in mm]):.2f} | fam {ci([x["fam"] for x in mm])} | bind {ci([x["bind"] for x in mm])}{extra}')
    pr('  == fast-weight norm after each exposure (IMM state) and finite flag')
    k0=[k for k in R[SL[0]]['W0_norm'] if k!='finite'][0]
    pr('    '+' | '.join(f'e{e} {np.mean([X[s][str(e)]["norm"][k0] for s in SL]):.2f} {all(X[s][str(e)]["norm"]["finite"] for s in SL)}' for e in EX)+f' (W0 {R[SL[0]]["W0_norm"][k0]:.2f})')
pr('\n== timing per seed (s) and peak memory (GiB): '+' | '.join(f'{s}: total {R[s]["total_s"]:.0f} peak {R[s]["peak_mem_gb"]:.1f}' for s in SL))
tk=R[SL[0]]['timing'];pr('   one exposure read (prefix forward + 256 candidate rows), u12 IMM per exposure: '+', '.join(f'{x:.1f}' for x in tk.get('u12_imm_s',[])))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
