"""[_b (12/29): + --prefix (pc for job 1418, pc_supp for the E2-TTT supplementary streams); for the E2-TTT KV-REMOVED read only streams with written_tokens > 0 are aggregated (a stream with nothing written leaves the fast weights at W0: no memory is tested), their count is printed; repetitions taken from the data (R = 1 / 8, or R_w of the supplementary streams).]
Analysis of the native-TTT positive control (Hans 12/29 KST; CPU; NEW file; implementation thread 12/29; descriptive).
Per model, read, format (F1 training prefix / F2 paraphrase / F3 R1 question), fact count n and repetitions R (fwd and rev orders pooled; units = fact sets x worlds, t-CI over units):
  log p of the gold, of the exposed others (mean), of the never-exposed (mean); top-1 among the n exposed (chance 1/n) and among all n + 4 (chance 1/(n+4));
  familiarity = (mean exposed - mean never) minus the same at the W0 read;
  matched binding (n >= 2, original streams) = for every place p of the set: log p(p | its own subject) - mean over the other subjects of the stream of log p(p | that subject) (the place prior cancels; no W0 needed), also W0-corrected;
  swap effect (n = 2) = [log p(P_A | A) - log p(P_B | A)] in the original stream minus the same in the place-swapped stream (same words, pairing exchanged; > 0 = the preferred answer follows the subject), averaged over A and B.
  python3 e63_pc_analyze.py --dir D --models tttlin,tttmlp,e2ttt [--worlds 231,232] [--out FILE]"""
import sys,json,os,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
PFX=g('--prefix','pc');D=g('--dir');MODELS=g('--models','tttlin,tttmlp,e2ttt').split(',');WS=[int(x) for x in g('--worlds','231,232').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray(v,float);n=len(v);m=v.mean()
    if n<2:return f'{m:7.3f} (n {n})'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
READS={'tttlin':('frozen','native'),'tttmlp':('frozen','native'),'e2ttt':('kv_removed','kv_kept')}
pr('Native-TTT POSITIVE CONTROL (facts only, no background; read right after the last exposure). Units = fact sets x worlds; mean [95 % t-CI] same-sign/units.')
for M in MODELS:
    R={w:json.load(open(f'{D}/{PFX}_{M}_s{w}.json')) for w in WS if os.path.exists(f'{D}/{PFX}_{M}_s{w}.json')}
    if not R:pr(f'\n#### {M}: no output');continue
    pr(f'\n################ {M} (worlds {sorted(R)})')
    ex=[s for w in R for s in R[w]['streams']]
    if M=='e2ttt':pr('  E2-TTT fast-weight writing: streams with 0 written tokens (shorter than 512: fast weights = W0, only the SWA window can use the facts) '+str(sum(1 for s in ex if s['written_tokens']==0))+f'/{len(ex)}; rows crossing a 512 boundary inside the query (KV kept): {sum(s["rows_crossing_512_in_query"] for s in ex)}; fast-weight relative change vs W0 by (n, R): '+', '.join(f'{n}/{r}: {np.mean([s["state_w0_rel"] for s in ex if s["n"]==n and s["reps"]==r]):.3f}' for n in (1,2,4,12) for r in (1,8)))
    else:pr(f'  padding to the 16-token mini-batch: {np.mean([s["pad_tokens"] for s in ex]):.1f} separator tokens per stream on average; inner-state relative change vs W0 by (n, R): '+', '.join(f'{n}/{r}: {np.mean([s["state_W1_rel"] for s in ex if s["n"]==n and s["reps"]==r]):.3f}' for n in (1,2,4,12) for r in (1,8)))
    for rd in READS[M]+('W0',):
        pr(f'\n  ==== read {rd}')
        for fmt in ('F1','F2','F3'):
            pr(f'   -- format {fmt} ({"training prefix" if fmt=="F1" else "paraphrase" if fmt=="F2" else "R1 question"})')
            for n in (1,2,4,12):
                for reps in sorted({s['reps'] for w in R for s in R[w]['streams'] if s['n']==n}):
                    U=collections.defaultdict(list)
                    for w in R:
                        for s in R[w]['streams']:
                            if s['n']!=n or s['reps']!=reps or s['cf']:continue
                            if rd=='kv_removed' and s.get('written_tokens',1)==0:continue
                            key=(w,s['set_idx'])
                            qs=[q for q in s['queries'] if q['fmt']==fmt]
                            for q in qs:
                                lp=np.asarray(q[rd]);w0=np.asarray(q['W0']);c=q['cands'];gi=c.index(q['gold']);exm=np.arange(n);nev=np.arange(n,len(c))
                                oth=[j for j in exm if j!=gi]
                                U[key].append(dict(gold=lp[gi],oth=lp[oth].mean() if oth else np.nan,nev=lp[nev].mean(),top1e=float(np.argmax(lp[:n])==gi),top1a=float(np.argmax(lp)==gi),fam=(lp[:n].mean()-lp[nev].mean())-(w0[:n].mean()-w0[nev].mean())))
                            if n>=2:
                                for q in qs:
                                    c=q['cands'];p=q['gold'];j=c.index(p);own=np.asarray(q[rd])[j];ow0=np.asarray(q['W0'])[j]
                                    others=[np.asarray(o[rd])[o['cands'].index(p)] for o in qs if o is not q];o0=[np.asarray(o['W0'])[o['cands'].index(p)] for o in qs if o is not q]
                                    U[key][-1].setdefault('bind_list',[]) if False else None
                                    U[('b',)+key].append(dict(bind=own-np.mean(others),bind_w0c=(own-np.mean(others))-(ow0-np.mean(o0))))
                    keys=[k for k in U if k[0]!='b'];
                    if not keys:continue
                    agg=lambda f:[np.nanmean([d[f] for d in U[k]]) for k in keys]
                    line=f'    n {n:2d} R {reps}: gold lp {ci(agg("gold"))} | exposed others {ci(agg("oth")) if n>1 else "   -   "} | never {ci(agg("nev"))} | top1 exposed {np.mean(agg("top1e")):.3f} (chance {1/n:.3f}) all {np.mean(agg("top1a")):.3f} (chance {1/(n+4):.3f})'+('' if rd=='W0' else f' | fam {ci(agg("fam"))}')
                    if n>=2:
                        bk=[k for k in U if k[0]=='b'];line+=f' | binding {ci([np.mean([d["bind"] for d in U[k]]) for k in bk])}'+('' if rd=='W0' else f' (W0-corr {ci([np.mean([d["bind_w0c"] for d in U[k]]) for k in bk])})')
                    pr(line)
        # swap effect (n = 2)
        pr(f'   -- n = 2 place-swap effect (original - swapped preference for the subject\'s original place; > 0 = answer follows the subject), units = pairs x worlds, orders pooled')
        for fmt in ('F1','F2','F3'):
            for reps in sorted({s['reps'] for w in R for s in R[w]['streams'] if s['n']==2}):
                E=collections.defaultdict(list)
                for w in R:
                    S2={(s['set_idx'],s['reps'],s['order'],s['cf']):s for s in R[w]['streams'] if s['n']==2}
                    for (si,r,o,cf),s in S2.items():
                        if cf or r!=reps:continue
                        if rd=='kv_removed' and (s.get('written_tokens',1)==0 or S2.get((si,r,o,True),{}).get('written_tokens',1)==0):continue
                        t=S2.get((si,r,o,True))
                        if t is None:continue
                        A,B_=s['set']
                        for f,pa,pb in ((A,A,B_),(B_,B_,A)):
                            qo=[q for q in s['queries'] if q['fact']==f and q['fmt']==fmt][0];qc=[q for q in t['queries'] if q['fact']==f and q['fmt']==fmt][0]
                            pref=lambda q:np.asarray(q[rd])[q['cands'].index(pa)]-np.asarray(q[rd])[q['cands'].index(pb)]
                            E[(w,si)].append(pref(qo)-pref(qc))
                pr(f'    {fmt} R {reps}: swap effect {ci([np.mean(v) for v in E.values()])}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
