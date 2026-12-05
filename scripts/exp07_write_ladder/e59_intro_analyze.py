"""Summary of job 1378 'intro' (E59 [S0504-INTROREAD-R4]; CPU; new file; implementation thread 12/05; descriptive, no threshold). Arms NAT and ISO1, exposures 8..128. Reads: ctx = R1 (SQuAD as context only, the stored number), bg = R1 after 8 chunks of plain TTT on the same SQuAD tokens (NAT: natural carried window; ISO1, W0: empty window); at the last exposure also bg0 (NAT, empty window) and the stream-like background tail ctxS / bgS (/ bgS0).
Measures (definitions of e59_ladder128_analyze.py) on S - W0: matched binding (MAIN: ISO1 - NAT at 128 after the background TTT), top-1 accuracy, gold / exposed wrong / never-exposed change, familiarity. The reads after TTT are given against TWO baselines: W0 read the same way after the same 8 chunks of TTT (W0 bg; like against like) and the plain W0 (W0 ctx).
Also: background-TTT diagnostics (CE of the first / last chunk, clip coefficient, summed update norm), the reference-identity table (max abs difference of the re-run R1 scores to the stored runs; must be 0) and the step checks.
  python e59_intro_analyze.py --dir DIR [--seeds 231,232,233,234]"""
import sys,json,os,random,numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];ARMS=('NAT','ISO1')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(S,W0,seed):
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cf=cands(seed);ctl=[np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(bind=d[:,0].mean()-np.mean(ctl),acc=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),fam=(d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean())
R={(arm,s):json.load(open(f'{D}/intro_{arm}_s{s}.json')) for arm in ARMS for s in SEEDS if os.path.exists(f'{D}/intro_{arm}_s{s}.json')}
print('1378 intro: files '+' '.join(f'{arm}:{sum((arm,s) in R for s in SEEDS)}' for arm in ARMS)+f' of seeds {SEEDS}; stopped: '+(' '.join(f'{k[0]}/{k[1]}' for k,v in R.items() if v.get('stopped')) or 'none'))
PTS=sorted({int(e) for v in R.values() for e in v['reads']});LAST=max(PTS) if PTS else None
BASE={'ctx':'ctx','bg':'bg','bg0':'bg','ctxS':'ctxS','bgS':'bgS','bgS0':'bgS'}      # like-against-like W0 baseline of every read
def val(arm,e,rd,key,base=None):
    out=[]
    for s in SEEDS:
        r=R.get((arm,s));x=(r or {}).get('reads',{}).get(str(e),{}).get(rd)
        out.append(meas(x,r['W0'][base or BASE[rd]],s)[key] if x is not None else np.nan)
    return np.array(out)
print('== reference identity: max abs difference of the re-run R1 scores to the stored run, per seed (must be 0)')
for arm in ARMS:print(f'  {arm}: '+' | '.join(f's{s} '+str({k:v for k,v in R[(arm,s)]['checks']['ref_max_abs'].items()}) for s in SEEDS if (arm,s) in R))
print('== step checks (NAT): TTT of e59_intro vs the engine steps, relative gradient-norm difference, first stream chunks | next chunks after the first point')
for s in SEEDS:
    if ('NAT',s) in R:c=R[('NAT',s)]['checks'];print(f'  s{s}: {[round(x,5) for x in c.get("first_chunks_gnorm_rel",[])]} | {[round(x,5) for x in c.get("next_chunks_gnorm_rel",[])]}')
LAB=dict(bind='R1 matched binding',acc='R1 top-1 accuracy (level)',gold='gold change',wrong='exposed wrong change',unexp='never-exposed change',fam='familiarity')
for key in LAB:
    print(f'== {LAB[key]}: ctx = background as context only; bg = after 8 chunks of background TTT (baseline: W0 after the same TTT) [bg vs plain W0 in brackets]')
    for e in PTS:print(f'  e{e:3d}: '+' | '.join(f'{arm} ctx {tci(val(arm,e,"ctx",key))} bg {tci(val(arm,e,"bg",key))} [{np.nanmean(val(arm,e,"bg",key,"ctx")):7.3f}]' for arm in ARMS))
    print(f'   ISO1 - NAT (seed-paired)'+(' [MAIN: bg at the last exposure]' if key=='bind' else '')+': ctx | bg | bg vs plain W0;   and bg - ctx within the arm: NAT | ISO1')
    for e in PTS:print(f'  e{e:3d}: {tci(val("ISO1",e,"ctx",key)-val("NAT",e,"ctx",key))} | {tci(val("ISO1",e,"bg",key)-val("NAT",e,"bg",key))} | {tci(val("ISO1",e,"bg",key,"ctx")-val("NAT",e,"bg",key,"ctx"))} ;  {tci(val("NAT",e,"bg",key)-val("NAT",e,"ctx",key))} | {tci(val("ISO1",e,"bg",key)-val("ISO1",e,"ctx",key))}')
if LAST:
    print(f'== extras at e{LAST}: NAT with the empty window (bg0), stream-like background tail (ctxS / bgS / bgS0); matched binding | top-1')
    for arm in ARMS:print(f'  {arm}: '+' | '.join(f'{rd} {tci(val(arm,LAST,rd,"bind"))} / {tci(val(arm,LAST,rd,"acc"))}' for rd in ('ctx','bg','bg0','ctxS','bgS','bgS0') if not np.isnan(val(arm,LAST,rd,'bind')).all()))
    print('   ISO1 - NAT, matched binding: bgS '+tci(val('ISO1',LAST,'bgS','bind')-val('NAT',LAST,'bgS','bind'))+' | ISO1 bg - NAT bg0 (both empty window) '+tci(val('ISO1',LAST,'bg','bind')-val('NAT',LAST,'bg0','bind'))+' | NAT bg - NAT bg0 '+tci(val('NAT',LAST,'bg','bind')-val('NAT',LAST,'bg0','bind')))
print('== W0 after the background TTT: top-1 and mean gold score, ctx | bg | ctxS | bgS (seed mean)')
for arm in ARMS:
    rs=[R[(arm,s)]['W0'] for s in SEEDS if (arm,s) in R]
    if rs:print(f'  (from the {arm} files) '+' | '.join(f'{rd} {np.mean([np.mean(np.asarray(w[rd]).argmax(1)==0) for w in rs]):.3f} / {np.mean([np.asarray(w[rd])[:,0].mean() for w in rs]):7.3f}' for rd in ('ctx','bg','ctxS','bgS') if all(rd in w for w in rs)))
print('== background TTT diagnostics (seed mean): CE of chunk 1 -> chunk 8 | mean clip coefficient | summed update norm')
def tt(arm,key):
    xs=[R[(arm,s)]['ttt'].get(key) for s in SEEDS if (arm,s) in R];xs=[x for x in xs if x]
    return None if not xs else f'{np.mean([x[0]["ce"] for x in xs]):.3f} -> {np.mean([x[-1]["ce"] for x in xs]):.3f} | {np.mean([np.mean([y["coef"] for y in x]) for x in xs]):.3f} | {np.mean([sum(y["update_norm"] for y in x) for x in xs]):.3f}'
for arm in ARMS:
    for key in ['W0|bg','W0|bgS']+[f'{e}|{v}' for e in PTS for v in ('bg','bg0','bgS','bgS0')]:
        t=tt(arm,key)
        if t:print(f'  {arm} {key:9s}: {t}')
GEN=g('--gen');GREF=g('--gen-ref')
if GEN:
    G_={s:json.load(open(f'{GEN}/geneval_s{s}.json')) for s in SEEDS if os.path.exists(f'{GEN}/geneval_s{s}.json')};GR_={s:json.load(open(f'{GREF}/geneval_s{s}.json')) for s in SEEDS if GREF and os.path.exists(f'{GREF}/geneval_s{s}.json')}
    def gv(src,arm,s,h,k):
        r=src.get(s);r=None if r is None else (r['W0'] if arm=='W0' else r['arms'].get(arm));d=(r or {}).get(str(h));return d['rates'][k] if d and d['rates'] else np.nan
    if G_:
        for h in (0,1):
            print(f'== generation eval after the background TTT, hint {h} (greedy exact match): correct | other read fact | binding;  stored plain weights for comparison')
            for arm in ('NATbg','NATbg0','ISO1bg'):print(f'  {arm}: '+' | '.join(tci([gv(G_,arm,s,h,k) for s in SEEDS]) for k in ('correct','other_read','binding')))
            for arm in ('W0','NAT','ISO1'):
                if GR_:print(f'  {arm} (stored, job 1372): '+' | '.join(tci([gv(GR_,arm,s,h,k) for s in SEEDS]) for k in ('correct','other_read','binding')))
            print('  correct, ISO1bg - NATbg: '+tci([gv(G_,'ISO1bg',s,h,'correct')-gv(G_,'NATbg',s,h,'correct') for s in SEEDS]))
