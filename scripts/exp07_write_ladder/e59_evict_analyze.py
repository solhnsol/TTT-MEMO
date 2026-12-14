"""Analysis of job 1386c 'evict' (Context eviction, E59 [S1214-EVICT-OK]; CPU; NEW file; implementation thread 12/14; seeds paired, mean [95% t-CI] same-sign/n; no threshold).
Per read (16 x 16 raw scores S): top-1 = mean(argmax == gold) over the 16 rows (chance 1/16; FIGURE AXIS), matched binding (e59_intro_analyze.meas: d = S - W0 read the same way; gold dS minus the same place's dS under the other questions that list it), gold rank, gold log-prob, exact-match hints 0 / 1 (full-vocabulary argmax at the gold row's two answer positions = gold token).
W0 baseline of the binding (like against like): S|ga|t -> W0 S|ga|t; S|na|t -> W0 S|na|t where W0 has it (0 8192 16384 32768 65536), else W0 S|ga|t (marked *); B|ga|t -> W0 B|ga|t; B|na|t -> W0 B|ga|t (marked *, W0 has no B (na)); cut -> W0 cut.
Comparisons fixed in the spec: (ga) t = 16384 ISO1 - NAT and NAT - W0; (ga) t = 0 per arm; (na) t = 16384 32768 65536 ISO1 - NAT; ISO1 (na) - (ga); carried - cut at 8192 9216 16384; boundary shape (descriptive); d-binned top-1 (d = answer-prediction position - last in-stream mention's first place token; window = 8192 positions back, q - k <= 8191).
  python e59_evict_analyze.py --dir experiments/exp07_write_ladder/evict [--seeds 231,232,233,234] [--fig out.png]"""
import sys,json,os,random,numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp07_write_ladder/evict');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];FIG=g('--fig')
ARMS=('W0','NAT','ISO1')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)==0:return f'{"-":>8s}'
    if len(x)<2:return f'{x.mean():8.3f}'
    m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
R={(arm,s):json.load(open(f'{D}/evict_{arm}_s{s}.json')) for arm in ARMS for s in SEEDS}
def base_key(k,s):
    w=R[('W0',s)]['reads']
    if k in w:return k,''
    tail,cond,t=k.split('|');alt=f'{tail}|ga|{t}'
    return (alt,'*') if alt in w else (None,'')
def meas(arm,s,k):
    j=R[(arm,s)];r=j['reads'].get(k)
    if r is None:return None
    S=np.asarray(r['S'],float);gold=S[:,0];rank=(S>gold[:,None]).sum(1)+1;o=dict(top1=float(np.mean(S.argmax(1)==0)),rank=float(rank.mean()),logp=float(gold.mean()),fac=(S.argmax(1)==0).astype(float))
    if 'top2' in r:
        t2=np.asarray(r['top2']);gi=np.asarray(j['gold_ids']);o['em0']=float(np.mean(t2[:,0]==gi[:,0]));o['em1']=float(np.mean(t2[:,1]==gi[:,1]))
    if 'd' in r:o['d']=np.asarray(r['d'])
    bk,_=base_key(k,s)
    if bk is not None:
        d=S-np.asarray(R[('W0',s)]['reads'][bk]['S'],float);cf=cands(s)
        ctl=[np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
        o['bind']=float(d[:,0].mean()-np.mean(ctl));o['fam']=float((d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean())
    return o
def vec(arm,k,key):
    out=[]
    for s in SEEDS:
        m=meas(arm,s,k);out.append(np.nan if (m is None or key not in m) else m[key])
    return np.asarray(out,float)
PLAN=R[('NAT',SEEDS[0])]['plan']
print(f'JOB 1386c evict, seeds {SEEDS}: mean [95% t-CI] same-sign/n (seed-paired)\n')
# ---------- checks
print('== CHECKS (max over seeds)')
for arm in ARMS:
    cs=[R[(arm,s)]['checks'] for s in SEEDS]
    em=max(max(c['engine_match_max_abs'].values()) for c in cs);pk=max(max(c['packed_vs_single_max_abs'].values()) for c in cs)
    r1=max(c['r1check_vs_stored_R1_max_abs (old packing offsets + bf16 context)'] for c in cs);bf=max(c['bf16_vs_fp32_read_t0_max_abs'] for c in cs);ta=max(c['true_append_bf16_max_abs'] for c in cs)
    rp=[c.get('phase1_repro') for c in cs];rps='n/a (no write)' if not any(rp) else f"W0 {max(x['W0_max_abs'] for x in rp):.3g}, dS {max(max(x['dS_max_abs'].values()) for x in rp):.3g} (refs {sorted({x['ref'].split('/')[-3]+'/'+x['ref'].split('/')[-2] for x in rp})})"
    ga0na0=max(np.abs(np.asarray(R[(arm,s)]['reads']['S|na|0']['S'])-np.asarray(R[(arm,s)]['reads']['S|ga|0']['S'])).max() for s in SEEDS)
    print(f'  {arm:4s}: engine match {em:.3g} (tol 0.05) | packed = single {pk:.3g} (tol 0.02) | phase-1 repro {rps} | (na) t0 = (ga) t0 {ga0na0:.3g} | true append bf16 {ta:.3g} | bf16 re-read t0 {bf:.3g} | R1 check vs stored R1 {r1:.3g}')
print('  R1 check, top-1 and binding of the re-read R1 context with the new reader vs the stored e128 R1 (NAT/ISO1; same W0 baseline):')
for arm in ('NAT','ISO1'):
    ref='kvmulti' if arm=='NAT' else 'cbo';t_new=[];t_old=[]
    for s in SEEDS:
        S=np.asarray(R[(arm,s)]['reads']['S|r1check']['S']);t_new.append(np.mean(S.argmax(1)==0))
        j=json.load(open(f'{D}/{ref}_s{s}.json'));W0=np.asarray(j['W0_R1']);dS=np.asarray(j['arms'][arm]['reads']['128']['dS1']);t_old.append(np.mean((W0+dS).argmax(1)==0))
    print(f'    {arm}: top-1 new {tci(t_new)} | stored {tci(t_old)} | new - stored {tci(np.asarray(t_new)-np.asarray(t_old))}')
print()
# ---------- curves
for key,lab in (('top1','ABSOLUTE TOP-1 (16 candidates, chance 0.0625) [FIGURE]'),('bind','MATCHED BINDING (vs W0 read the same way; * = W0 (ga) baseline)'),('rank','gold rank (1 = best)'),('logp','gold log-prob'),('em0','exact match, hint 0 (first answer token = full-vocab argmax)'),('fam','familiarity (exposed - never exposed, vs W0)')):
    print(f'== {lab}')
    for pk in ('S|ga','S|na','B|ga','B|na'):
        print(f'  -- {pk}   columns: '+' | '.join(ARMS)+' | ISO1-NAT | NAT-W0')
        for t in PLAN[pk]:
            k=f'{pk}|{t}';v={x:vec(x,k,key) for x in ARMS};star='*' if key in('bind','fam') and base_key(k,SEEDS[0])[1] else ' '
            print(f'   t={t:<6d}{star}'+' | '.join(tci(v[x]) for x in ARMS)+' | '+tci(v['ISO1']-v['NAT'])+' | '+tci(v['NAT']-v['W0']))
    print()
# ---------- fixed comparisons
print('== FIXED COMPARISONS (seed-paired): top-1 | matched binding')
def two(x,y,kx,ky=None,lab=''):
    ky=ky or kx;print(f'  {lab:46s} top-1 {tci(vec(x,kx,"top1")-(vec(y,ky,"top1") if y else 0))} | bind {tci(vec(x,kx,"bind")-(vec(y,ky,"bind") if y else 0))}')
for arm in ARMS:two(arm,None,'S|ga|0',lab=f'(ga) t=0 {arm} (level)')
two('ISO1','NAT','S|ga|16384',lab='(ga) t=16384 ISO1 - NAT');two('NAT','W0','S|ga|16384',lab='(ga) t=16384 NAT - W0')
two('ISO1','W0','S|ga|16384',lab='(ga) t=16384 ISO1 - W0')
for t in (16384,32768,65536):two('ISO1','NAT',f'S|na|{t}',lab=f'(na) t={t} ISO1 - NAT')
for t in (16384,32768,65536):two('NAT','W0',f'S|na|{t}',lab=f'(na) t={t} NAT - W0')
for t in (8192,16384,32768):two('ISO1','ISO1',f'S|na|{t}',f'S|ga|{t}',lab=f'ISO1 (na) - (ga) t={t}')
for t in (8192,16384,32768):two('NAT','NAT',f'S|na|{t}',f'S|ga|{t}',lab=f'NAT (na) - (ga) t={t}')
for t in (8192,9216,16384):
    for arm in ARMS:two(arm,arm,f'S|ga|{t}',f'S|cut|{t}',lab=f'carried - cut t={t} {arm}')
for t in (8192,16384):
    print(f'  cut t={t} levels: '+' | '.join(f'{x} {tci(vec(x,f"S|cut|{t}","top1"))}' for x in ARMS)+f' | ISO1-NAT cut top-1 {tci(vec("ISO1",f"S|cut|{t}","top1")-vec("NAT",f"S|cut|{t}","top1"))} bind {tci(vec("ISO1",f"S|cut|{t}","bind")-vec("NAT",f"S|cut|{t}","bind"))}')
print()
# ---------- d-binned
BINS=[(0,4096),(4096,7168),(7168,7680),(7680,8064),(8064,8192),(8192,8320),(8320,8704),(8704,9216),(9216,12288),(12288,1e9)]
def dbin(pk,arm,key='top1'):
    rows=[]
    for s in SEEDS:
        acc={b:[] for b in BINS}
        for t in PLAN[pk]:
            m=meas(arm,s,f'{pk}|{t}')
            if m is None or 'd' not in m:continue
            for f in range(16):
                for b in BINS:
                    if b[0]<=m['d'][f]<b[1]:acc[b].append(m['fac'][f])
        rows.append([np.mean(acc[b]) if acc[b] else np.nan for b in BINS])
    return np.asarray(rows)
print('== d-BINNED per-fact top-1 (pooled over the read points of the condition; d = answer position - last mention first place token; in window iff d <= 8191); n facts per bin from seed '+str(SEEDS[0]))
for pk in ('S|ga','S|na'):
    print(f'  -- {pk}')
    v={x:dbin(pk,x) for x in ARMS}
    for i,b in enumerate(BINS):
        n=sum(1 for t in PLAN[pk] for f in range(16) if (m:=meas('NAT',SEEDS[0],f'{pk}|{t}')) and b[0]<=m['d'][f]<b[1])
        print(f'   d in [{b[0]:>5d},{str(int(b[1])) if b[1]<1e9 else "inf":>5s}) n={n:<4d}'+' | '.join(f'{x} {tci(v[x][:,i])}' for x in ARMS)+' | ISO1-NAT '+tci(v['ISO1'][:,i]-v['NAT'][:,i]))
print()
# ---------- tail TTT diagnostics
print('== (na) tail TTT: mean CE of the tail chunks (first 8 | 8-31 | 32-63), mean clip coefficient, summed update norm (seed means)')
for arm in ARMS:
    for pk in ('S|na','B|na'):
        xs=[R[(arm,s)]['ttt'].get(pk) for s in SEEDS];xs=[x for x in xs if x]
        if not xs:continue
        ce=lambda a0,a1:np.mean([np.mean([y['ce'] for y in x[a0:a1]]) for x in xs if len(x)>a0])
        print(f'  {arm:4s} {pk}: CE {ce(0,8):.3f} | {ce(8,32):.3f} | {ce(32,64) if len(xs[0])>32 else float("nan"):.3f}; clip {np.mean([np.mean([y["coef"] for y in x]) for x in xs]):.3f}; sum update {np.mean([sum(y["update_norm"] for y in x) for x in xs]):.2f}; chunks {len(xs[0])}')
if FIG:
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    COL={'W0':'#8a8a8a','NAT':'#2b6cb0','ISO1':'#c05621'}
    fig,ax=plt.subplots(1,3,figsize=(16,4.6),sharey=True)
    for i,(pk,ttl) in enumerate((('S|ga','SQuAD tail, weights fixed (ga)'),('S|na','SQuAD tail, TTT continues (na)'),('B|ga','stream-like tail, weights fixed (ga)'))):
        for x in ARMS:
            ts=[t for t in PLAN[pk] if f'{pk}|{t}' in R[(x,SEEDS[0])]['reads']]
            if not ts:continue
            M=np.asarray([vec(x,f'{pk}|{t}','top1') for t in ts]);m=M.mean(1);h=stats.t.ppf(.975,len(SEEDS)-1)*M.std(1,ddof=1)/np.sqrt(len(SEEDS))
            xx=np.asarray(ts)/1024;ax[i].plot(xx,m,'-o',ms=3,color=COL[x],label=x);ax[i].fill_between(xx,m-h,m+h,color=COL[x],alpha=.15,lw=0)
        ax[i].axvspan(7296/1024,8064/1024,color='k',alpha=.06,lw=0);ax[i].axhline(1/16,color='k',ls=':',lw=1);ax[i].set_title(ttl,fontsize=10);ax[i].axvline(8,color='k',ls='--',lw=.8);ax[i].set_xlabel('tail tokens after the stream end (x1024)')
    ax[0].set_ylabel(f'absolute top-1 (16 cand.), {len(SEEDS)} seeds, 95% CI');fig.suptitle('dashed: t = 8192 (every fact mention out of the window); shaded: boundary grid 7296-8064; dotted: chance 1/16',fontsize=9,y=0.99);ax[0].legend(frameon=False)
    fig.tight_layout();fig.savefig(FIG,dpi=150);print('figure',FIG)
