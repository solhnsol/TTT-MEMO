"""CPU re-analysis of the update-window sweeps 1406b (BindBench U12, seeds 231-238) and 1407b (FictionalQA web-v2, worlds 211-218) (Hans 12/27 KST request: two-dataset comparison table, FQA per-world heterogeneity / leave-one-world-out / shared-event sensitivity / per-fact factors, window response curves, FQA familiarity sources, comparison with the earlier FQA selective masks V2F / V3F / V2S / ISO1; EXPLORATORY: the pre-specified validation result of 1406b / 1407b stays as reported; CPU only, stored results only, nothing estimated; NEW file; implementation thread 12/27).
Stage 1 (one process per dataset, because the FQ world loader patches the shared modules):
  python3 e62_wsweep_reanalysis.py collect --ds bb|fq --out J.json
    per seed and arm: R1 at every stored exposure (per fact: matched binding, familiarity, answer / candidate-set / within-set NLL over the 12 exposed candidates, top-1, rank, absolute log p of the gold, of the 11 exposed others and of the 4 never-exposed candidates, all also for W0), the in-window read R8f / R8mf at 128 (same per-fact measures vs W0 R8f / R8mf), D_own per fact (ORIG / OWN place NLL, all read points and k >= 103, sentence order), online NLL per token class (chunks 64-127 and all), access per seed (e61_wsweep_access_b json); FQ also: the earlier selective-mask cells (1380 grid V0F / V2F / V3F, 1382 V2S, 1380 ISO1) R1 per fact, and per-fact features (event, qid, number of distinct expressions in the stream, fact-sentence length, answer offset in the sentence, distance to the nearest earlier same-fact token).
Stage 2: python3 e62_wsweep_reanalysis.py report --bb J1 --fq J2 --out-prefix P     -> P_s1_tables.txt ... P_s5_selective.txt
Matched binding of fact p (as e61_wsweep_analyze): d[p, gold] - mean over the other questions q that list p among their 11 exposed others of d[q, p], d = score - W0 score; familiarity of question p: mean d over its 11 exposed others - mean d over its 4 never-exposed candidates; seed / world value = mean over the 16 facts."""
import sys,os,json,math,random,pathlib,hashlib,itertools
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
WS=(64,256,512,768,1024,2048,4096);ARMS=tuple(f'B{w}' for w in WS)+('NAT',);WOF={**{f'B{w}':w for w in WS},'NAT':8192}
E12=ROOT/'experiments/exp12_decomp';E07=ROOT/'experiments/exp07_write_ladder'
CFG={'bb':dict(dir=E12/'wsweep',w0=E12/'viscand',seeds=list(range(231,239)),access=E12/'wsweep/access_b_u12.json'),
     'fq':dict(dir=E12/'fqwsweep',w0=E12/'fqwsweep/w0',seeds=list(range(211,219)),access=E12/'wsweep/access_b_fq.json')}
SRC={}
def jl(p):
    p=pathlib.Path(p);SRC[str(p)]=hashlib.md5(open(p,'rb').read()).hexdigest();return json.load(open(p))
def cands12(s):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def perfact(S,W,s):
    """per-fact measures of a 16 x 16 score matrix S vs W0 W (rows = read facts, col 0 gold, 1..11 exposed others, 12..15 never exposed)"""
    S=np.asarray(S,float)[:16];W=np.asarray(W,float)[:16];C=S[:,:12];d=S-W;cf=cands12(s)
    bind=[float(d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]])) for p in range(16)]
    return dict(bind=bind,fam=(d[:,1:12].mean(1)-d[:,12:16].mean(1)).tolist(),answer=(-S[:,0]).tolist(),set=(-lse(C)).tolist(),within=(lse(C)-S[:,0]).tolist(),
                top1=(C.argmax(1)==0).astype(float).tolist(),rank=(1+(C[:,1:]>C[:,:1]).sum(1)).astype(float).tolist(),lp_gold=S[:,0].tolist(),lp_exp=S[:,1:12].mean(1).tolist(),lp_never=S[:,12:16].mean(1).tolist())
def collect(ds,out):
    c=CFG[ds];D=c['dir'];R=dict(ds=ds,seeds=c['seeds'],arms=list(ARMS),seed={})
    if ds=='fq':
        import fq_e2e as FE;FE.install()
    import e59_onlinenll as ON
    acc=jl(c['access']) if c['access'].exists() else {}
    for s in c['seeds']:
        r=dict(r1={},win={},down={},online={},access=acc.get(str(s)))
        kv={}
        for g in ('ga','gb'):
            j=jl(D/g/f'kvmulti_s{s}.json');W0=j['W0_R1']
            for a,v in j['arms'].items():kv[a]=v
        EX=sorted(int(e) for e in kv['NAT']['reads'])
        r['r1']['W0']={str(e):perfact(W0,W0,s) for e in EX}
        for a in ARMS:r['r1'][a]={str(e):perfact(np.asarray(W0,float)+np.asarray(kv[a]['reads'][str(e)]['dS1'],float),W0,s) for e in EX}
        w8=jl(D/'win8'/f'win8f_s{s}.json')
        for v in ('R8f','R8mf'):
            r['win'][v]={'W0':perfact(w8['W0'][v],w8['W0'][v],s),**{a:perfact(w8['arms'][a][v],w8['W0'][v],s) for a in ARMS}}
        w,ids,sha,ap=ON.world(s);CM=ON.class_masks(w['chunks'],ap,128)
        for a in ('NOTTT',)+ARMS:
            base=c['w0'] if a=='NOTTT' else next(D/g for g in ('ga','gb') if (D/g/f'viscand_{a}_s{s}.json').exists())
            p=base/f'viscand_{a}_s{s}.json'
            if not p.exists():continue
            vc=jl(p);z=np.load(base/f'onlinenll_{a}_s{s}.npz');SRC[str(base/f'onlinenll_{a}_s{s}.npz')]='npz'
            r['online'][a]={f'{cl}|{lo}':float(z['nll'][lo:][CM[cl][lo:]&z['valid'][lo:].astype(bool)].mean()) for cl in ('all','ans','ans_read','fact','bg') for lo in (0,64)}
            fx={}
            for k in vc['read_points']:
                for i,t in enumerate(vc['tables'][str(k)]):
                    e=fx.setdefault((k,t['fact']),dict(order=t['order'],ORIG=0.0,OWN=0.0))
                    for kp in ('ORIG','OWN'):e[kp]+=vc['reads'][str(k)][kp]['place'][i]
            dn={}
            for bl,ks in (('all',vc['read_points']),('late',[k for k in vc['read_points'] if k>=96])):
                for f_ in range(16):
                    xs=[fx[(k,f_)] for k in ks if (k,f_) in fx];dn[f'{bl}|{f_}']=dict(order=xs[0]['order'],ORIG=float(np.mean([x['ORIG'] for x in xs])),OWN=float(np.mean([x['OWN'] for x in xs])),order_share_name_first=float(np.mean([x['order']=='name_first' for x in xs])))
                    dn[f'{bl}|{f_}']['facts_by_order']={o:[float(np.mean([x['OWN']-x['ORIG'] for x in xs if x['order']==o]))] for o in ('name_first','place_first') if any(x['order']==o for x in xs)}
                    dn[f'{bl}|{f_}']['ORIG_by_order']={o:float(np.mean([x['ORIG'] for x in xs if x['order']==o])) for o in ('name_first','place_first') if any(x['order']==o for x in xs)}
                    dn[f'{bl}|{f_}']['OWN_by_order']={o:float(np.mean([x['OWN'] for x in xs if x['order']==o])) for o in ('name_first','place_first') if any(x['order']==o for x in xs)}
            r['down'][a]=dn
        if ds=='fq':
            g=jl(E07/'fq_e2e_pod/fq_e2e'/f'grid_s{s}.json');v2=jl(E07/'fq_e2e_v2s'/f'grid_s{s}.json');cb=jl(E07/'fq_e2e_pod/fq_e2e'/f'cbo_s{s}.json');Wg=g['W0_R1']
            r['w0_same_as_1380']=float(np.abs(np.asarray(Wg,float)-np.asarray(W0,float)).max())
            r['sel']={'W0':perfact(Wg,Wg,s)}
            for nm,src in (('V0F',g),('V2F',g),('V3F',g),('V2S',v2),('ISO1',cb)):
                r['sel'][nm]=perfact(np.asarray(src['W0_R1'],float)+np.asarray(src['arms'][nm]['reads']['128']['dS1'],float),src['W0_R1'],s)
            wf=FE.world_file(s);wj=jl(wf);feat=[]
            for f_ in range(16):
                f=wj['facts'][f_];sl=[];off=[];anc=set();gap=[]
                for k in range(128):
                    for x in wj['chunk_sents'][k]:
                        if int(x['fact'])==f_:
                            sl.append(int(x['end'])-int(x['start']));anc.add(int(x['anchor']));pp=wj['answer_pos'][k].get(str(f_)) or []
                            if pp:off.append(int(pp[0])-int(x['start']))
                            prev=[(k2,y) for k2 in range(max(0,k-8),k+1) for y in wj['chunk_sents'][k2] if int(y['fact'])==f_ and (k2<k or int(y['end'])<=int(x['start']))]
                            if prev and k>=1:k2,y=max(prev,key=lambda t:t[0]*1024+int(t[1]['end']));gap.append(k*1024+int(x['start'])-(k2*1024+int(y['end'])))
                feat.append(dict(fact=f_,event=f['event'],qid=f['qid'],n_expr_stream=len(anc),n_expr_world=len(f['anchors']),sent_len=float(np.mean(sl)),ans_offset=float(np.mean(off)) if off else None,prev_gap=float(np.mean(gap)) if gap else None,gold_ntok=None))
            r['features']=feat
        R['seed'][str(s)]=r;print(f'{ds} seed {s} collected',flush=True)
    R['sources']=SRC;json.dump(R,open(out,'w'));print('wrote',out,flush=True)
# ---------------- report
from scipy import stats
def ci(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)];n=len(v);m=v.mean()
    if n<2:return f'{m:8.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:8.3f} [{m-h:7.3f},{m+h:7.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def welch(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a.mean()-b.mean();va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b);se=math.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));h=stats.t.ppf(.975,df)*se;p=2*stats.t.sf(abs(d/se),df)
    return f'{d:+8.3f} [{d-h:7.3f},{d+h:7.3f}] Welch df {df:.1f} p {p:.3g}'
LAB={**{f'B{w}':f'W{w}' for w in WS},'NAT':'NAT8192','NOTTT':'W0','W0':'W0'}
def sv(J,f):return [f(J['seed'][str(s)],s) for s in J['seeds']]
def m16(x):return float(np.mean(x))
def report(bb,fq,P):
    J={'bb':json.load(open(bb)),'fq':json.load(open(fq))};NM={'bb':'BindBench U12 (seeds 231-238)','fq':'FictionalQA (worlds 211-218)'}
    # ---------- section 1
    L=[];pr=lambda *x:L.append(' '.join(str(y) for y in x))
    pr('S1 two-dataset comparison table (EXPLORATORY re-analysis; the pre-specified W768 / W1024 primary-endpoint result of 1406b / 1407b is unchanged). Per W: seed / world mean [95 % t-CI] same-sign/n of the absolute value || seed-paired arm - NAT [95 % t-CI].')
    for ds in ('bb','fq'):
        X=J[ds];pr(f'\n################ {NM[ds]}')
        pr('== R1 out-of-window, exposure 128 (C = 12 exposed candidates)')
        for key in ('bind','fam','answer','set','within','top1','rank'):
            pr(f'  -- {key}')
            for a in ('W0',)+ARMS:
                if a=='W0' and key in ('bind','fam'):continue
                v=sv(X,lambda r,s,a=a:m16(r['r1'][a]['128'][key]));line=f'    {LAB[a]:8s} {ci(v)}'
                if a not in ('W0','NAT'):line+=f' || - NAT {ci(np.asarray(v)-np.asarray(sv(X,lambda r,s:m16(r["r1"]["NAT"]["128"][key]))))}'
                pr(line)
        for vv in ('R8f','R8mf'):
            pr(f'== in-window {vv} at exposure 128 (context chunks 120-127, first context chunk hidden from the questions): bind / fam vs W0 and absolute within / top-1 / rank')
            for key in ('bind','fam','within','top1','rank'):
                pr(f'  -- {key}')
                for a in ('W0',)+ARMS:
                    if a=='W0' and key in ('bind','fam'):continue
                    v=sv(X,lambda r,s,a=a:m16(r['win'][vv][a][key]));line=f'    {LAB[a]:8s} {ci(v)}'
                    if a!='W0':line+=f' || - W0 {ci(np.asarray(v)-np.asarray(sv(X,lambda r,s:m16(r["win"][vv]["W0"][key]))))}' if key not in ('bind','fam') else ''
                    if a not in ('W0','NAT'):line+=f' || - NAT {ci(np.asarray(v)-np.asarray(sv(X,lambda r,s:m16(r["win"][vv]["NAT"][key]))))}'
                    pr(line)
        for bl in ('late','all'):
            for order in ('name_first','all'):
                pr(f'== D_own = OWN - ORIG place NLL per fact, read points {"k >= 103 [MAIN]" if bl=="late" else "all"}, sentences {order}')
                def dv(r,a,key,bl=bl,order=order):
                    xs=[]
                    for f_ in range(16):
                        e=r['down'][a][f'{bl}|{f_}']
                        if order=='all':xs.append(e['OWN']-e['ORIG'] if key=='D' else e[key])
                        elif order in e['ORIG_by_order']:xs.append(e['OWN_by_order'][order]-e['ORIG_by_order'][order] if key=='D' else e[f'{key}_by_order'][order])
                    return float(np.mean(xs)) if xs else float('nan')
                for a in ('NOTTT',)+ARMS:
                    if not all(a in X['seed'][str(s)]['down'] for s in X['seeds']):pr(f'    {LAB[a]:8s} not stored');continue
                    o,w_,d=[sv(X,lambda r,s,a=a,k=k:dv(r,a,k)) for k in ('ORIG','OWN','D')];line=f'    {LAB[a]:8s} ORIG {ci(o)} | OWN {ci(w_)} | D_own {ci(d)}'
                    if a not in ('NOTTT','NAT'):line+=f' || D_own - NAT {ci(np.asarray(d)-np.asarray(sv(X,lambda r,s:dv(r,"NAT","D"))))}'
                    pr(line)
        for lo,lab in (('64','chunks 64-127 [MAIN]'),('0','all 128 chunks')):
            pr(f'== online NLL on the common original stream, {lab} (mean per token)')
            for cl in ('all','ans_read','ans','fact','bg'):
                pr(f'  -- {cl}')
                for a in ('NOTTT',)+ARMS:
                    if not all(a in X['seed'][str(s)]['online'] for s in X['seeds']):pr(f'    {LAB[a]:8s} not stored (W0 online reads come from job 1404b, still running)' if ds=='bb' else f'    {LAB[a]:8s} not stored');continue
                    v=sv(X,lambda r,s,a=a:r['online'][a][f'{cl}|{lo}']);line=f'    {LAB[a]:8s} {ci(v)}'
                    if a not in ('NOTTT','NAT'):line+=f' || - NAT {ci(np.asarray(v)-np.asarray(sv(X,lambda r,s:r["online"]["NAT"][f"{cl}|{lo}"])))}'
                    pr(line)
        pr('== actual access (update forward, band W; chunks 7..127 every 8; per fact sentence): same-fact visible (query, key) pair share | accessible earlier same-fact sentences | accessible earlier other-fact sentences')
        WA=(64,256,512,768,1024,2048,4096,8192)
        for i,Wv in enumerate(WA):
            pr(f'    W{Wv:<5d} same-fact pair share {ci(sv(X,lambda r,s:r["access"]["same"][i]))} | same-fact sentences {ci(sv(X,lambda r,s:r["access"]["n_prev_visible"][i]))} | other-fact sentences {ci(sv(X,lambda r,s:r["access"]["n_other_visible"][i]))}')
    open(P+'_s1_tables.txt','w').write('\n'.join(L)+'\n')
    # ---------- section 2 FQ heterogeneity
    L=[];X=J['fq'];SL=X['seeds']
    pr('S2 FictionalQA per-world heterogeneity (EXPLORATORY). Binding = R1 e128 matched binding (vs W0); change = arm - NAT of the same world.')
    pr('== per-world binding change (arm - NAT), rows = worlds, columns = W')
    pr('    world  '+' '.join(f'{LAB[a]:>8s}' for a in ARMS[:-1])+'   NAT level')
    Dw={a:np.asarray(sv(X,lambda r,s,a=a:m16(r['r1'][a]['128']['bind'])-m16(r['r1']['NAT']['128']['bind']))) for a in ARMS[:-1]}
    natl=sv(X,lambda r,s:m16(r['r1']['NAT']['128']['bind']))
    for i,s in enumerate(SL):pr(f'    {s}    '+' '.join(f'{Dw[a][i]:+8.3f}' for a in ARMS[:-1])+f'   {natl[i]:+.3f}')
    pr('    mean   '+' '.join(f'{Dw[a].mean():+8.3f}' for a in ARMS[:-1]))
    pr('    median '+' '.join(f'{np.median(Dw[a]):+8.3f}' for a in ARMS[:-1]))
    pr('== dominance: share of the summed positive change carried by the largest world; robust summaries (median, 20 % trimmed mean, Huber-free); one-world influence = mean - leave-one-out mean')
    for a in ARMS[:-1]:
        v=Dw[a];top=int(np.argmax(v));pos=v[v>0].sum();infl=[v.mean()-np.delete(v,i).mean() for i in range(len(v))]
        pr(f'    {LAB[a]:6s} mean {v.mean():+.3f} median {np.median(v):+.3f} trimmed20 {stats.trim_mean(v,0.2):+.3f} | largest world {SL[top]} ({v[top]:+.3f}) = {v[top]/pos if pos>0 else float("nan"):.2f} of the positive sum | max influence {SL[int(np.argmax(np.abs(infl)))]} {infl[int(np.argmax(np.abs(infl)))]:+.3f}')
    pr('== leave-one-world-out (LOWO): change vs NAT over the remaining 7 worlds, mean [95 % t-CI] same-sign/7')
    for a in ARMS[:-1]:
        pr(f'  {LAB[a]}');[pr(f'    without {s}: {ci(np.delete(Dw[a],i))}') for i,s in enumerate(SL)]
    # shared events
    F={s:X['seed'][str(s)]['features'] for s in SL}
    ev={};[ev.setdefault(F[s][f]['event'],[]).append((s,f)) for s in SL for f in range(16)]
    qd={};[qd.setdefault(F[s][f]['qid'],[]).append((s,f)) for s in SL for f in range(16)]
    pr(f'== shared events across worlds: {len(ev)} distinct events over 128 read slots (worlds per event: {dict(sorted(__import__("collections").Counter(len(v) for v in ev.values()).items()))}); {len(qd)} distinct questions (qid) (qids in >= 2 worlds: {sum(len(v)>1 for v in qd.values())})')
    def fact_change(a,s,f):return X['seed'][str(s)]['r1'][a]['128']['bind'][f]-X['seed'][str(s)]['r1']['NAT']['128']['bind'][f]
    pr('   sensitivity A (fact level, event-clustered): per event the mean fact change over its slots, then mean [t-CI] over the events (each event counts once)')
    pr('   sensitivity B (qid-clustered): the same over the distinct questions')
    pr('   sensitivity C (first occurrence only): every event kept only in its first world (211 -> 218 order), world means of the kept facts, then over worlds')
    for a in ARMS[:-1]:
        A_=[np.mean([fact_change(a,s,f) for s,f in v]) for v in ev.values()];B_=[np.mean([fact_change(a,s,f) for s,f in v]) for v in qd.values()]
        seen=set();keep={s:[] for s in SL}
        for s in SL:
            for f in range(16):
                e=F[s][f]['event']
                if e not in seen:seen.add(e);keep[s].append(f)
        C_=[np.mean([fact_change(a,s,f) for f in keep[s]]) for s in SL if keep[s]]
        pr(f'    {LAB[a]:6s} A events {ci(A_)} | B qids {ci(B_)} | C first-occurrence worlds {ci(C_)} (facts kept per world {[len(keep[s]) for s in SL]})')
    pr('== per-fact effect distribution (128 facts = 8 worlds x 16): fact binding change vs NAT, quantiles; share > 0')
    for a in ARMS[:-1]:
        v=np.asarray([fact_change(a,s,f) for s in SL for f in range(16)]);q=np.percentile(v,[5,25,50,75,95])
        pr(f'    {LAB[a]:6s} p5 {q[0]:+.2f} p25 {q[1]:+.2f} median {q[2]:+.2f} p75 {q[3]:+.2f} p95 {q[4]:+.2f} | mean {v.mean():+.3f} | share > 0 {np.mean(v>0):.3f}')
    pr('== per-fact factors vs the fact binding change (W768, W1024 and the mean over W64-W1024): Spearman rho over the 128 facts, world-cluster bootstrap 95 % CI (2000 resamples of worlds), and the within-world rho (factor and change centred per world)')
    pr('   factors: n_expr_stream = distinct expressions (anchors) of the fact used in the stream; sent_len = fact-sentence length (tokens); ans_offset = answer start - sentence start (tokens) [the subject position is NOT stored in the FQ worlds, so the subject-answer distance is approximated by the answer offset in the sentence]; prev_gap = distance (tokens) from a sentence to the end of the previous mention of the same fact (mean over chunks)')
    rng=np.random.default_rng(0)
    for a,lab in (('B768','W768'),('B1024','W1024'),('MEAN','mean W64-W1024')):
        ch=np.asarray([[np.mean([fact_change(b,s,f) for b in ('B64','B256','B512','B768','B1024')]) if a=='MEAN' else fact_change(a,s,f) for f in range(16)] for s in SL])
        for fk in ('n_expr_stream','sent_len','ans_offset','prev_gap'):
            x=np.asarray([[F[s][f][fk] if F[s][f][fk] is not None else np.nan for f in range(16)] for s in SL],float);ok=np.isfinite(x)
            rho=stats.spearmanr(x[ok],ch[ok]).statistic;bs=[]
            for _ in range(2000):
                ix=rng.integers(0,len(SL),len(SL));xx=x[ix];cc=ch[ix];o=np.isfinite(xx)
                if np.unique(xx[o]).size>1:bs.append(stats.spearmanr(xx[o],cc[o]).statistic)
            xc=x-np.nanmean(x,1,keepdims=True);cc_=ch-ch.mean(1,keepdims=True);rw=stats.spearmanr(xc[ok],cc_[ok]).statistic
            pr(f'    {lab:16s} {fk:14s} rho {rho:+.3f} [{np.nanpercentile(bs,2.5):+.3f},{np.nanpercentile(bs,97.5):+.3f}] | within-world rho {rw:+.3f} | factor range {np.nanmin(x):.1f}-{np.nanmax(x):.1f}')
    open(P+'_s2_fq_heterogeneity.txt','w').write('\n'.join(L)+'\n')
    # ---------- section 3 response curves
    L=[];pr('S3 window response curves (EXPLORATORY). Per seed / world: OLS slope of the e128 R1 matched binding on log2(W) over W = 64 ... 4096 and NAT = 8192 (8 points); a negative slope = binding grows as the update window shrinks. Also the slope over W = 64 ... 1024 (the region below the ~1000-token repeat gap).')
    SLP={}
    for ds in ('bb','fq'):
        X=J[ds];pr(f'\n== {NM[ds]}')
        for rng_,ar in (('all 8 points',ARMS),('W64-W1024',ARMS[:5])):
            sl=[]
            for s in X['seeds']:
                r=X['seed'][str(s)];x=np.log2([WOF[a] for a in ar]);y=[m16(r['r1'][a]['128']['bind']) for a in ar];sl.append(float(np.polyfit(x,y,1)[0]))
            SLP[(ds,rng_)]=sl;pr(f'    slope ({rng_}) per seed/world: {" ".join(f"{v:+.3f}" for v in sl)} | mean {ci(sl)}')
    for rng_ in ('all 8 points','W64-W1024'):pr(f'\n== slope difference FQ - BindBench ({rng_}): {welch(SLP[("fq",rng_)],SLP[("bb",rng_)])}')
    pr('\n== binding vs the actual same-fact access (per seed / world: OLS slope of binding on the same-fact visible pair share over the 8 W; and on the number of accessible earlier same-fact sentences); dataset means [t-CI] and the FQ - BindBench difference')
    for key,lab in (('same','same-fact pair share'),('n_prev_visible','accessible same-fact sentences')):
        out={}
        for ds in ('bb','fq'):
            X=J[ds];WA=(64,256,512,768,1024,2048,4096,8192);sl=[];rr=[]
            for s in X['seeds']:
                r=X['seed'][str(s)];x=np.asarray(r['access'][key]);y=np.asarray([m16(r['r1'][a]['128']['bind']) for a in ARMS]);sl.append(float(np.polyfit(x,y,1)[0]));rr.append(stats.spearmanr(x,y).statistic)
            out[ds]=sl;pr(f'    {NM[ds]:32s} {lab}: slope {ci(sl)} | Spearman rho per seed mean {np.mean(rr):+.3f}')
        pr(f'    difference FQ - BindBench ({lab} slope): {welch(out["fq"],out["bb"])}')
    pr('\n== dataset difference of the effect at the validation widths (binding change vs NAT, e128; Welch over seeds / worlds; descriptive, NOT part of the pre-specified test)')
    for a in ('B768','B1024'):
        v={ds:np.asarray(sv(J[ds],lambda r,s,a=a:m16(r['r1'][a]['128']['bind'])-m16(r['r1']['NAT']['128']['bind']))) for ds in ('bb','fq')}
        pr(f'    {LAB[a]}: BindBench {ci(v["bb"])} | FQ {ci(v["fq"])} | FQ - BindBench {welch(v["fq"],v["bb"])}')
    pr('\n== the same for the in-window R8f binding (vs W0) at 128, arm - NAT')
    for a in ('B64','B256','B512','B768','B1024'):
        v={ds:np.asarray(sv(J[ds],lambda r,s,a=a:m16(r['win']['R8f'][a]['bind'])-m16(r['win']['R8f']['NAT']['bind']))) for ds in ('bb','fq')}
        pr(f'    {LAB[a]}: BindBench {ci(v["bb"])} | FQ {ci(v["fq"])} | FQ - BindBench {welch(v["fq"],v["bb"])}')
    open(P+'_s3_response.txt','w').write('\n'.join(L)+'\n')
    # ---------- section 4 familiarity sources
    L=[];pr('S4 familiarity sources (EXPLORATORY). R1 e128 absolute log p (summed over the candidate tokens) and its change vs W0: gold, the 11 exposed others (mean), the 4 never-exposed (mean); familiarity = d exposed others - d never exposed; answer change vs W0 split into candidate-set and within-set parts (d answer = d set + d within). Both datasets for contrast.')
    for ds in ('bb','fq'):
        X=J[ds];pr(f'\n== {NM[ds]}')
        pr('    W0 absolute: gold '+ci(sv(X,lambda r,s:m16(r['r1']['W0']['128']['lp_gold'])))+' | exposed others '+ci(sv(X,lambda r,s:m16(r['r1']['W0']['128']['lp_exp'])))+' | never exposed '+ci(sv(X,lambda r,s:m16(r['r1']['W0']['128']['lp_never']))))
        for a in ARMS:
            g=lambda k,a=a:np.asarray(sv(X,lambda r,s:m16(r['r1'][a]['128'][k])-m16(r['r1']['W0']['128'][k])))
            pr(f'    {LAB[a]:8s} d log p gold {ci(g("lp_gold"))} | d exposed others {ci(g("lp_exp"))} | d never exposed {ci(g("lp_never"))} | fam {ci(sv(X,lambda r,s,a=a:m16(r["r1"][a]["128"]["fam"])))}')
            da,ds_,dw=g('answer'),g('set'),g('within');pr(f'             d answer {ci(da)} = d set {ci(ds_)} + d within {ci(dw)} | set share {ds_.mean()/da.mean():.3f}')
        pr('  paired arm - NAT of the absolute log p changes:')
        for a in ARMS[:-1]:
            g=lambda k,a=a:np.asarray(sv(X,lambda r,s:m16(r['r1'][a]['128'][k])-m16(r['r1']['NAT']['128'][k])))
            pr(f'    {LAB[a]:8s} gold {ci(g("lp_gold"))} | exposed others {ci(g("lp_exp"))} | never exposed {ci(g("lp_never"))}')
    open(P+'_s4_familiarity.txt','w').write('\n'.join(L)+'\n')
    # ---------- section 5 selective masks
    L=[];X=J['fq'];pr('S5 FQA: the earlier selective masks vs the distance band, the SAME metrics (R1 e128, 12 exposed candidates, matched binding / familiarity vs W0, absolute answer / set / within / top-1 / rank) on the SAME worlds 211-218 and the same R1 items; changes vs the NAT of each source (1380 V0F for the selective cells, 1407b NAT for the bands) and vs 1407b NAT for all.')
    pr(f'   W0 R1 of 1380 vs 1407b, max abs difference over the worlds: {max(X["seed"][str(s)]["w0_same_as_1380"] for s in SL):.2e}')
    pr('   DIFFERENCES between the experiments (not directly comparable in these respects): selective cells = jobs 1380 (V0F = NAT, V2F, V3F through e59_grid.py; ISO1 through e59_cbo.py) and 1382 (V2S through e59_grid.py), 12/06; bands = job 1407b through e59_kvmulti.py, 12/26. V2F hides the earlier sentences of the SAME fact from the fact-sentence rows, while the sentences of the other facts and the background stay visible in their CLEAN state (states computed without any fact-sentence key), via a second (write) stream over a clean base stream (correction 12/27: an earlier version said OTHER facts); V3F hides every earlier fact sentence (same and other facts) from the fact-sentence rows, the background stays visible in its clean state (single clean forward); V2S = the same V2 visibility as V2F but the loss on the fact-sentence tokens only (loss S; correction 12/27: an earlier version of this file described V2S wrongly as V2 on the fact rows only, single forward); ISO1 = the read-fact sentences as isolated packed rows (own sentence only, no background or other fact), loss on those tokens only, one packed step per chunk. The band hides by DISTANCE from every row (background rows included), so it removes background context too, while the selective masks remove fact keys only and keep the background. Same model, worlds, stream, clipped SGD and 128 updates; the selective cells have no in-window R8f read, no online reader and no D_own, so only R1 is compared.')
    SEL=('V0F','V2F','V3F','V2S','ISO1')
    for key in ('bind','fam','answer','set','within','top1','rank'):
        pr(f'  -- {key}')
        for a in SEL+ARMS:
            src='sel' if a in SEL else 'r1';v=np.asarray(sv(X,lambda r,s,a=a,src=src:m16((r[src][a] if src=='sel' else r[src][a]['128'])[key])))
            ref=np.asarray(sv(X,lambda r,s,src=src:m16((r['sel']['V0F'] if src=='sel' else r['r1']['NAT']['128'])[key])));nat=np.asarray(sv(X,lambda r,s:m16(r['r1']['NAT']['128'][key])))
            pr(f'    {LAB.get(a,a):8s} {ci(v)}'+('' if a in ('V0F','NAT') else f' || - own NAT {ci(v-ref)}')+(f' || - 1407b NAT {ci(v-nat)}' if a in SEL else ''))
    open(P+'_s5_selective.txt','w').write('\n'.join(L)+'\n')
    print('report written',P)
if __name__=='__main__':
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
    if a[1]=='collect':collect(g('--ds'),g('--out'))
    elif a[1]=='report':report(g('--bb'),g('--fq'),g('--out-prefix'))
