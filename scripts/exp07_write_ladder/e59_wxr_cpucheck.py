"""Write x Read CPU checks recomputed from the server originals (Hans 12/15 11:31 KST "CPU 점검 결과는 서버 원본과 대조한 뒤 확정"; CPU, no model; NEW file; implementation thread 12/15). The values sent 12/15 00:28 - 03:24 KST (E59 [R1215-WXRCPU], [R1215-PAIRP2], [R1215-PAIRSEED], [R1215-PAIRLEVEL]) came from one-off scripts; this file recomputes every one of them from the stored files / the stream generator and prints recorded | recomputed | same (tolerance = the rounding of the recorded value).
 (1) template repetition, three criteria, seeds 231-238, all 32 facts x 128 chunks: (ga) frame number: distinct frames, mean uses per frame; (na) literal: distinct slot-removed token sequences of the fact sentences (narrative = X2 stream, ledger = XL stream), uses per literal sentence; (da) 3-gram: share of a sentence's 3-grams (none touching a noun slot) that occur in any fact sentence of the previous 8 chunks (chunks k-8..k-1; chunks 8..127), share of sentences fully seen, distinct 3-grams per sentence.
 (2) job 1377 stored reads (frameread_pod/frameread/cleanread_s231-234.json): per cell gold / exposed-wrong / never-exposed change (arm - W0), matched binding, top-1, gold log p; W0 levels.
 (3) job 1376 stored pair reads (nametest_pod/nametest/nametest_s231-234.json): D (arm), D (W0), D arm - W0, correct / partner place levels, same-seed context differences with t-CI.
 (4) phrases the fixed ledger bank never chose, per seed and part (in the lengths the seed needs).
 (5) seen-3-gram share of the read contexts against the written stream (a) chunks 0..127 / (b) 0..119: computed by e59_genctx.repetition (printed in the e59_genctx selftest output), compared here for X2 / XL / XF.
  python3 e59_wxr_cpucheck.py [--seeds 231,...] [--out FILE]"""
import sys,pathlib,json,random
import numpy as np
from scipy import stats
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;EXPD=ROOT/'experiments/exp07_write_ladder'
LINES=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);LINES.append(s)
def tci(x):
    x=np.asarray(x,float);m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return m,m-h,m+h
def same(rec,val,tol):return 'same' if abs(rec-val)<=tol else 'DIFFERENT'
def cmp(label,rec,val,tol=None):
    """rec = recorded number or (lo, hi) range; tol default = half of the last recorded digit"""
    if isinstance(rec,tuple):lo,hi=rec;ok=lo-1e-9<=val<=hi+1e-9;pr(f'  {label}: recorded {lo}~{hi} | recomputed {val:.4f} | {"inside" if ok else "OUTSIDE"}');return ok
    if tol is None:s=str(rec);tol=0.5*10**-(len(s.split('.')[1]) if '.' in s else 0)+1e-9
    pr(f'  {label}: recorded {rec} | recomputed {val:.4f} | {same(rec,val,tol)}');return abs(rec-val)<=tol
def rng_cmp(label,rec,vals):
    lo,hi=min(vals),max(vals);r0=rec[0];r1=rec[1];s0=str(r0);d=len(s0.split('.')[1]) if '.' in s0 else 0;tol=0.5*10**-d+1e-9
    ok=abs(round(lo,d)-r0)<=tol and abs(round(hi,d)-r1)<=tol;pr(f'  {label}: recorded {r0}~{r1} | recomputed {lo:.4f}~{hi:.4f} (seeds) | {"same" if ok else "DIFFERENT"}');return ok
def part1(seeds):
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP,e59_forminfo as FI
    pr('== (1) template repetition, three criteria (seeds '+','.join(map(str,seeds))+'; 32 facts x 128 chunks = 4096 sentences)')
    tk=LP.tk_load();R={};ok=True;NFP=FI.newframe_pools(tk);unused={}
    for s in seeds:
        U.install();enc,w,tf=R55.build(SP.synth_args(s,U.CELL),s,read_apps={16,32,64,128},arms=['NAT']);ids=np.asarray(R55.streams(w,enc)['A'][0],np.int64);ap,miss,_=LP.answer_positions(w,tk,128);ch=w['chunks'];assert miss==0
        fr=[int(x['frame']) for c in ch for x in c['sents']];r={'frames':len(set(fr)),'uses_per_frame':len(fr)/len(set(fr))}
        for kd in ('X2','XL','XF'):
            st=FI.build(w,ids,tk,kd,enc)[0];per=[]
            for k in range(128):
                rows=[]
                for d in ap[k]:
                    a,b=d['span'];slot=set(d['name'])|set(d['place']);base=k*CH;g={tuple(int(v) for v in st[base+i:base+i+3]) for i in range(a,b-2) if not ({i,i+1,i+2}&slot)};lit=tuple(int(st[base+i]) for i in range(a,b) if i not in slot);rows.append((g,lit))
                per.append(rows)
            lits=[l for rows in per for _,l in rows];r[kd+'_lit_distinct']=len(set(lits));r[kd+'_lit_uses']=len(lits)/len(set(lits))
            sh=[];full=[];n3=[]
            for k in range(8,128):
                prev=set().union(*[g for c in range(k-8,k) for g,_ in per[c]])
                for g,_ in per[k]:
                    if g:h=len(g&prev)/len(g);sh.append(h);full.append(h==1);n3.append(len(g))
            r[kd+'_tri']=float(np.mean(sh));r[kd+'_full']=float(np.mean(full));r[kd+'_n3']=float(np.mean(n3))
        used={}
        for k in range(128):
            fo={int(x['fact']):int(x['frame']) for x in ch[k]['sents']}
            for d in ap[k]:
                a,b=d['span'];s1,s2=sorted([list(d['name']),list(d['place'])]);need=(s1[0]-a,s2[0]-s1[-1]-1,b-s2[-1]-1)
                for nm,L in zip(('pre','mid','post'),need):used.setdefault((nm,L),set()).add(random.Random(f'E59forminfo|bank|{fo[int(d["fact"])]}|{nm}|{L}').choice(NFP[nm][L])[0])
        unused[s]={nm:(sum(len([x for x in NFP[nm][L] if x[0] not in used[(nm2,L)]]) for (nm2,L) in used if nm2==nm),sum(len(NFP[nm][L]) for (nm2,L) in used if nm2==nm)) for nm in ('pre','mid','post')}
        R[s]=r;pr(f'  seed {s}: frames {r["frames"]} ({r["uses_per_frame"]:.2f} uses each) | literal distinct X2 {r["X2_lit_distinct"]} ({r["X2_lit_uses"]:.2f}) XL {r["XL_lit_distinct"]} ({r["XL_lit_uses"]:.2f}) XF {r["XF_lit_distinct"]} | 3-gram seen in previous 8 chunks X2 {r["X2_tri"]:.3f} XL {r["XL_tri"]:.3f} XF {r["XF_tri"]:.3f}; fully seen X2 {r["X2_full"]:.3f} XL {r["XL_full"]:.3f} XF {r["XF_full"]:.3f}; 3-grams / sentence {r["X2_n3"]:.1f} | ledger phrases never chosen / pool: '+' '.join(f'{k}:{v[0]}/{v[1]}' for k,v in unused[s].items()))
    S=list(R);V=lambda k:[R[s][k] for s in S]
    if S==list(range(231,239)):
        pr('  -- against the recorded values (E59 [S1214-WXR-OK] criteria ga / na, [R1215-WXRCPU] (1) criterion da, [R1215-PAIRP2] (2) unused phrases)')
        ok&=all(R[s]['frames']==300 for s in S);ok&=cmp('(ga) uses per frame',13.65,np.mean(V('uses_per_frame')))
        recN=[3138,3408,3081,3375,3218,3484,3292,2977];recL=[827,972,839,850,1015,979,961,976]
        pr(f'  (na) narrative literal distinct: recorded {recN} | recomputed {V("X2_lit_distinct")} | {"same" if recN==V("X2_lit_distinct") else "DIFFERENT"}');ok&=recN==V('X2_lit_distinct')
        pr(f'  (na) ledger literal distinct: recorded {recL} | recomputed {V("XL_lit_distinct")} | {"same" if recL==V("XL_lit_distinct") else "DIFFERENT"}');ok&=recL==V('XL_lit_distinct')
        ok&=rng_cmp('(da) X2 share seen',(0.78,0.80),V('X2_tri'));ok&=cmp('(da) XL share seen (seed mean)',0.96,np.mean(V('XL_tri')));ok&=cmp('(da) XF share seen (seed mean)',0.95,np.mean(V('XF_tri')))
        ok&=rng_cmp('(da) X2 fully seen',(0.27,0.31),V('X2_full'));ok&=rng_cmp('(da) XL fully seen',(0.65,0.69),V('XL_full'));ok&=rng_cmp('(da) XF fully seen',(0.56,0.58),V('XF_full'))
        ok&=rng_cmp('(da) 3-grams per sentence (all kinds)',(13.6,14.0),V('X2_n3')+V('XL_n3')+V('XF_n3'))
        for nm,rec in (('pre',(59,69,235,240)),('mid',(30,41,160,163)),('post',(466,508,862,881))):
            u=[unused[s][nm][0] for s in S];p=[unused[s][nm][1] for s in S];o=(min(u),max(u),min(p),max(p))==rec;ok&=o;pr(f'  unused ledger phrases {nm}: recorded {rec[0]}~{rec[1]} / {rec[2]}~{rec[3]} | recomputed {min(u)}~{max(u)} / {min(p)}~{max(p)} | {"same" if o else "DIFFERENT"}')
    return ok
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def decomp(S,W0,seed):
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cf=cands(seed);ctl=[np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),bind=d[:,0].mean()-np.mean(ctl),top1=float(np.mean(S.argmax(1)==0)),glev=S[:,0].mean(),wlev=S[:,1:12].mean())
def part2():
    pr('== (2) job 1377 stored reads, R8c / R8b decomposition (seeds 231-234; experiments/exp07_write_ladder/frameread_pod/frameread/cleanread_s*.json); mean [95% t-CI] over seeds');ok=True;SE=[231,232,233,234]
    J={s:json.load(open(EXPD/f'frameread_pod/frameread/cleanread_s{s}.json')) for s in SE};M={}
    for arm in ('V3F','X2F','X5F'):
        for v in ('R8c','R8b','R8x_X2'):
            M[(arm,v)]={k:[decomp(J[s]['arms'][arm][v],J[s]['W0'][v],s)[k] for s in SE] for k in ('gold','wrong','unexp','bind','top1','glev','wlev')}
            pr(f'  {arm} @{v}: '+' | '.join(f'{k} {np.mean(x):.3f} [{tci(x)[1]:.3f},{tci(x)[2]:.3f}]' for k,x in M[(arm,v)].items()))
    for v in ('R8c','R8b','R8x_X2'):pr(f'  W0 @{v}: gold level {np.mean([np.asarray(J[s]["W0"][v])[:,0].mean() for s in SE]):.3f} | exposed wrong level {np.mean([np.asarray(J[s]["W0"][v])[:,1:12].mean() for s in SE]):.3f} | never exposed {np.mean([np.asarray(J[s]["W0"][v])[:,12:16].mean() for s in SE]):.3f}')
    pr('  -- against the recorded values ([R1215-WXRCPU] (2))');m=lambda a,v,k:float(np.mean(M[(a,v)][k]))
    for (a,v),rec in {('V3F','R8c'):(9.87,4.18,5.66,0.25),('V3F','R8b'):(16.35,10.65,5.67,0.92),('X2F','R8c'):(9.38,4.39,5.00,0.14)}.items():
        for k,r in zip(('gold','wrong','bind','top1'),rec):ok&=cmp(f'{a} @{a and v} {k}',r,m(a,v,k),tol=0.0051 if k!='top1' else 0.0051)
    ok&=cmp('W0 @R8c gold level',-13.45,float(np.mean([np.asarray(J[s]['W0']['R8c'])[:,0].mean() for s in SE])));ok&=cmp('W0 @R8c exposed wrong level',-8.76,float(np.mean([np.asarray(J[s]['W0']['R8c'])[:,1:12].mean() for s in SE])))
    return ok
def part3():
    pr('== (3) job 1376 stored pair reads (seeds 231-234; experiments/exp07_write_ladder/nametest_pod/nametest/nametest_s*.json); D = correct place - partner place, 16 x 11 pairs');ok=True;SE=[231,232,233,234]
    J={s:json.load(open(EXPD/f'nametest_pod/nametest/nametest_s{s}.json'))['pair'] for s in SE}
    def arr(s,who,v):
        p=J[s]['W0'] if who=='W0' else J[s]['arms'][who];key=v if who=='W0' or v!='P2x' else 'P2x'
        if who=='W0' and v=='P2x':key='P2x_X2'
        return np.asarray(p[key],float)
    D={}
    for arm,vs in (('V2F',('P2','P2b')),('V3F',('P2','P2b')),('X2F',('P2','P2b','P2x'))):
        for v in vs:
            a_=[arr(s,arm,v) for s in SE];w_=[arr(s,'W0',v) for s in SE];Dd=np.asarray([(x[:,0]-x[:,1]).mean()-(y[:,0]-y[:,1]).mean() for x,y in zip(a_,w_)]);D[(arm,v)]=Dd
            pr(f'  {arm} {v}: D arm {np.mean([(x[:,0]-x[:,1]).mean() for x in a_]):.3f} | D W0 {np.mean([(y[:,0]-y[:,1]).mean() for y in w_]):.3f} | D arm - W0 {Dd.mean():.3f} [{tci(Dd)[1]:.3f},{tci(Dd)[2]:.3f}] | share D > 0 {np.mean([((x[:,0]-x[:,1])>0).mean() for x in a_]):.3f} | levels correct {np.mean([x[:,0].mean() for x in a_]):.3f} partner {np.mean([x[:,1].mean() for x in a_]):.3f} | W0 levels {np.mean([y[:,0].mean() for y in w_]):.3f} {np.mean([y[:,1].mean() for y in w_]):.3f}')
    pr('  -- against the recorded values ([R1215-PAIRP2] (1), [R1215-PAIRSEED] (1), [R1215-PAIRLEVEL] (1))')
    for (a,v),r in {('V2F','P2'):3.834,('V2F','P2b'):0.919,('V3F','P2'):1.698,('V3F','P2b'):5.695,('X2F','P2'):1.633,('X2F','P2b'):1.538,('X2F','P2x'):5.130}.items():ok&=cmp(f'{a} {v} D arm - W0',r,float(D[(a,v)].mean()))
    for lab,x,rec in (('V3F P2b - P2',D[('V3F','P2b')]-D[('V3F','P2')],(3.997,3.187,4.807)),('V2F P2 - P2b',D[('V2F','P2')]-D[('V2F','P2b')],(2.915,2.487,3.344)),('O-B cross',D[('V2F','P2')]-D[('V2F','P2b')]+D[('V3F','P2b')]-D[('V3F','P2')],(6.912,6.279,7.545))):
        m,lo,hi=tci(x);o=all(abs(p-q)<=0.0015 for p,q in zip((m,lo,hi),rec));ok&=o;pr(f'  {lab}: recorded {rec[0]} [{rec[1]}, {rec[2]}] | recomputed {m:.3f} [{lo:.3f}, {hi:.3f}] | {"same" if o else "DIFFERENT"} | seeds {np.round(x,3).tolist()}')
    lev={('W0','P2'):(-13.497,-13.560),('V2F','P2'):(-1.191,-5.088),('V3F','P2'):(-3.533,-5.294),('V3F','P2b'):(-0.675,-6.465),('X2F','P2x'):(-0.915,-5.984)}
    for (who,v),(rc,rp) in lev.items():
        xs=[arr(s,who if who!='W0' else 'W0',v) for s in SE];ok&=cmp(f'{who} {v} correct level',rc,float(np.mean([x[:,0].mean() for x in xs])));ok&=cmp(f'{who} {v} partner level',rp,float(np.mean([x[:,1].mean() for x in xs])))
    return ok
def part5(path):
    pr(f'== (5) seen 3-grams of the read contexts vs the written stream ((a) chunks 0..127, (b) 0..119; from {path})');ok=True
    if not pathlib.Path(path).exists():pr('  file missing: run e59_genctx.py --selftest --seeds 231,...,238 --out',path);return False
    import re
    rows={}
    for l in open(path):
        m=re.match(r'\s+G0 (\S+)\s+(.*)',l)
        if m:
            for part in m.group(2).split(' ; '):
                q=re.match(r'vs (\S+): 3gram \(a\) ([\d.]+) \(b\) ([\d.]+) full\(b\) ([\d.]+)',part);rows.setdefault((m.group(1),q.group(1)),[]).append(tuple(float(q.group(i)) for i in (2,3,4)))
    for (ctx,view),rec in {('X2','X2'):((1.0,1.0),(0.985,0.992),(0.88,0.93)),('XL','XL'):((1.0,1.0),(0.999,1.0),(0.98,1.0)),('XF','XL'):((0.971,0.981),(0.971,0.980),(0.79,0.82)),('XF','X2'):((0.0,0.002),(0.0,0.002),(0.0,0.0))}.items():
        v=rows.get((ctx,view),[])
        if len(v)!=8:pr(f'  {ctx} vs {view}: {len(v)} seeds in the file');ok=False;continue
        for i,nm in enumerate(('(a)','(b)','full (b)')):ok&=rng_cmp(f'{ctx} context vs {view} stream {nm}',rec[i],[x[i] for x in v])
    return ok
if __name__=='__main__':
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;seeds=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];out=g('--out')
    res={'(1)':part1(seeds),'(2)':part2(),'(3)':part3(),'(5)':part5(g('--genctx',str(EXPD/'wxr3/genctx_selftest_231-238.txt')))}
    pr('== SUMMARY (every recorded value reproduced from the originals?)',res)
    if out:pathlib.Path(out).parent.mkdir(parents=True,exist_ok=True);open(out,'w').write('\n'.join(LINES)+'\n')
