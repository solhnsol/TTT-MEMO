"""Analysis of job 1409 'fqmatch' (amount-matched hiding on E2E 3B x FictionalQA worlds 211-218; Hans 12/27 KST; CPU; NEW file; implementation thread 12/27).
PRE-SPECIFIED PRIMARY (fixed before the results, Hans 12/27): e128 R1 out-of-window matched binding (vs W0; 12 exposed candidates), seed(world)-paired contrasts POWN - RANDM and POWN - OTHM; two-sided paired t-test per contrast (the request names no direction), Holm correction over the two (alpha 0.05); the exact two-sided sign-flip p (2^8 = 256 assignments) is reported beside it.
SECONDARY (exploratory): every arm - NAT; familiarity; answer / candidate-set / within-set NLL; top-1; rank (e128 and every stored exposure for binding); D_own with ORIG / OWN absolute (read points k >= 103 [main] and all; FQ sentences are all name_first); online NLL on the common original stream (chunks 64-127 [main] and all; all / answer / read-answer / fact / background tokens); per-world paired differences, 95 % t-CI, same-sign count; sensitivity of the primary contrasts to shared events (fact-level differences averaged per event / per question, then t over events / questions; first-occurrence worlds) and leave-one-world-out.
Arms: NAT (job 1407b, the same code path: e61_viscand through fq_e2e.install, kvmulti NAT arm), W0 online reads (1407b NOTTT), POWN / RANDM / OTHM (job 1409). Mask matching (counts per row, distances) = the CPU check of e62_matched_masks.py (file passed with --mask-report).
  python3 e62_fqmatch_analyze.py --dir D [--nat-dir D2] [--w0-dir D3] [--mask-report FILE] [--out FILE]"""
import sys,os,json,math,pathlib,itertools,hashlib
import numpy as np
from scipy import stats
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import fq_e2e as FE
FE.install()
import e62_wsweep_reanalysis as WR,e59_onlinenll as ON
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
E12=ROOT/'experiments/exp12_decomp';D=pathlib.Path(g('--dir',str(E12/'fqmatch')));NATD=pathlib.Path(g('--nat-dir',str(E12/'fqwsweep/ga')));W0D=pathlib.Path(g('--w0-dir',str(E12/'fqwsweep/w0')));MR=g('--mask-report');OUT=g('--out');SL=[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')];L=[];SRC={}
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def jl(p):SRC[str(p)]=hashlib.md5(open(p,'rb').read()).hexdigest();return json.load(open(p))
ARMS=('NAT','POWN','RANDM','OTHM');ci=WR.ci
R={}
for s in SL:
    kn=jl(NATD/f'kvmulti_s{s}.json');km=jl(D/f'kvmulti_s{s}.json');assert np.allclose(kn['W0_R1'],km['W0_R1']),('W0 R1 differs between 1407b and 1409',s)
    W0=km['W0_R1'];r=dict(r1={},online={},down={})
    EX=sorted(int(e) for e in km['arms']['POWN']['reads'])
    r['r1']['W0']={str(e):WR.perfact(W0,W0,s) for e in EX}
    for arm in ARMS:
        src=kn if arm=='NAT' else km;r['r1'][arm]={str(e):WR.perfact(np.asarray(W0,float)+np.asarray(src['arms'][arm]['reads'][str(e)]['dS1'],float),W0,s) for e in EX}
    w,ids,sha,ap=ON.world(s);CM=ON.class_masks(w['chunks'],ap,128)
    for arm in ('NOTTT',)+ARMS:
        base=W0D if arm=='NOTTT' else (NATD if arm=='NAT' else D);p=base/f'viscand_{arm}_s{s}.json'
        if not p.exists():continue
        vc=jl(p);z=np.load(base/f'onlinenll_{arm}_s{s}.npz')
        r['online'][arm]={f'{cl}|{lo}':float(z['nll'][lo:][CM[cl][lo:]&z['valid'][lo:].astype(bool)].mean()) for cl in ('all','ans','ans_read','fact','bg') for lo in (0,64)}
        fx={}
        for k in vc['read_points']:
            for i,t in enumerate(vc['tables'][str(k)]):
                e=fx.setdefault((k,t['fact']),dict(ORIG=0.0,OWN=0.0))
                for kp in ('ORIG','OWN'):e[kp]+=vc['reads'][str(k)][kp]['place'][i]
        for bl,ks in (('all',vc['read_points']),('late',[k for k in vc['read_points'] if k>=96])):
            r['down'][(arm,bl)]={kp:float(np.mean([fx[(k,f)][kp] for k in ks for f in range(16) if (k,f) in fx])) for kp in ('ORIG','OWN')}
    r['features']=[dict(event=f['event'],qid=f['qid']) for f in jl(FE.world_file(s))['facts'][:16]]
    R[s]=r
m16=lambda x:float(np.mean(x))
def v(arm,key,e='128'):return np.asarray([m16(R[s]['r1'][arm][e][key]) for s in SL])
pr(f'JOB 1409 fqmatch analysis: FictionalQA worlds {SL}; arms NAT (1407b) / POWN / RANDM / OTHM (1409); W0 online reads from 1407b')
if MR:pr(f'mask matching (CPU check before the job): {MR} md5 {hashlib.md5(open(MR,"rb").read()).hexdigest()}');[pr('  '+x) for x in open(MR).read().splitlines() if x.lstrip().startswith(('POWN','RANDM','OTHM'))]
# primary
pr('\n== PRIMARY (pre-specified): e128 R1 matched binding, POWN - RANDM and POWN - OTHM; two-sided paired t per contrast, Holm over the two (alpha 0.05); exact two-sided sign-flip p beside it')
P={}
for b in ('RANDM','OTHM'):
    d=v('POWN','bind')-v(b,'bind');n=len(d);t=d.mean()/(d.std(ddof=1)/np.sqrt(n));p=float(2*stats.t.sf(abs(t),n-1))
    fl=[abs(np.mean(d*np.asarray(sg))) for sg in itertools.product((1,-1),repeat=n)];pe=float(np.mean([x>=abs(d.mean())-1e-12 for x in fl]));P[b]=(d,t,p,pe)
order=sorted(P,key=lambda k:P[k][2]);adj={};run=0.0
for i,k in enumerate(order):run=max(run,min(1.0,(len(order)-i)*P[k][2]));adj[k]=run
for b in ('RANDM','OTHM'):
    d,t,p,pe=P[b];pr(f'    POWN - {b}: d bind {ci(d)} | t({len(d)-1}) {t:+.3f} | two-sided p {p:.4g} | Holm-adjusted p {adj[b]:.4g} -> {"REJECT H0" if adj[b]<0.05 else "not rejected"} | exact sign-flip two-sided p {pe:.4g}')
    pr('      per world: '+' '.join(f'{s}:{x:+.3f}' for s,x in zip(SL,d)))
# secondary R1
pr('\n== SECONDARY (exploratory): R1 e128, absolute per arm || arm - NAT || POWN - arm')
for key in ('bind','fam','answer','set','within','top1','rank'):
    pr(f'  -- {key}')
    if key not in ('bind','fam'):pr(f'    W0     {ci(v("W0",key))}')
    for arm in ARMS:
        line=f'    {arm:6s} {ci(v(arm,key))}'
        if arm!='NAT':line+=f' || - NAT {ci(v(arm,key)-v("NAT",key))}'
        if arm in ('RANDM','OTHM'):line+=f' || POWN - {arm} {ci(v("POWN",key)-v(arm,key))}'
        pr(line)
pr('  -- matched binding at every stored exposure: POWN - RANDM | POWN - OTHM | POWN - NAT')
for e in sorted(R[SL[0]]['r1']['POWN'],key=int):pr(f'    e{int(e):<4d} {ci(v("POWN","bind",e)-v("RANDM","bind",e))} | {ci(v("POWN","bind",e)-v("OTHM","bind",e))} | {ci(v("POWN","bind",e)-v("NAT","bind",e))}')
# D_own
for bl in ('late','all'):
    pr(f'\n== D_own = OWN - ORIG place NLL per fact (summed over its place tokens), read points {"k >= 103 [MAIN]" if bl=="late" else "all"}; FQ sentences are all name_first')
    for arm in ('NOTTT',)+ARMS:
        if not all((arm,bl) in R[s]['down'] for s in SL):pr(f'    {arm:6s} not stored');continue
        o=np.asarray([R[s]['down'][(arm,bl)]['ORIG'] for s in SL]);w_=np.asarray([R[s]['down'][(arm,bl)]['OWN'] for s in SL]);dd=w_-o;line=f'    {arm:6s} ORIG {ci(o)} | OWN {ci(w_)} | D_own {ci(dd)}'
        if arm not in ('NOTTT','NAT'):
            dn=np.asarray([R[s]['down'][('NAT',bl)]['OWN']-R[s]['down'][('NAT',bl)]['ORIG'] for s in SL]);line+=f' || D_own - NAT {ci(dd-dn)}'
        if arm in ('RANDM','OTHM'):
            dp=np.asarray([R[s]['down'][('POWN',bl)]['OWN']-R[s]['down'][('POWN',bl)]['ORIG'] for s in SL]);line+=f' || POWN - {arm} {ci(dp-dd)}'
        pr(line)
# online
for lo,lab in (('64','chunks 64-127 [MAIN]'),('0','all 128 chunks')):
    pr(f'\n== online NLL on the common original stream, {lab}')
    for cl in ('all','ans_read','ans','fact','bg'):
        pr(f'  -- {cl}')
        for arm in ('NOTTT',)+ARMS:
            if not all(arm in R[s]['online'] for s in SL):pr(f'    {arm:6s} not stored');continue
            x=np.asarray([R[s]['online'][arm][f'{cl}|{lo}'] for s in SL]);line=f'    {arm:6s} {ci(x)}'
            if arm not in ('NOTTT','NAT'):line+=f' || - NAT {ci(x-np.asarray([R[s]["online"]["NAT"][f"{cl}|{lo}"] for s in SL]))}'
            pr(line)
# sensitivity
pr('\n== sensitivity of the primary contrasts (exploratory): A event-clustered (fact-level difference averaged per event, t over the events), B question-clustered, C first-occurrence worlds (each event kept only in its first world), D leave-one-world-out')
ev={};qd={}
for s in SL:
    for f in range(16):ev.setdefault(R[s]['features'][f]['event'],[]).append((s,f));qd.setdefault(R[s]['features'][f]['qid'],[]).append((s,f))
for b in ('RANDM','OTHM'):
    fd=lambda s,f:R[s]['r1']['POWN']['128']['bind'][f]-R[s]['r1'][b]['128']['bind'][f]
    A_=[np.mean([fd(s,f) for s,f in x]) for x in ev.values()];B_=[np.mean([fd(s,f) for s,f in x]) for x in qd.values()]
    seen=set();keep={s:[] for s in SL}
    for s in SL:
        for f in range(16):
            e=R[s]['features'][f]['event']
            if e not in seen:seen.add(e);keep[s].append(f)
    C_=[np.mean([fd(s,f) for f in keep[s]]) for s in SL if keep[s]];d=P[b][0]
    pr(f'    POWN - {b}: A events (n {len(A_)}) {ci(A_)} | B questions (n {len(B_)}) {ci(B_)} | C first-occurrence worlds {ci(C_)}')
    pr('      D LOWO: '+' | '.join(f'without {s}: {np.delete(d,i).mean():+.3f}' for i,s in enumerate(SL)))
pr('\n== sources (md5)');[pr(f'  {k} {x}') for k,x in SRC.items()]
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
