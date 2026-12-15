"""Analysis of job 1389 'wxr3' = Write x Read stage 3 (E59 [S1214-WXR-OK] generalisation read + [S1215-WXR-G2L], Hans 12/15 11:31 KST with three conditions; CPU; NEW file; implementation thread 12/15; descriptive, no threshold). Seeds paired, mean [95% t-CI] same-sign/n.
Symbols: write conditions B = V3F (background only), N = X2F (narrative frames, fixed nouns), L = XLF (fixed ledger frames), O = V2F (Original). Contexts: G0 = the written chunks 120..127 (job 1387 r127: B R8b, N R8x_X2, L R8x_XL, O R8c), G0' = chunks 56..63 (1387 r63), G1 = the second world (new sentences, seen frames: G1B, G1N, G1L, G1O), G2 = new frames (G2N narrative of new part combinations, G2O the same with the second world's names / places, G2La second ledger bank of the first phrase list, G2Lb ledger bank of the new phrase list NF2). Metrics as e59_wxr_analyze.py: matched binding (arm - W0 read the same way), absolute top-1 (16 candidates, chance 0.0625), gold / exposed wrong / never exposed change, gold level.
Hans 12/15 conditions: (1) the three template-repetition criteria are printed with their definitions next to every context (from the e59_genctx selftest file of the job); (2) Original context: the pair read is given as ABSOLUTE scores and as the change against W0, with the matched binding and top-1 kept; (3) no experiment name / place in a generalisation context: the per-context leak count stored by the read (must be 0) is printed.
  python3 e59_genread_analyze.py [--dir experiments/exp07_write_ladder/wxr3] [--wxr experiments/exp07_write_ladder/wxr] [--pair-prev experiments/exp07_write_ladder/nametest_pod/nametest] [--seeds 231,...,238]"""
import sys,json,os,re,random,numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D3=g('--dir','experiments/exp07_write_ladder/wxr3');DW=g('--wxr','experiments/exp07_write_ladder/wxr');PP=g('--pair-prev','experiments/exp07_write_ladder/nametest_pod/nametest');SEEDS=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')]
ARM={'B':'V3F','N':'X2F','L':'XLF','O':'V2F'};SYM='BNLO';GN=('G1B','G1N','G1L','G1O','G2N','G2O','G2La','G2Lb')
PAIRS=(('C1','N','L'),('C2','N','B'),('C3','L','B'),('C5','O','N'),('C6','O','B'),('C7','O','L'))
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def parts(S,W0,seed):
    S=np.asarray(S,float);d=S-np.asarray(W0,float);cf=cands(seed);ctl=np.mean([np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)])
    return dict(bind=d[:,0].mean()-ctl,top1=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),lvgold=S[:,0].mean())
GR={s:json.load(open(f'{D3}/genread_s{s}.json')) for s in SEEDS if os.path.exists(f'{D3}/genread_s{s}.json')}
R127={s:json.load(open(f'{DW}/r127/cleanread_s{s}.json')) for s in SEEDS if os.path.exists(f'{DW}/r127/cleanread_s{s}.json')}
R63={s:json.load(open(f'{DW}/r63/cleanread_s{s}.json')) for s in SEEDS if os.path.exists(f'{DW}/r63/cleanread_s{s}.json')}
def gval(arm,ctx,key):
    out=[]
    for s in SEEDS:
        r=GR.get(s)
        if r is None or arm not in r['arms'] or ctx not in r['arms'][arm]['gen']:out.append(np.nan);continue
        out.append(parts(r['arms'][arm]['gen'][ctx],r['W0']['gen'][ctx],s)[key])
    return np.asarray(out)
def cval(R,arm,v,key):
    return np.asarray([parts(R[s]['arms'][arm][v],R[s]['W0'][v],s)[key] if s in R and arm in R[s]['arms'] and v in R[s]['arms'][arm] else np.nan for s in SEEDS])
print(f'JOB 1389 wxr3 (stage 3): genread seeds {sorted(GR)}; 1387 r127 seeds {sorted(R127)}, r63 seeds {sorted(R63)}\n')
# ---- Hans condition 3: leak counts
print('== CONDITION 3 (Hans 12/15): experiment-world names / places occurring in a generalisation context (must be 0) | tokens equal to a leading-space first token of a candidate place (reported)')
for nm in GN:
    v=[GR[s]['contexts'][nm]['leak'] for s in GR if nm in GR[s]['contexts']]
    if v:print(f'  {nm:5s}: full names / places {sum(x[0] for x in v)} over {len(v)} seeds | first-token hits per seed {[x[1] for x in v]} | {GR[min(GR)]["contexts"][nm]["ref"]}')
# ---- Hans condition 1: the three criteria
print('\n== CONDITION 1 (Hans 12/15): template repetition of every read context, three criteria. Written stream = the fact rows\' view while writing: X1 = real (V2F; V3F wrote the same tokens with no other sentence visible), X2 = X2F, XL = XLF.')
print('   (ga) frame number: the writing-frame number of a context sentence occurs in the written stream: 1 for G0 / G1 (all 300 frames are used by every seed), 0 for G2N / G2O (new frames), ledger: G1L uses the bank XLF wrote, G2La / G2Lb do not.')
print('   (na) literal: share of context sentences whose token sequence without the two noun slots equals a written sentence; (da) 3-gram: mean share of a sentence\'s 3-grams (none touching a noun slot) that occur in the written fact sentences; (a) written chunks 0..127 (the read chunks included), (b) chunks 0..119; full = share of sentences with every 3-gram seen in (b). Within-stream repetition (3-grams of the previous 8 chunks, criterion da of [R1215-WXRCPU]) is in e59_wxr_cpucheck.py output.')
fn=f'{D3}/genctx_selftest_231-238.txt'
if os.path.exists(fn):
    rows={}
    for l in open(fn):
        m=re.match(r'\s+(G0 \S+|G\d\w+)\s+(?:sentences.*?\| )?(vs .*)',l)
        if not m:continue
        nm=m.group(1).replace('G0 ','G0:')
        for part in m.group(2).split(' ; '):
            q=re.match(r'vs (\S+): 3gram \(a\) ([\d.]+) \(b\) ([\d.]+) full\(b\) ([\d.]+) literal \(a\) ([\d.]+) \(b\) ([\d.]+)',part)
            if q:rows.setdefault((nm,q.group(1)),[]).append([float(q.group(i)) for i in range(2,7)])
    print('   context        | vs X1 (V2F, V3F): 3gram a / b / full b, literal a / b | vs X2 (X2F) | vs XL (XLF)   [mean over seeds; min-max in brackets for 3gram b]')
    for nm in sorted({k[0] for k in rows},key=lambda x:(not x.startswith('G0'),x)):
        cols=[]
        for v in ('X1','X2','XL'):
            x=np.asarray(rows.get((nm,v),[[np.nan]*5]));cols.append(f'{x[:,0].mean():.3f}/{x[:,1].mean():.3f}/{x[:,2].mean():.3f}, {x[:,3].mean():.3f}/{x[:,4].mean():.3f} [{x[:,1].min():.3f}-{x[:,1].max():.3f}]')
        print(f'   {nm:14s} | '+' | '.join(cols)+f'  (n seeds {len(rows.get((nm,"X1"),[]))})')
else:print('   genctx selftest file missing:',fn)
# ---- generalisation tables
for key,lab in (('bind','matched binding (arm - W0)'),('top1','absolute top-1 (chance 0.0625)'),('gold','gold change'),('wrong','exposed wrong change'),('unexp','never-exposed change'),('lvgold','gold level (log p)')):
    print(f'\n== GENERALISATION READ, {lab}: rows = write condition, columns = context')
    print('       '+''.join(f'{c:>30s}' for c in GN))
    for x in SYM:print(f'  {x}={ARM[x]} '+''.join(f'{tci(gval(ARM[x],c,key)):>30s}' for c in GN))
    if key=='lvgold':print('  W0     '+''.join(f'{tci([np.asarray(GR[s]["W0"]["gen"][c])[:,0].mean() for s in GR]):>30s}' for c in GN))
# ---- ladder: own-kind context G0 -> G0' -> G1 -> G2
OWN={'B':[('G0','R127','R8b'),("G0'",'R63','R8b'),('G1','gen','G1B')],'N':[('G0','R127','R8x_X2'),("G0'",'R63','R8x_X2'),('G1','gen','G1N'),('G2','gen','G2N')],'L':[('G0','R127','R8x_XL'),("G0'",'R63','R8x_XL'),('G1','gen','G1L'),('G2a','gen','G2La'),('G2b','gen','G2Lb')],'O':[('G0','R127','R8c'),("G0'",'R63','R8c'),('G1','gen','G1O'),('G2','gen','G2O')]}
def oval(arm,src,v,key):return gval(arm,v,key) if src=='gen' else cval(R127 if src=='R127' else R63,arm,v,key)
for key in ('bind','top1'):
    print(f'\n== OWN-KIND LADDER ({key}): the write condition read in its own kind of context, from the written chunks to never-written text; differences seed-paired')
    for x in SYM:
        arm=ARM[x];L_=OWN[x];vals=[oval(arm,src,v,key) for _,src,v in L_]
        print(f'  {x}={arm}: '+' | '.join(f'{nm} ({v}) {tci(z)}' for (nm,_,v),z in zip(L_,vals)))
        print('      steps: '+' | '.join(f'{L_[i][0]} - {L_[i+1][0]} {tci(vals[i]-vals[i+1])}' for i in range(len(L_)-1))+(f' | G0 - G1 {tci(vals[0]-vals[2])}' if len(L_)>2 else ''))
# ---- G1 4 x 4 match effects
G1C={'B':'G1B','N':'G1N','L':'G1L','O':'G1O'}
for key in ('bind','top1'):
    B=lambda w,r:gval(ARM[w],G1C[r],key)
    print(f'\n== G1 (new sentences, seen frames) 4 x 4 match effects ({key}): pair | read a: B(a,a)-B(a,b) | read b: B(b,b)-B(b,a) | write@a: B(a,a)-B(b,a) | write@b: B(b,b)-B(a,b) | interaction')
    for c,x,y in PAIRS:print(f'  {c} {x}-{y}: {tci(B(x,x)-B(x,y))} | {tci(B(y,y)-B(y,x))} | {tci(B(x,x)-B(y,x))} | {tci(B(y,y)-B(x,y))} | {tci(B(x,x)-B(x,y)+B(y,y)-B(y,x))}')
    dg=np.nanmean([B(x,x) for x in SYM],0);od=np.nanmean([B(x,y) for x in SYM for y in SYM if x!=y],0);print(f'  C4 diagonal - off-diagonal: {tci(dg-od)}')
print('\n== phrase-list control: G2Lb - G2La per write condition (for V2F / V3F / X2F both ledger contexts are unseen; a difference there is the list itself)')
for key in ('bind','top1'):print(f'  {key}: '+' | '.join(f'{x}={ARM[x]} {tci(gval(ARM[x],"G2Lb",key)-gval(ARM[x],"G2La",key))}' for x in SYM))
# ---- pair reads
def pair_load():
    P={}
    for s in SEEDS:
        e={'W0':{},'arms':{}}
        f=f'{DW}/name/nametest_s{s}.json'
        if os.path.exists(f):r=json.load(open(f))['pair'];e['W0'].update({k:v for k,v in r['W0'].items() if k in ('P2','P2b')});[e['arms'].setdefault(x,{}).update({k:v for k,v in y.items() if k in ('P2','P2b')}) for x,y in r['arms'].items()]
        q=f'{PP}/nametest_s{s}.json'
        if os.path.exists(q):
            r=json.load(open(q))['pair']
            for x in ('V2F','V3F','X2F'):
                if x in r['arms'] and x not in e['arms']:e['arms'][x]={k:v for k,v in r['arms'][x].items() if k in ('P2','P2b')};e.setdefault('src',{})[x]='1376'
            for k in ('P2','P2b'):e['W0'].setdefault(k+'@1376',r['W0'][k])
        if s in GR:
            e['W0'].update(GR[s]['W0']['pair'])
            for x,y in GR[s]['arms'].items():e['arms'].setdefault(x,{}).update(y['pair'])
        P[s]=e
    return P
PR=pair_load()
def pd(arm,v,what='Ddiff'):
    out=[]
    for s in SEEDS:
        e=PR[s];w0key=v+'@1376' if e.get('src',{}).get(arm)=='1376' and v in ('P2','P2b') else v
        if arm not in e['arms'] or v not in e['arms'][arm] or w0key not in e['W0']:out.append(np.nan if what!='lv' else (np.nan,)*4);continue
        x=np.asarray(e['arms'][arm][v],float);y=np.asarray(e['W0'][w0key],float)
        if what=='Ddiff':out.append((x[:,0]-x[:,1]).mean()-(y[:,0]-y[:,1]).mean())
        elif what=='Darm':out.append((x[:,0]-x[:,1]).mean())
        elif what=='DW0':out.append((y[:,0]-y[:,1]).mean())
        elif what=='acc':out.append(((x[:,0]-x[:,1])>0).mean())
        elif what=='lv':out.append((x[:,0].mean(),x[:,1].mean(),y[:,0].mean(),y[:,1].mean()))
    return np.asarray(out,float)
PC={'B':'P2b','N':'P2x_X2','L':'P2x_XL','O':'P2'}
print('\n== PAIR READ 4 x 4 (D = own place - partner place, both sentences hidden; arm - W0): rows = write condition, columns = context B=P2b | N=P2x_X2 | L=P2x_XL | O=P2 (P2 / P2b: job 1387, V2F / V3F / X2F of 231-234 from job 1376 with their own W0; P2x_*: this job, every arm)')
for x in SYM:print(f'  {x}={ARM[x]} '+' | '.join(f'{r} {tci(pd(ARM[x],PC[r]))}' for r in SYM))
print('  pair accuracy (share D_arm > 0, chance 0.5):')
for x in SYM:print(f'  {x}={ARM[x]} '+' | '.join(f'{r} {tci(pd(ARM[x],PC[r],"acc"))}' for r in SYM))
P_=lambda w,r:pd(ARM[w],PC[r])
print('  pair-read match effects: pair | read a | read b | write@a | write@b | interaction')
for c,x,y in PAIRS:print(f'  {c} {x}-{y}: {tci(P_(x,x)-P_(x,y))} | {tci(P_(y,y)-P_(y,x))} | {tci(P_(x,x)-P_(y,x))} | {tci(P_(y,y)-P_(x,y))} | {tci(P_(x,x)-P_(x,y)+P_(y,y)-P_(y,x))}')
print('  reproduction of job 1387 pair cells by this job (same arm and context, P2x of the own kind; max abs over the 176 x 2 scores):')
for s in SEEDS:
    f=f'{DW}/name/nametest_s{s}.json'
    if s in GR and os.path.exists(f):
        r=json.load(open(f))['pair'];out={}
        for arm,kd in (('X2F','X2'),('XLF','XL')):
            if arm in r['arms'] and 'P2x' in r['arms'][arm] and arm in GR[s]['arms']:out[f'{arm} P2x_{kd}']=round(float(np.abs(np.asarray(r['arms'][arm]['P2x'])-np.asarray(GR[s]['arms'][arm]['pair']['P2x_'+kd])).max()),5)
        for kd in ('X2','XL'):
            if 'P2x_'+kd in r['W0']:out[f'W0 P2x_{kd}']=round(float(np.abs(np.asarray(r['W0']['P2x_'+kd])-np.asarray(GR[s]['W0']['pair']['P2x_'+kd])).max()),5)
        print(f'   seed {s}: {out}')
# ---- Hans condition 2: Original context, absolute and vs W0
print('\n== CONDITION 2 (Hans 12/15): ORIGINAL context (O = R8c / P2, the real other-fact sentences in the window), absolute scores and change against W0, per write condition')
for x in SYM:
    arm=ARM[x];lv=pd(arm,'P2','lv')
    print(f'  {x}={arm}: pair read P2: D arm (absolute) {tci(pd(arm,"P2","Darm"))} | D W0 {tci(pd(arm,"P2","DW0"))} | D arm - W0 {tci(pd(arm,"P2"))} | pair accuracy {tci(pd(arm,"P2","acc"))}')
    print(f'        own place: arm {tci(lv[:,0])} W0 {tci(lv[:,2])} change {tci(lv[:,0]-lv[:,2])} || partner place: arm {tci(lv[:,1])} W0 {tci(lv[:,3])} change {tci(lv[:,1]-lv[:,3])}')
    if R127:print(f'        16-candidate R8c (job 1387): matched binding {tci(cval(R127,arm,"R8c","bind"))} | top-1 {tci(cval(R127,arm,"R8c","top1"))} | gold level {tci(cval(R127,arm,"R8c","lvgold"))} | gold change {tci(cval(R127,arm,"R8c","gold"))} | exposed wrong change {tci(cval(R127,arm,"R8c","wrong"))}')
    print(f'        Original-form contexts WITHOUT candidate places: G1O binding {tci(gval(arm,"G1O","bind"))} top-1 {tci(gval(arm,"G1O","top1"))} gold level {tci(gval(arm,"G1O","lvgold"))} | G2O binding {tci(gval(arm,"G2O","bind"))} top-1 {tci(gval(arm,"G2O","top1"))} gold level {tci(gval(arm,"G2O","lvgold"))}')
