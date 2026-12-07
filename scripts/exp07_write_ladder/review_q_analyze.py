"""Review follow-up Q2 / Q10 / Q12 / Q13 (CPU only; NEW file; queue thread 12/07; Hans 12/07 review; descriptive).
Q2  U12 E2E (1371 NAT, ISO1 of 1363 / 1366) R1 matched binding at e128 and familiarity: ISO1 - NAT seed-paired
Q10 frame-read cells: difference of the seed-paired R8c - R8b contrasts between arms (1377 frameread files and 1375 cleanread files)
Q12 U12 read items: composition of the 16 candidates of every question (which fact's gold each candidate is), world seed 231
Q13 FQA: event overlap between the 8 worlds; world-level paired differences with t CI, exact sign-flip permutation p (2^8), leave-one-world-out range
  python review_q_analyze.py"""
import sys,json,os,random,itertools,collections
import numpy as np
from scipy import stats
ROOT='/home/solhnsol/workspace/TTT-MEMO/';E7=ROOT+'experiments/exp07_write_ladder/'
sys.path[:0]=[ROOT+'scripts/exp07_write_ladder',ROOT+'scripts/exp07_write_ladder/e57',ROOT+'scripts/exp04_what_ttt_retains',ROOT+'scripts/exp05_write_dynamics']
tq=lambda df:stats.t.ppf(.975,df)
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
L=lambda p:json.load(open(p))
def cands(seed):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def meas(dS,seed,W0=None,absolute=True):
    dS=np.asarray(dS,float);cf=cands(seed);mb=[]
    for f in range(16):
        oth=[dS[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]];mb.append(dS[f,0]-np.mean(oth))
    return dict(bind=float(np.mean(mb)),fam=float(np.mean(dS[:,1:12].mean(1)-dS[:,12:16].mean(1))))
# ---------------- Q2
print('== Q2 U12 E2E R1 e128, seeds 231..238: NAT (1371, nat_pod) vs ISO1 (1363 redo1/iso1 for 231-234, 1366 ladder128/iso1 for 235-238)')
SE=list(range(231,239))
def arm(armn,s):
    if armn=='NAT':p=E7+f'nat_pod/kvmulti_s{s}.json'
    else:
        p=E7+f'redo1/iso1/cbo_s{s}.json'
        if not os.path.exists(p):p=E7+f'ladder128/iso1/cbo_s{s}.json'
    r=L(p);return r['arms'][armn]['reads']['128']['dS1'],p
V={a:{s:meas(arm(a,s)[0],s) for s in SE} for a in ('NAT','ISO1')}
for key,nm in (('bind','matched binding'),('fam','familiarity (exposed wrong - never exposed, change vs W0)')):
    n=np.array([V['NAT'][s][key] for s in SE]);i=np.array([V['ISO1'][s][key] for s in SE])
    print(f'  {nm}: NAT {tci(n)} | ISO1 {tci(i)} | ISO1 - NAT {tci(i-n)}')
    print('    per seed NAT :',' '.join(f'{x:.3f}' for x in n));print('    per seed ISO1:',' '.join(f'{x:.3f}' for x in i))
print('  files:',[os.path.relpath(arm('ISO1',s)[1],E7) for s in (231,235)])
# ---------------- Q10
def parts(R,s,armn,v):
    S=np.asarray(R[s]['arms'][armn][v],float);W=np.asarray(R[s]['W0'][v],float);d=S-W;cf=cands(s)
    ctl=np.mean([np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]);return d[:,0].mean()-ctl
def contrast(R,armn,SEEDS):return np.array([parts(R,s,armn,'R8c')-parts(R,s,armn,'R8b') for s in SEEDS])
for nm,d in (('1377 frameread (hide-first reads)',E7+'frameread_pod/frameread'),('1375 cleanread',E7+'x5_pod/forminfo/cleanread')):
    SS=[231,232,233,234];R={s:L(f'{d}/cleanread_s{s}.json') for s in SS}
    print(f'== Q10 {nm}: matched binding of (arm - W0): R8c - R8b per arm, then differences of the seed-paired contrasts')
    A=[a for a in ('X2F','V3F','X5F','V2F') if all(a in R[s]['arms'] for s in SS)]
    C={a:contrast(R,a,SS) for a in A}
    for a in A:print(f'  {a}: R8c - R8b {tci(C[a])}')
    for x,y in (('X2F','V3F'),('X2F','X5F'),('V3F','X5F')):
        if x in C and y in C:print(f'  ({x}: R8c-R8b) - ({y}: R8c-R8b) {tci(C[x]-C[y])}')
# ---------------- Q12
import e59_u12 as U
G=U.install()
enc=G.load_enc(ROOT+'data/tokenizer/llama3/tokenizer.json');bg=G.default_bg()
w=G.cell_world(231,'u12_k32',enc,bg,decoys=('names',));fx={str(f['id']):f for f in w['facts']};print('== Q12 U12 world seed 231: 32 facts (ids 0..31); read facts = ids 0..15, extra (never asked, never a candidate) = 16..31')
import e59_kvpos2 as KP
items=KP.items2(w,list(w['unexposed'])[:4] if 'unexposed' in w else ['?']*4)
cf=cands(231)
print('  per question f: candidate list = [own gold] + 11 golds of other read facts (seeded random.Random("kvpos2|231|f")) + 4 never-exposed fresh places')
for f in (0,1):
    it=items[f];print(f'  Q{f}: prefix = {it["prefix"]!r}; gold = {it["cands"][0]!r} (fact {f})')
    print('    candidates -> fact whose gold it is:',[(c.strip(),cid) for c,cid in zip(it['cands'],it['cand_fact'])])
ok=True;allc=[]
for s in SE:
    c=cands(s);ok&=all(len(set(x))==12 and x[0]==f for f,x in enumerate(c));allc.append(np.mean([sum(1 for z in x[1:] if z>=0) for x in c]))
print(f'  all 8 seeds: every question has own gold + 11 DISTINCT other read facts golds (ids 0..15 only, so no extra-fact place is a candidate): {ok}; never exposed = 4 places not in any sentence of the stream (cand_exposed [True]*12+[False]*4)')
cnt=collections.Counter()
for s in SE:
    for x in cands(s):
        for z in x[1:]:cnt[z]+=1
print('  how often fact g appears as a wrong candidate (seed 231 over 16 questions, then mean over seeds):',[sum(1 for x in cands(231) if g in x[1:]) for g in range(16)],'mean',np.mean([cnt[g]/8 for g in range(16)]))
# ---------------- Q13
W={}
for s in range(211,219):W[s]=L(E7+f'fq/worlds_web/e2e/fq_{s-10}_cap3_VAR_w0.json')
ev={s:{f['event'] for f in W[s]['facts']} for s in W};eu={s:set(W[s]['events_used']) for s in W}
print('== Q13 FQA worlds 211..218: events of the 16 read facts per world, events_used (stream) per world')
print('  read-fact events per world:',{s:len(v) for s,v in ev.items()},'events_used per world:',{s:len(v) for s,v in eu.items()})
allev=collections.Counter(e for s in ev for e in ev[s]);print(f'  distinct read-fact events over the 8 worlds: {len(allev)} (of 8*16={sum(len(v) for v in ev.values())} slots); events used in k worlds:',dict(sorted(collections.Counter(allev.values()).items())))
J=np.array([[len(ev[a]&ev[b])/len(ev[a]|ev[b]) for b in W] for a in W]);iu=np.triu_indices(8,1)
print(f'  pairwise Jaccard of read-fact events: mean {J[iu].mean():.3f} min {J[iu].min():.3f} max {J[iu].max():.3f}; pairwise shared events (of 16): mean {np.mean([len(ev[a]&ev[b]) for a,b in zip(*[ [list(W)[i] for i in x] for x in iu])]):.2f}')
Ju=np.array([[len(eu[a]&eu[b])/len(eu[a]|eu[b]) for b in W] for a in W]);print(f'  same for events_used: mean Jaccard {Ju[iu].mean():.3f}; events_used union {len(set().union(*eu.values()))}')
qs=collections.defaultdict(list)
for s in W:
    for f in W[s]['facts']:qs[f['qid']].append(s)
print(f'  identical question ids (event/style/question) shared between worlds: {sum(1 for v in qs.values() if len(v)>1)} of {len(qs)} distinct qids; max worlds sharing one qid {max(len(v) for v in qs.values())}')
# world-level paired differences
SD=list(range(211,219))
Gd={s:L(E7+f'fq_e2e_pod/fq_e2e/grid_s{s}.json') for s in SD};Cd={s:L(E7+f'fq_e2e_pod/fq_e2e/cbo_s{s}.json') for s in SD};Vd={s:L(E7+f'fq_e2e_v2s/grid_s{s}.json') for s in SD}
def bind(arm,s):
    src,cell={'NAT':(Gd[s],'V0F'),'V2F':(Gd[s],'V2F'),'V3F':(Gd[s],'V3F'),'ISO1':(Cd[s],'ISO1'),'V2S':(Vd[s],'V2S')}[arm]
    return meas(np.asarray(src['arms'][cell]['reads']['128']['dS1'],float),s)['bind']
B={a:np.array([bind(a,s) for s in SD]) for a in ('NAT','V2F','V3F','ISO1','V2S')}
def signflip(d):
    d=np.asarray(d,float);obs=abs(d.mean());n=len(d);cnt=0
    for sg in itertools.product((1,-1),repeat=n):cnt+= abs(np.mean(np.array(sg)*d))>=obs-1e-12
    return cnt/2**n
print('  world-level (n=8) paired differences, R1 matched binding e128: mean [95% t CI] same-sign | exact sign-flip two-sided p (256 flips) | leave-one-world-out mean range | sd of the 8 differences')
for x,y in (('ISO1','NAT'),('V3F','V2F'),('V2S','V2F'),('ISO1','V2S')):
    d=B[x]-B[y];loo=[np.delete(d,i).mean() for i in range(8)]
    print(f'  {x}-{y}: {tci(d)} | p {signflip(d):.4f} | LOO [{min(loo):.3f},{max(loo):.3f}] | sd {d.std(ddof=1):.3f}')
# event-block view: do worlds that share more events give more similar differences?
d=B['V3F']-B['V2F'];sh=np.array([[len(ev[a]&ev[b]) for b in W] for a in W]);print('  V3F-V2F per world:',np.round(d,2).tolist())
