"""FQA world / per-fact table for the worlds 211-218 (CPU only; NEW file; queue thread 12/28 on the coordinator's request for the 215 / 216 analysis; descriptive, reads stored files only).
1 per world: number of read facts, events, events (and facts) shared with other worlds (same event id among the 16 read facts)
2 per fact: expressions (anchors of the fact), mentions in the stream, sentence length (tokens, stream mentions), distance of the answer start from the sentence start, distance (tokens) to the previous mention of the same fact (mean / median / min / max)
3 per fact R1 e128 matched binding (change vs W0, same definition as e61_wsweep_analyze_b.py decomp mb) for NAT, POWN, RANDM, OTHM (job 1409; NAT from job 1407b), W768, W1024 (job 1407b); W0 R1 answer and within-set NLL per fact; effect concentration (share of the sum of the positive per-fact differences carried by the top 1 / top 3 facts)
4 per world: event and qid list of the 16 read facts, candidate composition of every question (12 exposed candidates as fact ids: own + 11 others; the 4 never-exposed places are the same item list tail), gold strings
5 per world: W0 R1 answer and within level
  python3 e62_fq_world_facts_cpu.py [--out FILE]"""
import sys,json,random,pathlib,collections
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
E7=ROOT/'experiments/exp07_write_ladder';E12=ROOT/'experiments/exp12_decomp'
WORLDS=list(range(211,219))
jl=lambda p:json.load(open(p))
W={s:jl(E7/f'fq/worlds_web/e2e/fq_{s-10}_cap3_VAR_w0.json') for s in WORLDS}
KV={}
for s in WORLDS:
    for sub in ('fqwsweep/ga','fqwsweep/gb','fqmatch'):
        p=E12/sub/f'kvmulti_s{s}.json'
        if p.exists():
            k=jl(p);KV.setdefault(s,{'W0':k['W0_R1']})
            for arm,r in k['arms'].items():KV[s][arm]=np.asarray(r['reads']['128']['dS1'],float)
def cands12(s):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def perfact_bind(dS,s):
    d=np.asarray(dS,float)[:16];cf=cands12(s)
    return np.array([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)])
ARMS=[('NAT','NAT'),('POWN','POWN'),('RANDM','RANDM'),('OTHM','OTHM'),('B768','W768'),('B1024','W1024')]
# 1 world level
EV={s:[f['event'] for f in W[s]['facts'][:16]] for s in WORLDS};QD={s:[f['qid'] for f in W[s]['facts'][:16]] for s in WORLDS}
pr('== 1 worlds (16 read facts each; 16 fact sentences per chunk, each read fact once per chunk, 128 chunks => 128 mentions per fact)')
for s in WORLDS:
    others=set().union(*[set(EV[t]) for t in WORLDS if t!=s]);shared=[f for f in range(16) if EV[s][f] in others]
    oq=set().union(*[set(QD[t]) for t in WORLDS if t!=s]);sq=[f for f in range(16) if QD[s][f] in oq]
    ev_used=set(W[s]['events_used'])
    pr(f'  world {s}: facts 16, distinct events {len(set(EV[s]))}, events shared with another world {len(set(EV[s][f] for f in shared))} (facts {len(shared)}: {shared}), qids shared {len(sq)} (facts {sq}), events_used (stream) {len(ev_used)}, extra/reserve facts in file {len(W[s]["reserve"])}')
    cnt=collections.Counter(EV[s]);dup=[e for e,c in cnt.items() if c>1]
    if dup:pr(f'    events used by more than one read fact in this world: {dup}')
# 2/3 per fact
pr('\n== 2/3 per fact: expressions n_anc | stream mentions | sentence length mean ntok (stream) | answer offset in sentence (tokens, mean) | distance to previous mention (tokens) mean/median/min/max | W0 R1 answer, within || e128 matched binding (change vs W0): NAT POWN RANDM OTHM W768 W1024')
BIND={};CON={}
for s in WORLDS:
    w=W[s];A={f:[] for f in range(16)};ln={f:[] for f in range(16)};off={f:[] for f in range(16)};last={}
    pos={f:[] for f in range(16)}
    for k,ch in enumerate(w['chunk_sents']):
        ap=w['answer_pos'][k]
        for e in ch:
            f=int(e['fact']);
            if f>15:continue
            A[f].append(e['anchor']);ln[f].append(int(e['end'])-int(e['start']));pos[f].append(k*1024+int(e['start']))
            p=ap.get(str(f)) if isinstance(ap,dict) else None
            if p:off[f].append(int(p[0])-int(e['start']))
    W0=np.asarray(KV[s]['W0'],float)[:16];C=W0[:,:12];w0ans=-W0[:,0];w0wi=lse(C)-W0[:,0]
    B={arm:perfact_bind(KV[s][arm],s) for arm,_ in ARMS if arm in KV[s]}
    BIND[s]=B
    pr(f'-- world {s}')
    for f in range(16):
        gap=np.diff(pos[f]);nanc=len(w['facts'][f]['anchors'])
        row=' '.join(f'{B[a][f]:+7.3f}' if a in B else '   n/a ' for a,_ in ARMS)
        pr(f'  f{f:02d} n_anc {nanc:2d} | mentions {len(pos[f]):3d} (distinct anchors used {len(set(A[f]))}) | len {np.mean(ln[f]):5.1f} | ans_off {np.mean(off[f]) if off[f] else float("nan"):5.1f} | prev-mention dist {gap.mean():7.1f}/{np.median(gap):7.1f}/{gap.min():5d}/{gap.max():5d} | W0 ans {w0ans[f]:6.2f} within {w0wi[f]:5.2f} || {row}')
    # concentration
    for a1,a2,lab in (('POWN','RANDM','POWN-RANDM'),('POWN','OTHM','POWN-OTHM'),('B768','NAT','W768-NAT'),('B1024','NAT','W1024-NAT')):
        if a1 in B and a2 in B:
            d=B[a1]-B[a2];srt=np.sort(d)[::-1];pos_sum=d[d>0].sum()
            top1=srt[0]/pos_sum if pos_sum>0 else float('nan');top3=srt[:3].sum()/pos_sum if pos_sum>0 else float('nan');idx=np.argsort(-d)[:3].tolist()
            pr(f'  {lab}: world mean {d.mean():+.3f}; top facts {idx} values {np.round(d[idx],3).tolist()}; share of positive sum: top1 {top1:.2f}, top3 {top3:.2f}; facts with d>0: {(d>0).sum()}/16')
            CON[(s,lab)]=d
# 4 events qids candidates
pr('\n== 4 per world: read fact -> event | qid | gold | candidate fact ids (12 exposed: own + 11 others, kvpos2 rule with the world seed)')
for s in WORLDS:
    cf=cands12(s);pr(f'-- world {s}')
    for f in range(16):
        it=W[s]['items'][f];pr(f'  f{f:02d} {EV[s][f]} | {QD[s][f]} | gold {it["gold"].strip()!r} | cands {cf[f]}')
    pr('  never-exposed candidate strings (item f00 tail, the 4 places not in the stream): '+str([c.strip() for c in W[s]['items'][0]['cands'][12:]]))
# 5 world level W0
pr('\n== 5 world level W0 R1 (12 exposed candidates), mean over the 16 facts')
for s in WORLDS:
    W0=np.asarray(KV[s]['W0'],float)[:16];C=W0[:,:12];pr(f'  world {s}: answer {(-W0[:,0]).mean():7.3f} | set {(-lse(C)).mean():7.3f} | within {(lse(C)-W0[:,0]).mean():6.3f} | top1 {(C.argmax(1)==0).mean():.3f}')
# 6 across worlds: world means of the per-fact effects
pr('\n== 6 world mean of the e128 binding per arm (the 16 facts) and per-world difference as in the primary tests')
for s in WORLDS:pr(f'  world {s}: '+' | '.join(f'{lab} {BIND[s][a].mean():+.3f}' for a,lab in ARMS if a in BIND[s]))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
