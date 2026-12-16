"""FQA event overlap of the worlds 211..218 (P0 #7 pre-check, E59 [S1216-FQEVENT] draft; CPU, read only; NEW file; implementation thread 12/16). The stored per-fact results (grid / cbo / clean / name / mcq jsons of jobs 1380 / 1381 / 1382, fqctx of 1391) index the 16 read facts by fact id 0..15 (meta 'fact' / question order) and carry no event id; the event of fact id i of world L is facts[i]['event'] of the world file (E2E: fq/worlds_web/e2e/fq_<L-10>_cap3_VAR_w0.json; Qwen 1381: fq/worlds_web/qwen/, same facts / ids / events / qids, checked here). Prints per world the events of the read facts, the never-exposed control golds (ctrl_extra / reserve) and their events, and over the 8 worlds: worlds per event, questions (qid) per event, qids reused across worlds, world-pair overlap.
  python3 e59_fq_events.py [--out FILE]"""
import sys,os,json,glob,collections,hashlib
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s);L.append(s)
def load(d,pat):return {int(os.path.basename(f).split('_')[1])+10:(f,json.load(open(f))) for f in sorted(glob.glob(os.path.join(ROOT,d,pat)))}
E=load('experiments/exp07_write_ladder/fq/worlds_web/e2e','fq_*_cap3_VAR_w0.json');Q=load('experiments/exp07_write_ladder/fq/worlds_web/qwen','fq_*_cap3_VAR_w0.json')
pr('world files (md5):');[pr(f'  {lab} {os.path.relpath(f,ROOT)} {hashlib.md5(open(f,"rb").read()).hexdigest()}') for lab,(f,w) in E.items()]
pr('Qwen (1381) world files carry the same (id, event, qid) list as E2E:',{lab:[(x['id'],x['event'],x['qid']) for x in Q[lab][1]['facts']]==[(x['id'],x['event'],x['qid']) for x in w['facts']] for lab,(f,w) in E.items() if lab in Q})
ev_w=collections.defaultdict(set);ev_q=collections.defaultdict(set);qw=collections.defaultdict(set)
for lab,(f,w) in E.items():
    assert all(i==x['id'] for i,x in enumerate(w['facts']))
    fe=[x['event'] for x in w['facts']];read=set(fe);ce=[x.get('event') for x in (w.get('ctrl_extra') or [])];rs=[x.get('event') for x in (w.get('reserve') or []) if isinstance(x,dict)]
    pr(f'  world {lab}: read facts 16, distinct events {len(read)} (facts per event in the world: {dict(collections.Counter(collections.Counter(fe).values()))}); fact id -> event: {fe}; control / reserve events {ce} / {rs} (in the read events: {[e in read for e in ce+rs]})')
    for x in w['facts']:ev_w[x['event']].add(lab);ev_q[x['event']].add(x['qid']);qw[x['qid']].add(lab)
n=[len(v) for v in ev_w.values()];q=[len(v) for v in ev_q.values()]
pr(f'events over the 8 worlds: {len(ev_w)} distinct (of 128 read slots); worlds per event min {min(n)} mean {sum(n)/len(n):.2f} max {max(n)}, histogram {dict(sorted(collections.Counter(n).items()))}')
pr(f'questions (qid) per event over the worlds: min {min(q)} mean {sum(q)/len(q):.2f} max {max(q)}, histogram {dict(sorted(collections.Counter(q).items()))}; distinct qids {len(qw)}; qids read in >= 2 worlds {sum(len(v)>1 for v in qw.values())} (max {max(len(v) for v in qw.values())} worlds)')
labs=sorted(E);J=[]
for i in range(len(labs)):
    for j in range(i+1,len(labs)):
        a={x['event'] for x in E[labs[i]][1]['facts']};b={x['event'] for x in E[labs[j]][1]['facts']};J.append((len(a&b),len(a&b)/len(a|b)))
pr(f'world pairs (28): shared events mean {sum(x[0] for x in J)/len(J):.2f} (min {min(x[0] for x in J)}, max {max(x[0] for x in J)}), Jaccard mean {sum(x[1] for x in J)/len(J):.3f} ({min(x[1] for x in J):.3f}-{max(x[1] for x in J):.3f})')
pr('per event: worlds | qids:');[pr(f'  {e}: worlds {sorted(ev_w[e])} | {len(ev_q[e])} qids') for e in sorted(ev_w)]
a=sys.argv
if '--out' in a:open(a[a.index('--out')+1],'w').write('\n'.join(L)+'\n')
