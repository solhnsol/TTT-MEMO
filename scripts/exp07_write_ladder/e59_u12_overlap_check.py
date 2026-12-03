import sys,pathlib,types,collections,itertools
import numpy as np
HERE=pathlib.Path('scripts/exp07_write_ladder').resolve();ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import e59_u12 as U,e55_run as R55,e59_leak_probe as LP
from tokenizers import Tokenizer
tk=Tokenizer.from_file(str(ROOT/'data/tokenizer/llama3/tokenizer.json'));G=U.install();enc=lambda t:tk.encode(t,add_special_tokens=False).ids
for seed in range(231,235):
    a=types.SimpleNamespace(cell=U.CELL,seed=seed,tokenizer_file=None,bg='pool',decoy='names',stub=False,arms='NAT');e_,w,tf=R55.build(a,seed,read_apps={16,32,64,128},arms=['NAT']);ch=w['chunks'];F=w['facts']
    P={f['id']:tuple(enc(' '+f['P'])) for f in F};X={f['id']:tuple(enc(' '+f['X'])) for f in F}
    print(f'seed {seed}: facts {len(F)}; distinct places {len(set(f["P"] for f in F))}, distinct names {len(set(f["X"] for f in F))}; place token lengths {dict(collections.Counter(len(v) for v in P.values()))}; name token lengths {dict(collections.Counter(len(v) for v in X.values()))}')
    if seed==231:print('   keys of a fact:',list(F[0].keys()));print('   examples:',[(f['id'],f['X'],f['P'],f.get('J'),f.get('group')) for f in F[:4]+F[16:18]])
    for nm,T in (('place',P),('name',X)):
        first=collections.Counter(v[0] for v in T.values());sh_first=sum(c for c in first.values() if c>1)
        tokset={i:set(v) for i,v in T.items()};pairs=[(i,j) for i,j in itertools.combinations(T,2) if tokset[i]&tokset[j]]
        rr=[p for p in pairs if p[0]<16 and p[1]<16];rx=[p for p in pairs if (p[0]<16)!=(p[1]<16)];xx=[p for p in pairs if p[0]>=16 and p[1]>=16]
        print(f'   {nm}: facts whose FIRST token is shared with another fact {sh_first}/32; fact pairs sharing ANY token {len(pairs)}/496 (read-read {len(rr)}, read-extra {len(rx)}, extra-extra {len(xx)})')
    px=[(i,j) for i in P for j in X if set(P[i])&set(X[j])];print(f'   place tokens that are also name tokens of some fact: {len(px)} (place, name) pairs')
    # leak inside the stream: tokens of fact f's place appearing OUTSIDE fact f's own sentences (other fact sentences / background), per chunk
    ap,miss,tot=LP.answer_positions(w,tk,len(ch))
    full=0;part_o=0;part_b=0;nch=len(ch);cnt_first_o=0;cnt_first_b=0
    for k,c in enumerate(ch):
        ids=np.asarray(c['ids']);fid=np.full(len(ids),-1)
        for x in c['sents']:fid[int(x['start']):int(x['end'])]=int(x['fact'])
        for f,pt in P.items():
            L=len(pt);hit=[i for i in range(len(ids)-L+1) if tuple(ids[i:i+L])==pt and fid[i]!=f];full+=len(hit)
            ft=(ids==pt[0])&(fid!=f);cnt_first_o+=int((ft&(fid>=0)).sum());cnt_first_b+=int((ft&(fid<0)).sum())
    print(f'   in the stream ({nch} chunks x 32 facts): whole place of fact f found outside f\'s own sentence {full} times; FIRST place token of f found in another fact\'s sentence {cnt_first_o} times ({cnt_first_o/(nch*32):.3f} per fact and chunk), in the background {cnt_first_b} times ({cnt_first_b/(nch*32):.3f})')
    d=ap[5][0];
    if seed==231:print('   answer_positions entry keys:',list(d.keys()))
    od=collections.Counter(dd['order'] for k in range(nch) for dd in ap[k]);print('   sentence order (which entity comes first):',dict(od))
