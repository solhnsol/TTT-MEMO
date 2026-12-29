"""Shared stream / query assembly of the native-TTT positive control (Hans 12/29 KST); pure python, no model; NEW file; implementation thread 12/29.
Conditions per world: fact count n in {1, 2, 4, 12} (sets of e63_pc_prep.py), repetitions R in {1, 8} (repetition r shows exposure sentence r of every fact of the set, one sentence per fact per repetition, NO background), fact order 'fwd' (set order) and 'rev' (reversed) in every repetition (counterbalances which fact is last, i.e. the recency position of each answer), and for n = 2 the place-SWAPPED counterfactual (each sentence of A carries B's place tokens and vice versa: the same words, the pairing exchanged).
Queries (one per fact of the set and format): F1 = the LAST shown sentence of the fact up to its place (the training prefix); F2 = the held-out paraphrase sentence up to its place (a frame never shown); F3 = the R1 question frame (separator + question). Candidates = the places of the n facts (exposed) + 4 never-exposed places (facts 16-31, rotated per set); gold = the place paired with the queried subject IN THIS STREAM (swapped in the counterfactual). Every candidate is scored as the summed log p of its tokens after the prefix.
  build(pc) -> list of streams: dict(sid, n, set_idx, reps, order, cf, tokens (no BOS), queries=[dict(fact, fmt, prefix, cands=[place ids], gold=place id)])"""
def stream_tokens(pc,facts,reps,order,swap):
    F={x['fact']:x for x in pc['facts']};seq=list(facts) if order=='fwd' else list(facts)[::-1];out=[]
    for r in range(reps):
        for f in seq:
            s=F[f]['expo'][r];t=list(s['toks'])
            if swap is not None and f in swap:
                g=swap[f];t=t[:s['place_off']]+list(pc['candidates'][g])+t[s['place_off']+s['place_len']:]
            out+=t
    return out
def build(pc):
    F={x['fact']:x for x in pc['facts']};streams=[];sid=0;never=pc['never_pool']
    for n,sets in pc['sets'].items():
        for si,fs in enumerate(sets):
            nv=[never[(si*4+j)%len(never)] for j in range(4)]
            for reps in (1,8):
                for order in ('fwd','rev'):
                    for cf in ((False,True) if int(n)==2 else (False,)):
                        swap={fs[0]:fs[1],fs[1]:fs[0]} if cf else None
                        toks=stream_tokens(pc,fs,reps,order,swap);qs=[]
                        for f in fs:
                            gold=swap[f] if cf else f;last=F[f]['expo'][reps-1]
                            for fmt,prefix in (('F1',last['toks'][:last['place_off']]),('F2',F[f]['para']['toks'][:F[f]['para']['place_off']]),('F3',[pc['sep']]+list(F[f]['question']))):
                                qs.append(dict(fact=f,fmt=fmt,prefix=list(prefix),cands=list(fs)+nv,gold=gold))
                        streams.append(dict(sid=sid,n=int(n),set_idx=si,set=list(fs),reps=reps,order=order,cf=cf,tokens=toks,queries=qs));sid+=1
    return streams
def rows_of(pc,stream):
    """candidate rows of a stream: (query index, candidate place id, row tokens, (a, b) span of the candidate)"""
    out=[]
    for qi,q in enumerate(stream['queries']):
        for p in q['cands']:
            c=list(pc['candidates'][p]);r=q['prefix']+c;out.append((qi,p,r,(len(q['prefix']),len(r))))
    return out
