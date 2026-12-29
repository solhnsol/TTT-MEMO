"""E2-TTT supplementary positive-control streams (coordinator 12/29 after the 1418 pre-check: a facts-only stream shorter than 512 tokens writes nothing into the E2-TTT fast weights, so the KV-removed read of such streams tests no memory at all; NEW file; e63_pc_common.py unchanged; implementation thread 12/29).
Same fact sets (n = 1 / 2 / 4 / 12), orders (fwd / rev) and the n = 2 place swap as e63_pc_common; ONLY the number of repetitions changes: R_w = the smallest R such that the WRITTEN part of BOS + stream (complete 512-token TTT chunks) contains at least 8 complete repetitions of the set (8 x repetition length <= 512 x floor((1 + R x repetition length) / 512)); repetition r shows exposure sentence r mod 8 of every fact (the 8 distinct exposure frames cycle). Queries as e63_pc_common (F1 = the last shown sentence up to the place, F2 = the held-out paraphrase, F3 = the R1 question).
  build_supp(pc) -> streams in the e63_pc_common format with 'reps' = R_w and 'written_reps_min' = 8"""
import e63_pc_common as C
def stream_tokens(pc,facts,reps,order,swap):
    F={x['fact']:x for x in pc['facts']};seq=list(facts) if order=='fwd' else list(facts)[::-1];out=[]
    for r in range(reps):
        for f in seq:
            s=F[f]['expo'][r%8];t=list(s['toks'])
            if swap is not None and f in swap:
                g=swap[f];t=t[:s['place_off']]+list(pc['candidates'][g])+t[s['place_off']+s['place_len']:]
            out+=t
    return out
def reps_needed(pc,facts,order,swap,chunk=512,target=8):
    R=1
    while True:
        toks=stream_tokens(pc,facts,R,order,swap);rep_len=len(stream_tokens(pc,facts,1,order,swap))
        written=(1+len(toks))//chunk*chunk
        if written-1>=target*rep_len and R>=target:return R,rep_len,written
        R+=1
def build_supp(pc):
    F={x['fact']:x for x in pc['facts']};streams=[];sid=0;never=pc['never_pool']
    for n,sets in pc['sets'].items():
        for si,fs in enumerate(sets):
            nv=[never[(si*4+j)%len(never)] for j in range(4)]
            for order in ('fwd','rev'):
                for cf in ((False,True) if int(n)==2 else (False,)):
                    swap={fs[0]:fs[1],fs[1]:fs[0]} if cf else None
                    R,rep_len,written=reps_needed(pc,fs,order,swap);toks=stream_tokens(pc,fs,R,order,swap);qs=[]
                    for f in fs:
                        gold=swap[f] if cf else f;last=F[f]['expo'][(R-1)%8]
                        for fmt,prefix in (('F1',last['toks'][:last['place_off']]),('F2',F[f]['para']['toks'][:F[f]['para']['place_off']]),('F3',[pc['sep']]+list(F[f]['question']))):
                            qs.append(dict(fact=f,fmt=fmt,prefix=list(prefix),cands=list(fs)+nv,gold=gold))
                    streams.append(dict(sid=sid,n=int(n),set_idx=si,set=list(fs),reps=R,order=order,cf=cf,tokens=toks,queries=qs,rep_len=rep_len,written_planned=written));sid+=1
    return streams
