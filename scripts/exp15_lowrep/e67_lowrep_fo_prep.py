"""Facts Only streams for the low-repetition 2-fact pairs, TTT-Linear / TTT-MLP (Hans 12/31 10:04 KST "진행해" to the Facts Only control: same 16 same-occupation pairs, orig + place swap, the SAME fact sentences, frames and order, neutral background removed, sentences input back to back, native recurrent update; CPU; NEW file; e67_lowrep_prep.py outputs unchanged; implementation thread 12/31).
Stream (Llama-2 tokens, per-part tokenization as e67_lowrep_prep.py so the place tokens = the candidate tokens): BOS + for exposure k = 0, 1, ...: [sep, S_first(k), sep, S_second(k)] where S_first / S_second are the two fact sentences of chunk k of the background stream in the same order (A first iff (k + pair) even), the same frames and words (the gap sentences and the background are removed). Read point e: the prefix ends after exposure e; for the 16-token TTT mini-batch the prefix of THAT read point is padded at its end with separator tokens (0-15; the padding enters only that read point's state, never the later stream; recorded).
Recorded per (seed, pair, read point): cumulative tokens (without / with padding), updates (= padded length / 16), and for every early Exact (EX, chunks 0-3) and Recent Exact (EXr) sentence the elapsed tokens from its end to the end of the stream at e (without padding).
Queries / rows: unchanged (lr_*.json rows['tttlin'], lr_exr_*.json rows['tttlin']).
  python3 e67_lowrep_fo_prep.py --data D [--seeds ...] [--pairs 4]"""
import sys,json,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e67_lowrep_prep as P
EX=[1,2,4,8,16,32];NEXPO=128
def main():
    import argparse,gen_world_ctl as GW
    ap=argparse.ArgumentParser();ap.add_argument('--data');ap.add_argument('--seeds',default='231,232,233,234');ap.add_argument('--pairs',type=int,default=4);a=ap.parse_args()
    T,BOS=P.tokenizers();tk=T['tttlin'];bank=GW.frame_bank('300',0,0,0)[0];D=pathlib.Path(a.data);sep=tk.encode('\n\n')
    for s in [int(x) for x in a.seeds.split(',')]:
        for p in range(a.pairs):
            m=json.load(open(D/f'lr_s{s}_p{p}.json'));X=json.load(open(D/f'lr_exr_s{s}_p{p}.json'));out={}
            for v in ('orig','swap'):
                pl={m['A']:m['PA'],m['B']:m['PB']} if v=='orig' else {m['A']:m['PB'],m['B']:m['PA']}
                ids=[BOS['tttlin']];ends=[];sent={}
                for k in range(NEXPO):
                    first,second=(m['A'],m['B']) if (k+p)%2==0 else (m['B'],m['A'])
                    for who in (first,second):
                        fi=m['frames'][who][k];pre,pt,post=P.sentence_parts(bank[fi],who,pl[who],m['occ']);ids+=sep;st=len(ids);a_=tk.encode(pre);b_=tk.encode(pt);c_=tk.encode(post)
                        place=list(range(st+len(a_),st+len(a_)+len(b_)));ids+=a_+b_+c_;sent[(k,who)]=dict(start=st,end=len(ids),place=place)
                        assert tk.decode([ids[i] for i in place]).strip()==pl[who],(s,p,v,k,who)
                    ends.append(len(ids))
                out[v]=dict(ids=ids,ends=ends,sent={f'{k}|{w}':d for (k,w),d in sent.items()})
            # place tokens = candidate tokens of the R1 rows
            rows=m['rows']['tttlin'];cand=lambda gi:rows['rows'][gi][rows['spans'][gi][0]:rows['spans'][gi][1]]
            for v in ('orig','swap'):
                for k in (0,31):
                    for who in (m['A'],m['B']):
                        d=out[v]['sent'][f'{k}|{who}'];gold=(m['PA'] if who==m['A'] else m['PB']) if v=='orig' else (m['PB'] if who==m['A'] else m['PA']);gi=m['cands'].index(gold)
                        assert [out[v]['ids'][i] for i in d['place']]==cand(gi),('place tokens differ from the candidate tokens',s,p,v,k,who)
            info={};ann={}
            for e in EX:
                n=out['orig']['ends'][e-1];pad=(-n)%16;info[str(e)]=dict(tokens=n,tokens_padded=n+pad,pad=pad,updates=(n+pad)//16)
                A={'EX':[],'EXr':[]}
                for i,q in enumerate(m['queries']):
                    if q['fmt']!='EX':continue
                    d=out['orig']['sent'][f'{q["chunk"]}|{q["person"]}'];A['EX'].append(dict(query_index=i,chunk=q['chunk'],start=d['start'],end=d['end'],elapsed=(n-d['end']) if q['chunk']<e else None,window=None if q['chunk']<e else 'not yet shown'))
                for j,q in enumerate(X['queries']):
                    if q['e']!=e:continue
                    d=out['orig']['sent'][f'{q["chunk"]}|{q["person"]}'];A['EXr'].append(dict(exr_index=j,chunk=q['chunk'],start=d['start'],end=d['end'],elapsed=n-d['end'],window=None))
                ann[str(e)]=A
            np.savez_compressed(D/f'lr_fo_tttlin_s{s}_p{p}.npz',orig=np.asarray(out['orig']['ids'],np.int32),swap=np.asarray(out['swap']['ids'],np.int32))
            json.dump(dict(seed=s,pair=p,ends={v:out[v]['ends'] for v in out},read_points=info,annotations=ann,separator=sep),open(D/f'lr_fo_s{s}_p{p}.json','w'))
            print(f'seed {s} pair {p}: facts-only tokens e1 {info["1"]["tokens"]} (pad {info["1"]["pad"]}), e8 {info["8"]["tokens"]}, e32 {info["32"]["tokens"]} (pad {info["32"]["pad"]}, updates {info["32"]["updates"]}); EXr elapsed e32 {[x["elapsed"] for x in ann["32"]["EXr"]]}; EX elapsed e32 {[x["elapsed"] for x in ann["32"]["EX"]][:4]}',flush=True)
if __name__=='__main__':main()
