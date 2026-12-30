"""Recent Exact (EXr) queries for the low-repetition 2-fact streams (Hans 12/31 00:05 KST "네 모델 모두 1–32회 추가 ... 기존 Early Exact와 Recent Exact를 동일한 상태에서 평가하고, 각 평가 문장의 마지막 실제 노출로부터 경과한 토큰 수도 기록 ... KV ON에서는 해당 원문이 실제 창 안에 남아 있는지도 구분"; CPU; NEW file; e67_lowrep_prep.py outputs unchanged; implementation thread 12/31).
Per (seed, pair), read point e in 1, 2, 4, 8, 16, 32 and person X: EXr(e, X) = the MOST RECENT name-first training sentence of X shown up to e (chunk <= e - 1; chunks 0-3 are name-first by construction, later chunks mix name-first / place-first frames), cut right before the place; candidates = the 16 of the stream (same token ids as the other formats). Also for every EARLY Exact query (EX, chunks 0-3) and every EXr query, per tokenizer and read point:
  elapsed = tokens from the END of that training sentence to the end of the stream at e (the sentence's own last token excluded);
  window status of the ORIGINAL sentence for the KV ON reads: E2E = the visible range of the KV ON read (context = the last min(e, 8) chunks; when e >= 8 the first context chunk is hidden from the rows, so the rows see stream positions >= (e - 7) x 1024; else >= 0); E2-TTT = the 512-token SWA window of the LAST row token (row length without BOS counted: positions >= e x 1024 - (512 - row length)); 'full' (whole sentence visible), 'partial', 'none'. TTT-Linear / TTT-MLP have no KV (no window status).
Rows: native = BOS + prefix + candidate (MTok continuation encoding), llama3 = '\\n\\n' + prefix + candidate (no filler, as e67_lowrep_e2e.py).
  python3 e67_lowrep_exr_prep.py --data D [--seeds ...] [--pairs 4]"""
import sys,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e67_lowrep_prep as P
EX=[1,2,4,8,16,32];CH=1024
def sent_len(tk,frame,X,Pl,o):
    pre,pt,post=P.sentence_parts(frame,X,Pl,o);return len(tk.encode(pre))+len(tk.encode(pt))+len(tk.encode(post))
def window(model,start,end,e,rowlen):
    if model=='llama3':V=(e-7)*CH if e>=8 else 0
    else:V=e*CH-(512-rowlen)
    return 'full' if start>=V else ('partial' if end>V else 'none'),V
def main():
    import argparse,gen_world_ctl as GW
    ap=argparse.ArgumentParser();ap.add_argument('--data');ap.add_argument('--seeds',default='231,232,233,234');ap.add_argument('--pairs',type=int,default=4);a=ap.parse_args()
    T,BOS=P.tokenizers();bank=GW.frame_bank('300',0,0,0)[0];D=pathlib.Path(a.data)
    for s in [int(x) for x in a.seeds.split(',')]:
        for p in range(a.pairs):
            m=json.load(open(D/f'lr_s{s}_p{p}.json'));W=dict(A=m['A'],B=m['B'],PA=m['PA'],PB=m['PB'],never=m['never'],occ=m['occ']);fr=m['frames'];cands=[' '+c for c in m['cands']]
            q_exr=[]
            for e in EX:
                for X in (m['A'],m['B']):
                    ks=[k for k in range(e) if bank[fr[X][k]].find('{X}')<bank[fr[X][k]].find('{P}')];k=max(ks);fi=fr[X][k];f=bank[fi]
                    q_exr.append(dict(e=e,person=X,fmt='EXr',frame=fi,chunk=k,prefix=f[:f.find('{P}')].format(X=X,o=m['occ'],a_o=P.art(m['occ'])).rstrip()))
            rows={}
            for t in P.TOKS:
                tk=T[t];R=[];S=[]
                for q in q_exr:
                    if t=='llama3':
                        for c in cands:
                            text='\n\n'+q['prefix']+c;e_=tk.t.encode(text,add_special_tokens=False);a_=len('\n\n'+q['prefix']);pos=[i for i,(x,y) in enumerate(e_.offsets) if y>a_];R.append(e_.ids);S.append((pos[0],pos[-1]+1))
                    else:
                        pp=tk.encode(q['prefix'])
                        for c in cands:
                            full=tk.encode(q['prefix']+c);assert full[:len(pp)]==pp;r=[BOS[t]]+full;R.append(r);S.append((1+len(pp),len(r)))
                rows[t]=dict(rows=R,spans=S)
            # elapsed tokens and window status, for EX (early, chunks 0-3) and EXr queries, per tokenizer, read point and variant-independent positions
            ann={}
            qs_ex=[(i,q) for i,q in enumerate(m['queries']) if q['fmt']=='EX']
            for t in P.TOKS:
                tk=T[t];pos=m['positions']['orig'][t];A={}
                def info(X,chunk,frame,e,rowlen):
                    lab=[l for l in ('first','second') if pos[chunk][l]['person']==X][0];st=pos[chunk][lab]['start'];ln=sent_len(tk,bank[frame],X,m['PA'] if X==m['A'] else m['PB'],m['occ']);en=st+ln;w,V=window(t,st,en,e,rowlen)
                    return dict(start=st,end=en,elapsed=e*CH-en,window=w if t in ('llama3','e2ttt') else None,visible_from=V if t in ('llama3','e2ttt') else None)
                for e in EX:
                    A[str(e)]={'EX':[],'EXr':[]}
                    for i,q in qs_ex:
                        rl=max(len(r) for r in m['rows'][t]['rows'][i*16:(i+1)*16])-(0 if t=='llama3' else 1)
                        d=info(q['person'],q['chunk'],q['frame'],e,rl) if q['chunk']<e else dict(start=None,end=None,elapsed=None,window='not yet shown',visible_from=None);d.update(query_index=i,chunk=q['chunk']);A[str(e)]['EX'].append(d)
                    for j,q in enumerate(q_exr):
                        if q['e']!=e:continue
                        rl=max(len(r) for r in rows[t]['rows'][j*16:(j+1)*16])-(0 if t=='llama3' else 1);d=info(q['person'],q['chunk'],q['frame'],e,rl);d.update(exr_index=j,chunk=q['chunk']);A[str(e)]['EXr'].append(d)
                ann[t]=A
            json.dump(dict(seed=s,pair=p,queries=q_exr,rows=rows,annotations=ann,cands=m['cands'],A=m['A'],B=m['B']),open(D/f'lr_exr_s{s}_p{p}.json','w'))
            a32=ann['llama3']['32'];print(f'seed {s} pair {p}: EXr chunks at e32 {[q["chunk"] for q in q_exr if q["e"]==32]}; elapsed (llama3) EXr e32 {[x["elapsed"] for x in a32["EXr"]]}, EX e32 {[x["elapsed"] for x in a32["EX"]]}; window E2E EXr e32 {[x["window"] for x in a32["EXr"]]} E2-TTT {[x["window"] for x in ann["e2ttt"]["32"]["EXr"]]}',flush=True)
if __name__=='__main__':main()
