"""Low-repetition 2-fact streams, common world for 4 models (Hans 12/30 07:27 KST: same-occupation fact pairs, 4 pairs per seed x 4 seeds, exposures 1-32 (stream to 128 chunks prepared for a later continuation), Exact / same relation without occupation / R1, place-swap control, order control; CPU, project .venv-exp02a; NEW file; implementation thread 12/30).
DATA GENERATION (one independent world per (seed, pair): rng 'LR|seed|pair'): two persons A, B with the SAME occupation (drawn per pair), two exposed places P_A, P_B and 14 never-exposed places, names / places drawn from the generator syllable inventories (the two names share no first / last 3 letters, the two exposed places no first 3 / last 4 letters) (gen_world_ctl SYL1X x SYL2X, PL_PREX x PL_SUFX) restricted to ONE token-length triple (llama3, Llama-2, Mistral; ' ' + word) so that within every tokenizer the two names and the 16 places have equal token length; per person 128 distinct frames of the 300-frame bank (chunks 0-3 name-first: the Exact frames); background = the cleaned Books paragraph pool (gen_facts.default_bg_pool, names stripped, reference-text filtered), shuffled per (seed, pair); no world name / place in the background (checked).
CHUNK k (exactly 1024 tokens in EVERY tokenizer; chunk 0 starts with BOS): background text (paragraphs starting at the same paragraph boundary in every tokenizer, cut at the token budget) + TAIL = sep S_first sep GAP1 sep S_second sep GAP2 sep, where S = the fact sentence (frame filled, occupation = the pair's occupation), GAP = a short neutral background sentence (same text in every tokenizer); per-part tokenization (sentence prefix / ' ' + place / rest encoded separately: the place tokens = the candidate tokens). Order: A first in chunk k iff (k + pair) is even (the last-mentioned fact alternates with the chunk and is balanced over pairs at every read point). Both sentences lie in the last ~130 tokens (E2-TTT 512-token window: checked <= 470 tokens before the chunk end); the stream after e chunks has exactly 1024 e tokens (E2-TTT pending 0, TTT mini-batch 16, E2E chunk 1024).
VARIANTS: orig and SWAP (P_A and P_B exchanged in every sentence: same words, pairing exchanged; gold swapped) = one paired unit.
QUERIES per person (11): EX 4 (the chunk-0..3 name-first training prefixes), PN 4 (same relation without occupation: e65 PN frames 0, 1, 4, 5 = occupation-at+residence / residence / origin / community without the occupation), R1 3 (QFRAMES); candidates [P_A, P_B, 14 never]; gold = own place (orig) / partner place (swap).
OUTPUT per (seed, pair, tokenizer): lr_<tok>_s<seed>_p<pair>.npz (orig, swap token streams, 128 x 1024) + one json per (seed, pair) with the world, frames, positions, rows per tokenizer.
  python3 e67_lowrep_prep.py --seeds 231,232,233,234 --pairs 4 --out DIR | --selftest"""
import sys,json,random,pathlib,collections,re
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp13_native_ttt',ROOT/'scripts/exp14_fmtcross',ROOT/'scripts/exp09_qwen_ttt',ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains'):sys.path.insert(0,str(p))
NCH=128;CH=1024;NNEV=14;TOKS=('llama3','tttlin','e2ttt')
PN_IDX=(0,1,4,5)
def tokenizers():
    from tokenizers import Tokenizer
    import e60_mistral_b as MB,e63_native_prep as NP
    l3=Tokenizer.from_file(str(ROOT/'data/tokenizer/llama3/tokenizer.json'))
    class L3:
        def __init__(s,t):s.t=t
        def encode(s,text):return s.t.encode(text,add_special_tokens=False).ids
        def decode(s,ids):return s.t.decode(ids)
    class SP:
        def __init__(s,f):s.m=MB.MTok(Tokenizer.from_file(f));s.f=f
        def encode(s,text):return s.m.encode(text).ids
        def decode(s,ids):return s.m.decode(ids)
    T={'llama3':L3(l3),'tttlin':SP(NP.tok_file('tttlin')),'e2ttt':SP(NP.tok_file('e2ttt'))}
    BOS={'llama3':l3.token_to_id('<|begin_of_text|>'),'tttlin':1,'e2ttt':1}
    return T,BOS
def lens(T,w):return tuple(len(T[t].encode(' '+w)) for t in TOKS)
def inventories(T):
    import gen_world_ctl as GW
    names=sorted({a+b for a in GW.SYL1X for b in GW.SYL2X});places=sorted({a+b for a in GW.PL_PREX for b in GW.PL_SUFX})
    nl=collections.defaultdict(list);pl=collections.defaultdict(list)
    for n in names:nl[lens(T,n)].append(n)
    for p in places:pl[lens(T,p)].append(p)
    tn=max(nl,key=lambda k:len(nl[k]));tp=max(pl,key=lambda k:len(pl[k]));return nl[tn],pl[tp],tn,tp
def build_world(seed,pair,NAMES,PLACES,bank,qf,occ,paras):
    import gen_world_ctl as GW
    r=random.Random(f'LR|{seed}|{pair}')
    for _ in range(1000):
        A,B=r.sample(NAMES,2);ps=r.sample(PLACES,2+NNEV)
        PA,PB=ps[0],ps[1]
        if len({A[:3],B[:3]})==2 and A[-3:]!=B[-3:] and PA[:3]!=PB[:3] and PA[-4:]!=PB[-4:] and not any(x in pp or pp in x for x in (A,B) for pp in ps):break
    o=r.choice(occ);nf=[i for i,f in enumerate(bank) if f.find('{X}')<f.find('{P}')];fr={}
    for X in (A,B):
        first=r.sample(nf,4);rest=[i for i in range(len(bank)) if i not in first];r.shuffle(rest);fr[X]=first+rest[:NCH-4]
    pp=paras[:];random.Random(f'LRbg|{seed}|{pair}').shuffle(pp)
    return dict(seed=seed,pair=pair,A=A,B=B,PA=ps[0],PB=ps[1],never=ps[2:],occ=o,frames=fr,paras=pp)
def art(o):return ('an ' if o[0] in 'aeiou' else 'a ')+o
def sentence_parts(frame,X,P,o):
    i=frame.find('{P}');pre=frame[:i].format(X=X,o=o,a_o=art(o)).rstrip();post=frame[i+3:].format(X=X,o=o,a_o=art(o))
    return pre,' '+P,post
def realize(W,T,BOS,bank,variant):
    """-> {tok: (ids [NCH*CH], positions per chunk)}; variant orig / swap"""
    pl={W['A']:W['PA'],W['B']:W['PB']} if variant=='orig' else {W['A']:W['PB'],W['B']:W['PA']}
    paras=W['paras'];gaps=[s for p in paras[-60:] for s in re.split(r'(?<=[.!?])\s+',p) if 60<=len(s)<=160]
    out={}
    for t in TOKS:
        tk=T[t];sep=tk.encode('\n\n');ids=[];pos=[];pi=0
        for k in range(NCH):
            first,second=(W['A'],W['B']) if (k+W['pair'])%2==0 else (W['B'],W['A'])
            tail=[];info={}
            g1=gaps[(2*k)%len(gaps)];g2=gaps[(2*k+1)%len(gaps)]
            parts=[('sep',sep)]
            for who,lab in ((first,'first'),(second,'second')):
                fi=W['frames'][who][k];pre,pt,post=sentence_parts(bank[fi],who,pl[who],W['occ'])
                parts+=[(f'{lab}:pre',tk.encode(pre)),(f'{lab}:place',tk.encode(pt)),(f'{lab}:post',tk.encode(post)),('sep',sep),(f'gap{1 if lab=="first" else 2}',tk.encode(g1 if lab=='first' else g2)),('sep',sep)]
                info[lab]=dict(person=who,frame=fi)
            tail=[x for _,p_ in parts for x in p_];budget=CH-len(tail)-(1 if k==0 else 0)
            bg=[];j=pi
            while len(bg)<budget:bg+=tk.encode(paras[j])+sep;j+=1
            if t=='llama3':W.setdefault('_pi_next',{})[k]=j
            pi=W['_pi_next'][k] if '_pi_next' in W and k in W['_pi_next'] else j
            chunk=([BOS[t]] if k==0 else [])+bg[:budget]+tail;assert len(chunk)==CH,(t,k,len(chunk))
            off=len(chunk)-len(tail);o=off
            for lab,p_ in parts:
                if lab.endswith(':place'):info[lab.split(':')[0]]['place']=[k*CH+o+q for q in range(len(p_))]
                if lab.endswith(':pre'):info[lab.split(':')[0]]['start']=k*CH+o
                o+=len(p_)
            info['bg_tokens']=budget;ids+=chunk;pos.append(info)
        out[t]=(np.asarray(ids,np.int32),pos)
    return out
def queries(W,bank,qf):
    import e65_native_fmt_prep as N
    qs=[]
    for X,P,Q in ((W['A'],W['PA'],W['PB']),(W['B'],W['PB'],W['PA'])):
        fill=lambda t:t.format(X=X,o=W['occ'],a_o=art(W['occ']))
        for c in range(4):
            fi=W['frames'][X][c];f=bank[fi];qs.append(dict(person=X,fmt='EX',frame=fi,chunk=c,prefix=fill(f[:f.find('{P}')]).rstrip()))
        for i in PN_IDX:qs.append(dict(person=X,fmt='PN',frame=i,rel=N.REL[i],prefix=fill(N.PN[i][:N.PN[i].find('{P}')] if '{P}' in N.PN[i] else N.PN[i]).rstrip()))
        for i,q in enumerate(qf):qs.append(dict(person=X,fmt='R1',frame=i,prefix=fill(q)))
    return qs
def rows_for(W,T,BOS,qs):
    cands=[' '+W['PA'],' '+W['PB']]+[' '+x for x in W['never']];R={}
    for t in TOKS:
        tk=T[t];rows=[];spans=[]
        for q in qs:
            if t=='llama3':
                for c in cands:
                    text='\n\n'+q['prefix']+c;e=tk.t.encode(text,add_special_tokens=False);a=len('\n\n'+q['prefix']);pos=[i for i,(s,u) in enumerate(e.offsets) if u>a];assert tk.decode([e.ids[i] for i in pos]).strip()==c.strip();rows.append(e.ids);spans.append((pos[0],pos[-1]+1))
            else:
                p=tk.encode(q['prefix'])
                for c in cands:
                    full=tk.encode(q['prefix']+c);assert full[:len(p)]==p and len(full)>len(p),(q['prefix'],c);r=[BOS[t]]+full;rows.append(r);spans.append((1+len(p),len(r)))
        R[t]=dict(rows=rows,spans=spans)
    return R
def checks(W,S,qs,R,T):
    bad=[]
    names=[W['A'],W['B']];places=[W['PA'],W['PB']]+W['never']
    for k in range(NCH):
        for t in TOKS:
            ids,pos=S['orig'][t];txt=T[t].decode(list(ids[k*CH:(k+1)*CH]))
            bgtxt=T[t].decode(list(ids[k*CH:k*CH+pos[k]['bg_tokens']+(1 if k==0 else 0)]))
            if any(x in bgtxt for x in names+places):bad.append(('name/place in background',t,k))
            for lab in ('first','second'):
                if (k+1)*CH-pos[k][lab]['start']>470:bad.append(('fact too far from the chunk end',t,k,lab))
                pl_=T[t].decode([int(ids[i]) for i in pos[k][lab]['place']]).strip();exp_=(W['PA'] if pos[k][lab]['person']==W['A'] else W['PB'])
                if pl_!=exp_:bad.append(('place tokens',t,k,lab,pl_,exp_))
    for q in qs:
        if any(p in q['prefix'] for p in places):bad.append(('place in prefix',q['prefix']))
        if q['person'] not in q['prefix']:bad.append(('name missing',q['prefix']))
    for t in TOKS:
        assert all(len(r)<=64 for r in R[t]['rows']),max(len(r) for r in R[t]['rows'])
        a,b=S['orig'][t][0],S['swap'][t][0];assert len(a)==len(b)==NCH*CH
    return bad
def selftest():
    # order balance: at every read point e the last-mentioned person is A for half of the pairs
    for e in (1,2,4,8,16,32):
        k=e-1;last=['B' if (k+p)%2==0 else 'A' for p in range(4)];assert last.count('A')==2,(e,last)
    pre,pt,post=sentence_parts('At sixty, {X} the {o}, who lived in {P}, rolled the lamp.','Ursar','Calstead','falconer');assert pre=='At sixty, Ursar the falconer, who lived in' and pt==' Calstead' and post==', rolled the lamp.'
    print('e67_lowrep_prep selftest ok: order balanced over the 4 pairs at every read point; sentence split before the place')
def run(a):
    import gen_world_ctl as GW,gen_facts as G
    T,BOS=tokenizers();bank=GW.frame_bank('300',0,0,0)[0];qf=GW.QFRAMES;occ=GW.OCC
    NAMES,PLACES,tn,tp=inventories(T);print(f'name inventory {len(NAMES)} (token lengths llama3/Llama-2/Mistral {tn}), place inventory {len(PLACES)} ({tp})',flush=True)
    enc=lambda s:T['llama3'].encode(s);refs=G.reference_grams(enc,ROOT);paras=G.default_bg_pool(0,enc,refs,books=G.DEFAULT_BOOKS)
    allw=set(NAMES)|set(PLACES);paras=[p for p in paras if not any(w in p for w in re.findall(r'[A-Z][a-z]+',p) if w in allw)]
    print(f'background pool {len(paras)} paragraphs',flush=True)
    O=pathlib.Path(a.out);O.mkdir(parents=True,exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(',')]:
        for pair in range(a.pairs):
            W=build_world(seed,pair,NAMES,PLACES,bank,qf,occ,paras);S={v:realize(W,T,BOS,bank,v) for v in ('orig','swap')}
            qs=queries(W,bank,qf);R=rows_for(W,T,BOS,qs);bad=checks(W,S,qs,R,T);assert not bad,bad[:5]
            for t in TOKS:np.savez_compressed(O/f'lr_{t}_s{seed}_p{pair}.npz',orig=S['orig'][t][0],swap=S['swap'][t][0])
            meta=dict(seed=seed,pair=pair,A=W['A'],B=W['B'],PA=W['PA'],PB=W['PB'],never=W['never'],occ=W['occ'],frames=W['frames'],queries=qs,cands=[W['PA'],W['PB']]+W['never'],rows=R,
                      positions={v:{t:S[v][t][1] for t in TOKS} for v in ('orig','swap')},token_lengths=dict(names=tn,places=tp),bos=BOS,chunk=CH,n_chunks=NCH,order_rule='A first in chunk k iff (k + pair) even')
            json.dump(meta,open(O/f'lr_s{seed}_p{pair}.json','w'))
            tail=[CH-S['orig'][t][1][0]['bg_tokens']-1 for t in TOKS];far={t:max((k+1)*CH-S['orig'][t][1][k][lab]['start'] for k in range(NCH) for lab in ('first','second')) for t in TOKS}
            print(f'seed {seed} pair {pair}: {W["A"]} / {W["B"]} ({W["occ"]}) -> {W["PA"]} / {W["PB"]}; tail tokens chunk 0 {dict(zip(TOKS,tail))}; max distance of a fact sentence start from the chunk end {far}; {len(qs)} queries; checks ok',flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',default='231,232,233,234');ap.add_argument('--pairs',type=int,default=4);ap.add_argument('--out');ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    selftest() if a.selftest else run(a)
