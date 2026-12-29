"""Positive-control data for the native-TTT BindBench evaluation (Hans 12/29 KST "신규 가설 실험이 아닌 기존 Native TTT 평가의 Positive Control로 진행"; CPU; NEW file; implementation thread 12/29).
From the prepared U12 worlds (e63_native_prep.py; tokenizer per model: e2ttt = Mistral vocabulary, tttlin = Llama-2 vocabulary, used for TTT-Linear and TTT-MLP) and per read fact f (0..15): the NAME-FIRST fact sentences of the stream (the name occurs before the place, so a prefix up to the place carries the subject), each as the token list [separator, sentence tokens] with the place span; only sentences whose place tokens equal the MTok encoding of ' ' + place; distinct prefixes. Per fact: 8 EXPOSURE sentences (repetition r uses sentence r) + 1 held-out PARAPHRASE sentence (a different frame, prefix never shown); the R1 question frame of the fact (items prefix text, no BOS) for format 3.
Candidates: ' ' + place of every world fact (MTok continuation encoding); never-exposed pool = the places of facts 16-31 (absent from a facts-only stream of read facts).
Fact sets per world (seeded, rng 'PC|<world>'): n = 1: each of the 16 read facts; n = 2: 8 disjoint pairs (+ the place-swapped counterfactual of each pair); n = 4: 4 disjoint groups; n = 12: 1 group of 12.
  python3 e63_pc_prep.py --model e2ttt|tttlin --worlds 231,232 --data D --out DIR"""
import sys,json,random,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp09_qwen_ttt',ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp04_what_ttt_retains'):sys.path.insert(0,str(p))
from tokenizers import Tokenizer
import e60_mistral_b as MB
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
model=g('--model');D=pathlib.Path(g('--data'));OUT=pathlib.Path(g('--out'));OUT.mkdir(parents=True,exist_ok=True)
for w in [int(x) for x in g('--worlds','231,232').split(',')]:
    meta=json.load(open(D/f'{model}_s{w}.json'));S=np.load(D/f'{model}_s{w}.npz')['stream'];CH=meta['chunk'];tk=MB.MTok(Tokenizer.from_file(meta['tokenizer']))
    places=meta['places'];names=meta['names'];cand=[tk.encode(' '+p).ids for p in places]
    facts=[]
    for f in range(16):
        seen=set();sents=[]
        for k in range(128):
            for ff,s,e in meta['sents'][k]:
                if ff!=f:continue
                pp=meta['place_pos'][str(k)][str(f)];a0=k*CH+s-1;toks=[int(x) for x in S[a0:k*CH+e]];po=pp[0]-a0;pl=len(pp)
                txt=tk.decode(toks);ni=txt.find(names[f]);pi=txt.find(places[f])
                if ni<0 or pi<0 or ni>pi:continue
                if toks[po:po+pl]!=cand[f]:continue
                key=tuple(toks[:po])
                if key in seen:continue
                seen.add(key);sents.append(dict(chunk=k,toks=toks,place_off=po,place_len=pl,text=txt))
        assert len(sents)>=9,('fewer than 9 distinct name-first sentences',model,w,f,len(sents))
        q=meta['items'][f];facts.append(dict(fact=f,name=names[f],place=places[f],expo=sents[:8],para=sents[8],question=tk.encode(q['prefix_text']).ids,question_text=q['prefix_text'],n_namefirst=len(sents)))
    rng=random.Random(f'PC|{w}');perm=list(range(16));rng.shuffle(perm)
    sets={'1':[[f] for f in range(16)],'2':[perm[2*i:2*i+2] for i in range(8)],'4':[perm[4*i:4*i+4] for i in range(4)],'12':[perm[:12]]}
    out=dict(model=model,world=w,bos=meta['bos'],sep=13 if model=='e2ttt' else None,candidates=cand,never_pool=list(range(16,32)),facts=facts,sets=sets,tokenizer=meta['tokenizer'])
    out['sep']=facts[0]['expo'][0]['toks'][0]
    json.dump(out,open(OUT/f'pc_{model}_s{w}.json','w'))
    print(f'{model} world {w}: name-first distinct sentences per fact min {min(x["n_namefirst"] for x in facts)} max {max(x["n_namefirst"] for x in facts)}; separator id {out["sep"]}; sentence length mean {np.mean([len(s["toks"]) for x in facts for s in x["expo"]]):.1f} tokens; sets {[(k,len(v)) for k,v in sets.items()]}',flush=True)
