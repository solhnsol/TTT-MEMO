"""Data preparation for the native-TTT BindBench runs (E2-TTT MLP 1.3B, TTT-Linear 1.3B Pile 8K; Hans 12/28 KST "E²-TTT와 TTT-Linear 1.3B 모두 진행"; CPU; NEW file; implementation thread 12/28).
Builds, per model tokenizer and world seed, the U12 BindBench world with that tokenizer (the Mistral-port machinery of scripts/exp09_qwen_ttt/e60_mistral_b.py, unchanged: SentencePiece continuation encoding MTok, 1280-token chunks, 32 facts once per chunk = 16 read + 16 extra), and writes one npz + json per (model, seed) for the GPU scripts (which run in a separate PyTorch environment and never import the exp07 / exp09 code):
  stream      int32 [128 * 1280]  the token stream (no BOS; the GPU script prepends BOS once)
  sents       per chunk the (fact, start, end) of every fact sentence (chunk-local; the separator token before a sentence is start-1)
  place_pos   per chunk and read fact the stream positions of the place (answer) tokens
  items       16 read items: question prefix ids (BOS + question frame) and 16 candidate id lists (gold first, 11 exposed others, 4 never exposed; summed log p over the candidate tokens), cand_fact, cand_exposed
  factonly    the fact-only stream: per chunk the 32 fact sentences (each with its separator token) concatenated in stream order, no background (lengths per chunk stored)
  background  8192 tokens of neutral text (SQuAD dev paragraphs without any world name / place; as the E2E R1 tail) for the delayed reads (512 / 2048 / 8192)
  lmtext      131072 tokens of DCLM validation text (data/dclm_val_subset, decoded from Llama-3 ids and re-encoded) for the long-stream stability check
Tokenizers: E2-TTT = the Mistral-7B SentencePiece vocabulary (same vocab as mistralai/Mistral-7B-v0.1, checked), TTT-Linear = the Llama-2 SentencePiece vocabulary; both prepend the metaspace to a fragment, so MTok (encode('\\n' + s), drop ['▁', '<0x0A>']) is used for every fragment.
  python3 e63_native_prep.py --model e2ttt|tttlin --seeds 231,232,233,234 --out DIR  [--check]"""
import sys,os,json,glob,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp09_qwen_ttt',ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains'):sys.path.insert(0,str(p))
HUB=pathlib.Path.home()/'.cache/huggingface/hub'
TOK={'e2ttt':'models--zeyun-zhong--e2-ttt-mlp-1.3B-15B','tttlin':'models--RetentionLabs--TTT-Linear-1.3B-Base-Pile-8k'}
def tok_file(model):return sorted(glob.glob(str(HUB/TOK[model]/'snapshots/*/tokenizer.json')))[0]
def build(model,seed):
    import e60_mistral_b as MB
    MB.install_tokenizer();MB.install_chunks()
    from tokenizers import Tokenizer
    import gen_facts as G,cell_band_ladder as CB,e59_leak_probe as LP,e59_u12 as U
    from e59_kvpos2 import items2
    tf=tok_file(model);tk=MB.MTok(Tokenizer.from_file(tf));CHM=MB.CHM
    U.install();enc=G.load_enc(tf);refs=G.reference_grams(enc,CB.ROOT);bg=G.default_bg_pool(seed,enc,refs,books=G.cell_books(U.CELL))
    w=G.cell_world(seed,U.CELL,enc,bg,decoys=('names',),read_apps=(1,2,4,8,16,32,64,128));ch=G.realize(w);ids=np.asarray([int(x) for x in G.stream_ids(ch)],np.int32)
    assert len(ch)==128 and all(len(c['ids'])==CHM for c in ch) and all(sorted(int(x['fact']) for x in c['sents'])==list(range(32)) for c in ch)
    ap,miss,tot=LP.answer_positions(w,tk,128);assert miss==0
    bos=tk.token_to_id('<s>');UX=G.fresh_places(w,enc,4);its=items2(w,UX);items=[]
    for it in its:
        p=tk.encode(it['prefix']).ids;cs=[]
        for c in it['cands']:
            f=tk.encode(it['prefix']+c).ids;assert f[:len(p)]==p and len(f)>len(p);cs.append(f[len(p):])
        items.append(dict(fact=it['fact'],prefix=[bos]+p,cands=cs,cand_fact=it['cand_fact'],cand_exposed=it['cand_exposed'],prefix_text=it['prefix'],cand_text=it['cands']))
    sents=[[(int(x['fact']),int(x['start']),int(x['end'])) for x in sorted(c['sents'],key=lambda x:x['start'])] for c in ch]
    place=[{int(d['fact']):[int(k*CHM+q) for q in d['place']] for d in ap[k] if int(d['fact'])<16} for k in range(128)]
    fo=[];fl=[]
    for k,c in enumerate(ch):
        seg=np.concatenate([ids[k*CHM+s-1:k*CHM+e] for _,s,e in sents[k]]);fo.append(seg);fl.append(len(seg))
    # neutral background (SQuAD, forbid list as e55_run.forbid_list) and DCLM text
    forbid=[x['X'] for x in w['facts']+w['ctrl']]+[x['P'] for x in w['facts']]+list(w['unexposed'])+[x['X'] for k_ in ('names','decoy') if k_ in w for x in w[k_]['facts']]+[x['P'] for k_ in ('names','decoy') if k_ in w for x in w[k_]['facts']]
    d=json.load(open(ROOT/'data/squad/dev-v1.1.json'));paras=[' '.join(p['context'].split()) for x in d['data'] for p in x['paragraphs']][:600];paras=[x for x in paras if not any(nm in x for nm in forbid)]
    bgids=tk.encode('\n\n'.join(paras)).ids;assert len(bgids)>=8192;bgids=np.asarray(bgids[:8192],np.int32)
    l3=Tokenizer.from_file(str(ROOT/'data/tokenizer/llama3/tokenizer.json'));raw=np.fromfile(ROOT/'data/dclm_val_subset/val_c0_200x8193.u32le.bin',dtype='<u4').reshape(200,8193);lm=[];i=0
    while sum(len(x) for x in lm)<131072:lm.append(tk.encode(l3.decode(raw[i].tolist())+'\n\n').ids);i+=1
    lm=np.asarray([t for x in lm for t in x][:131072],np.int32)
    meta=dict(model=model,seed=seed,tokenizer=tf,chunk=CHM,n_chunks=128,bos=bos,sents=sents,place_pos={str(k):{str(f):v for f,v in place[k].items()} for k in range(128)},items=items,factonly_len=fl,fact_share=float(np.mean([sum(e-s for _,s,e in x)/CHM for x in sents])),dclm_docs_used=i,
              n_read=16,places=[x['P'] for x in w['facts']],names=[x['X'] for x in w['facts']])
    return ids,np.concatenate(fo).astype(np.int32),bgids,lm,meta,tk
if __name__=='__main__':
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
    model=g('--model');out=pathlib.Path(g('--out'));out.mkdir(parents=True,exist_ok=True)
    for s in [int(x) for x in g('--seeds','231').split(',')]:
        ids,fo,bg,lm,meta,tk=build(model,s)
        np.savez_compressed(out/f'{model}_s{s}.npz',stream=ids,factonly=fo,background=bg,lmtext=lm);json.dump(meta,open(out/f'{model}_s{s}.json','w'))
        if '--check' in a:
            for k in (0,64,127):
                for f,st,en in meta['sents'][k][:3]:
                    if f<16:
                        pp=meta['place_pos'][str(k)][str(f)];gold=[int(ids[q]) for q in pp];it=meta['items'][f];assert it['cands'][0]==gold,('gold candidate != stream place tokens',k,f,tk.decode(gold),tk.decode(it['cands'][0]))
            print(f'  check ok: gold candidate tokens = stream place tokens (chunks 0 / 64 / 127)')
        print(f'{model} seed {s}: stream {len(ids)} tokens (128 x {meta["chunk"]}), fact share {meta["fact_share"]:.3f}, fact-only stream {len(fo)} tokens (chunks {min(meta["factonly_len"])}-{max(meta["factonly_len"])}), background {len(bg)}, DCLM text {len(lm)} tokens ({meta["dclm_docs_used"]} docs), candidate lengths {sorted({len(c) for it in meta["items"] for c in it["cands"]})}',flush=True)
