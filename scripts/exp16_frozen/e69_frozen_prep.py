"""Frozen-weight positive control, shared TEXT inputs (Hans 12/31 13:45 + 14:35 KST: query validity and in-context recall of frozen models; datasets BindBench + FictionalQA; formats Exact / same-relation paraphrase / R1 (BindBench R1 per frame); contexts C0 no context, C1 facts only (one training sentence per read fact, 16 sentences, random order), C2 last attention window of the existing stream; the same facts, sentences, candidates and context TEXT for every model of a world; CPU; NEW file; implementation thread 12/31).
World = the E2E world of the existing format cross (BindBench: U12 world with the llama3 tokenizer = E2E / Llama-3.2-3B tokens, identical to job 1420 (facts, candidates checked against fmtcross_base_s<seed>.json); FictionalQA: worlds_web/e2e, queries and candidates of job 1426 fqfmt_s<seed>.json). Candidates = the R1 candidates (own gold + 11 other read-fact golds = exposed, 4 never exposed); C1 holds one sentence of each of the 16 read facts, so every exposed candidate appears once in C1 and the 4 never-exposed ones never (the R1 exposed / never split is kept).
C1 sentence per fact: seeded draw ('e69c1|<ds>|<seed>|<fact>') among the fact's distinct training sentences (BindBench: the stream sentences of the fact; FQA: its anchors); order seeded ('e69order|<ds>|<seed>'); joined with the stream separator. C1f = the same C1 sentences at the end of a 1024-llama3-token context (BOS + neutral filler + C1 + separator; the E2E reader needs a context of whole 1024-token chunks; all models get the same text). C2 = the last 8 chunks of the stream (8192 llama3 tokens; the E2E 8K window), stored as llama3 ids and decoded text.
Per query annotations: C1: whether the C1 sentence of the fact is the Exact source sentence of the query (EX only); C2: number of sentences of the fact in the window, whether the gold string occurs in the window text, whether the Exact source sentence occurs in the window (EX), tokens from the end of the window to the latest sentence of the fact.
  python3 e69_frozen_prep.py --out experiments/exp16_frozen/prep [--seeds-bb 231,...] [--seeds-fq 211,...]"""
import sys,os,json,random,argparse,collections,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp09_qwen_ttt',ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp14_fmtcross',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
L3=str(ROOT/'data/tokenizer/llama3/tokenizer.json');BOS=128000;FILLER_SENT='The road wound on through the fields and the long afternoon passed without any news of consequence to anyone.'      # = stage2.FILLER_SENT (the E2E 48-token slot filler)
CH=1024;WIN=8;NREAD=16;NC=16
FQW=ROOT/'experiments/exp07_write_ladder/fq/worlds_web/e2e';FQO=ROOT/'experiments/exp14_fmtcross/fq';BBO=ROOT/'experiments/exp14_fmtcross/p0'
INV={211+i:201+i for i in range(8)}
def h(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:16]
def bindbench(seed,tok):
    import e68b_qwen4b_fmt as B;B.QG.get_E()
    import cell_band_ladder as CB,e64_fmtcross as X,gen_world_ctl as GW
    enc,w,stream,sha,items=CB.build_world(L3,seed,'u12_k32',[8,16,32,64,96,128])
    ref=json.load(open(BBO/f'fmtcross_base_s{seed}.json'));assert [it['cands'] for it in items]==ref['cands'] and [it['cand_fact'] for it in items]==ref['cand_fact'],('world differs from job 1420',seed)
    qs=[q for q in X.queries(w,GW.QFRAMES,seed,('base','aux')) if q['fmt'] in ('R1','EX','PN','PO')]
    base=[q['prefix'] for q in ref['queries']];mine=[q['prefix'] for q in qs if q['fmt'] in ('R1','EX','PO')];assert sorted(base)==sorted(mine),('base queries differ from job 1420',seed)
    sents=collections.defaultdict(dict)
    for c in w['chunks']:
        for s in c['sents']:
            if s['fact']<NREAD:sents[s['fact']].setdefault(s['text'],[]).append(c['k'])
    src={}
    for q in qs:
        if q['fmt']=='EX':
            t=[s['text'] for s in w['chunks'][q['chunk']]['sents'] if s['fact']==q['fact'] and s['text'].startswith(q['prefix'])];assert len(t)==1,(seed,q['prefix']);src[id(q)]=t[0]
    cands=[it['cands'] for it in items];cf=[it['cand_fact'] for it in items];gold=[c[0].strip() for c in cands]
    win=[int(t) for c in w['chunks'][-WIN:] for t in c['ids']];assert len(win)==WIN*CH
    sentpos=[(s['fact'],s['text'],(len(w['chunks'])-WIN+i)*CH+s['end']) for i,c in enumerate(w['chunks'][-WIN:]) for s in c['sents']]
    return dict(qs=qs,src=src,sents={f:sorted(v) for f,v in sents.items()},cands=cands,cand_fact=cf,gold=gold,win=win,sentpos=sentpos,end=len(w['chunks'])*CH,sep=w['sep'],stream_sha=sha)
def fqa(seed,tok):
    W=json.load(open(FQW/f'fq_{INV[seed]}_cap3_VAR_w0.json'));K=json.load(open(FQO/f'fqfmt_s{seed}.json'))
    qs=[dict(q) for q in K['queries'] if q['fmt'] in ('R1','EX','PA')];cands=K['cands'];cf=K['cand_fact'];gold=[c[0].strip() for c in cands]
    assert gold==[f['gold'] for f in W['facts'][:NREAD]],seed
    sents={f:sorted({a['text'] for a in W['facts'][f]['anchors']}) for f in range(NREAD)}
    src={id(q):W['facts'][q['fact']]['anchors'][q['frame']]['text'] for q in qs if q['fmt']=='EX'}
    for q in qs:
        if q['fmt']=='EX':assert src[id(q)].startswith(q['prefix'].strip()[:20]),(seed,q['prefix'][:40])
    win=[int(t) for k in range(128-WIN,128) for t in W['chunk_ids'][k]];assert len(win)==WIN*CH
    sentpos=[(s['fact'],W['facts'][s['fact']]['anchors'][s['anchor']]['text'],k*CH+s['end']) for k in range(128-WIN,128) for s in W['chunk_sents'][k]]
    return dict(qs=qs,src=src,sents=sents,cands=cands,cand_fact=cf,gold=gold,win=win,sentpos=sentpos,end=128*CH,sep=W['sep'],stream_sha=W['sha'])
def build(ds,seed,tok):
    D=bindbench(seed,tok) if ds=='bb' else fqa(seed,tok)
    sepT=tok.decode(D['sep']);pick={}
    for f in range(NREAD):
        cand=D['sents'][f] if ds=='fq' else sorted(D['sents'][f]);pick[f]=random.Random(f'e69c1|{ds}|{seed}|{f}').choice(cand)
    order=list(range(NREAD));random.Random(f'e69order|{ds}|{seed}').shuffle(order)
    c1=sepT.join(pick[f] for f in order);wtext=tok.decode(D['win'])
    fill=tok.encode((FILLER_SENT+' ')*60,add_special_tokens=False).ids;core=tok.encode(c1+sepT,add_special_tokens=False).ids;nf=CH-1-len(core);assert nf>0;c1f=[BOS]+fill[-nf:]+core;assert len(c1f)==CH
    for q in D['qs']:
        f=q['fact'];g=D['gold'][f];s=D['src'].get(id(q))
        pos=[p for ff,t,p in D['sentpos'] if ff==f]
        q['ann']=dict(c1_is_exact_source=(pick[f]==s) if s is not None else None,c2_fact_sentences=len(pos),c2_gold_in_window=g in wtext,c2_exact_source_in_window=(s in wtext) if s is not None else None,c2_tokens_since_latest=(D['end']-max(pos)) if pos else None)
    for q in D['qs']:q.pop('_id',None)
    out=dict(dataset=ds,seed=seed,world_tokenizer='llama3 (E2E / Llama-3.2-3B)',stream_sha=D['stream_sha'],queries=D['qs'],cands=D['cands'],cand_fact=D['cand_fact'],gold=D['gold'],
             contexts=dict(C1=dict(text=c1,order=order,sentence_per_fact={str(f):pick[f] for f in range(NREAD)},separator=sepT),C1f=dict(ids_llama3=c1f,text=tok.decode(c1f[1:]),filler_tokens_llama3=nf,note='1024 llama3 tokens = BOS + neutral filler (stage2.FILLER_SENT, cut from the left) + the C1 sentences + separator: the C1 condition in the 1024-multiple context the E2E reader needs; the same text for every model'),C2=dict(ids_llama3=D['win'],text=wtext,chunks=list(range(128-WIN,128)))),
             counts=dict(collections.Counter(q['fmt'] for q in D['qs'])))
    out['text_sha']=h([out['queries'],out['cands'],out['contexts']['C1']['text'],out['contexts']['C2']['text']]);return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='experiments/exp16_frozen/prep');ap.add_argument('--seeds-bb',default='231,232,233,234,235,236,237,238');ap.add_argument('--seeds-fq',default='211,212,213,214,215,216,217,218');a=ap.parse_args()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(L3);o=Path(a.out);o.mkdir(parents=True,exist_ok=True)
    for ds,ss in (('bb',a.seeds_bb),('fq',a.seeds_fq)):
        for s in [int(x) for x in ss.split(',') if x]:
            J=build(ds,s,tok);json.dump(J,open(o/f'{ds}_s{s}.json','w'))
            A=[q['ann'] for q in J['queries']];ex=[q['ann'] for q in J['queries'] if q['fmt']=='EX']
            print(f"{ds} s{s}: {J['counts']} | C1 {len(tok.encode(J["contexts"]["C1"]["text"],add_special_tokens=False).ids)} tok, C1f filler {J["contexts"]["C1f"]["filler_tokens_llama3"]} | C2 gold in window {sum(x['c2_gold_in_window'] for x in A)}/{len(A)}, fact sentences in window mean {sum(x['c2_fact_sentences'] for x in A)/len(A):.1f} min {min(x['c2_fact_sentences'] for x in A)} | EX source in C1 {sum(bool(x['c1_is_exact_source']) for x in ex)}/{len(ex)}, in C2 {sum(bool(x['c2_exact_source_in_window']) for x in ex)}/{len(ex)} | text {J['text_sha']}",flush=True)
if __name__=='__main__':main()
