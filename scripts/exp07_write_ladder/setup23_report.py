"""Section 2.3 set-up facts (CPU only; NEW file; queue thread 12/09; read-only): regenerates the U12 world of seed 231 with the real build call (e55_run.build, bg='pool') and reads the stored FQA world 211 (E2E and Qwen versions). Prints the numbers and verbatim texts requested by the paper thread.
  CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python3 setup23_report.py [u12|fqa]"""
import sys,json,random,re,hashlib,collections
import numpy as np
ROOT='/home/solhnsol/workspace/TTT-MEMO/'
sys.path[:0]=[ROOT+p for p in ('scripts/exp07_write_ladder','scripts/exp07_write_ladder/e57','scripts/exp04_what_ttt_retains','scripts/exp05_write_dynamics','experiments/exp07_write_ladder/fq/code')]
from tokenizers import Tokenizer
TKL=Tokenizer.from_file(ROOT+'data/tokenizer/llama3/tokenizer.json')
QW=Tokenizer.from_file('/home/solhnsol/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539/tokenizer.json')
which=sys.argv[1] if len(sys.argv)>1 else 'all'
def mark(tk,ids,spans):
    out='';prev=0
    for a,b in sorted(spans):
        out+=tk.decode(ids[prev:a])+' ⟦'+tk.decode(ids[a:b])+'⟧ ';prev=b
    return out+tk.decode(ids[prev:])
def spacing(chunks_spans,CH=1024):
    pos=collections.defaultdict(list)
    for k,sp in enumerate(chunks_spans):
        for f,a in sp:pos[f].append(k*CH+a)
    d=np.concatenate([np.diff(sorted(v)) for v in pos.values()]);return d.mean(),d.min(),d.max()
if which in('u12','all'):
    import e59_u12 as U;U.install()
    import gen_facts as G,e55_run as R55,e57_syn_pass as SP,e57_oracle_run as OR,gen_world_ctl as GC
    ci=OR.register_cell(U.CELL);ro=list(ci['read_apps']);SEED=231
    enc,w,tf=R55.build(SP.synth_args(SEED,U.CELL),SEED,read_apps=set(ro),arms=['NAT']);S=R55.streams(w,enc);ids0,sha=S['A']
    print(f'== U12 world seed {SEED}: cell {U.CELL} (k=32 facts = 16 read + 16 extra, one sentence per fact per chunk), bg = {SP.synth_args(SEED,U.CELL).bg}; stream sha {sha} (stored in experiments/exp07_write_ladder/u12_scr/E59_us_*_s231.json); n_chunks {w["n_chunks"]}, 1024 tokens each')
    ch=w['chunks'];print(f'(1) name_len {w["name_len"]} tokens, place_len {w["place_len"]} tokens (with the leading space); sentences per chunk: {sorted({len(c["sents"]) for c in ch})}')
    # background units per chunk: replay of gen_facts._stream
    bg=G.default_bg_pool(SEED,enc,G.reference_grams(enc,__import__("pathlib").Path(ROOT)),books=G.cell_books(U.CELL));sep=enc('\n\n');u=G.make_units(bg[:len(bg)//2],enc,sep);ui=0;nbs=[]
    for c in ch:
        cost=sum(x['end']-x['start']+len(sep) for x in c['sents']);rem=1024-cost
        nb=0
        while True:
            L=len(u[ui][0])
            if L<=rem:nb+=1;rem-=L;ui+=1
            else:ui+=1;break
        nbs.append(nb)
    print(f'    background units per chunk (replay of gen_facts._stream; units used {ui} vs stored {w["units_used"]}, stored min {w["min_units_per_chunk"]}): min {min(nbs)} mean {np.mean(nbs):.2f} max {max(nbs)}; bg pool paragraphs {len(bg)}, units in the real half {len(u)}')
    fs=[np.sum([x['end']-x['start'] for x in c['sents']])/1024 for c in ch];print(f'    fact-sentence token share (spans, without the separator): mean {np.mean(fs):.3f} min {min(fs):.3f} max {max(fs):.3f}; sentence tokens per chunk mean {np.mean(fs)*1024:.0f}')
    m,mn,mx=spacing([[(x['fact'],x['start']) for x in c['sents']] for c in ch]);print(f'    token distance between consecutive mentions of one fact: mean {m:.0f} min {mn} max {mx}')
    fr=collections.defaultdict(list)
    for c in ch:
        for x in c['sents']:fr[x['fact']].append(x['frame'])
    dist=[len(set(v)) for v in fr.values()];print(f'    distinct frames used per fact over 128 chunks: min {min(dist)} mean {np.mean(dist):.1f} max {max(dist)} (frames per fact stored: {sorted({len(f["frames"]) for f in w["facts"]})})')
    dup=[len(c['sents'])-len({x['frame'] for x in c['sents']}) for c in ch];print(f'    duplicate frames inside one chunk (32 sentences - distinct frames): mean {np.mean(dup):.2f} max {max(dup)}')
    allf=[x['frame'] for c in ch for x in c['sents']];cnt=collections.Counter(allf);print(f'    over the whole stream: {len(allf)} sentences use {len(cnt)} distinct frame ids (bank {len(w["bank"])}); a frame is used {min(cnt.values())}..{max(cnt.values())} times')
    f0=w['facts'][0];print(f'(2) fact 0: X (name) {f0["X"]!r}, P (place) {f0["P"]!r}, occupation o {f0["o"]!r}, group {f0["group"]}')
    for k in (0,63,127):
        x=[s for s in ch[k]['sents'] if s['fact']==0][0];print(f'    chunk {k} frame {x["frame"]}: {x["text"]}')
    QF=GC.QFRAMES;print('    QFRAMES:');[print(f'      [{i}] {q!r}') for i,q in enumerate(QF)]
    print(f'    read prefix of fact 0 (qframe 0): {QF[0].format(X=f0["X"])!r}')
    UX=G.fresh_places(w,enc,4);r=random.Random(f"kvpos2|{SEED}|0");oth=[h for h in range(16) if h!=0];r.shuffle(oth);cl=[0]+oth[:11]
    print('    16 candidates (own gold, 11 exposed wrong = golds of other read facts, 4 never exposed fresh places):');print('      own     ',repr(' '+w['facts'][0]['P']));print('      exposed ',[(h,' '+w['facts'][h]['P']) for h in cl[1:]]);print('      unexposed',[' '+x for x in UX])
    print('    frames300.txt sha256',hashlib.sha256(open(ROOT+'scripts/exp04_what_ttt_retains/frames300.txt','rb').read()).hexdigest());print('    first 5 frames:');[print('      ',l.rstrip()) for l in open(ROOT+'scripts/exp04_what_ttt_retains/frames300.txt').readlines()[:5]]
    k=5;c=ch[k];print(f'(3) decoded chunk {k} (fact sentences between ⟦ ⟧; other text = background units):');print(mark(TKL,c['ids'],[(x['start'],x['end']) for x in c['sents']]))
    print('    CELL_BOOKS[u12_k32] =',G.CELL_BOOKS[U.CELL]);bs=json.load(open(ROOT+'scripts/exp07_write_ladder/e55_bgbooks_sha.json'));print('    e55_bgbooks_sha.json keys',list(bs),'; sha256 of the books used:',{b:bs['sha256'].get(re.sub(r'\D','',b)) for b in G.CELL_BOOKS[U.CELL]})
    print('    e55_bgbooks_manifest.json (experiments/exp07_write_ladder):',str(json.load(open(ROOT+'experiments/exp07_write_ladder/e55_bgbooks_manifest.json')))[:600])
    # (4) read context
    d=json.load(open(ROOT+'data/squad/dev-v1.1.json'));paras=[p['context'] for x in d['data'] for p in x['paragraphs']];paras=[' '.join(x.split()) for x in paras[:400]];forbid=R55.forbid_list(w);keep=[(i,p) for i,p in enumerate(paras) if not any(nm in p for nm in forbid)]
    text='\n\n'.join(p for _,p in keep);ids=TKL.encode(text).ids;last=TKL.decode(ids[:8191]);cum=0;used=0
    for i,p in keep:
        cum+=len(p)+2
        if cum<=len(last):used+=1
    print(f'(4) R1 context: BOS + first 8191 tokens of the {len(keep)} of the first 400 SQuAD dev paragraphs (paragraph indices 0..399) that contain no name / place of the world (forbid_list size {len(forbid)}), joined by blank lines; the 8191 tokens cover about the first {used+1} kept paragraphs (index of the last one: {keep[min(used,len(keep)-1)][0]}); total tokens of all kept paragraphs {len(ids)}')
    print('    (BOS id is read from the runtime at read time, not recomputed here)')
if which in('fqa','all'):
    import fq_e2e as FE,fq_world as FW
    B=ROOT+'experiments/exp07_write_ladder/fq/'
    for ver,tk,path in (('E2E (Llama-3 tokenizer)',TKL,B+'worlds_web/e2e/fq_201_cap3_VAR_w0.json'),('Qwen3-4B-Base',QW,B+'worlds_web/qwen/fq_201_cap3_VAR_w0.json')):
        w=json.load(open(path));print(f'\n== FQA world label 211 (builder seed {w["seed"]}), {ver}: {path.replace(ROOT,"")}');print('(6) format:',w['format'])
        print('    facts (question | gold | event):')
        for f in w['facts']:print(f'      {f["id"]:>2} | {f["question"].replace(chr(10)," ")} | {f["gold"]} | {f["event"]}')
        na=[len(f['anchors']) for f in w['facts']];print(f'    anchors per fact: min {min(na)} max {max(na)} mean {np.mean(na):.2f}; facts with exactly 3 anchors: {sum(1 for x in na if x==3)}; styles over all anchors: {dict(collections.Counter(a["style"] for f in w["facts"] for a in f["anchors"]))}')
        cs=w['chunk_sents'];nch=len(cs);fs=[sum(x['end']-x['start'] for x in c)/1024 for c in cs];print(f'    chunks {nch}; fact sentences per chunk {sorted({len(c) for c in cs})}; fact-token share (spans): mean {np.mean(fs):.3f} min {min(fs):.3f} max {max(fs):.3f}; stored chunk_stats {w["chunk_stats"]}')
        sch=w['schedule'];nbg=[sum(1 for p in c if "bg" in p) for c in sch];print(f'    background sentences per chunk (schedule): min {min(nbg)} mean {np.mean(nbg):.2f} max {max(nbg)}')
        m,mn,mx=spacing([[(x['fact'],x['start']) for x in c] for c in cs]);print(f'    token distance between consecutive mentions of one fact: mean {m:.0f} min {mn} max {mx}')
        ac=collections.defaultdict(collections.Counter)
        for c in cs:
            for x in c:ac[x['fact']][x['anchor']]+=1
        allcnt=[v for f in ac for v in ac[f].values()];print(f'    anchor appearances over {nch} chunks: per (fact, anchor) count min {min(allcnt)} mean {np.mean(allcnt):.1f} max {max(allcnt)}; anchors never used {sum(1 for f in w["facts"] for i in range(len(f["anchors"])) if ac[f["id"]][i]==0 if isinstance(f["id"],int))}')
        print('    web provenance:',{k:v for k,v in w['web'].items() if k not in ('forbidden_golds','forbidden_names')},'| reserve ids',[r.get('id') for r in w['reserve']],'reserve events',[r['event'] for r in w['reserve']],'| ctrl_extra events',w['ctrl_extra_source'],'| W0-dropped fact ids',w['w0_dropped_ids'],'| reserve removed by the W0 screen',w['w0_screen_removed_reserve_ids'])
        # (8) fact 0
        f0=w['facts'][0];seen=[];
        for k,c in enumerate(cs):
            for x in c:
                if x['fact']==0 and x['anchor'] not in [s[1] for s in seen] and len(seen)<3:seen.append((k,x['anchor']))
        print(f'(8) fact 0: question {f0["question"]!r}; gold {f0["gold"]!r}; event {f0["event"]}');[print(f'      chunk {k} anchor {a} style {f0["anchors"][a]["style"]}: {f0["anchors"][a]["text"]}') for k,a in seen]
    # candidates via the real item builder
    w=json.load(open(B+'worlds_web/e2e/fq_201_cap3_VAR_w0.json'));tk=TKL
    gw=FE.to_gen_world_web(w,tk);items=FE.fq_items2(gw,[c['P'] for c in gw['ctrl']]);it=items[0]
    print('    read prefix:',repr(it['prefix']));print('    16 candidates:',it['cands']);print('    cand_fact',it['cand_fact'],'cand_exposed',it.get('cand_exposed'),'(own gold at index',it['gold_idx'],'; the last 4 are the control golds = never exposed in the stream)')
    k=5;ids=w['chunk_ids'][k];print(f'    decoded E2E chunk {k} (fact sentences between ⟦ ⟧):');print(mark(TKL,ids,[(x['start'],x['end']) for x in w['chunk_sents'][k]]))
    wq=json.load(open(B+'worlds_web/qwen/fq_201_cap3_VAR_w0.json'));print(f'    decoded Qwen chunk {k}:');print(mark(QW,wq['chunk_ids'][k],[(x['start'],x['end']) for x in wq['chunk_sents'][k]]))
    # (9) overlap between worlds
    W={s:json.load(open(B+f'worlds_web/e2e/fq_{s-10}_cap3_VAR_w0.json')) for s in range(211,219)};golds={s:{f['gold'] for f in W[s]['facts']} for s in W}
    ev={s:{f['event'] for f in W[s]['facts']} for s in W};qid={s:{f['qid'] for f in W[s]['facts']} for s in W}
    import itertools
    print('(9) overlap between worlds 211..218: pairwise shared events of 16 (mean %.2f, min %d, max %d); shared qids (mean %.2f, max %d); shared gold strings (mean %.2f, max %d); distinct events %d, distinct qids %d, distinct golds %d over 128 slots'%(np.mean([len(ev[a]&ev[b]) for a,b in itertools.combinations(W,2)]),min(len(ev[a]&ev[b]) for a,b in itertools.combinations(W,2)),max(len(ev[a]&ev[b]) for a,b in itertools.combinations(W,2)),np.mean([len(qid[a]&qid[b]) for a,b in itertools.combinations(W,2)]),max(len(qid[a]&qid[b]) for a,b in itertools.combinations(W,2)),np.mean([len(golds[a]&golds[b]) for a,b in itertools.combinations(W,2)]),max(len(golds[a]&golds[b]) for a,b in itertools.combinations(W,2)),len(set().union(*ev.values())),len(set().union(*qid.values())),len(set().union(*golds.values()))))
    br=json.load(open(B+'worlds_web/build_report.json'));print('    build_report.json dolma:',br['dolma'],br['dolma_sources'])
    try:
        import pandas as pd
        fic=pd.read_parquet(B+'data/fictions.parquet');mcq=pd.read_parquet(B+'data/gend_mcq_w_grades_03-01-26.parquet');print('    original FictionalQA files: data/fictions.parquet',fic.shape,list(fic.columns)[:8],'| data/gend_mcq_w_grades_03-01-26.parquet',mcq.shape,list(mcq.columns)[:10]);ecol=[c for c in fic.columns if 'event' in c.lower()];print('    event column(s)',ecol,'; distinct events in fictions.parquet',fic[ecol[0]].nunique() if ecol else 'n/a')
    except Exception as e:print('    parquet read failed:',repr(e)[:200])
