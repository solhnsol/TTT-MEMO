"""[e68b, 12/31 implementation thread: e68_qwen4b_fmt.py (job 1428, withdrawn) COPIED with 2 fixes: (1) the R1 context out is built PER SEED AFTER the world (e59_qwen_ladder.neutral_tail takes the forbid list from the world, as job 1379 e59_qwen_grid.run); 1428 built it once before any world = the fallback tail, not the stored context; (2) OPT nv7 / sqs OFF: only the out context is read (the patched read_all would add the nv7 and sqs contexts, ~3x cost); the stored out read is unaffected by these options.]
Qwen3-4B U12 BindBench evaluation-format cross read on the SAVED final fast weights (Hans 12/31 13:26 KST: pretrained-model format cross, priority 1 = Qwen3-4B BindBench, all 8 seeds, formats Exact / same relation without occupation / R1; candidate score matrices saved; GPU; reads only, no write; NEW file, every existing script unchanged; implementation thread 12/31).
Model, fast weights, world, candidates, R1 context and scoring = jobs 1379 / 1390 (e59_qwen_grid.py) and 1393 (e59_qwen_hideread.py, the loader / hash check copied): fast weights = gate / up / down of the last 9 of 36 layers, final_<arm>_s<seed>.pt (sha256 checked against final_state._hash of the stored json), arms W0 (base) / NAT / ISO1 (V2F / V3F optional), seeds 231-238; world = CB.build_world (U12, Qwen tokenizer), items with 16 candidates (12 exposed + 4 never exposed); context = the stored R1 context 'out' (BOS + 8192-token neutral tail; full attention, no window); rows scored one by one (no packing, so no packing-offset visibility issue); fp32 readout; score = summed log p of the candidate tokens.
FORMATS (e64_fmtcross.queries on the Qwen world, the same frames as the E2E BindBench cross read): R1 = the 3 question frames (own frame = the stored R1 item; its rows are asserted equal to the stored R1 rows), EX = 4 name-first training sentences of the fact cut before the place (2 with / 2 without the occupation before it), PN = the 4 same-relation frames without occupation. Same 16 candidates and gold in every format; row = tok(prefix + candidate) as the stored R1 rows (no filler, no extra separator).
REPRODUCTION: own-frame R1 scores vs the stored reads['128']['out'] (max |diff|; --check asserts <= --tol for the first seed).
  python3 e68b_qwen4b_fmt.py <job 1379 COMMON arguments> --seeds 231,...,238 --arms W0,NAT,ISO1 --out O [--check]"""
import sys,json,time,hashlib,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE.parent/'exp07_write_ladder',HERE.parent/'exp07_write_ladder'/'e57',HERE.parent/'exp14_fmtcross',HERE.parent/'exp04_what_ttt_retains'):sys.path.insert(0,str(p))
import numpy as np
import e59_qwen_grid as QG
CH=QG.CH;NREAD=QG.NREAD;NC=QG.NC
def state_hash(st):
    h=hashlib.sha256()
    for n in sorted(st):h.update(st[n].numpy().tobytes())
    return h.hexdigest()
def stored_json(dirs,arm,seed):
    for d in dirs:
        p=Path(d)/f'e59qg_{arm}_s{seed}.json'
        if p.exists():return p
    raise FileNotFoundError((arm,seed,dirs))
def build_queries(w,items,seed,tok):
    import e64_fmtcross as X,gen_world_ctl as GW
    qs=[q for q in X.queries(w,GW.QFRAMES,seed,('base','aux')) if q['fmt'] in ('R1','EX','PN')]
    never=[c.strip() for c in items[0]['cands'][12:]];bad=X.leak_check(w,qs,never);assert not bad,bad[:3]
    for f in range(NREAD):assert items[f]['fact']==f and items[f]['gold_idx']==0
    rows=[]
    for q in qs:
        it=items[q['fact']];p=tok.encode(q['prefix']).ids;q['prefix_tokens']=len(p)
        nm=[x for x in w['facts'] if x['id']==q['fact']][0];i=q['prefix'].rfind(nm['X']);q['dist_name']=len(p)-len(tok.encode(q['prefix'][:i+len(nm['X'])]).ids) if i>=0 else None
        for c in it['cands']:f=tok.encode(q['prefix']+c).ids;assert f[:len(p)]==p and len(f)>len(p),(q['prefix'],c);rows.append((f,(len(p),len(f))))
    return qs,rows
def run(a):
    import torch
    import qwen_runtime as QR,cell_band_ladder as CB,world_text as WT
    if a.threads:torch.set_num_threads(a.threads)
    E,QL2=QG.get_E();QL2.OPT.update(slide_read=False,slide_write=False,nv7=False,sqs=False)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);dev,mdir,tok,bos,model,lcfg=E.QL.build(a);assert a.chunk==CH
    rd={'bf16':None,'fp32':torch.float32}[a.readout_dtype] if not a.tiny else None;init=QR.lora_state(model);pad=tok.token_to_id('<|endoftext|>');lg=lambda *x:print(*x,flush=True)
    reads=[int(x) for x in a.reads.split(',')];SUM=[]
    for si,seed in enumerate([int(x) for x in a.seeds.split(',')]):
        tf=QR.tokenizer_file(mdir);enc,w,stream,sha,items=CB.build_world(tf,seed,a.cell,reads);rows0,nt=CB.item_rows(tok,items);assert len(rows0)==NREAD*NC
        out_ids=list(WT.neutral_tail(tok,bos,a.tail_len)[0]);assert len(out_ids)==8192 and (bos is None or out_ids[0]==bos) and QL2.LAST.get('w') is w,('R1 context not built from this world',seed)
        qs,rows=build_queries(w,items,seed,tok);own=sorted([i for i,q in enumerate(qs) if q['fmt']=='R1' and q['own']],key=lambda i:qs[i]['fact'])
        for i in own:assert [rows[i*NC+c] for c in range(NC)]==rows0[qs[i]['fact']*NC:(qs[i]['fact']+1)*NC],('own-frame R1 rows differ from the stored R1 rows',seed,qs[i]['fact'])
        fn=out/f'qwen4b_fmt_s{seed}.json';RES=json.load(open(fn)) if fn.exists() and not a.rerun else dict(seed=seed,stream_sha=sha,queries=qs,cand_fact=[it['cand_fact'] for it in items],cands=[it['cands'] for it in items],occupation=[x['o'] for x in w['facts']],sets='base',context='out = BOS + SQuAD tail without the world names / places (stored R1 context, e59_qwen_ladder.neutral_tail after build_world)',out_ids_sha=hashlib.sha256(np.asarray(out_ids,np.int64).tobytes()).hexdigest()[:16],scores={},sources={},args=vars(a))
        for arm in a.arms.split(','):
            if arm in RES['scores'] and not a.rerun:lg('done',arm,seed);continue
            t0=time.monotonic();sj=stored_json(a.stored_dirs.split(','),arm,seed);S=json.load(open(sj));assert S['meta']['stream_sha']==sha and S['meta']['cand_fact']==[it['cand_fact'] for it in items],('world / candidates differ from the stored run',arm,seed)
            if arm=='W0':st=init;hsh=None
            else:
                sf=Path(a.states)/f'final_{arm}_s{seed}.pt';st=torch.load(sf,map_location='cpu');hsh=state_hash(st);assert hsh==S['final_state']['_hash'],('stored final weights differ from the run',arm,seed)
            QR.load_lora_state_(model,st)
            sc=np.asarray(CB.read_all(model,{'out':out_ids},rows,dev,a.readout_batch,pad,rd)['out']).reshape(len(qs),NC)
            ref=np.asarray(S['reads'][str(max(reads))]['out']);d=float(np.abs(sc[own]-ref).max())
            RES['scores'][arm]={'out':sc.tolist()};RES['sources'][arm]=dict(json=str(sj),state_sha256=hsh,r1own_vs_stored_out_maxabs=d,sec=time.monotonic()-t0);json.dump(RES,open(fn,'w'))
            lg(f'qwen4b fmt s{seed} {arm}: {len(rows)} rows, own-frame R1 vs stored R1 (out, e{max(reads)}) max abs {d:.3g} | {time.monotonic()-t0:.0f}s');SUM.append(d)
            if a.check and si==0:assert d<=a.tol,('stored R1 not reproduced',arm,seed,d)
        QR.load_lora_state_(model,init)
    lg(f'QWEN4B FMT done: {len(SUM)} reads; largest R1 reproduction difference {max(SUM) if SUM else float("nan"):.3g}')
def parser():
    ap=QG.parser();ap.add_argument('--states',default='experiments/exp09_qwen_ttt/grid/states');ap.add_argument('--stored-dirs',default='experiments/exp09_qwen_ttt/grid_pod/grid,experiments/exp09_qwen_ttt/grid');ap.add_argument('--check',action='store_true');ap.add_argument('--tol',type=float,default=0.05);ap.set_defaults(arms='W0,NAT,ISO1');return ap
if __name__=='__main__':
    import torch
    a=parser().parse_args();torch.manual_seed(0);run(a)
