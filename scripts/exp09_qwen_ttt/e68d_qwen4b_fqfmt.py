"""[e68d, 12/31 implementation thread: e68c_qwen4b_fqfmt.py (job 1429, failed rc=1 at the context assertion, no score written) COPIED with one fix: the FQ world patch (fq_qwen.install) and the Qwen ladder install now run BEFORE the argument parser; in 1429 parser() -> e59_qwen_grid.parser() installed the ladder first, fq_qwen.install then replaced its build_world wrapper, the world was built without LAST[w] and the R1 context fell back to the default tail (caught by the assertion). FQ / ladder order and every other line unchanged.]
Qwen3-4B x FictionalQA evaluation-format cross read on the SAVED final fast weights of job 1381 (Hans 12/31 13:26 KST: pretrained-model format cross, priority 2 = Qwen3-4B FQA, 8 worlds; formats Exact / same-relation paraphrase / R1; candidate score matrices saved; GPU; reads only; NEW file, every existing script unchanged; implementation thread 12/31).
Model / world / items / R1 context = job 1381 (fq_qwen.py: FQ web worlds 211-218 in Qwen tokens, fq_items2 = own gold + 11 other exposed golds + 4 never-exposed control golds) read as e68b_qwen4b_fmt.py (job 1428b): R1 context out built per world AFTER the world (e59_qwen_ladder.neutral_tail), only the out context read (nv7 / sqs off), full attention, fp32 readout, rows one by one, score = summed log p of the candidate tokens.
Weights: W0 and experiments/exp09_qwen_ttt/fq_qwen/states/final_{NAT,ISO1}_s<world>.pt (sha256 checked against final_state._hash of experiments/exp09_qwen_ttt/fq_qwen_pod/fq_qwen/e59qg_<arm>_s<world>.json).
FORMATS = e66_fqfmt.queries (the E2E FQA format cross, job 1426) on the QWEN world with the Qwen tokenizer: R1 = the dataset question (rows asserted equal to the stored R1 rows), EX = up to 4 exposed anchor sentences cut before the answer (identifiable first; review verdicts of exact_review.json looked up by the decoded prefix text; the prefixes are compared with the E2E selection fq/fmtcross/fqfmt_queries_s<world>.json and the agreement is stored), PA = 4 hand-written same-relation paraphrases (seeded as E2E); candidates = the R1 candidates, leading space stripped when the stream answer has none (as E2E).
REPRODUCTION: R1 scores vs the stored reads['128']['out'] (--check asserts <= --tol for the first world).
  python3 e68d_qwen4b_fqfmt.py <job 1381 COMMON arguments: --cell fq ...> --seeds 211,...,218 --arms W0,NAT,ISO1 --out O [--check]"""
import sys,os,json,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE.parent/'exp07_write_ladder',HERE.parent/'exp07_write_ladder'/'e57',HERE.parent/'exp04_what_ttt_retains',HERE.parent/'exp05_write_dynamics'):sys.path.insert(0,str(p))
import numpy as np
REVIEW=ROOT/'experiments/exp07_write_ladder/fq/fmtcross/exact_review.json';E2EQ=ROOT/'experiments/exp07_write_ladder/fq/fmtcross'
_S={}
def setup():
    """fq_qwen world patches FIRST (cell fq), then the Qwen ladder install (its U12 wrapper passes cell fq to the FQ build_world); once per process, before anything imports the ladder"""
    if 'r' not in _S:
        import fq_qwen as FQ
        assert 'e59_qwen_ladder' not in sys.modules,'the Qwen ladder was installed before the FQ world patch'
        FQ.install();import e68b_qwen4b_fmt as B;E,QL2=B.QG.get_E();_S['r']=(FQ,B,E,QL2)
    return _S['r']
def build_queries(seed,items,tok,FQ):
    import e66_fqfmt as X
    W=json.load(open(FQ.WDIR/f'fq_{FQ.INV[seed]}_cap3_VAR_w0.json'));worlds={s:json.load(open(FQ.WDIR/f'fq_{FQ.INV[s]}_cap3_VAR_w0.json')) for s in X.SEEDS};sh=X.shared_events(worlds)
    qs=X.queries(W,seed,tok,json.load(open(REVIEW)),sh);NC=16
    assert [x['gold'] for x in W['facts'][:16]]==[items[f]['cands'][0].strip() for f in range(16)],'world golds differ from the items'
    e2e=json.load(open(E2EQ/f'fqfmt_queries_s{seed}.json'));agree={}
    for fm in ('R1','EX','PA'):
        a_=[(q['fact'],q['prefix']) for q in qs if q['fmt']==fm];b_=[(q['fact'],q['prefix']) for q in e2e if q['fmt']==fm];agree[fm]=dict(qwen=len(a_),e2e=len(b_),same=len(set(a_)&set(b_)))
    rows=[];QC=[]
    for q in qs:
        it=items[q['fact']];cands=[c if q['lead']==' ' else c.lstrip() for c in it['cands']];QC.append(cands);p=tok.encode(q['prefix']).ids;q['prefix_tokens']=len(p);q['joint_split']=0
        for c in cands:
            f=tok.encode(q['prefix']+c).ids
            if not (f[:len(p)]==p and len(f)>len(p)):f=p+tok.encode(c).ids;q['joint_split']+=1      # boundary merge: prefix and candidate tokenised apart (recorded per query)
            rows.append((f,(len(p),len(f))))
    return qs,rows,QC,agree
def run(a):
    import torch
    FQ,B,E,QL2=setup();import qwen_runtime as QR,cell_band_ladder as CB,world_text as WT
    if a.threads:torch.set_num_threads(a.threads)
    QL2.OPT.update(slide_read=False,slide_write=False,nv7=False,sqs=False)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);dev,mdir,tok,bos,model,lcfg=E.QL.build(a);assert a.chunk==B.CH
    rd={'bf16':None,'fp32':torch.float32}[a.readout_dtype] if not a.tiny else None;init=QR.lora_state(model);pad=tok.token_to_id('<|endoftext|>');lg=lambda *x:print(*x,flush=True)
    reads=[int(x) for x in a.reads.split(',')];SUM=[]
    for si,seed in enumerate([int(x) for x in a.seeds.split(',')]):
        tf=QR.tokenizer_file(mdir);enc,w,stream,sha,items=CB.build_world(tf,seed,a.cell,reads);rows0,nt=CB.item_rows(tok,items);assert len(rows0)==16*16
        out_ids=list(WT.neutral_tail(tok,bos,a.tail_len)[0]);assert len(out_ids)==8192 and (bos is None or out_ids[0]==bos) and QL2.LAST.get('w') is w,('R1 context not built from this world',seed)
        qs,rows,QC,agree=build_queries(seed,items,tok,FQ);NQ=len(qs);r1=sorted([i for i,q in enumerate(qs) if q['fmt']=='R1'],key=lambda i:qs[i]['fact'])
        for i in r1:assert [rows[i*16+c] for c in range(16)]==rows0[qs[i]['fact']*16:(qs[i]['fact']+1)*16],('R1 rows differ from the stored R1 rows',seed,qs[i]['fact'])
        fn=out/f'qwen4b_fqfmt_s{seed}.json';RES=json.load(open(fn)) if fn.exists() and not a.rerun else dict(seed=seed,sets='base',stream_sha=sha,queries=qs,cands_per_query=QC,cand_fact=[it['cand_fact'] for it in items],e2e_prefix_agreement=agree,context='out = BOS + SQuAD tail without the world strings (stored R1 context)',out_ids_sha=hashlib.sha256(np.asarray(out_ids,np.int64).tobytes()).hexdigest()[:16],scores={},sources={},args=vars(a))
        for arm in a.arms.split(','):
            if arm in RES['scores'] and not a.rerun:lg('done',arm,seed);continue
            t0=time.monotonic();sj=B.stored_json(a.stored_dirs.split(','),arm,seed);S=json.load(open(sj));assert S['meta']['stream_sha']==sha and S['meta']['cand_fact']==[it['cand_fact'] for it in items],('world / candidates differ from the stored run',arm,seed)
            if arm=='W0':st=init;hsh=None
            else:
                sf=Path(a.states)/f'final_{arm}_s{seed}.pt';st=torch.load(sf,map_location='cpu');hsh=B.state_hash(st);assert hsh==S['final_state']['_hash'],('stored final weights differ from the run',arm,seed)
            QR.load_lora_state_(model,st)
            sc=np.asarray(CB.read_all(model,{'out':out_ids},rows,dev,a.readout_batch,pad,rd)['out']).reshape(NQ,16)
            ref=np.asarray(S['reads'][str(max(reads))]['out']);d=float(np.abs(sc[r1]-ref).max())
            RES['scores'][arm]={'out':sc.tolist()};RES['sources'][arm]=dict(json=str(sj),state_sha256=hsh,r1own_vs_stored_out_maxabs=d,sec=time.monotonic()-t0);json.dump(RES,open(fn,'w'))
            lg(f'qwen4b fqfmt s{seed} {arm}: {len(rows)} rows, R1 vs stored R1 (out, e{max(reads)}) max abs {d:.3g} | {time.monotonic()-t0:.0f}s');SUM.append(d)
            if a.check and si==0:assert d<=a.tol,('stored R1 not reproduced',arm,seed,d)
        QR.load_lora_state_(model,init)
    lg(f'QWEN4B FQFMT done: {len(SUM)} reads; largest R1 reproduction difference {max(SUM) if SUM else float("nan"):.3g}')
def parser():
    import e68b_qwen4b_fmt as B
    ap=B.parser();ap.set_defaults(states='experiments/exp09_qwen_ttt/fq_qwen/states',stored_dirs='experiments/exp09_qwen_ttt/fq_qwen_pod/fq_qwen',arms='W0,NAT,ISO1');return ap
if __name__=='__main__':
    import torch
    setup();a=parser().parse_args();torch.manual_seed(0);run(a)
