"""[e71c, 01/01 implementation thread: e71_xmodel_fmt.py (used by the running job 1434b, left unchanged) COPIED with one addition: --port qwen17 = the stored Qwen3-1.7B-Base run (job 1410, scripts/exp09_qwen_ttt/e60_xmodel_b.py install, imported unchanged; Hans 12/31 13:26 KST priority 5 "시간 여유 시").]
Cross-model RETRAIN + evaluation-format cross on the SAME final fast weights, Llama-3.2-3B / Mistral-7B BindBench (Hans 12/31 13:26 KST priorities 3 and 4: retrain, first confirm the stored R1 results are reproduced, then every format on the same final weights; formats Exact / same-relation paraphrase without occupation / R1 (+ PO); final weights and candidate score matrices saved; GPU; NEW file, e60_xmodel_mb.py / e61_llama.py / e60_mistral_b.py and every ladder file UNCHANGED (imported); implementation thread 12/31).
Run = the stored cross-model run exactly (jobs 1408 Llama via e61_llama.install, 1403b Mistral via e60_mistral_b.install; same arguments W0S / NAT / POWN / P1s / ISO1, seeds 231-234), with two additions in THIS process:
  (1) at the LAST R1 read of every arm (read point = the last chunk, the final weights in memory, right after the stock R1 read of that point) the fast weights are saved (states/final_<arm>_s<seed>.pt, sha256 of the tensors in sorted order as e68b) and the format rows are scored on the same weights in the stock R1 context 'out' (BOS + the 8192-token SQuAD tail of the run; nv7 / sqs off for these rows only);
  (2) format queries = e64_fmtcross.queries on the run's world (R1 3 frames, EX 4 name-first training prefixes, PN 4 frames without occupation, PO 4 with occupation), candidates = the R1 items (items2 of the world with fresh_places(w, enc, 4), recomputed; own-frame R1 rows asserted equal to the run's R1 rows token for token), row = tokens(prefix + candidate) with the run's tokenizer proxy.
REPRODUCTION: (a) own-frame R1 format scores vs the stock R1 read of the same call (same weights: must match, max abs stored); (b) the whole R1 read of the new run vs the stored run (--stored DIR; e71_xmodel_fmt.py --compare, CPU) for every arm, seed and read point.
Output per seed: xfmt_s<seed>.json (queries, cands, cand_fact, scores[arm]['out'] (W0S stored as 'W0'), sources: state file / sha256 / reproduction (a)); the stock run files (e59q_*, xmodel_*) as before.
  python3 e71c_xmodel_fmt.py --port llama|mistral|qwen17 <the stored job's COMMON arguments> --world-seed S --arms W0S,NAT,POWN,P1s,ISO1 --out O | --compare --new O --stored D --seeds 231,... [--tol 0.05] | --rows-check --port P --seed S"""
import sys,os,json,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp14_fmtcross'):sys.path.insert(0,str(p))
import numpy as np
CUR={}
def state_hash(st):
    h=hashlib.sha256()
    for n in sorted(st):h.update(st[n].numpy().tobytes())
    return h.hexdigest()
def port_install(port):
    if port=='llama':import e61_llama as P;E,X=P.install()
    elif port=='mistral':import e60_mistral_b as P;E,X=P.install()
    elif port=='qwen17':import e60_xmodel_b as X;E=X.install()
    else:raise KeyError(port)
    return E,X
def fmt_rows(E,a,w):
    """-> queries, rows, items, tokenizer: e64 queries on the run's world, candidates = items2(w, fresh_places(w, enc, 4))"""
    import gen_facts as G,gen_world_ctl as GW,e64_fmtcross as XF
    from e59_kvpos2 import items2
    QR=E.QR;tf=QR.tokenizer_file(QR.resolve_model(QR.MODEL_IDS.get(a.model_id,a.model_id)));tk=E.WT.load_tokenizer(tf);enc=G.load_enc(tf)
    items=items2(w,G.fresh_places(w,enc,4));qs=[q for q in XF.queries(w,GW.QFRAMES,a.world_seed,('base','aux')) if q['fmt'] in ('R1','EX','PN','PO')]
    never=[c.strip() for c in items[0]['cands'][12:]];bad=XF.leak_check(w,qs,never);assert not bad,bad[:3]
    for f in range(16):assert items[f]['fact']==f and items[f]['gold_idx']==0
    rows=[]
    for q in qs:
        it=items[q['fact']];p=tk.encode(q['prefix']).ids
        for c in it['cands']:f_=tk.encode(q['prefix']+c).ids;assert f_[:len(p)]==p and len(f_)>len(p),(q['prefix'],c);rows.append((f_,(len(p),len(f_))))
    return qs,rows,items,tk
def install_fmt(E,X):
    import torch
    QR=E.QR;prev_run_arm=E.run.__globals__['run_arm'];prev_ra=E.CB.read_all;QL2=X.QL2
    def run_arm_fmt(a,arm,w,stream,k_range,model,dev,T,fix,CH_,sep,log=print,ST=None):
        qs,rows,items,tk=fmt_rows(E,a,w);own=sorted([i for i,q in enumerate(qs) if q['fmt']=='R1' and q['own']],key=lambda i:qs[i]['fact'])
        CUR.update(arm=arm,a=a,w=w,qs=qs,rows=rows,items=items,own=own,last_in=list(stream[len(stream)-a.window_chunks*CH_:]),model=model,done=False)
        try:yield from prev_run_arm(a,arm,w,stream,k_range,model,dev,T,fix,CH_,sep,log,ST)
        finally:
            assert CUR.get('done'),('the final R1 read with the format rows did not happen',arm)
            CUR.clear()
    def read_all_fmt(model,ctxs,rows,dev,batch,pad,rd):
        res=prev_ra(model,ctxs,rows,dev,batch,pad,rd)
        if CUR and not CUR.get('done') and 'in' in ctxs and list(ctxs['in'])==CUR['last_in'] and model is CUR['model']:
            a=CUR['a'];arm=CUR['arm'];qs=CUR['qs'];own=CUR['own'];NC=16
            for i in own:assert [CUR['rows'][i*NC+c] for c in range(NC)]==list(rows[CUR['qs'][i]['fact']*NC:(CUR['qs'][i]['fact']+1)*NC]),('own-frame R1 rows differ from the run R1 rows',arm,qs[i]['fact'])
            t0=time.monotonic();o=dict(QL2.OPT);QL2.OPT.update(nv7=False,sqs=False)
            try:sc=np.asarray(prev_ra(model,{'out':ctxs['out']},CUR['rows'],dev,batch,pad,rd)['out']).reshape(len(qs),NC)
            finally:QL2.OPT.clear();QL2.OPT.update(o)
            d=float(np.abs(sc[own]-np.asarray(res['out'])).max())
            out=Path(a.out);(out/'states').mkdir(parents=True,exist_ok=True);st=QR.lora_state(model);hs=state_hash(st);sf=None
            if arm!='W0S':sf=out/'states'/f'final_{arm}_s{a.world_seed}.pt';torch.save(st,sf)
            fn=out/f'xfmt_s{a.world_seed}.json';J=json.load(open(fn)) if fn.exists() else dict(seed=a.world_seed,sets='base',model_id=a.model_id,queries=qs,cand_fact=[it['cand_fact'] for it in CUR['items']],cands=[it['cands'] for it in CUR['items']],occupation=[x['o'] for x in CUR['w']['facts']],context='out = the run R1 context (BOS + 8192-token SQuAD tail)',scores={},sources={})
            assert [q['prefix'] for q in J['queries']]==[q['prefix'] for q in qs],'queries differ between arms'
            key='W0' if arm=='W0S' else arm;J['scores'][key]={'out':sc.tolist()};J['sources'][key]=dict(state_file=str(sf) if sf else None,state_sha256=hs,r1own_vs_stored_out_maxabs=d,note='reproduction (a): own-frame R1 format rows vs the stock R1 read of the same weights and call',sec=time.monotonic()-t0)
            json.dump(J,open(fn,'w'));print(f'{arm} s{a.world_seed}: final weights saved ({hs[:12]}), {len(CUR["rows"])} format rows, own-frame R1 vs stock R1 max abs {d:.3g} ({time.monotonic()-t0:.0f}s)',flush=True)
            assert d<=a.fmt_tol,('format rows do not reproduce the stock R1 read',arm,d);CUR['done']=True
        return res
    E.run.__globals__['run_arm']=run_arm_fmt;E.CB.read_all=read_all_fmt
    import cell_band_ladder as CBm
    CBm.read_all=read_all_fmt
    return E
def compare(a):
    """CPU: whole R1 read of the new run vs the stored run, every arm / seed / read point / context"""
    rows=[];worst=0.0
    for s in [int(x) for x in a.seeds.split(',')]:
        for arm in a.arms.split(','):
            n=Path(a.new)/f'e59q_{arm}_s{s}.json';o=Path(a.stored)/f'e59q_{arm}_s{s}.json'
            if not (n.exists() and o.exists()):rows.append((s,arm,'missing'));continue
            N=json.load(open(n));O=json.load(open(o));assert N['meta']['stream_sha']==O['meta']['stream_sha'],(s,arm)
            for e in O['reads']:
                for c in ('out','sqs','nv7','in'):
                    if c in O['reads'][e] and c in N['reads'].get(e,{}):d=float(np.abs(np.asarray(N['reads'][e][c])-np.asarray(O['reads'][e][c])).max());rows.append((s,arm,f'e{e} {c}',d));worst=max(worst,d)
    for r in rows:print(*r)
    print(f'R1 REPRODUCTION new vs stored: max abs {worst:.4g} over {sum(1 for r in rows if len(r)==4)} reads; missing {sum(1 for r in rows if r[-1]=="missing")}');assert worst<=a.tol,worst
def main():
    import argparse
    if '--compare' in sys.argv:
        ap=argparse.ArgumentParser();ap.add_argument('--compare',action='store_true');ap.add_argument('--new');ap.add_argument('--stored');ap.add_argument('--seeds',default='231');ap.add_argument('--arms',default='W0S,NAT,POWN,P1s,ISO1');ap.add_argument('--tol',type=float,default=0.05);return compare(ap.parse_args())
    port=sys.argv[sys.argv.index('--port')+1];del sys.argv[sys.argv.index('--port'):sys.argv.index('--port')+2]
    E,X=port_install(port)
    if '--rows-check' in sys.argv:
        seed=int(sys.argv[sys.argv.index('--seed')+1]);import qwen_runtime as QR,cell_band_ladder as CB
        mid={'llama':'meta-llama/Llama-3.2-3B','mistral':'mistralai/Mistral-7B-v0.1','qwen17':'Qwen/Qwen3-1.7B-Base'}[port];tf=QR.tokenizer_file(QR.resolve_model(QR.MODEL_IDS.get(mid,mid)));tk=E.WT.load_tokenizer(tf)
        enc,w,stream,sha,items=E.CB.build_world(tf,seed,'u12_k32',[1,8,16,32,64,128]);rows0,nt=CB.item_rows(tk,items)
        class A_:pass
        A=A_();A.model_id=mid;A.world_seed=seed;qs,rows,items2_,_=fmt_rows(E,A,w);own=sorted([i for i,q in enumerate(qs) if q['fmt']=='R1' and q['own']],key=lambda i:qs[i]['fact'])
        assert [it['cands'] for it in items2_]==[it['cands'] for it in items],'recomputed items differ from the run items'
        for i in own:assert [rows[i*16+c] for c in range(16)]==rows0[qs[i]['fact']*16:(qs[i]['fact']+1)*16],(seed,i)
        import collections;print(f'{port} s{seed}: world sha {sha}, items identical, own-frame R1 rows identical; queries {dict(collections.Counter(q["fmt"] for q in qs))}; rows {len(rows)}; chunk {len(w["chunks"][0]["ids"])} tokens');return
    install_fmt(E,X);ap=E.parser();ap.add_argument('--fmt-tol',type=float,default=1e-3);a=ap.parse_args()
    import torch
    torch.manual_seed(0);E.run(a)
if __name__=='__main__':main()
