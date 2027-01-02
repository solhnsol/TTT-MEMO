"""E2-TTT BindBench re-read with a NEUTRAL CONTEXT in the SWA window and the exposure state FROZEN (Hans 2027-01-02 15:57 KST manuscript comment: "E^2는 앞에 문맥을 주고 다시 해야 ... SWA 쓰는 모델인데 문맥을 아예 없애버리면 안될것같은데"; GPU; NEW file; e63_e2ttt_bind_d.py (load / Patch / score_rows / load_data) imported unchanged; implementation thread 01/02).
STATES: the saved 1423c states (experiments/exp13_native_ttt/fmt_final/states/e2ttt_s<seed>/e<e>.pt: fast weights w0, w1 and momenta after exposures 1, 2, 4, 8, 16, 32, 64, 128 of the U12 stream = the native update rule of 1413; sha256 checked against fmt_e2ttt_s<seed>.json) -> no stream is re-run. Pending stream tokens not yet written (e1: 257, e >= 2: 1) are not in the state (as in IMM / DEL).
READ NEU (main): the state's (w0, w1) patched in (e63 Patch), every row = BOS + the first N tokens of the neutral SQuAD tail of the data file (e63 background: no world name / place; the same source as the E2E R1 context) + '\\n' + prefix + candidate, scored by ONE fresh forward without cache. N = 509 - (longest row without BOS), so every sequence (BOS + N + '\\n' + row) has at most 511 tokens, below one 512-token TTT chunk: no fast-weight update happens inside the read (state frozen) and the 512-token SWA window holds only neutral text and the question (no fact in the window). W0-NEU: the same rows with the checkpoint fast weights.
Also (reference, same code path): IMM0 = N 0 (rows alone, = the stored IMM read). CHECK (--check, first seed): the own-frame R1 rows in the exact 1413 layout reproduce the stored 1412/1413 W0 and IMM e128 scores (max abs <= --tol), every sequence < 512 tokens (the neutral text is the e63 background, built without world names / places).
Queries (--fmts, default R1, EX, PN) / candidates = the format-cross data (experiments/exp13_native_ttt/fmt_data/fmt_e2ttt_s<seed>.json: R1 3 frames, EX, PN, PO, R1O, OCC, CF; 16 stored R1 candidates: gold, 11 exposed others, 4 never exposed).
  python e73_e2ttt_neutral.py --seeds 231,232,233,234 --data D --fmt F --states S --main M --out O [--check]"""
import sys,os,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e63_e2ttt_bind_d as B
EX=[1,2,4,8,16,32,64,128];SEP=13
def log(*x):print(*x,flush=True)
def sha(p):h=hashlib.sha256();h.update(open(p,'rb').read());return h.hexdigest()
def neutral_rows(ROWS,SPANS,bg,N):
    rows=[];spans=[]
    for r,(a,b) in zip(ROWS,SPANS):
        x=[r[0]]+bg[:N]+[SEP]+r[1:];off=N+1;rows.append(x);spans.append((a+off,b+off))
    return rows,spans
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',default='231,232,233,234');ap.add_argument('--data',default='experiments/exp13_native_ttt/data');ap.add_argument('--fmt',default='experiments/exp13_native_ttt/fmt_data');ap.add_argument('--states',default='experiments/exp13_native_ttt/fmt_final');ap.add_argument('--main',default='experiments/exp13_native_ttt/e2ttt_main');ap.add_argument('--out',default='experiments/exp13_native_ttt/neutral')
    ap.add_argument('--check',action='store_true');ap.add_argument('--tol',type=float,default=0.05);ap.add_argument('--bs',type=int,default=32);ap.add_argument('--fmts',default='R1,EX,PN');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);m,snap=B.load();L=len(B.ttt_layers(m));first=True
    for seed in [int(x) for x in a.seeds.split(',')]:
        fn=out/f'neu_e2ttt_s{seed}.json'
        if fn.exists():log('exists',fn);continue
        t0=time.monotonic();FM=json.load(open(Path(a.fmt)/f'fmt_e2ttt_s{seed}.json'));keep=[i for i,q in enumerate(FM['queries']) if q['fmt'] in a.fmts.split(',')];Q=[FM['queries'][i] for i in keep];ROWS=[list(FM['rows'][i*16+j]) for i in keep for j in range(16)];SPANS=[tuple(FM['spans'][i*16+j]) for i in keep for j in range(16)];NQ=len(Q)
        z,meta=B.load_data(Path(a.data),seed);bg=z['background'].tolist();F=json.load(open(Path(a.states)/f'fmt_e2ttt_s{seed}.json'))
        maxr=max(len(r) for r in ROWS)-1;N=509-maxr;assert N>=256,N
        nrows,nspans=neutral_rows(ROWS,SPANS,bg,N);assert max(len(r) for r in nrows)<512
        own=sorted([i for i,q in enumerate(Q) if q['fmt']=='R1' and q['own']],key=lambda i:Q[i]['fact'])
        R=dict(model='e2ttt',seed=seed,queries=Q,cand_fact=FM['cand_fact'],cand_exposed=FM['cand_exposed'],neutral_tokens=N,neutral_text_source='e63 data background (SQuAD tail, no world name / place)',scores={},states={},checks={},timing={})
        if a.check and first:
            ownR=[ROWS[i*16+j] for i in own for j in range(16)];ownS=[SPANS[i*16+j] for i in own for j in range(16)];stored=json.load(open(Path(a.main)/f'e2ttt_bind_s{seed}.json'))
            with B.Patch(m,None):w0=B.score_rows(m,ownR,ownS).reshape(16,16)
            st=torch.load(Path(a.states)/'states'/f'e2ttt_s{seed}'/'e128.pt');assert sha(Path(a.states)/'states'/f'e2ttt_s{seed}'/'e128.pt')==F['states']['e128']['sha256']
            with B.Patch(m,st):imm=B.score_rows(m,ownR,ownS).reshape(16,16)
            d0=float(np.abs(w0-np.asarray(stored['W0'])).max());d1=float(np.abs(imm-np.asarray(stored['streams']['u12']['128']['IMM'])).max());R['checks']['own-frame R1, 1413 layout vs stored W0 / IMM e128 (max abs)']=[d0,d1];log('check reproduction W0 / IMM e128',d0,d1);assert d0<=a.tol and d1<=a.tol,(d0,d1)
        for name,stf in [('W0',None)]+[(f'e{e}',Path(a.states)/'states'/f'e2ttt_s{seed}'/f'e{e}.pt') for e in EX]:
            t=time.monotonic();st=None
            if stf is not None:
                assert sha(stf)==F['states'][name]['sha256'],('state file differs from the 1423c record',stf);st=torch.load(stf);R['states'][name]=dict(file=str(stf),pending=int(st[0]['buf']))
            with B.Patch(m,st):
                R['scores'][f'{name}_NEU']=B.score_rows(m,nrows,nspans,bs=a.bs).reshape(NQ,16).tolist()
                R['scores'][f'{name}_IMM0']=B.score_rows(m,ROWS,SPANS,bs=64).reshape(NQ,16).tolist()
            R['timing'][name]=time.monotonic()-t;log(f'seed {seed} {name}: NEU ({N} neutral tokens) + IMM0 read, {time.monotonic()-t:.0f}s');del st;torch.cuda.empty_cache()
        R['timing']['total_s']=time.monotonic()-t0;json.dump(R,open(fn,'w'));log('wrote',fn);first=False
if __name__=='__main__':main()
