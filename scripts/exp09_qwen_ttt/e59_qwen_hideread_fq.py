"""Qwen3-4B x FictionalQA clean re-read with the FIRST CONTEXT CHUNK HIDDEN (job 1395 'qwen_hideread_fq'; coordinator 12/21 for Hans's 12/22 seminar table: the Qwen x FQA cells R8c - R8b and Write x Read C4; GPU, reads only, no write; NEW file, nothing existing is changed; implementation thread 12/21; descriptive, no threshold).
= e59_qwen_hideread.py (job 1393, U12) run on the FQ web worlds 211-218 through the fq_qwen.py world patches (fq_qwen.install: FQ world file, fq_items2 item set, answer positions of the world file), with two textual changes to the loaded hideread source:
  - the reproduction check compares only the reads the stored FQ run has (job 1381 time cuts: W0 stored no clean / pair read, NAT only pair, ISO1 none, V2F / V3F clean + pair); missing ones are recorded as absent;
  - the final log line tolerates arms without a stored read.
Weights: W0 and experiments/exp09_qwen_ttt/fq_qwen/states/final_{NAT,V2F,V3F,ISO1}_s<world>.pt (sha256 checked against final_state._hash of the stored jsons experiments/exp09_qwen_ttt/fq_qwen_pod/fq_qwen/e59qg_<arm>_s<world>.json). Reads per arm and world: R8c / R8b (plain), R8cH / R8bH (first chunk hidden), P2 / P2b (pair; first chunk hidden).
  python3 e59_qwen_hideread_fq.py --seeds 211,...,218 --arms W0,NAT,V2F,V3F,ISO1 --out O <the job 1381 COMMON arguments> | --selftest"""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import numpy as np
PATCHES=(("sc,sp=S['extra']['clean'],S['extra']['pair'];dif={k:float(np.abs(np.asarray(R[k])-np.asarray(sc[k])).max()) for k in ('R8c','R8b')};dif.update({k:float(np.abs(np.asarray(P[k])-np.asarray(sp[k])).max()) for k in ('P2','P2b')})",
          "sc,sp=S['extra'].get('clean',{}),S['extra'].get('pair',{});dif={k:float(np.abs(np.asarray(R[k])-np.asarray(sc[k])).max()) for k in ('R8c','R8b') if k in sc};dif.update({k:float(np.abs(np.asarray(P[k])-np.asarray(sp[k])).max()) for k in ('P2','P2b') if k in sp})"),
         ("mx=max((max(d.values()) for _,_,d in SUM),default=float('nan'))","mx=max((max(d.values()) for _,_,d in SUM if d),default=float('nan'))"),
         ("ap.set_defaults(arms='W0,NAT,V2F,V3F')","ap.set_defaults(arms='W0,NAT,V2F,V3F,ISO1',states='experiments/exp09_qwen_ttt/fq_qwen/states',stored_dirs='experiments/exp09_qwen_ttt/fq_qwen_pod/fq_qwen')"))
def load_hideread():
    src=open(HERE/'e59_qwen_hideread.py').read()
    for old,new in PATCHES:assert src.count(old)==1,('e59_qwen_hideread.py changed: patch point gone',old[:60]);src=src.replace(old,new)
    g={'__name__':'e59_qwen_hideread_fq','__file__':str(HERE/'e59_qwen_hideread.py')};exec(compile(src,str(HERE/'e59_qwen_hideread.py'),'exec'),g);return g
def selftest():
    """tiny Qwen-shaped model on CPU, FQ world 211, 9 chunks: the FQ grid (fq_qwen.py source) writes V2F with its state saved and W0 / V2F clean + pair reads; the patched hideread re-reads W0 and V2F (exact reproduction on CPU, state hash checked, hidden-first reads differ, 1024 hidden tokens, context chunks 1..8) and an arm whose stored json has no clean / pair read (stored W0 extras = collision only, as in job 1381)"""
    import tempfile,torch,fq_qwen as FQ
    FQ.install();src=FQ.load_grid();gg={'__name__':'e59_qwen_grid_fq','__file__':str(HERE/'e59_qwen_grid.py')};exec(compile(src,str(HERE/'e59_qwen_grid.py'),'exec'),gg)
    sys.argv=[sys.argv[0]];td=Path(tempfile.mkdtemp())
    base=['--tiny','--device','cpu','--max-chunks','9','--chunk','1024','--reads','9','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','99','--world-seed','211','--cell','fq','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8']
    gg['EXTRAS'].update(W0=('clean','pair'),V2F=('clean','pair'));a=gg['parser']().parse_args(base+['--out',str(td/'g'),'--arms','V2F']);torch.manual_seed(0);gg['run'](a)
    g=load_hideread();h=g['parser']().parse_args(base+['--out',str(td/'h'),'--arms','W0,V2F','--seeds','211','--states',str(td/'g'/'states'),'--stored-dirs',str(td/'g')]);torch.manual_seed(0);g['run'](h)
    for arm in ('W0','V2F'):
        r=json.load(open(td/'h'/f'e59qh_{arm}_s211.json'));assert set(r['repro_max_abs'])=={'R8c','R8b','P2','P2b'} and max(r['repro_max_abs'].values())<=1e-6,(arm,r['repro_max_abs'])
        assert r['hidden_first_tokens']==1024 and r['ctx_chunks']==list(range(1,9)) and np.asarray(r['clean']['R8cH']).shape==(16,16) and np.asarray(r['pair']['P2']).shape[1]==2
        assert np.abs(np.asarray(r['clean']['R8cH'])-np.asarray(r['clean']['R8c'])).max()>1e-6 and np.abs(np.asarray(r['clean']['R8bH'])-np.asarray(r['clean']['R8b'])).max()>1e-6,arm
    S=json.load(open(td/'g'/'e59qg_W0_s211.json'));S['extra']={'col':{}};json.dump(S,open(td/'g'/'e59qg_W0_s211.json','w'))
    h2=g['parser']().parse_args(base+['--out',str(td/'h2'),'--arms','W0','--seeds','211','--states',str(td/'g'/'states'),'--stored-dirs',str(td/'g')]);g['run'](h2)
    r2=json.load(open(td/'h2'/'e59qh_W0_s211.json'));r1=json.load(open(td/'h'/'e59qh_W0_s211.json'));assert r2['repro_max_abs']=={} and r2['clean']==r1['clean'],'an arm without stored reads is read the same, with no reproduction entry'
    p=g['parser']().parse_args([]);assert p.arms=='W0,NAT,V2F,V3F,ISO1' and p.states.endswith('fq_qwen/states') and p.stored_dirs.endswith('fq_qwen_pod/fq_qwen')
    print('e59_qwen_hideread_fq selftest ok (tiny model, FQ world 211: stored clean / pair reads reproduced exactly, state hash checked, hidden-first reads differ, arm without stored reads handled, FQ defaults)',td)
def main():
    if '--selftest' in sys.argv:return selftest()
    import torch,fq_qwen as FQ
    FQ.install();g=load_hideread();a=g['parser']().parse_args();print('e59_qwen_hideread_fq: FQ worlds',a.seeds,'arms',a.arms,flush=True);torch.manual_seed(0);g['run'](a)
if __name__=='__main__':main()
