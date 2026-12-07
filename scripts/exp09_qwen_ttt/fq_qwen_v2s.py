"""FQA V2S on Qwen3-4B-Base: the arm V2S (E2E U12 1373 definition: level V2 = the write stream with the clean base copy, loss S = token mean over ALL fact-sentence rows only, no background rows) added to the 1381 FQ Qwen grid (fq_qwen.py -> e59_qwen_grid.py) (job 1383; GPU; NEW file, no existing file is edited; queue thread 12/07; Hans 12/07 "V2S로 진행해봐"; EXPLORATORY).
Patched in this process only, on top of fq_qwen.load_grid() (the 1381 patches):
  - GARMS gets 'V2S'; EXTRAS['V2S'] = ('clean','pair') (the same reads as V2F)
  - loss_weights of V2S = 'S' (zero weight on background rows, fact rows / number of fact rows) instead of 'F'
  - the natural-stream (background) gradient of V2S is zeros (no backward of the background loss); the fact part is the V2F write stream (W.dual, mask 'V2') exactly as V2F
  Everything else is the 1381 code (fullmlp last 9 of 36 layers fp32, fixed norm 0.30426, window 8, R1 sqs / out / nv7, final weights).
  python3 fq_qwen_v2s.py --world-seed 211 --cell fq --fast fullmlp --lr 1.0 --clip 1.0 --step-norm 0.30426 --window-chunks 8 --arms V2S --reads 8,16,32,64,96,128 --readout-dtype fp32 --tail-len 8192 --slide-write 1 --out O
  python3 fq_qwen_v2s.py --selftest     tiny Qwen-shaped model on CPU, FQ world 211, 3 chunks, arms NAT, V2F, V2S"""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
import fq_qwen as FQ
PATCH=(("GARMS=('NAT','V2F','V3F','ISO1')","GARMS=('NAT','V2F','V3F','ISO1','V2S')"),
       ("'V2F':('clean','pair'),'V3F':('clean','pair')","'V2F':('clean','pair'),'V2S':('clean','pair'),'V3F':('clean','pair')"),
       ("wn,ww=GR.loss_weights(chunk_meta[kk],valid,'F')","wn,ww=GR.loss_weights(chunk_meta[kk],valid,'S' if arm=='V2S' else 'F')"),
       ("g=list(torch.autograd.grad(l1,fix.ps));nlN=nl.detach()","g=([torch.zeros_like(p_) for p_ in fix.ps] if arm=='V2S' else list(torch.autograd.grad(l1,fix.ps)));nlN=nl.detach()"))
def load_grid_v2s():
    src=FQ.load_grid()
    for old,new in PATCH:
        assert src.count(old)==1,('e59_qwen_grid.py / fq_qwen.py changed: V2S patch point gone',old,src.count(old));src=src.replace(old,new)
    return src
def main():
    FQ.install();src=load_grid_v2s();g={'__name__':'e59_qwen_grid_fq_v2s','__file__':str(HERE/'e59_qwen_grid.py')};exec(compile(src,str(HERE/'e59_qwen_grid.py'),'exec'),g)
    if '--selftest' in sys.argv:return selftest(g)
    import torch
    a=g['parser']().parse_args();print('fq_qwen_v2s: V2S on the FQ world, arms',a.arms,flush=True);torch.manual_seed(0);g['run'](a)
def selftest(g):
    import tempfile,shutil,torch
    sys.argv=[sys.argv[0]];td=Path(tempfile.mkdtemp())
    base=['--tiny','--device','cpu','--max-chunks','3','--chunk','1024','--reads','1,3','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','99','--world-seed','211','--cell','fq','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8','--no-save']
    a=g['parser']().parse_args(base+['--out',str(td/'o'),'--arms','NAT,V2F,V2S']);torch.manual_seed(0);g['run'](a)
    R={x:json.load(open(td/'o'/f'e59qg_{x}_s211.json')) for x in ('NAT','V2F','V2S')}
    for x,r in R.items():assert len(r['steps'])==3 and np.asarray(r['reads']['3']['sqs']).shape==(16,16) and r['error'] is None,x
    V2,S=R['V2F']['steps'],R['V2S']['steps']
    assert abs(S[0]['all_ce']-R['NAT']['steps'][0]['all_ce'])<1e-4,'chunk 0: natural forward = NAT forward'
    assert abs(S[0]['fact_ce']-V2[0]['fact_ce'])<1e-4,'chunk 0: the fact rows of V2S are read from the same write stream as V2F'
    assert all(e['gnorm_nat_part']==0.0 for e in S) and all(e['gnorm_fact_part']>0 for e in S),'V2S: no background gradient'
    assert all(abs(e['applied_norm']-0.25)<=1e-4*0.25+1e-7 for e in S),'fixed step norm'
    assert all(abs(S[i]['ce']-S[i]['fact_ce'])<1e-4 for i in range(3)),'V2S trained loss = mean CE of the fact rows (write stream)'
    for x in ('V2F','V2S'):
        ex=R[x]['extra'];assert np.asarray(ex['clean']['R8c']).shape==(16,16) and np.asarray(ex['pair']['P2']).shape==(176,2),x
    print('fq_qwen_v2s selftest ok (tiny model, FQ world 211: NAT / V2F / V2S, chunk-0 equalities, no background gradient, fixed norm, clean / pair reads)')
    shutil.rmtree(td,ignore_errors=True)
if __name__=='__main__':main()
