"""Training-instability record of a Qwen cross-model run (job 1410 'xmodel_qwen17_sel'; Hans 12/28 KST "1405는 (A)로 진행합니다. 사전 선정 규칙을 유지하고 학습 불안정성을 명시해 주세요"; CPU; NEW file; implementation thread 12/28; descriptive).
Per seed and write arm (e59q_<arm>_s<seed>.json + cband_W0_s<seed>.json of the run directory): the first-update jump = R1 'sqs' answer NLL (summed log p of the gold) at exposure 1 minus W0 (the selection sweep's definition, e61_qsweep_analyze.py); write CE of chunk 1, its maximum over the 128 chunks and the chunk of the maximum, the mean of the last 8 chunks; the run's diverged flag (non-finite or last-8 CE > 4.0) and error; canary NLL - W0; applied step norm (min / max). Then per arm the mean over seeds and the number of seeds with diverged = True.
  python3 e62_qwen_instab.py --dir D [--seeds 231,232,233,234] [--out FILE]"""
import sys,os,json,math
import numpy as np
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SL=[int(x) for x in g('--seeds','231,232,233,234').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ans(sc):S=np.asarray(sc,float)[:16];return float((-S[:,0]).mean())
pr(f'Training-instability record, {D}, seeds {SL}: first-update jump (R1 sqs answer NLL e1 - W0) | write CE chunk 1 / max (chunk) / last 8 | diverged | canary - W0 | applied step norm')
rows={}
for s in SL:
    W0=json.load(open(f'{D}/cband_W0_s{s}.json'))['reads']
    for arm in ('NAT','POWN','P1s','ISO1','W0S'):
        p=f'{D}/e59q_{arm}_s{s}.json'
        if not os.path.exists(p):continue
        j=json.load(open(p));st=j['steps'];ce=[e['ce'] for e in st]
        jump=ans(j['reads']['1']['sqs'])-ans(W0['1']['sqs']) if '1' in j['reads'] and '1' in W0 else float('nan')
        r=dict(jump=jump,ce1=ce[0] if ce else float('nan'),cemax=max(ce) if ce else float('nan'),kmax=int(np.argmax(ce)) if ce else -1,last8=j.get('last8_ce',float('nan')),div=bool(j.get('diverged')),err=j.get('error'),can=(j['canary']-j['canary_w0']) if j.get('canary') is not None and j.get('canary_w0') is not None else float('nan'),nmin=min((e['applied_norm'] for e in st),default=float('nan')),nmax=max((e['applied_norm'] for e in st),default=float('nan')))
        rows.setdefault(arm,[]).append(r)
        pr(f'  seed {s} {arm:4s} jump {r["jump"]:+8.3f} | CE chunk1 {r["ce1"]:.3f} max {r["cemax"]:.3f} (chunk {r["kmax"]}) last8 {r["last8"]:.3f} | diverged {r["div"]} error {r["err"]} | canary - W0 {r["can"]:+.3f} | step norm {r["nmin"]:.4f}-{r["nmax"]:.4f}')
pr('== per arm over seeds: mean jump | mean CE max | mean last-8 CE | diverged seeds')
for arm,rs in rows.items():pr(f'  {arm:4s} jump {np.mean([r["jump"] for r in rs]):+8.3f} | CE max {np.mean([r["cemax"] for r in rs]):.3f} | last8 {np.mean([r["last8"] for r in rs]):.3f} | diverged {sum(r["div"] for r in rs)}/{len(rs)}')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
