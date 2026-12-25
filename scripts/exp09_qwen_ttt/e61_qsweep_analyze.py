"""Selection analysis of job 1405 'qsweep' (Qwen3-1.7B update-size x fast-layer sweep on the DEVELOPMENT seed 239; Hans 12/26 KST "Qwen 설정 선정은 독립적인 개발 시드에서 ISO1 R1 Within-set NLL을 주 기준으로, top-1을 보조 기준으로 ... 첫 업데이트의 손실 급증과 학습 안정성도 확인"; CPU; NEW file; implementation thread 12/26).
Per configuration (directory cfg_n<norm>_l<layers>): R1 'sqs' reads of NAT and ISO1 at 1 / 8 / 16 / 32 / 64 / 128 exposures and W0 (cband_W0). Within-set NLL over the 12 exposed candidates (gold + 11; = the R1 12-candidate decomposition of e61_r1decomp.py): -log p(gold) / sum_C p; top-1 within C; answer NLL -log p(gold); the first-update jump = answer NLL at exposure 1 minus W0; stability: error, diverged flag, last-8 write CE, canary drift, finite steps.
SELECTION RULE (fixed before the results): among the configurations whose NAT and ISO1 runs finished without error and with finite steps, the lowest ISO1 within-set NLL at exposure 128 (mean over the 16 read facts); ties (difference < 0.05) broken by the higher ISO1 top-1 at 128. The first-update jump and the other stability numbers are reported next to it (not part of the rule).
  python3 e61_qsweep_analyze.py --dir D [--seed 239] [--out FILE]"""
import sys,os,json,glob,math
import numpy as np
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');S=int(g('--seed','239'));OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def r1(sc):
    S_=np.asarray(sc,float)[:16];C=S_[:,:12];return dict(answer=float((-S_[:,0]).mean()),within=float((lse(C)-S_[:,0]).mean()),top1=float((C.argmax(1)==0).mean()))
rows=[]
for d in sorted(glob.glob(f'{D}/cfg_n*_l*')):
    nm=os.path.basename(d);w0p=f'{d}/cband_W0_s{S}.json';J={x:(json.load(open(f'{d}/e59q_{x}_s{S}.json')) if os.path.exists(f'{d}/e59q_{x}_s{S}.json') else None) for x in ('NAT','ISO1')}
    if not os.path.exists(w0p) or any(v is None for v in J.values()):pr(f'  {nm}: incomplete');continue
    W0=json.load(open(w0p))['reads'];res=dict(cfg=nm)
    for x,j in J.items():
        st=j['steps'];ok=j['error'] is None and all(math.isfinite(e['ce']) for e in st)
        e1=r1(j['reads']['1']['sqs']) if '1' in j['reads'] else None;w01=r1(W0['1']['sqs']) if '1' in W0 else None;e128=r1(j['reads']['128']['sqs']);w0128=r1(W0['128']['sqs'])
        res[x]=dict(ok=ok,diverged=j['diverged'],last8=j['last8_ce'],canary=j['canary']-j['canary_w0'],jump1=(e1['answer']-w01['answer']) if e1 and w01 else float('nan'),within128=e128['within'],top1_128=e128['top1'],answer128=e128['answer'],w0_within=w0128['within'],ce1=st[0]['ce'] if st else float('nan'),ce_max=max(e['ce'] for e in st) if st else float('nan'))
    rows.append(res)
pr(f'Qwen3-1.7B sweep, development seed {S}; R1 sqs, C = 12 exposed candidates (within-set uniform ln12 = 2.485); selection rule in the header')
for r in rows:
    for x in ('NAT','ISO1'):
        q=r[x];pr(f"  {r['cfg']:16s} {x:4s} ok {q['ok']} diverged {q['diverged']} | first-update jump (answer NLL e1 - W0) {q['jump1']:+7.3f} | write CE chunk1 {q['ce1']:.3f} max {q['ce_max']:.3f} last8 {q['last8']:.3f} | canary - W0 {q['canary']:+.3f} | e128 within {q['within128']:.3f} (W0 {q['w0_within']:.3f}) top1 {q['top1_128']:.3f} answer {q['answer128']:.3f}")
ok=[r for r in rows if r['NAT']['ok'] and r['ISO1']['ok']]
if ok:
    best=min(r['ISO1']['within128'] for r in ok);tie=[r for r in ok if r['ISO1']['within128']-best<0.05];sel=max(tie,key=lambda r:r['ISO1']['top1_128'])
    pr(f"\nSELECTED: {sel['cfg']} (ISO1 within-set e128 {sel['ISO1']['within128']:.3f}, top-1 {sel['ISO1']['top1_128']:.3f}; {len(tie)} configuration(s) within 0.05 of the best)")
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
