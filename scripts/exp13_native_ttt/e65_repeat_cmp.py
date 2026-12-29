"""Run-to-run float difference of the TTT e128 IMM state (coordinator 12/30 KST after the 1423 TTT-Linear check: own-frame R1 IMM e128 max abs 0.074 vs the stored 1412 scores). Inputs: two --repeat outputs of e65_native_fmt_run_b.py (same call, separate processes), the stored 1412 json and the query file; output: max / mean / median |diff| A vs B, A vs stored, B vs stored, and the per-seed matched binding and familiarity (16 x 16 own-frame R1, vs the stored W0) under stored / A / B (CPU; NEW file).
  python3 e65_repeat_cmp.py --a A.json --b B.json --stored S.json --fmt F.json [--out FILE]"""
import sys,json,numpy as np
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
A=np.asarray(json.load(open(g('--a')))['imm_own']);B=np.asarray(json.load(open(g('--b')))['imm_own']);J=json.load(open(g('--stored')));S=np.asarray(J['streams']['u12']['128']['IMM']);W=np.asarray(J['W0']);cf=json.load(open(g('--fmt')))['cand_fact']
def st(x,y):d=np.abs(x-y);return f'max {d.max():.4f} mean {d.mean():.4f} median {np.median(d):.4f}'
def m(M):
    d=M-W;b=np.mean([d[p,0]-np.mean([d[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]);f=(d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean();t=(M[:,:12].argmax(1)==0).mean();return f'binding {b:.4f} familiarity {f:.4f} top-1 {t:.4f}'
L=[f'run A vs run B (same call, separate processes): {st(A,B)}',f'run A vs stored 1412: {st(A,S)}',f'run B vs stored 1412: {st(B,S)}',f'stored 1412: {m(S)}',f'run A: {m(A)}',f'run B: {m(B)}']
print('\n'.join(L));o=g('--out')
if o:open(o,'w').write('\n'.join(L)+'\n')
