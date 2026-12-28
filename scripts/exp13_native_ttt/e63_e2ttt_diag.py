"""E2-TTT fast-weight accumulation diagnostic (job 1417; coordinator 12/28 after the 1413 result "친숙도가 거의 오르지 않았어요 ... 재정규화 아래에서도 갱신이 실제로 누적되는지"; GPU ~5 min; NEW file; uses e63_e2ttt_bind_d.py unchanged; implementation thread 12/28; descriptive).
Seed 231, U12 stream. Native states (one forward each) at W0, exposures 1, 8, 32, 128 and after DEL8192 from e128. Per state and layer (then mean / min / max over the 24 layers): cosine of w0 and of w1 with W0 (flattened per layer) and with the previous state, ||w - W0|| / ||W0||, the momentum buffer norms; NLL of one fixed unrelated probe text (DCLM tokens not in the stream) read with the patched state (SWA KV removed, as the BindBench reads); the R1 candidate score change vs W0 split into the COMMON shift (mean over a question's 16 candidates) and the candidate-SPECIFIC part (gold minus the mean of the 11 exposed others, exposed others minus never-exposed).
  python3 e63_e2ttt_diag.py --data D --out FILE"""
import sys,json,time,pathlib
import numpy as np,torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import e63_e2ttt_bind_d as B
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--data');OUT=g('--out');t0=time.monotonic()
m,snap=B.load();L=len(B.ttt_layers(m));z,meta=B.load_data(D,231);bos=meta['bos'];items=meta['items'];S=z['stream'].tolist();bg=z['background'].tolist();lm=z['lmtext'].tolist()
W0=[dict(w0=l.w0.data.reshape(l.w0.shape[0],-1).float().clone(),w1=l.w1.data.reshape(l.w1.shape[0],-1).float().clone()) for l in B.ttt_layers(m)]
states={'W0':None}
for e in (1,8,32,128):c,_=B.native(m,[bos]+S[:e*B.CHM]);states[f'e{e}']=B.fast_state(c,L);del c
c,_=B.native(m,[bos]+S[:128*B.CHM]+bg[:8192]);states['e128+DEL8192']=B.fast_state(c,L);del c
probe=[bos]+lm[100000:100448]
def probe_nll(st):
    x=torch.as_tensor(probe,device='cuda')[None]
    with B.Patch(m,st),torch.no_grad():lg=m(input_ids=x,use_cache=False).logits[0,:-1].float();lp=torch.log_softmax(lg,-1).gather(-1,x[0,1:,None])[:,0]
    return float(-lp.mean())
def flat(st,i,k):return (st[i][k].reshape(W0[i][k].shape[0],-1).float() if st is not None else W0[i][k]).flatten()
rep={'checkpoint':snap,'states':{}};prev=None;S0=np.asarray(B.read(m,None,items))
for name,st in states.items():
    r={}
    for k in ('w0','w1'):
        cw=[float(torch.nn.functional.cosine_similarity(flat(st,i,k),W0[i][k].flatten(),dim=0)) for i in range(L)]
        rel=[float((flat(st,i,k)-W0[i][k].flatten()).norm()/W0[i][k].flatten().norm()) for i in range(L)]
        cp=[float(torch.nn.functional.cosine_similarity(flat(st,i,k),flat(prev,i,k),dim=0)) for i in range(L)] if name!='W0' else None
        r[k]=dict(cos_W0_mean=float(np.mean(cw)),cos_W0_min=float(np.min(cw)),rel_change_mean=float(np.mean(rel)),rel_change_max=float(np.max(rel)),cos_prev_mean=(float(np.mean(cp)) if cp else None))
    if st is not None:r['momentum_norm_mean']=float(np.mean([x['m0'].float().norm().item() for x in st]));r['pending']=st[0]['buf']
    r['probe_nll']=probe_nll(st)
    Sx=np.asarray(B.read(m,st,items));d=Sx-S0;ex=np.asarray(items[0]['cand_exposed']);ne=int(ex.sum())
    r['cand_change']=dict(common_shift_mean=float(d.mean(1).mean()),common_shift_abs=float(np.abs(d.mean(1)).mean()),gold_minus_exposed_others=float((d[:,0]-d[:,1:ne].mean(1)).mean()),exposed_minus_never=float((d[:,1:ne].mean(1)-d[:,ne:].mean(1)).mean()),within_question_sd=float(d.std(1).mean()))
    rep['states'][name]=r;prev=st
    print(f'{name:14s} w0 cos(W0) {r["w0"]["cos_W0_mean"]:.5f} (min {r["w0"]["cos_W0_min"]:.5f}) rel {r["w0"]["rel_change_mean"]:.4f} cos(prev) {r["w0"]["cos_prev_mean"]} | w1 cos(W0) {r["w1"]["cos_W0_mean"]:.5f} rel {r["w1"]["rel_change_mean"]:.4f} | probe NLL {r["probe_nll"]:.4f} | candidates: common shift {r["cand_change"]["common_shift_mean"]:+.3f}, gold - exposed others {r["cand_change"]["gold_minus_exposed_others"]:+.3f}, exposed - never {r["cand_change"]["exposed_minus_never"]:+.3f}, within-question sd {r["cand_change"]["within_question_sd"]:.3f}'+(f' | momentum {r["momentum_norm_mean"]:.4f}' if 'momentum_norm_mean' in r else ''),flush=True)
rep['sec']=time.monotonic()-t0;rep['peak_mem_gb']=torch.cuda.max_memory_allocated()/2**30;json.dump(rep,open(OUT,'w'),indent=1);print(f'wrote {OUT} ({rep["sec"]:.0f}s, peak {rep["peak_mem_gb"]:.1f} GiB)')
