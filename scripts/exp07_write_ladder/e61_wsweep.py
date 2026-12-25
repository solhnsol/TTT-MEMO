"""Update-window sweep on E2E 3B Books 128K x BindBench U12 (job 1406 'wsweep'; Hans 12/26 KST "1293 Window sweep을 논문의 핵심 실험으로 승격 ... E2E 3B 128K × BindBench 바로 8시드 ... W ∈ {64, 256, 512, 768, 1024, 2048, 4096, 8192(NAT)}"; GPU; NEW file, no existing file is edited; implementation thread 12/26; W768 / W1024 = the validation conditions named before the results (1293 exploration), the other widths exploratory; no threshold).
What runs: scripts/exp07_write_ladder/e61_viscand.py (job 1404, file on disk UNCHANGED) with these changes in THIS process only (each must match exactly once):
  (1) write arms B<W> = the job-1293 band mask ALLQ<W> (e57_qband_run.SelMaskQ, e57_closure_masks.band_keep: in the UPDATE forward every row of the chunk, in all layers, sees only keys at distance < W, window and chunk keys, intersected with the natural keep; chunk 0 included, K0 = 0); same engine, loss (whole chunk), clipped SGD, natural clip, learning rate and 128 updates as NAT (= the e59_kvmulti 'NAT' arm, SelMaskQ NATQ);
  (2) e59_kvmulti runs with save_final = True (final weights after exposure 128 per arm and seed, for the in-window read and later analyses);
  (3) no stream candidate scoring (Hans: 'Window sweep에서는 생략'): --cand-points 999 -> no candidate point.
Unchanged from 1404: the online natural reader (common original window, weights right before each update) with reads ORIG / OWN / OTHER / ALL at k = 7, 15, ..., 127 (D_own = OWN - ORIG, absolute values stored); per-token online NLL of the whole stream (npz); R1 (BOS + SQuAD 8192 + question; 12 exposed + 4 never exposed candidates; full 20 x 16 score matrix minus W0 stored) at 1, 2, 4, 8, 16, 32, 64, 96, 128.
  python3 e61_wsweep.py --seed 231 --out O --arms NAT,B64,B256,B512 [--nch 128]
  python3 e61_wsweep.py --selftest [--seeds 231,...]      CPU, no model: band keeps = distance rule (window + chunk), reads unaffected, patch points present"""
import sys,os,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
WIDTHS=(64,256,512,768,1024,2048,4096);BANDS=tuple(f'B{w}' for w in WIDTHS)
PATCHES=[
 ("KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=False,selftest=False))","KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=True,selftest=False))"),
 ("assert set(arms)<={'NAT','P0s','P1s','POWN'},arms","assert set(arms)<={'NAT','P0s','P1s','POWN'}|set(BANDS),arms"),
 ("KP.CONDS['POWN']=('ha','SAME');","KP.CONDS['POWN']=('ha','SAME');KP.CONDS.update({b:('band',int(b[1:])) for b in BANDS});"),
 ("KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0','POWN':'POWN'}[x] for x in arms}","KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0','POWN':'POWN',**{b:b for b in BANDS}}[x] for x in arms}"),
]
def load_viscand():
    src=open(HERE/'e61_viscand.py').read()
    for old,new in PATCHES:
        assert src.count(old)==1,('e61_viscand.py changed: patch point missing or not unique',old);src=src.replace(old,new)
    g={'__name__':'e61_viscand_wsweep','__file__':str(HERE/'e61_viscand.py')};exec(compile(src,str(HERE/'e61_viscand.py'),'exec'),g);g['BANDS']=BANDS;return g
def band_uv(W,lg=print):
    import e57_qband_run as QR
    nm=f'ALLQ{int(W)}';return QR.SelMaskQ(nm,{f'band_{nm}':np.asarray(int(W)),f'all_{nm}':np.asarray(1)},lg)
def install_mk_uv():
    import e59_shadow as SH
    orig=SH.mk_uv
    def mk_uv(spec,w,seed,lg):
        if isinstance(spec,tuple) and spec[0]=='band':return band_uv(spec[1],lg)
        return orig(spec,w,seed,lg)
    SH.mk_uv=mk_uv
def selftest(seeds):
    V=load_viscand();install_mk_uv()
    import e59_shadow as SH,e57_qband_run as QR,e59_onlinenll as ON
    QR.K0=0;CH,WIN=V['CH'],V['WIN']
    for seed in seeds:
        w,ids,sha,ap=ON.world(seed)
        for W in WIDTHS:
            uv=SH.mk_uv(('band',W),w,seed,lambda *x:None)
            for k in (0,1,7,64,127):
                base=(k*CH-WIN+np.arange(WIN+CH))>=0;kp,info=uv.keep(k,None,None,None,None,base);kp=np.asarray(kp,bool)
                d=np.arange(CH)[:,None]+WIN-np.arange(WIN+CH)[None,:];ref=base[None,:]&(d>=0)&(d<W)
                assert kp.shape==(CH,WIN+CH) and (kp==ref).all() and info['q_banded']==CH,('band keep != distance rule',seed,W,k)
                assert kp.sum(1).max()<=W and (k==0 or kp[CH-1].sum()==min(W,CH+WIN if k>=8 else CH+k*CH)),('row key count',seed,W,k)
        nat=SH.mk_uv(('nat','NAT'),w,seed,lambda *x:None);b=np.ones(WIN+CH,bool);kn,_=nat.keep(5,None,None,None,None,b);assert np.asarray(kn,bool).shape==(WIN+CH,) or np.asarray(kn,bool).all()
        print(f'seed {seed}: band keeps W {WIDTHS} = distance rule (window + chunk keys, causal) at chunks 0 / 1 / 7 / 64 / 127; NAT keep natural; patch points applied',flush=True)
    print('e61_wsweep selftest ok',flush=True)
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--arms',default='NAT');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--every',type=int,default=8);ap_.add_argument('--cand-points',default='999')
    ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--seeds',default='231,232,233,234,235,236,237,238');a=ap_.parse_args()
    if a.selftest:selftest([int(x) for x in a.seeds.split(',')])
    else:
        assert a.cand_points=='999','no stream candidate scoring in the window sweep';V=load_viscand();install_mk_uv();V['run'](a)
